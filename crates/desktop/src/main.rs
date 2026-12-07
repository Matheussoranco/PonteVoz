#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod audio;
mod model_setup;

use crate::audio::{CpalHeadphonePlayback, CpalMicCapture};
use eframe::egui;
use live_translator_core::{
    CaptionEntry, CaptionKind, Clock, LiveSession, MetricsEvent, MetricsSink, SessionConfig,
    SessionCounters, SessionState, SystemClock, UiEvent, UiSink,
};
use live_translator_runtime::{
    AsrRuntimeConfig, ModelBundle, MtRuntimeConfig, OfflineReadiness, OptimaMtTranslator,
    SherpaStreamingAsr, SherpaSynthesizer, TtsRuntimeConfig,
};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

struct UiState {
    session_state: SessionState,
    current_caption: Option<CaptionEntry>,
    unclear_banner: Option<CaptionEntry>,
    scrollback: Vec<CaptionEntry>,
    counters: SessionCounters,
    latencies_ms: Vec<i64>,
    last_latency_ms: Option<i64>,
    error_banner: Option<String>,
}

impl Default for UiState {
    fn default() -> Self {
        Self {
            session_state: SessionState::Idle,
            current_caption: None,
            unclear_banner: None,
            scrollback: Vec::new(),
            counters: SessionCounters::default(),
            latencies_ms: Vec::new(),
            last_latency_ms: None,
            error_banner: None,
        }
    }
}

#[derive(Default, Clone)]
struct DownloadState {
    in_progress: bool,
    progress: f32,
    status: String,
    finished_ok: bool,
    error: Option<String>,
}

struct DesktopSink {
    ui_state: Arc<Mutex<UiState>>,
    ctx: egui::Context,
    metrics_file: Mutex<Option<std::fs::File>>,
}

impl UiSink for DesktopSink {
    fn emit(&self, event: UiEvent) {
        let mut st = self.ui_state.lock().unwrap();
        match event {
            UiEvent::StateChanged(s) => st.session_state = s,
            UiEvent::ActiveCaptionShown(entry) => {
                st.unclear_banner = None;
                st.current_caption = Some(entry.clone());
                insert_ordered(&mut st.scrollback, entry);
                st.counters.phrases_spoken += 1;
            }
            UiEvent::StaleCaptionInserted(entry) => {
                insert_ordered(&mut st.scrollback, entry);
                st.counters.stale_audio_drops += 1;
            }
            UiEvent::UnclearMarkerShown(entry) => {
                st.unclear_banner = Some(entry.clone());
                insert_ordered(&mut st.scrollback, entry);
                st.counters.unclear_misses += 1;
            }
            UiEvent::SessionCleared => {
                if let Some(c) = &mut st.current_caption {
                    c.wipe();
                }
                st.current_caption = None;
                if let Some(u) = &mut st.unclear_banner {
                    u.wipe();
                }
                st.unclear_banner = None;
                for entry in &mut st.scrollback {
                    entry.wipe();
                }
                st.scrollback.clear();
                st.counters = SessionCounters::default();
                st.latencies_ms.clear();
                st.last_latency_ms = None;
            }
        }
        drop(st);
        self.ctx.request_repaint();
    }
}

impl MetricsSink for DesktopSink {
    fn record(&self, event: MetricsEvent) {
        if let MetricsEvent::PhrasePlayed {
            end_to_onset_ms,
            mid_turn,
            ..
        } = &event
        {
            let mut st = self.ui_state.lock().unwrap();
            st.last_latency_ms = Some(*end_to_onset_ms);
            st.latencies_ms.push(*end_to_onset_ms);
            if *mid_turn {
                st.counters.mid_turn_spoken += 1;
            }
        }
        if let Ok(mut guard) = self.metrics_file.lock() {
            if let Some(f) = guard.as_mut() {
                if let Ok(line) = serde_json::to_string(&event) {
                    let _ = writeln!(f, "{line}");
                }
            }
        }
        self.ctx.request_repaint();
    }
}

fn insert_ordered(scrollback: &mut Vec<CaptionEntry>, entry: CaptionEntry) {
    match scrollback.binary_search_by_key(&entry.seq_id, |e| e.seq_id) {
        Ok(i) => scrollback[i] = entry,
        Err(i) => scrollback.insert(i, entry),
    }
}

struct PonteVozApp {
    models_dir: PathBuf,
    readiness: OfflineReadiness,
    download_state: Arc<Mutex<DownloadState>>,
    cafe_mode_denoiser: bool,
    stale_cutoff_ms: i64,
    threads: i32,
    metrics_path_input: String,
    show_telemetry: bool,
    ui_state: Arc<Mutex<UiState>>,
    sink: Arc<DesktopSink>,
    clock: Arc<SystemClock>,
    active_session: Option<Arc<LiveSession>>,
    active_mic: Option<CpalMicCapture>,
}

impl PonteVozApp {
    fn new(cc: &eframe::CreationContext<'_>, models_dir: PathBuf) -> Self {
        let readiness = probe_readiness(&models_dir);
        let ui_state = Arc::new(Mutex::new(UiState::default()));
        let sink = Arc::new(DesktopSink {
            ui_state: Arc::clone(&ui_state),
            ctx: cc.egui_ctx.clone(),
            metrics_file: Mutex::new(None),
        });

        Self {
            models_dir,
            readiness,
            download_state: Arc::new(Mutex::new(DownloadState::default())),
            cafe_mode_denoiser: false,
            stale_cutoff_ms: 2500,
            threads: 4,
            metrics_path_input: String::new(),
            show_telemetry: true,
            ui_state,
            sink,
            clock: Arc::new(SystemClock::new()),
            active_session: None,
            active_mic: None,
        }
    }

    fn refresh_readiness(&mut self) {
        self.readiness = probe_readiness(&self.models_dir);
    }

    fn start_model_download(&mut self, ctx: &egui::Context) {
        {
            let mut ds = self.download_state.lock().unwrap();
            if ds.in_progress {
                return;
            }
            ds.in_progress = true;
            ds.progress = 0.0;
            ds.status = "Starting download...".to_string();
            ds.finished_ok = false;
            ds.error = None;
        }

        let ds = Arc::clone(&self.download_state);
        let dir = self.models_dir.clone();
        let ctx_clone = ctx.clone();

        std::thread::Builder::new()
            .name("pontevoz-model-dl".into())
            .spawn(move || {
                let res = model_setup::download_all_models(&dir, |msg, frac| {
                    let mut st = ds.lock().unwrap();
                    st.status = msg;
                    st.progress = frac;
                    ctx_clone.request_repaint();
                });
                let mut st = ds.lock().unwrap();
                st.in_progress = false;
                match res {
                    Ok(()) => {
                        st.finished_ok = true;
                        st.progress = 1.0;
                        st.error = None;
                    }
                    Err(e) => {
                        st.finished_ok = false;
                        st.error = Some(format!("Download failed (check internet): {e}"));
                    }
                }
                ctx_clone.request_repaint();
            })
            .ok();
    }

    fn start_session(&mut self) {
        if self.active_session.is_some() {
            return;
        }
        self.ui_state.lock().unwrap().error_banner = None;

        let res = (|| -> anyhow::Result<(Arc<LiveSession>, CpalMicCapture)> {
            // Optional numeric-only telemetry output file (never writes speech or text).
            {
                let mut f_guard = self.sink.metrics_file.lock().unwrap();
                let trimmed = self.metrics_path_input.trim();
                if !trimmed.is_empty() {
                    let path = PathBuf::from(trimmed);
                    if let Some(parent) = path.parent() {
                        if !parent.as_os_str().is_empty() {
                            std::fs::create_dir_all(parent)?;
                        }
                    }
                    *f_guard = Some(
                        OpenOptions::new()
                            .create(true)
                            .write(true)
                            .truncate(true)
                            .open(path)?,
                    );
                } else {
                    *f_guard = None;
                }
            }

            let bundle = ModelBundle::discover(&self.models_dir, None)?;
            let asr = SherpaStreamingAsr::from_bundle(
                &bundle,
                AsrRuntimeConfig {
                    num_threads: self.threads,
                    enable_denoiser: self.cafe_mode_denoiser,
                    ..Default::default()
                },
            )?;
            let mt = Arc::new(OptimaMtTranslator::from_dir(
                &bundle.mt_dir,
                MtRuntimeConfig {
                    num_threads: self.threads as usize,
                    ..Default::default()
                },
            )?);
            let tts = Arc::new(SherpaSynthesizer::from_paths(
                &bundle.tts,
                TtsRuntimeConfig {
                    num_threads: self.threads,
                    ..Default::default()
                },
            )?);
            let playback = Arc::new(CpalHeadphonePlayback::open_default(
                Arc::clone(&self.clock) as Arc<dyn Clock>,
            )?);

            let mut scfg = SessionConfig::default();
            scfg.stale_cutoff_ms = self.stale_cutoff_ms;

            let session = Arc::new(LiveSession::new(
                scfg,
                Box::new(asr),
                mt,
                tts,
                playback,
                Arc::clone(&self.clock) as Arc<dyn Clock>,
                self.sink.clone(),
                self.sink.clone(),
            ));
            session.start();

            let sess_mic = Arc::clone(&session);
            let clk_mic = Arc::clone(&self.clock);
            let mic = CpalMicCapture::start(move |frame_16k| {
                let now = clk_mic.now_ms();
                let _ = sess_mic.push_audio_frame(frame_16k, now);
            })?;

            Ok((session, mic))
        })();

        match res {
            Ok((session, mic)) => {
                self.active_session = Some(session);
                self.active_mic = Some(mic);
            }
            Err(err) => {
                self.ui_state.lock().unwrap().error_banner =
                    Some(format!("Could not start: {err}"));
            }
        }
    }

    fn stop_session(&mut self) {
        // Drop mic stream first so capture halts immediately.
        self.active_mic = None;
        if let Some(session) = self.active_session.take() {
            session.stop();
        }
        *self.sink.metrics_file.lock().unwrap() = None;
    }
}

impl Drop for PonteVozApp {
    fn drop(&mut self) {
        self.stop_session();
    }
}

impl eframe::App for PonteVozApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let dl_snap = {
            let mut ds = self.download_state.lock().unwrap();
            let snap = ds.clone();
            if ds.finished_ok {
                ds.finished_ok = false;
            }
            snap
        };
        if dl_snap.finished_ok {
            self.refresh_readiness();
        }

        let snap_state;
        let current_cap;
        let unclear_banner;
        let scrollback;
        let counters;
        let last_lat;
        let median_lat;
        let err_banner;

        {
            let st = self.ui_state.lock().unwrap();
            snap_state = st.session_state;
            current_cap = st.current_caption.clone();
            unclear_banner = st.unclear_banner.clone();
            scrollback = st.scrollback.clone();
            counters = st.counters;
            last_lat = st.last_latency_ms;
            median_lat = if st.latencies_ms.is_empty() {
                None
            } else {
                let mut sorted = st.latencies_ms.clone();
                sorted.sort_unstable();
                Some(sorted[sorted.len() / 2])
            };
            err_banner = st.error_banner.clone();
        }

        let listening = snap_state == SessionState::Listening;

        egui::TopBottomPanel::top("header").show(ctx, |ui| {
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.heading("PonteVoz  PT-BR → EN");
                ui.separator();

                let (badge_color, badge_text) = if self.readiness.ready {
                    (
                        egui::Color32::from_rgb(34, 160, 88),
                        self.readiness.summary.as_str(),
                    )
                } else {
                    (
                        egui::Color32::from_rgb(200, 120, 30),
                        self.readiness.summary.as_str(),
                    )
                };
                ui.colored_label(badge_color, badge_text);

                if !self.readiness.ready && !dl_snap.in_progress && ui.button("Recheck").clicked() {
                    self.refresh_readiness();
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if listening {
                        let stop_btn = egui::Button::new(
                            egui::RichText::new("STOP & CLEAR")
                                .strong()
                                .color(egui::Color32::WHITE),
                        )
                        .fill(egui::Color32::from_rgb(195, 45, 45));
                        if ui.add(stop_btn).clicked() {
                            self.stop_session();
                        }
                        ui.colored_label(
                            egui::Color32::from_rgb(230, 60, 60),
                            "● LISTENING (HEADPHONES ACTIVE)",
                        );
                    } else {
                        let start_btn = egui::Button::new(
                            egui::RichText::new("START SESSION")
                                .strong()
                                .color(egui::Color32::WHITE),
                        )
                        .fill(egui::Color32::from_rgb(35, 130, 85));
                        if ui.add_enabled(self.readiness.ready, start_btn).clicked() {
                            self.start_session();
                        }
                        ui.label("Idle (nothing saved)");
                    }
                });
            });

            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.add_enabled(
                    !listening,
                    egui::Checkbox::new(&mut self.cafe_mode_denoiser, "Busy Café Denoiser (GTCRN)"),
                );
                ui.separator();
                ui.label("Stale cutoff (ms):");
                ui.add_enabled(
                    !listening,
                    egui::DragValue::new(&mut self.stale_cutoff_ms).range(800..=6000),
                );
                ui.separator();
                ui.checkbox(&mut self.show_telemetry, "Timing Telemetry");
            });
            ui.add_space(4.0);
        });

        if self.show_telemetry {
            egui::TopBottomPanel::bottom("telemetry").show(ctx, |ui| {
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label(format!(
                        "Spoken: {} | Mid-turn: {} | Stale drops: {} | Unclear gaps: {}",
                        counters.phrases_spoken,
                        counters.mid_turn_spoken,
                        counters.stale_audio_drops,
                        counters.unclear_misses
                    ));
                    ui.separator();
                    let lat_str = match (last_lat, median_lat) {
                        (Some(l), Some(m)) => {
                            format!("Last: {l} ms | Median: {m} ms (target <= 1000 ms)")
                        }
                        _ => "Latency: --".to_string(),
                    };
                    ui.label(lat_str);
                });
                ui.horizontal(|ui| {
                    ui.label("Numeric-only JSONL log (optional, zero text/audio):");
                    ui.add_enabled(
                        !listening,
                        egui::TextEdit::singleline(&mut self.metrics_path_input)
                            .hint_text("e.g. runs/dell-quiet.jsonl"),
                    );
                });
                ui.add_space(4.0);
            });
        }

        egui::CentralPanel::default().show(ctx, |ui| {
            if let Some(err) = err_banner {
                ui.colored_label(egui::Color32::from_rgb(220, 70, 70), err);
                ui.add_space(6.0);
            }

            if !self.readiness.ready {
                ui.group(|ui| {
                    ui.heading("One-Time Offline Model Setup");
                    ui.label("Click below once while connected to Wi-Fi to download the local Portuguese → English speech models (~350 MB).");
                    ui.label("Once it says 'Offline Ready', you can disconnect from the internet completely.");
                    ui.add_space(6.0);

                    if dl_snap.in_progress {
                        ui.add(
                            egui::ProgressBar::new(dl_snap.progress)
                                .text(&dl_snap.status)
                                .animate(true),
                        );
                    } else {
                        let dl_btn = egui::Button::new(
                            egui::RichText::new("Download Offline Models (~350 MB)")
                                .strong()
                                .color(egui::Color32::WHITE),
                        )
                        .fill(egui::Color32::from_rgb(45, 115, 200));
                        if ui.add(dl_btn).clicked() {
                            self.start_model_download(ctx);
                        }
                        if let Some(err) = &dl_snap.error {
                            ui.add_space(4.0);
                            ui.colored_label(egui::Color32::from_rgb(220, 70, 70), err);
                        }
                    }
                    ui.add_space(4.0);
                    ui.label(
                        egui::RichText::new(format!("Storage folder: {}", self.models_dir.display()))
                            .small()
                            .color(egui::Color32::GRAY),
                    );
                });
                ui.add_space(10.0);
            }

            // Current aligned caption panel (shown strictly when headphone audio starts).
            egui::Frame::group(ui.style())
                .inner_margin(16.0)
                .show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    ui.set_min_height(96.0);
                    ui.label(
                        egui::RichText::new("NOW SPEAKING")
                            .small()
                            .color(egui::Color32::GRAY),
                    );
                    ui.add_space(6.0);
                    if let Some(cap) = &current_cap {
                        ui.label(egui::RichText::new(&cap.text).size(28.0).strong());
                    } else if listening {
                        ui.label(
                            egui::RichText::new("Listening for Portuguese speech...")
                                .size(20.0)
                                .italics()
                                .color(egui::Color32::GRAY),
                        );
                    } else {
                        ui.label(
                            egui::RichText::new("Put on headphones and press START SESSION.")
                                .size(18.0)
                                .color(egui::Color32::GRAY),
                        );
                    }

                    if let Some(banner) = &unclear_banner {
                        ui.add_space(8.0);
                        ui.colored_label(
                            egui::Color32::from_rgb(230, 165, 45),
                            format!("⚠ {}", banner.text),
                        );
                    }
                });

            ui.add_space(12.0);
            ui.label(
                egui::RichText::new("SESSION SCROLLBACK (in-memory only — cleared on Stop)")
                    .small()
                    .color(egui::Color32::GRAY),
            );
            ui.separator();

            egui::ScrollArea::vertical()
                .stick_to_bottom(true)
                .show(ui, |ui| {
                    for entry in &scrollback {
                        ui.horizontal_wrapped(|ui| match entry.kind {
                            CaptionKind::Spoken => {
                                ui.label(egui::RichText::new(&entry.text).size(17.0));
                            }
                            CaptionKind::StaleAudioSkipped => {
                                ui.colored_label(
                                    egui::Color32::from_rgb(160, 175, 200),
                                    format!("{}  [audio skipped]", entry.text),
                                );
                            }
                            CaptionKind::UnclearMarker => {
                                ui.colored_label(
                                    egui::Color32::from_rgb(220, 160, 50),
                                    format!("— {} —", entry.text),
                                );
                            }
                        });
                        ui.add_space(4.0);
                    }
                });
        });
    }
}

fn probe_readiness(models_dir: &PathBuf) -> OfflineReadiness {
    ModelBundle::discover(models_dir, None)
        .map(|b| b.check_readiness())
        .unwrap_or_else(|e| OfflineReadiness {
            ready: false,
            missing_files: Vec::new(),
            total_bytes: 0,
            summary: format!("Setup needed: {e}"),
        })
}

fn default_models_dir() -> PathBuf {
    if let Some(arg) = std::env::args().nth(1) {
        return PathBuf::from(arg);
    }
    // 1) Portable folder: `models/` right next to PonteVoz.exe (if already present or writable).
    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            let beside_exe = exe_dir.join("models");
            if beside_exe.exists() {
                return beside_exe;
            }
            if let Ok(test) = std::fs::create_dir_all(&beside_exe) {
                let _ = test;
                return beside_exe;
            }
        }
    }
    // 2) Fallback to LocalAppData on Windows or local ./models.
    if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
        return PathBuf::from(local_app_data).join("PonteVoz").join("models");
    }
    PathBuf::from("models")
}

fn main() -> eframe::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .init();

    let models_dir = default_models_dir();

    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([880.0, 640.0])
            .with_title("PonteVoz — Live Translator (PT-BR → EN, Offline)"),
        ..Default::default()
    };

    eframe::run_native(
        "PonteVoz",
        native_options,
        Box::new(move |cc| Ok(Box::new(PonteVozApp::new(cc, models_dir)))),
    )
}
