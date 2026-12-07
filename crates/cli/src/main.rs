use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use live_translator_core::{
    AudioChunk, AudioPlayback, Clock, CoreError, LiveSession, MetricsEvent, MetricsSink,
    SessionConfig, Synthesizer, SystemClock, Translator, UiEvent, UiSink,
};
use live_translator_runtime::{
    AsrRuntimeConfig, ModelBundle, MtRuntimeConfig, OptimaMtTranslator, SherpaStreamingAsr,
    SherpaSynthesizer, TtsRuntimeConfig,
};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Parser)]
#[command(
    name = "live-translator-cli",
    about = "Offline PT-BR -> EN live translator benchmark & smoke harness"
)]
struct Cli {
    #[arg(long, default_value = "models")]
    models_dir: PathBuf,
    #[arg(long)]
    asr_profile: Option<String>,
    #[arg(long, default_value_t = 4)]
    threads: i32,
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Verify that all required models exist locally for offline operation.
    Check,
    /// Measure local PT -> EN MT and EN TTS latency on a single Portuguese phrase.
    ProbeText {
        text: String,
        #[arg(long, default_value_t = 3)]
        supertonic_steps: i32,
    },
    /// Generate a repeatable 16 kHz mono Brazilian Portuguese conversation WAV fixture.
    GenFixture {
        #[arg(long, default_value = "fixtures/generated/quiet_pt_br.wav")]
        output: PathBuf,
        /// Add synthetic café ambient noise (dB SNR, e.g. 12.0) to simulate a busy café.
        #[arg(long)]
        cafe_noise_snr_db: Option<f32>,
    },
    /// Deterministic WAV-seam benchmark through the full live streaming pipeline.
    BenchWav {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        metrics_out: Option<PathBuf>,
        /// Feed audio at real-time 1x pacing to measure live latency & staleness accurately.
        #[arg(long, default_value_t = true)]
        realtime: bool,
        /// Enable GTCRN online speech denoiser (busy café mode).
        #[arg(long, default_value_t = false)]
        denoiser: bool,
        #[arg(long, default_value_t = 2500)]
        stale_cutoff_ms: i64,
        #[arg(long, default_value_t = 3)]
        supertonic_steps: i32,
        /// Artificial extra playback delay (ms) to test stale-drop behavior deterministically.
        #[arg(long, default_value_t = 0)]
        inject_playback_delay_ms: u64,
    },
}

struct JsonlMetricsSink {
    file: Option<Mutex<std::fs::File>>,
    events: Mutex<Vec<MetricsEvent>>,
}

impl JsonlMetricsSink {
    fn new(path: Option<&PathBuf>) -> Result<Self> {
        let file = if let Some(p) = path {
            if let Some(parent) = p.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
            let f = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(p)
                .with_context(|| format!("opening metrics output {}", p.display()))?;
            Some(Mutex::new(f))
        } else {
            None
        };
        Ok(Self {
            file,
            events: Mutex::new(Vec::new()),
        })
    }

    fn events(&self) -> Vec<MetricsEvent> {
        self.events.lock().unwrap().clone()
    }
}

impl MetricsSink for JsonlMetricsSink {
    fn record(&self, event: MetricsEvent) {
        if let Some(f_mtx) = &self.file {
            if let Ok(line) = serde_json::to_string(&event) {
                if let Ok(mut f) = f_mtx.lock() {
                    let _ = writeln!(f, "{line}");
                }
            }
        }
        self.events.lock().unwrap().push(event);
    }
}

struct ConsoleUiSink;
impl UiSink for ConsoleUiSink {
    fn emit(&self, event: UiEvent) {
        match event {
            UiEvent::StateChanged(s) => println!("[state] {s:?}"),
            UiEvent::ActiveCaptionShown(c) => {
                println!(
                    "[PLAY  #{:02} @ {:>6}ms] {}",
                    c.seq_id, c.timestamp_ms, c.text
                );
            }
            UiEvent::StaleCaptionInserted(c) => {
                println!(
                    "[STALE #{:02} @ {:>6}ms] {} (audio skipped)",
                    c.seq_id, c.timestamp_ms, c.text
                );
            }
            UiEvent::UnclearMarkerShown(c) => {
                println!(
                    "[GAP   #{:02} @ {:>6}ms] {}",
                    c.seq_id, c.timestamp_ms, c.text
                );
            }
            UiEvent::SessionCleared => println!("[state] Session cleared (in-memory wiped)"),
        }
    }
}

/// Simulated real-time headphone playback for deterministic headless benchmarks.
struct SimulatedHeadphonePlayback {
    clock: Arc<SystemClock>,
    cancelled: AtomicBool,
    inject_delay_ms: u64,
}

impl SimulatedHeadphonePlayback {
    fn new(clock: Arc<SystemClock>, inject_delay_ms: u64) -> Self {
        Self {
            clock,
            cancelled: AtomicBool::new(false),
            inject_delay_ms,
        }
    }
}

impl AudioPlayback for SimulatedHeadphonePlayback {
    fn play_blocking(
        &self,
        _seq_id: u64,
        audio: AudioChunk,
        on_onset: Box<dyn FnOnce(i64) + Send>,
    ) -> Result<(), CoreError> {
        self.cancelled.store(false, Ordering::SeqCst);
        std::thread::sleep(Duration::from_millis(15));
        if self.cancelled.load(Ordering::SeqCst) {
            return Ok(());
        }
        let onset = self.clock.now_ms();
        on_onset(onset);

        let total_ms = audio.duration_ms() + self.inject_delay_ms;
        let deadline = Instant::now() + Duration::from_millis(total_ms);
        while Instant::now() < deadline {
            if self.cancelled.load(Ordering::SeqCst) {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        Ok(())
    }

    fn stop_and_flush(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
    }
}

fn resample_to_16k(mono: &[f32], src_sr: u32) -> Vec<f32> {
    if src_sr == 16_000 || mono.is_empty() {
        return mono.to_vec();
    }
    let ratio = src_sr as f64 / 16_000.0;
    let out_len = (mono.len() as f64 / ratio).floor() as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f64 * ratio;
        let idx = (pos as usize).min(mono.len() - 1);
        let frac = (pos - idx as f64) as f32;
        let s0 = mono[idx];
        let s1 = mono.get(idx + 1).copied().unwrap_or(s0);
        out.push(s0 + (s1 - s0) * frac);
    }
    out
}

fn load_wav_16k_mono(path: &PathBuf) -> Result<Vec<f32>> {
    let mut reader =
        hound::WavReader::open(path).with_context(|| format!("opening WAV {}", path.display()))?;
    let spec = reader.spec();
    let channels = spec.channels as usize;
    let raw: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .collect::<std::result::Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let max_val = (1i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|r| r.map(|v| v as f32 / max_val))
                .collect::<std::result::Result<_, _>>()?
        }
    };

    let mono: Vec<f32> = if channels == 1 {
        raw
    } else {
        raw.chunks(channels)
            .map(|frame| frame.iter().sum::<f32>() / channels as f32)
            .collect()
    };
    Ok(resample_to_16k(&mono, spec.sample_rate))
}

fn generate_pt_fixture(
    bundle: &ModelBundle,
    threads: i32,
    output: &PathBuf,
    cafe_noise_snr_db: Option<f32>,
) -> Result<()> {
    let tts = SherpaSynthesizer::from_paths(
        &bundle.tts,
        TtsRuntimeConfig {
            num_threads: threads,
            speed: 1.0,
            supertonic_steps: 5,
            ..Default::default()
        },
    )?;

    // Mix of short Brazilian Portuguese phrases + a longer multi-clause turn.
    let turns = [
        ("Bom dia pessoal, tudo bem com vocês?", 1200usize),
        (
            "Então a gente precisa decidir hoje o cronograma do projeto, porque o cliente pediu uma atualização ainda esta semana e o time de design já terminou as telas.",
            1500,
        ),
        ("Você pode revisar o relatório depois do almoço?", 1200),
        (
            "Perfeito, vamos nos encontrar na sala dois às três horas.",
            1000,
        ),
    ];

    let mut pcm_16k: Vec<f32> = vec![0.0; 16_000 / 2]; // 500ms lead-in silence
    for (pt_line, pause_ms) in turns {
        let chunk = tts.synthesize_lang(pt_line, "pt")?;
        let resampled = resample_to_16k(&chunk.samples, chunk.sample_rate);
        pcm_16k.extend_from_slice(&resampled);
        pcm_16k.extend(std::iter::repeat_n(0.0f32, (16_000 * pause_ms) / 1000));
    }

    // Optional deterministic pink-ish ambient café noise mix.
    if let Some(snr_db) = cafe_noise_snr_db {
        let speech_rms = (pcm_16k
            .iter()
            .map(|s| (*s as f64) * (*s as f64))
            .sum::<f64>()
            / pcm_16k.len().max(1) as f64)
            .sqrt();
        let noise_rms = speech_rms / 10f64.powf(snr_db as f64 / 20.0);
        let mut rng_state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut lp = 0.0f64;
        for s in &mut pcm_16k {
            // Deterministic LCG + low-pass filter to approximate room/café chatter spectrum.
            rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u = ((rng_state >> 33) as f64 / (1u64 << 31) as f64) * 2.0 - 1.0;
            lp = 0.85 * lp + 0.15 * u;
            *s = (*s + (lp * noise_rms * 2.8) as f32).clamp(-0.98, 0.98);
        }
    }

    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 16_000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(output, spec)?;
    for s in &pcm_16k {
        writer.write_sample((s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16)?;
    }
    writer.finalize()?;
    println!(
        "Wrote {} ({:.2}s @ 16kHz, cafe_noise_snr_db={:?})",
        output.display(),
        pcm_16k.len() as f64 / 16_000.0,
        cafe_noise_snr_db
    );
    Ok(())
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .init();

    let cli = Cli::parse();
    let bundle = ModelBundle::discover(&cli.models_dir, cli.asr_profile.as_deref())?;
    let readiness = bundle.check_readiness();

    match cli.cmd {
        Command::Check => {
            println!("{}", readiness.summary);
            if !readiness.ready {
                for m in &readiness.missing_files {
                    println!("  missing: {}", m.display());
                }
                bail!("offline models incomplete");
            }
            Ok(())
        }
        Command::GenFixture {
            output,
            cafe_noise_snr_db,
        } => {
            if !readiness.ready {
                bail!("{}", readiness.summary);
            }
            generate_pt_fixture(&bundle, cli.threads, &output, cafe_noise_snr_db)
        }
        Command::ProbeText {
            text,
            supertonic_steps,
        } => {
            if !readiness.ready {
                bail!("{}", readiness.summary);
            }
            let t0 = Instant::now();
            let mt = OptimaMtTranslator::from_dir(
                &bundle.mt_dir,
                MtRuntimeConfig {
                    num_threads: cli.threads as usize,
                    ..Default::default()
                },
            )?;
            let mt_load = t0.elapsed();

            let t1 = Instant::now();
            let tts = SherpaSynthesizer::from_paths(
                &bundle.tts,
                TtsRuntimeConfig {
                    num_threads: cli.threads,
                    supertonic_steps,
                    ..Default::default()
                },
            )?;
            let tts_load = t1.elapsed();

            let t_mt = Instant::now();
            let en = mt.translate_pt_to_en(&text)?;
            let mt_ms = t_mt.elapsed().as_secs_f64() * 1000.0;

            let t_tts = Instant::now();
            let audio = tts.synthesize_en(&en)?;
            let tts_ms = t_tts.elapsed().as_secs_f64() * 1000.0;

            println!(
                "MT load:  {:.0} ms | TTS load: {:.0} ms",
                mt_load.as_secs_f64() * 1000.0,
                tts_load.as_secs_f64() * 1000.0
            );
            println!("PT input: {text}");
            println!("EN out:   {en}");
            println!(
                "Timing:   MT={mt_ms:.1} ms | TTS={tts_ms:.1} ms | Total={:.1} ms | Audio={} ms ({} Hz)",
                mt_ms + tts_ms,
                audio.duration_ms(),
                audio.sample_rate
            );
            Ok(())
        }
        Command::BenchWav {
            input,
            metrics_out,
            realtime,
            denoiser,
            stale_cutoff_ms,
            supertonic_steps,
            inject_playback_delay_ms,
        } => {
            if !readiness.ready {
                bail!("{}", readiness.summary);
            }
            let samples = load_wav_16k_mono(&input)?;
            let total_audio_ms = (samples.len() as u64 * 1000) / 16_000;
            println!(
                "Loaded {} ({:.2}s @ 16kHz), ASR={}, denoiser={}, stale_cutoff={}ms",
                input.display(),
                total_audio_ms as f64 / 1000.0,
                bundle.asr.profile,
                denoiser,
                stale_cutoff_ms
            );

            let asr = SherpaStreamingAsr::from_bundle(
                &bundle,
                AsrRuntimeConfig {
                    num_threads: cli.threads,
                    enable_denoiser: denoiser,
                    ..Default::default()
                },
            )?;
            let mt = Arc::new(OptimaMtTranslator::from_dir(
                &bundle.mt_dir,
                MtRuntimeConfig {
                    num_threads: cli.threads as usize,
                    ..Default::default()
                },
            )?);
            let tts = Arc::new(SherpaSynthesizer::from_paths(
                &bundle.tts,
                TtsRuntimeConfig {
                    num_threads: cli.threads,
                    supertonic_steps,
                    ..Default::default()
                },
            )?);

            let clock = Arc::new(SystemClock::new());
            let playback = Arc::new(SimulatedHeadphonePlayback::new(
                Arc::clone(&clock),
                inject_playback_delay_ms,
            ));
            let metrics = Arc::new(JsonlMetricsSink::new(metrics_out.as_ref())?);
            let ui = Arc::new(ConsoleUiSink);

            let mut scfg = SessionConfig::default();
            scfg.stale_cutoff_ms = stale_cutoff_ms;

            let session = LiveSession::new(
                scfg,
                Box::new(asr),
                mt,
                tts,
                playback,
                clock.clone(),
                metrics.clone(),
                ui,
            );

            session.start();
            let chunk_samples = 1280usize;
            let mut padded = samples;
            padded.extend(std::iter::repeat_n(0.0f32, 16_000 * 2));

            let start_instant = Instant::now();
            for (idx, chunk) in padded.chunks(chunk_samples).enumerate() {
                let target_elapsed = Duration::from_millis(((idx + 1) as u64) * 80);
                if realtime {
                    if let Some(wait) = target_elapsed.checked_sub(start_instant.elapsed()) {
                        std::thread::sleep(wait);
                    }
                }
                let frame_end = clock.now_ms();
                session.push_audio_frame(chunk, frame_end)?;
            }

            session.flush_workers();
            let counters = session.stop().unwrap_or_default();

            let mut latencies: Vec<i64> = metrics
                .events()
                .iter()
                .filter_map(|e| match e {
                    MetricsEvent::PhrasePlayed {
                        end_to_onset_ms, ..
                    } => Some(*end_to_onset_ms),
                    _ => None,
                })
                .collect();
            latencies.sort_unstable();
            let median = if latencies.is_empty() {
                None
            } else {
                Some(latencies[latencies.len() / 2])
            };

            println!("--- Summary (numeric only, zero text persisted) ---");
            println!(
                "committed={} spoken={} mid_turn={} stale_drops={} unclear_misses={} median_end_to_onset_ms={:?}",
                counters.phrases_committed,
                counters.phrases_spoken,
                counters.mid_turn_spoken,
                counters.stale_audio_drops,
                counters.unclear_misses,
                median
            );
            Ok(())
        }
    }
}
