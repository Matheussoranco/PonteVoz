use crate::asr::{AsrRuntimeConfig, SherpaStreamingAsr};
use crate::model_store::ModelBundle;
use crate::translator::{MtRuntimeConfig, OptimaMtTranslator};
use crate::tts::{SherpaSynthesizer, TtsRuntimeConfig};
use live_translator_core::{
    AudioChunk, AudioPlayback, Clock, CoreError, LiveSession, MetricsEvent, MetricsSink,
    SessionConfig, SessionState, SystemClock, UiEvent, UiSink,
};
use std::ffi::{CStr, CString, c_char, c_void};
use std::path::Path;
use std::sync::Arc;

pub const LT_UI_STATE_IDLE: i32 = 0;
pub const LT_UI_STATE_LISTENING: i32 = 1;
pub const LT_UI_ACTIVE_CAPTION: i32 = 2;
pub const LT_UI_STALE_CAPTION: i32 = 3;
pub const LT_UI_UNCLEAR_MARKER: i32 = 4;
pub const LT_UI_SESSION_CLEARED: i32 = 5;

pub type LtUiCallback = Option<
    extern "C" fn(
        user_data: *mut c_void,
        event_kind: i32,
        seq_id: u64,
        timestamp_ms: i64,
        text_utf8: *const c_char,
    ),
>;

pub type LtOnsetCallback = extern "C" fn(onset_ctx: *mut c_void, actual_onset_ms: i64);

pub type LtPlayAudioCallback = Option<
    extern "C" fn(
        user_data: *mut c_void,
        seq_id: u64,
        samples: *const f32,
        sample_count: i32,
        sample_rate: i32,
        onset_cb: LtOnsetCallback,
        onset_ctx: *mut c_void,
    ) -> i32,
>;

pub type LtStopAudioCallback = Option<extern "C" fn(user_data: *mut c_void)>;
pub type LtMetricsCallback =
    Option<extern "C" fn(user_data: *mut c_void, json_line_utf8: *const c_char)>;

#[repr(C)]
pub struct LtEngineConfig {
    pub models_dir: *const c_char,
    pub asr_profile: *const c_char,
    pub num_threads: i32,
    pub enable_denoiser: i32,
    pub stale_cutoff_ms: i64,
    pub supertonic_steps: i32,
}

pub struct LtEngine {
    session: LiveSession,
    clock: Arc<SystemClock>,
}

struct CallbackPlayback {
    play_cb: LtPlayAudioCallback,
    stop_cb: LtStopAudioCallback,
    user_data: usize,
}

unsafe impl Send for CallbackPlayback {}
unsafe impl Sync for CallbackPlayback {}

fn drop_onset_ctx(onset_ctx: *mut c_void) {
    if onset_ctx.is_null() {
        return;
    }
    let _boxed: Box<Box<dyn FnOnce(i64) + Send>> =
        unsafe { Box::from_raw(onset_ctx as *mut Box<dyn FnOnce(i64) + Send>) };
}

extern "C" fn onset_trampoline(onset_ctx: *mut c_void, actual_onset_ms: i64) {
    if onset_ctx.is_null() {
        return;
    }
    let boxed: Box<Box<dyn FnOnce(i64) + Send>> =
        unsafe { Box::from_raw(onset_ctx as *mut Box<dyn FnOnce(i64) + Send>) };
    (*boxed)(actual_onset_ms);
}

impl AudioPlayback for CallbackPlayback {
    fn play_blocking(
        &self,
        seq_id: u64,
        audio: AudioChunk,
        on_onset: Box<dyn FnOnce(i64) + Send>,
    ) -> Result<(), CoreError> {
        let Some(play_cb) = self.play_cb else {
            return Ok(());
        };
        let ctx = Box::into_raw(Box::new(on_onset)) as *mut c_void;
        let rc = play_cb(
            self.user_data as *mut c_void,
            seq_id,
            audio.samples.as_ptr(),
            audio.samples.len() as i32,
            audio.sample_rate as i32,
            onset_trampoline,
            ctx,
        );
        if rc != 0 {
            // The platform declined playback and (by contract) will not fire the
            // onset callback, so free the boxed closure here to avoid a leak.
            drop_onset_ctx(ctx);
            Err(CoreError::Playback(format!(
                "platform playback callback returned {rc}"
            )))
        } else {
            Ok(())
        }
    }

    fn stop_and_flush(&self) {
        if let Some(stop_cb) = self.stop_cb {
            stop_cb(self.user_data as *mut c_void);
        }
    }
}

struct CallbackUi {
    cb: LtUiCallback,
    user_data: usize,
}
unsafe impl Send for CallbackUi {}
unsafe impl Sync for CallbackUi {}

impl UiSink for CallbackUi {
    fn emit(&self, event: UiEvent) {
        let Some(cb) = self.cb else { return };
        let ud = self.user_data as *mut c_void;
        match event {
            UiEvent::StateChanged(SessionState::Idle) => {
                cb(ud, LT_UI_STATE_IDLE, 0, 0, std::ptr::null());
            }
            UiEvent::StateChanged(SessionState::Listening) => {
                cb(ud, LT_UI_STATE_LISTENING, 0, 0, std::ptr::null());
            }
            UiEvent::StateChanged(SessionState::Stopping) => {}
            UiEvent::ActiveCaptionShown(entry) => {
                if let Ok(c) = CString::new(entry.text) {
                    cb(
                        ud,
                        LT_UI_ACTIVE_CAPTION,
                        entry.seq_id,
                        entry.timestamp_ms,
                        c.as_ptr(),
                    );
                }
            }
            UiEvent::StaleCaptionInserted(entry) => {
                if let Ok(c) = CString::new(entry.text) {
                    cb(
                        ud,
                        LT_UI_STALE_CAPTION,
                        entry.seq_id,
                        entry.timestamp_ms,
                        c.as_ptr(),
                    );
                }
            }
            UiEvent::UnclearMarkerShown(entry) => {
                if let Ok(c) = CString::new(entry.text) {
                    cb(
                        ud,
                        LT_UI_UNCLEAR_MARKER,
                        entry.seq_id,
                        entry.timestamp_ms,
                        c.as_ptr(),
                    );
                }
            }
            UiEvent::SessionCleared => {
                cb(ud, LT_UI_SESSION_CLEARED, 0, 0, std::ptr::null());
            }
        }
    }
}

struct CallbackMetrics {
    cb: LtMetricsCallback,
    user_data: usize,
}
unsafe impl Send for CallbackMetrics {}
unsafe impl Sync for CallbackMetrics {}

impl MetricsSink for CallbackMetrics {
    fn record(&self, event: MetricsEvent) {
        let Some(cb) = self.cb else { return };
        if let Ok(line) = serde_json::to_string(&event)
            && let Ok(c) = CString::new(line)
        {
            cb(self.user_data as *mut c_void, c.as_ptr());
        }
    }
}

fn cstr_opt<'a>(p: *const c_char) -> Option<&'a str> {
    if p.is_null() {
        return None;
    }
    unsafe { CStr::from_ptr(p).to_str().ok() }.filter(|s| !s.is_empty())
}

#[unsafe(no_mangle)]
pub extern "C" fn lt_check_offline_ready(
    models_dir: *const c_char,
    asr_profile: *const c_char,
) -> i32 {
    let Some(dir) = cstr_opt(models_dir) else {
        return 0;
    };
    let asr = cstr_opt(asr_profile);
    match ModelBundle::discover(Path::new(dir), asr) {
        Ok(b) if b.check_readiness().ready => 1,
        _ => 0,
    }
}

/// # Safety
/// `config` must be null or point to a valid `LtEngineConfig` whose non-null string fields are NUL-terminated UTF-8.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lt_engine_create(
    config: *const LtEngineConfig,
    play_cb: LtPlayAudioCallback,
    stop_cb: LtStopAudioCallback,
    ui_cb: LtUiCallback,
    metrics_cb: LtMetricsCallback,
    user_data: *mut c_void,
) -> *mut LtEngine {
    if config.is_null() {
        return std::ptr::null_mut();
    }
    let cfg = unsafe { &*config };
    let Some(dir) = cstr_opt(cfg.models_dir) else {
        return std::ptr::null_mut();
    };
    let asr_profile = cstr_opt(cfg.asr_profile);
    let threads = if cfg.num_threads > 0 {
        cfg.num_threads
    } else {
        2
    };

    let bundle = match ModelBundle::discover(Path::new(dir), asr_profile) {
        Ok(b) => b,
        Err(e) => {
            tracing::error!("model discovery failed: {e}");
            return std::ptr::null_mut();
        }
    };
    if !bundle.check_readiness().ready {
        tracing::error!("models not offline ready");
        return std::ptr::null_mut();
    }

    let asr = match SherpaStreamingAsr::from_bundle(
        &bundle,
        AsrRuntimeConfig {
            num_threads: threads,
            enable_denoiser: cfg.enable_denoiser != 0,
            ..Default::default()
        },
    ) {
        Ok(a) => a,
        Err(e) => {
            tracing::error!("ASR init failed: {e}");
            return std::ptr::null_mut();
        }
    };

    let translator = match OptimaMtTranslator::from_dir(
        &bundle.mt_dir,
        MtRuntimeConfig {
            num_threads: threads as usize,
            ..Default::default()
        },
    ) {
        Ok(t) => Arc::new(t),
        Err(e) => {
            tracing::error!("MT init failed: {e}");
            return std::ptr::null_mut();
        }
    };

    let synthesizer = match SherpaSynthesizer::from_paths(
        &bundle.tts,
        TtsRuntimeConfig {
            num_threads: threads,
            supertonic_steps: if cfg.supertonic_steps > 0 {
                cfg.supertonic_steps
            } else {
                3
            },
            ..Default::default()
        },
    ) {
        Ok(s) => Arc::new(s),
        Err(e) => {
            tracing::error!("TTS init failed: {e}");
            return std::ptr::null_mut();
        }
    };

    let mut session_cfg = SessionConfig::default();
    if cfg.stale_cutoff_ms > 0 {
        session_cfg.stale_cutoff_ms = cfg.stale_cutoff_ms;
    }

    let clock = Arc::new(SystemClock::new());
    let ud = user_data as usize;
    let session = LiveSession::new(
        session_cfg,
        Box::new(asr),
        translator,
        synthesizer,
        Arc::new(CallbackPlayback {
            play_cb,
            stop_cb,
            user_data: ud,
        }),
        Arc::clone(&clock) as Arc<dyn Clock>,
        Arc::new(CallbackMetrics {
            cb: metrics_cb,
            user_data: ud,
        }),
        Arc::new(CallbackUi {
            cb: ui_cb,
            user_data: ud,
        }),
    );

    Box::into_raw(Box::new(LtEngine { session, clock }))
}

/// # Safety
/// `engine` must be null or a live pointer returned by `lt_engine_create`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lt_engine_start(engine: *mut LtEngine) -> u64 {
    if engine.is_null() {
        return 0;
    }
    unsafe { (*engine).session.start() }
}

/// # Safety
/// `engine` must be null or a live pointer returned by `lt_engine_create`, and `samples_16k` must be valid for `sample_count` floats when non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lt_engine_push_audio(
    engine: *mut LtEngine,
    samples_16k: *const f32,
    sample_count: i32,
    frame_age_ms: i64,
) -> i32 {
    if engine.is_null() || samples_16k.is_null() || sample_count <= 0 {
        return -1;
    }
    let eng = unsafe { &*engine };
    let slice = unsafe { std::slice::from_raw_parts(samples_16k, sample_count as usize) };
    // Stamp the frame with its actual capture time, not with "now": the caller
    // reports how old the frame is (capture lag), mirroring the JNI bridge.
    let frame_end_ms = eng.clock.now_ms() - frame_age_ms.clamp(0, 10_000);
    match eng.session.push_audio_frame(slice, frame_end_ms) {
        Ok(()) => 0,
        Err(_) => -1,
    }
}

/// Free an onset context that the platform playback layer will never fire
/// (e.g. playback was cancelled or failed before the first sample played).
/// Mirrors the JNI `nativeDropOnset`; prevents leaking the boxed `FnOnce`.
///
/// # Safety
/// `onset_ctx` must be a context previously handed to a `LtPlayAudioCallback`
/// via `onset_cb`/`onset_ctx`, and must not have been fired or freed yet.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lt_drop_onset(onset_ctx: *mut c_void) {
    drop_onset_ctx(onset_ctx);
}

/// # Safety
/// `engine` must be null or a live pointer returned by `lt_engine_create`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lt_engine_stop(engine: *mut LtEngine) {
    if engine.is_null() {
        return;
    }
    unsafe {
        (*engine).session.stop();
    }
}

/// # Safety
/// `engine` must be null or a live pointer returned by `lt_engine_create`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lt_engine_now_ms(engine: *const LtEngine) -> i64 {
    if engine.is_null() {
        return 0;
    }
    unsafe { (*engine).clock.now_ms() }
}

/// # Safety
/// `engine` must be null or a live pointer returned by `lt_engine_create`, and must not be used again after this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lt_engine_destroy(engine: *mut LtEngine) {
    if engine.is_null() {
        return;
    }
    unsafe {
        let boxed = Box::from_raw(engine);
        boxed.session.stop();
    }
}
