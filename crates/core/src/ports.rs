use crate::types::{AudioChunk, MetricsEvent, UiEvent};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum CoreError {
    #[error("asr failure: {0}")]
    Asr(String),
    #[error("translation failure: {0}")]
    Translation(String),
    #[error("tts failure: {0}")]
    Tts(String),
    #[error("audio playback failure: {0}")]
    Playback(String),
    #[error("session not listening")]
    NotListening,
}

/// Output of one streaming ASR step over a fresh audio frame.
#[derive(Debug, Clone, Default)]
pub struct AsrStepOutput {
    /// Cumulative partial transcript for the current utterance stream.
    pub partial_text: String,
    /// True if the ASR recognizer signaled an utterance endpoint.
    pub is_endpoint: bool,
    /// True if VAD currently considers speech active.
    pub vad_speech_active: bool,
    /// Optional average token confidence in [0.0, 1.0].
    pub confidence: Option<f32>,
    /// Estimated timestamp (ms, monotonic) of the last recognized word/token if available.
    pub last_token_end_ms: Option<i64>,
    /// RMS loudness in dBFS of the processed audio frame.
    pub rms_db: f32,
}

/// Streaming Brazilian Portuguese ASR + VAD front-end boundary.
pub trait StreamingAsr: Send {
    fn accept_audio(&mut self, samples_16k: &[f32], frame_end_ms: i64) -> Result<AsrStepOutput, CoreError>;
    fn reset(&mut self);
}

/// Offline Portuguese -> English text translator boundary.
pub trait Translator: Send + Sync {
    fn translate_pt_to_en(&self, pt_text: &str) -> Result<String, CoreError>;
}

/// Offline English TTS synthesizer boundary.
pub trait Synthesizer: Send + Sync {
    fn synthesize_en(&self, en_text: &str) -> Result<AudioChunk, CoreError>;
}

/// Monotonic clock boundary so timing and staleness are 100% deterministic in tests.
pub trait Clock: Send + Sync {
    fn now_ms(&self) -> i64;
}

/// System monotonic clock implementation.
pub struct SystemClock {
    origin: std::time::Instant,
}

impl SystemClock {
    pub fn new() -> Self {
        Self {
            origin: std::time::Instant::now(),
        }
    }
}

impl Default for SystemClock {
    fn default() -> Self {
        Self::new()
    }
}

impl Clock for SystemClock {
    fn now_ms(&self) -> i64 {
        self.origin.elapsed().as_millis() as i64
    }
}

/// Headphone audio playback boundary.
///
/// Implementations MUST invoke `on_onset(onset_ms)` precisely when the audio samples
/// begin audible output (i.e. when the first frames enter the audio output buffer / callback).
pub trait AudioPlayback: Send + Sync {
    fn play_blocking(
        &self,
        seq_id: u64,
        audio: AudioChunk,
        on_onset: Box<dyn FnOnce(i64) + Send>,
    ) -> Result<(), CoreError>;

    /// Immediately halt current playback and discard any queued audio.
    fn stop_and_flush(&self);
}

/// Numeric-only telemetry sink. Never receives speech audio or transcript text.
pub trait MetricsSink: Send + Sync {
    fn record(&self, event: MetricsEvent);
}

/// UI / platform observer for state changes and aligned captions.
pub trait UiSink: Send + Sync {
    fn emit(&self, event: UiEvent);
}

/// No-op sinks useful for tests or headless benchmarks.
pub struct NullMetricsSink;
impl MetricsSink for NullMetricsSink {
    fn record(&self, _event: MetricsEvent) {}
}

pub struct NullUiSink;
impl UiSink for NullUiSink {
    fn emit(&self, _event: UiEvent) {}
}
