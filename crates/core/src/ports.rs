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

#[derive(Debug, Clone, Default)]
pub struct AsrStepOutput {
    pub partial_text: String,
    pub is_endpoint: bool,
    pub vad_speech_active: bool,
    pub confidence: Option<f32>,
    /// Best estimate of when the last recognized speech ended (session clock).
    pub last_token_end_ms: Option<i64>,
    pub rms_db: f32,
    /// Start time (session clock) of each word in `partial_text`, when the
    /// recognizer provides timestamps; empty otherwise.
    pub word_start_ms: Vec<i64>,
}

pub trait StreamingAsr: Send {
    fn accept_audio(&mut self, samples_16k: &[f32], frame_end_ms: i64) -> Result<AsrStepOutput, CoreError>;
    fn reset(&mut self);
}

pub trait Translator: Send + Sync {
    fn translate_pt_to_en(&self, pt_text: &str) -> Result<String, CoreError>;
}

pub trait Synthesizer: Send + Sync {
    fn synthesize_en(&self, en_text: &str) -> Result<AudioChunk, CoreError>;
}

pub trait Clock: Send + Sync {
    fn now_ms(&self) -> i64;
}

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

pub trait AudioPlayback: Send + Sync {
    fn play_blocking(
        &self,
        seq_id: u64,
        audio: AudioChunk,
        on_onset: Box<dyn FnOnce(i64) + Send>,
    ) -> Result<(), CoreError>;

    fn stop_and_flush(&self);
}

pub trait MetricsSink: Send + Sync {
    fn record(&self, event: MetricsEvent);
}

pub trait UiSink: Send + Sync {
    fn emit(&self, event: UiEvent);
}

pub struct NullMetricsSink;
impl MetricsSink for NullMetricsSink {
    fn record(&self, _event: MetricsEvent) {}
}

pub struct NullUiSink;
impl UiSink for NullUiSink {
    fn emit(&self, _event: UiEvent) {}
}
