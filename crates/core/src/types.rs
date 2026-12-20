use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SessionState {
    Idle,
    Listening,
    Stopping,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum CaptionKind {
    Spoken,
    StaleAudioSkipped,
    UnclearMarker,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CaptionEntry {
    pub seq_id: u64,
    pub kind: CaptionKind,
    pub text: String,
    pub timestamp_ms: i64,
}

impl CaptionEntry {
    pub fn wipe(&mut self) {
        // Volatile stores: without them the optimizer may delete the zeroing as
        // dead stores right before the buffer is freed.
        unsafe {
            for b in self.text.as_bytes_mut() {
                std::ptr::write_volatile(b, 0);
            }
        }
        self.text.clear();
        self.text.shrink_to_fit();
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SessionSnapshot {
    pub state: SessionStateView,
    pub current_caption: Option<CaptionEntry>,
    pub unclear_banner: Option<CaptionEntry>,
    pub scrollback: Vec<CaptionEntry>,
    pub counters: SessionCounters,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SessionStateView {
    #[default]
    Idle,
    Listening,
    Stopping,
}

impl From<SessionState> for SessionStateView {
    fn from(value: SessionState) -> Self {
        match value {
            SessionState::Idle => Self::Idle,
            SessionState::Listening => Self::Listening,
            SessionState::Stopping => Self::Stopping,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionCounters {
    pub phrases_committed: u64,
    pub phrases_spoken: u64,
    pub mid_turn_spoken: u64,
    pub stale_audio_drops: u64,
    pub unclear_misses: u64,
}

#[derive(Debug, Clone)]
pub struct AudioChunk {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

impl AudioChunk {
    pub fn duration_ms(&self) -> u64 {
        if self.sample_rate == 0 {
            return 0;
        }
        (self.samples.len() as u64 * 1000) / self.sample_rate as u64
    }

    pub fn wipe(&mut self) {
        // Volatile stores so the zeroing survives dead-store elimination before
        // the samples buffer is freed.
        for s in self.samples.iter_mut() {
            unsafe { std::ptr::write_volatile(s, 0.0) };
        }
        self.samples.clear();
        self.samples.shrink_to_fit();
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CommittedPhrase {
    pub seq_id: u64,
    pub source_pt: String,
    pub source_phrase_end_ms: i64,
    pub asr_commit_ms: i64,
    pub mid_turn: bool,
    pub rms_db: f32,
}

#[derive(Debug, Clone)]
pub struct ReadyUtterance {
    pub seq_id: u64,
    pub english_text: String,
    pub audio: AudioChunk,
    pub source_phrase_end_ms: i64,
    pub asr_commit_ms: i64,
    pub mt_done_ms: i64,
    pub tts_done_ms: i64,
    pub mid_turn: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum MetricsEvent {
    SessionStarted {
        session_id: u64,
        ts_ms: i64,
    },
    PhrasePlayed {
        session_id: u64,
        seq_id: u64,
        source_phrase_end_ms: i64,
        asr_commit_ms: i64,
        mt_done_ms: i64,
        tts_done_ms: i64,
        playback_onset_ms: i64,
        end_to_onset_ms: i64,
        asr_to_mt_ms: i64,
        mt_to_tts_ms: i64,
        tts_to_onset_ms: i64,
        audio_duration_ms: u64,
        mid_turn: bool,
    },
    StaleAudioDropped {
        session_id: u64,
        seq_id: u64,
        source_phrase_end_ms: i64,
        dropped_at_ms: i64,
        age_ms: i64,
        stale_cutoff_ms: i64,
        mid_turn: bool,
    },
    UnclearSpeechMarked {
        session_id: u64,
        seq_id: u64,
        segment_end_ms: i64,
        segment_duration_ms: i64,
        rms_db_tenths: i32,
        reason_code: UnclearReasonCode,
    },
    SessionStopped {
        session_id: u64,
        ts_ms: i64,
        counters: SessionCounters,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnclearReasonCode {
    EmptyTranscript,
    LowSignalRms,
    NonLexicalNoise,
    EmptyTranslation,
    TranslationFailed,
    SynthesisFailed,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UiEvent {
    StateChanged(SessionState),
    ActiveCaptionShown(CaptionEntry),
    StaleCaptionInserted(CaptionEntry),
    UnclearMarkerShown(CaptionEntry),
    SessionCleared,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionConfig {
    pub min_mid_turn_words: usize,
    pub max_mid_turn_words: usize,
    pub stability_updates: usize,
    pub pause_commit_ms: i64,
    pub stale_cutoff_ms: i64,
    pub min_unclear_speech_ms: i64,
    pub min_speech_rms_db: f32,
    pub unclear_marker_text: String,
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self {
            min_mid_turn_words: 4,
            max_mid_turn_words: 12,
            stability_updates: 2,
            pause_commit_ms: 320,
            stale_cutoff_ms: 2500,
            min_unclear_speech_ms: 600,
            min_speech_rms_db: -48.0,
            unclear_marker_text: "Couldn't hear clearly".to_string(),
        }
    }
}
