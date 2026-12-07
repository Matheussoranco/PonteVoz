use serde::{Deserialize, Serialize};

/// Session lifecycle state visible to platform shells.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SessionState {
    Idle,
    Listening,
    Stopping,
}

/// Visual status of an entry in conversational scrollback.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum CaptionKind {
    /// Committed English phrase whose audio started playing on headphones.
    Spoken,
    /// Committed English phrase whose audio was skipped because it became stale.
    /// Kept in conversational order in scrollback, never promoted to the current line.
    StaleAudioSkipped,
    /// Brief visual marker for unclear/unintelligible speech. Never spoken aloud.
    UnclearMarker,
}

/// One ordered entry in the active session's in-memory scrollback.
/// Cleared and zeroed on Stop; never persisted to disk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CaptionEntry {
    pub seq_id: u64,
    pub kind: CaptionKind,
    pub text: String,
    pub timestamp_ms: i64,
}

impl CaptionEntry {
    /// Overwrites the in-memory text buffer with zeros before dropping.
    pub fn wipe(&mut self) {
        // Safety: replacing UTF-8 bytes with zero bytes (valid UTF-8 NULs) before clearing.
        unsafe {
            for b in self.text.as_bytes_mut() {
                *b = 0;
            }
        }
        self.text.clear();
        self.text.shrink_to_fit();
    }
}

/// Snapshot of UI-visible state for the active session.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SessionSnapshot {
    pub state: SessionStateView,
    /// Currently displayed caption (updated ONLY when its English audio starts).
    pub current_caption: Option<CaptionEntry>,
    /// Brief visual banner when recent speech couldn't be heard clearly.
    pub unclear_banner: Option<CaptionEntry>,
    /// Ordered in-memory scrollback for the current session only.
    pub scrollback: Vec<CaptionEntry>,
    /// Numeric-only live counters (no speech or text).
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

/// Numeric-only counters for diagnosing coverage, stalls, and drops without storing content.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionCounters {
    pub phrases_committed: u64,
    pub phrases_spoken: u64,
    pub mid_turn_spoken: u64,
    pub stale_audio_drops: u64,
    pub unclear_misses: u64,
}

/// PCM audio buffer returned by TTS synthesis.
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
        for s in &mut self.samples {
            *s = 0.0;
        }
        self.samples.clear();
        self.samples.shrink_to_fit();
    }
}

/// A committed Brazilian Portuguese phrase emitted by the streaming chunker.
#[derive(Debug, Clone, PartialEq)]
pub struct CommittedPhrase {
    pub seq_id: u64,
    pub source_pt: String,
    /// Monotonic timestamp (ms) when the source phrase ended in the capture stream.
    pub source_phrase_end_ms: i64,
    /// Monotonic timestamp (ms) when ASR/chunker committed this phrase.
    pub asr_commit_ms: i64,
    /// True when committed while the original speaker was still talking (longer turn).
    pub mid_turn: bool,
    /// Estimated speech signal quality (RMS in dBFS).
    pub rms_db: f32,
}

/// A synthesized English utterance ready for the staleness/playback scheduler.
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

/// Strictly numeric telemetry event. By construction contains NO speech audio and NO text.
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
        /// Signed offset: `playback_onset_ms - source_phrase_end_ms`.
        /// Negative values preserve true overlap when English starts before the phrase ends.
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
    LowConfidence,
    LowSignalRms,
    NonLexicalNoise,
    EmptyTranslation,
}

/// Events pushed from the core engine to the UI / platform shell.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UiEvent {
    StateChanged(SessionState),
    /// Emitted precisely when audio playback begins for this phrase.
    ActiveCaptionShown(CaptionEntry),
    /// Emitted when stale audio was skipped; UI keeps this in scrollback order
    /// without promoting it to the current line.
    StaleCaptionInserted(CaptionEntry),
    /// Brief visual indicator that a segment was unclear. No spoken warning.
    UnclearMarkerShown(CaptionEntry),
    /// Emitted on Stop so UI clears all visible captions and scrollback immediately.
    SessionCleared,
}

/// Configurable parameters for the prototype streaming, staleness, and unclear rules.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionConfig {
    /// Minimum words before a mid-turn stable prefix can be committed while speaker continues.
    pub min_mid_turn_words: usize,
    /// Maximum words buffered in an active turn before forcing a mid-turn commit.
    pub max_mid_turn_words: usize,
    /// Number of consecutive ASR updates a prefix must remain unchanged before mid-turn commit.
    pub stability_updates: usize,
    /// Silence pause (ms) that triggers phrase commit even before full ASR endpoint.
    pub pause_commit_ms: i64,
    /// Staleness cutoff (ms) from `source_phrase_end_ms` to playback start.
    /// If `now_ms - source_phrase_end_ms > stale_cutoff_ms`, audio is skipped and never played.
    pub stale_cutoff_ms: i64,
    /// Minimum speech duration (ms) for an unintelligible segment to emit an unclear marker.
    pub min_unclear_speech_ms: i64,
    /// Minimum speech RMS (dBFS) below which speech is considered too faint/unclear.
    pub min_speech_rms_db: f32,
    /// Minimum ASR confidence (0.0..=1.0) when provided by backend.
    pub min_asr_confidence: f32,
    /// Visual label shown for unclear speech (never spoken aloud).
    pub unclear_marker_text: String,
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self {
            min_mid_turn_words: 4,
            max_mid_turn_words: 9,
            stability_updates: 1,
            pause_commit_ms: 320,
            stale_cutoff_ms: 2500,
            min_unclear_speech_ms: 600,
            min_speech_rms_db: -48.0,
            min_asr_confidence: 0.30,
            unclear_marker_text: "Couldn't hear clearly".to_string(),
        }
    }
}
