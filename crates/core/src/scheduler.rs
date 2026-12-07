use crate::ports::{AudioPlayback, Clock, CoreError, MetricsSink, UiSink};
use crate::types::{
    CaptionEntry, CaptionKind, MetricsEvent, ReadyUtterance, SessionConfig, SessionCounters,
    SessionSnapshot, SessionState, SessionStateView, UiEvent, UnclearReasonCode,
};
use std::sync::{Arc, Mutex};

/// Manages the active session's scrollback, active caption alignment, staleness cutoff,
/// unclear markers, and strict in-memory wipe on Stop.
pub struct PlaybackScheduler {
    config: SessionConfig,
    session_id: u64,
    clock: Arc<dyn Clock>,
    playback: Arc<dyn AudioPlayback>,
    metrics: Arc<dyn MetricsSink>,
    ui: Arc<dyn UiSink>,
    state: Arc<Mutex<SchedulerState>>,
}

struct SchedulerState {
    session_state: SessionState,
    current_caption: Option<CaptionEntry>,
    unclear_banner: Option<CaptionEntry>,
    scrollback: Vec<CaptionEntry>,
    counters: SessionCounters,
}

impl PlaybackScheduler {
    pub fn new(
        session_id: u64,
        config: SessionConfig,
        clock: Arc<dyn Clock>,
        playback: Arc<dyn AudioPlayback>,
        metrics: Arc<dyn MetricsSink>,
        ui: Arc<dyn UiSink>,
    ) -> Self {
        Self {
            config,
            session_id,
            clock,
            playback,
            metrics,
            ui,
            state: Arc::new(Mutex::new(SchedulerState {
                session_state: SessionState::Listening,
                current_caption: None,
                unclear_banner: None,
                scrollback: Vec::new(),
                counters: SessionCounters::default(),
            })),
        }
    }

    pub fn snapshot(&self) -> SessionSnapshot {
        let guard = self.state.lock().unwrap();
        SessionSnapshot {
            state: SessionStateView::from(guard.session_state),
            current_caption: guard.current_caption.clone(),
            unclear_banner: guard.unclear_banner.clone(),
            scrollback: guard.scrollback.clone(),
            counters: guard.counters,
        }
    }

    pub fn note_phrase_committed(&self) {
        let mut guard = self.state.lock().unwrap();
        guard.counters.phrases_committed += 1;
    }

    /// Records a brief visual unclear marker (NEVER spoken aloud).
    pub fn mark_unclear(
        &self,
        seq_id: u64,
        segment_end_ms: i64,
        segment_duration_ms: i64,
        rms_db: f32,
        reason_code: UnclearReasonCode,
    ) {
        let entry = {
            let mut guard = self.state.lock().unwrap();
            if guard.session_state != SessionState::Listening {
                return;
            }
            guard.counters.unclear_misses += 1;
            let entry = CaptionEntry {
                seq_id,
                kind: CaptionKind::UnclearMarker,
                text: self.config.unclear_marker_text.clone(),
                timestamp_ms: segment_end_ms,
            };
            guard.unclear_banner = Some(entry.clone());
            insert_ordered(&mut guard.scrollback, entry.clone());
            entry
        };

        self.metrics.record(MetricsEvent::UnclearSpeechMarked {
            session_id: self.session_id,
            seq_id,
            segment_end_ms,
            segment_duration_ms,
            rms_db_tenths: (rms_db * 10.0).round() as i32,
            reason_code,
        });
        self.ui.emit(UiEvent::UnclearMarkerShown(entry));
    }

    /// Evaluates staleness right before playback:
    /// - If overdue (`now_ms - source_phrase_end_ms > stale_cutoff_ms`), drops audio permanently
    ///   and retains the caption in conversational scrollback order without making it the current line.
    /// - Otherwise plays audio and updates the current caption ONLY when the audio onset callback fires.
    pub fn dispatch_utterance(&self, mut utt: ReadyUtterance) -> Result<(), CoreError> {
        {
            let guard = self.state.lock().unwrap();
            if guard.session_state != SessionState::Listening {
                utt.audio.wipe();
                return Err(CoreError::NotListening);
            }
        }

        let now_ms = self.clock.now_ms();
        let age_ms = now_ms - utt.source_phrase_end_ms;

        if age_ms > self.config.stale_cutoff_ms {
            // Stale audio: discard PCM immediately, never play later, keep caption in scrollback order.
            utt.audio.wipe();
            let entry = {
                let mut guard = self.state.lock().unwrap();
                if guard.session_state != SessionState::Listening {
                    return Ok(());
                }
                guard.counters.stale_audio_drops += 1;
                let entry = CaptionEntry {
                    seq_id: utt.seq_id,
                    kind: CaptionKind::StaleAudioSkipped,
                    text: utt.english_text,
                    timestamp_ms: now_ms,
                };
                insert_ordered(&mut guard.scrollback, entry.clone());
                // Critically: do NOT overwrite `guard.current_caption`!
                entry
            };

            self.metrics.record(MetricsEvent::StaleAudioDropped {
                session_id: self.session_id,
                seq_id: utt.seq_id,
                source_phrase_end_ms: utt.source_phrase_end_ms,
                dropped_at_ms: now_ms,
                age_ms,
                stale_cutoff_ms: self.config.stale_cutoff_ms,
                mid_turn: utt.mid_turn,
            });
            self.ui.emit(UiEvent::StaleCaptionInserted(entry));
            return Ok(());
        }

        // Fresh audio: caption must appear ONLY when audible playback starts.
        let audio_duration_ms = utt.audio.duration_ms();
        let state_ref = Arc::clone(&self.state);
        let metrics_ref = Arc::clone(&self.metrics);
        let ui_ref = Arc::clone(&self.ui);
        let session_id = self.session_id;
        let seq_id = utt.seq_id;
        let english_text = utt.english_text;
        let source_phrase_end_ms = utt.source_phrase_end_ms;
        let asr_commit_ms = utt.asr_commit_ms;
        let mt_done_ms = utt.mt_done_ms;
        let tts_done_ms = utt.tts_done_ms;
        let mid_turn = utt.mid_turn;

        let on_onset = Box::new(move |onset_ms: i64| {
            let entry = {
                let mut guard = state_ref.lock().unwrap();
                if guard.session_state != SessionState::Listening {
                    return;
                }
                guard.counters.phrases_spoken += 1;
                if mid_turn {
                    guard.counters.mid_turn_spoken += 1;
                }
                // Clear any transient unclear banner once normal speech resumes.
                guard.unclear_banner = None;
                let entry = CaptionEntry {
                    seq_id,
                    kind: CaptionKind::Spoken,
                    text: english_text,
                    timestamp_ms: onset_ms,
                };
                guard.current_caption = Some(entry.clone());
                insert_ordered(&mut guard.scrollback, entry.clone());
                entry
            };

            metrics_ref.record(MetricsEvent::PhrasePlayed {
                session_id,
                seq_id,
                source_phrase_end_ms,
                asr_commit_ms,
                mt_done_ms,
                tts_done_ms,
                playback_onset_ms: onset_ms,
                end_to_onset_ms: onset_ms - source_phrase_end_ms,
                asr_to_mt_ms: mt_done_ms - asr_commit_ms,
                mt_to_tts_ms: tts_done_ms - mt_done_ms,
                tts_to_onset_ms: onset_ms - tts_done_ms,
                audio_duration_ms,
                mid_turn,
            });
            ui_ref.emit(UiEvent::ActiveCaptionShown(entry));
        });

        self.playback.play_blocking(seq_id, utt.audio, on_onset)
    }

    /// Stops playback, wipes all in-memory captions/scrollback, and returns final numeric counters.
    pub fn stop_and_wipe(&self) -> SessionCounters {
        self.playback.stop_and_flush();
        let counters = {
            let mut guard = self.state.lock().unwrap();
            guard.session_state = SessionState::Idle;
            if let Some(cap) = guard.current_caption.as_mut() {
                cap.wipe();
            }
            guard.current_caption = None;
            if let Some(banner) = guard.unclear_banner.as_mut() {
                banner.wipe();
            }
            guard.unclear_banner = None;
            for entry in &mut guard.scrollback {
                entry.wipe();
            }
            guard.scrollback.clear();
            guard.scrollback.shrink_to_fit();
            guard.counters
        };
        self.ui.emit(UiEvent::SessionCleared);
        self.ui.emit(UiEvent::StateChanged(SessionState::Idle));
        counters
    }
}

/// Inserts a caption entry into scrollback preserving conversational `seq_id` order.
fn insert_ordered(scrollback: &mut Vec<CaptionEntry>, entry: CaptionEntry) {
    match scrollback.binary_search_by_key(&entry.seq_id, |e| e.seq_id) {
        Ok(idx) => scrollback[idx] = entry,
        Err(idx) => scrollback.insert(idx, entry),
    }
}
