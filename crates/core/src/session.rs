use crate::chunker::{ChunkerOutput, PhraseCommitter};
use crate::ports::{
    AudioPlayback, Clock, CoreError, MetricsSink, StreamingAsr, Synthesizer, Translator, UiSink,
};
use crate::scheduler::PlaybackScheduler;
use crate::types::{
    CommittedPhrase, MetricsEvent, ReadyUtterance, SessionConfig, SessionCounters, SessionSnapshot,
    SessionState, UiEvent, UnclearReasonCode,
};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};

/// End-to-end live translation session orchestrator.
///
/// Architecture:
/// - Caller feeds 16 kHz mono PCM frames via `push_audio_frame` while session is `Listening`.
/// - Streaming ASR + `PhraseCommitter` run immediately on the ingest path so mid-turn phrases
///   commit without waiting for the speaker to finish.
/// - Committed phrases flow into a decoupled background worker pipeline:
///     `Translate (PT -> EN)` -> `Synthesize (EN TTS)` -> `PlaybackScheduler (staleness + onset alignment)`
///   so audio capture and streaming ASR never stall while TTS or headphone playback runs!
/// - `stop()` increments the session generation, halts playback immediately, drains/cancels
///   in-flight workers, and wipes all in-memory captions and scrollback.
pub struct LiveSession {
    config: SessionConfig,
    asr: Mutex<Box<dyn StreamingAsr>>,
    translator: Arc<dyn Translator>,
    synthesizer: Arc<dyn Synthesizer>,
    playback: Arc<dyn AudioPlayback>,
    clock: Arc<dyn Clock>,
    metrics: Arc<dyn MetricsSink>,
    ui: Arc<dyn UiSink>,
    session_counter: AtomicU64,
    active: Mutex<Option<ActiveSession>>,
}

struct ActiveSession {
    session_id: u64,
    cancel: Arc<AtomicBool>,
    committer: PhraseCommitter,
    scheduler: Arc<PlaybackScheduler>,
    phrase_tx: Option<mpsc::Sender<CommittedPhrase>>,
    mt_tts_handle: Option<JoinHandle<()>>,
    playback_handle: Option<JoinHandle<()>>,
}

impl LiveSession {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        config: SessionConfig,
        asr: Box<dyn StreamingAsr>,
        translator: Arc<dyn Translator>,
        synthesizer: Arc<dyn Synthesizer>,
        playback: Arc<dyn AudioPlayback>,
        clock: Arc<dyn Clock>,
        metrics: Arc<dyn MetricsSink>,
        ui: Arc<dyn UiSink>,
    ) -> Self {
        Self {
            config,
            asr: Mutex::new(asr),
            translator,
            synthesizer,
            playback,
            clock,
            metrics,
            ui,
            session_counter: AtomicU64::new(0),
            active: Mutex::new(None),
        }
    }

    pub fn state(&self) -> SessionState {
        let guard = self.active.lock().unwrap();
        if guard.is_some() {
            SessionState::Listening
        } else {
            SessionState::Idle
        }
    }

    pub fn snapshot(&self) -> SessionSnapshot {
        let guard = self.active.lock().unwrap();
        match guard.as_ref() {
            Some(act) => act.scheduler.snapshot(),
            None => SessionSnapshot::default(),
        }
    }

    /// Starts a fresh listening session. Idempotent if already listening (so Android
    /// lock/unlock lifecycle events never duplicate or restart the pipeline).
    pub fn start(&self) -> u64 {
        let mut active_guard = self.active.lock().unwrap();
        if let Some(existing) = active_guard.as_ref() {
            return existing.session_id;
        }

        let session_id = self.session_counter.fetch_add(1, Ordering::SeqCst) + 1;
        {
            let mut asr_guard = self.asr.lock().unwrap();
            asr_guard.reset();
        }

        let cancel = Arc::new(AtomicBool::new(false));
        let scheduler = Arc::new(PlaybackScheduler::new(
            session_id,
            self.config.clone(),
            Arc::clone(&self.clock),
            Arc::clone(&self.playback),
            Arc::clone(&self.metrics),
            Arc::clone(&self.ui),
        ));

        let (phrase_tx, phrase_rx) = mpsc::channel::<CommittedPhrase>();
        let (utt_tx, utt_rx) = mpsc::channel::<ReadyUtterance>();

        // Stage 1 worker: PT -> EN translation + EN TTS synthesis.
        let mt_tts_handle = {
            let cancel = Arc::clone(&cancel);
            let translator = Arc::clone(&self.translator);
            let synthesizer = Arc::clone(&self.synthesizer);
            let clock = Arc::clone(&self.clock);
            let scheduler = Arc::clone(&scheduler);
            let stale_cutoff_ms = self.config.stale_cutoff_ms;

            thread::Builder::new()
                .name(format!("lt-mt-tts-{session_id}"))
                .spawn(move || {
                    while let Ok(phrase) = phrase_rx.recv() {
                        if cancel.load(Ordering::SeqCst) {
                            break;
                        }
                        let en_text = match translator.translate_pt_to_en(&phrase.source_pt) {
                            Ok(t) => t.trim().to_string(),
                            Err(err) => {
                                tracing::warn!("translation error on seq {}: {err}", phrase.seq_id);
                                continue;
                            }
                        };
                        let mt_done_ms = clock.now_ms();
                        if cancel.load(Ordering::SeqCst) {
                            break;
                        }
                        if en_text.is_empty() {
                            scheduler.mark_unclear(
                                phrase.seq_id,
                                phrase.source_phrase_end_ms,
                                0,
                                phrase.rms_db,
                                UnclearReasonCode::EmptyTranslation,
                            );
                            continue;
                        }

                        // Early staleness short-circuit: if already overdue before TTS even starts,
                        // skip spending CPU on TTS and send an empty AudioChunk straight to scheduler
                        // so the stale caption is still retained in scrollback order!
                        let age_before_tts = mt_done_ms - phrase.source_phrase_end_ms;
                        let (audio, tts_done_ms) = if age_before_tts > stale_cutoff_ms {
                            (
                                crate::types::AudioChunk {
                                    samples: Vec::new(),
                                    sample_rate: 16_000,
                                },
                                mt_done_ms,
                            )
                        } else {
                            let audio = match synthesizer.synthesize_en(&en_text) {
                                Ok(a) => a,
                                Err(err) => {
                                    tracing::warn!("tts error on seq {}: {err}", phrase.seq_id);
                                    continue;
                                }
                            };
                            (audio, clock.now_ms())
                        };

                        if cancel.load(Ordering::SeqCst) {
                            break;
                        }
                        let ready = ReadyUtterance {
                            seq_id: phrase.seq_id,
                            english_text: en_text,
                            audio,
                            source_phrase_end_ms: phrase.source_phrase_end_ms,
                            asr_commit_ms: phrase.asr_commit_ms,
                            mt_done_ms,
                            tts_done_ms,
                            mid_turn: phrase.mid_turn,
                        };
                        if utt_tx.send(ready).is_err() {
                            break;
                        }
                    }
                })
                .expect("spawn mt-tts worker")
        };

        // Stage 2 worker: serial headphone playback with staleness check + onset alignment.
        let playback_handle = {
            let cancel = Arc::clone(&cancel);
            let scheduler = Arc::clone(&scheduler);

            thread::Builder::new()
                .name(format!("lt-playback-{session_id}"))
                .spawn(move || {
                    while let Ok(mut utt) = utt_rx.recv() {
                        if cancel.load(Ordering::SeqCst) {
                            utt.audio.wipe();
                            break;
                        }
                        if let Err(err) = scheduler.dispatch_utterance(utt) {
                            if !matches!(err, CoreError::NotListening) {
                                tracing::warn!("playback error: {err}");
                            }
                        }
                    }
                })
                .expect("spawn playback worker")
        };

        self.metrics.record(MetricsEvent::SessionStarted {
            session_id,
            ts_ms: self.clock.now_ms(),
        });
        self.ui.emit(UiEvent::StateChanged(SessionState::Listening));

        *active_guard = Some(ActiveSession {
            session_id,
            cancel,
            committer: PhraseCommitter::new(self.config.clone()),
            scheduler,
            phrase_tx: Some(phrase_tx),
            mt_tts_handle: Some(mt_tts_handle),
            playback_handle: Some(playback_handle),
        });
        session_id
    }

    /// Feeds one 16 kHz mono PCM frame into the active listening session.
    /// `frame_end_ms` is the monotonic timestamp (ms) of the end of this audio frame.
    pub fn push_audio_frame(
        &self,
        samples_16k: &[f32],
        frame_end_ms: i64,
    ) -> Result<(), CoreError> {
        let mut active_guard = self.active.lock().unwrap();
        let Some(act) = active_guard.as_mut() else {
            return Err(CoreError::NotListening);
        };

        let step = {
            let mut asr_guard = self.asr.lock().unwrap();
            asr_guard.accept_audio(samples_16k, frame_end_ms)?
        };

        let now_ms = self.clock.now_ms();
        let outputs = act.committer.on_asr_step(&step, now_ms);
        for item in outputs {
            match item {
                ChunkerOutput::CommitPhrase(phrase) => {
                    act.scheduler.note_phrase_committed();
                    if let Some(tx) = &act.phrase_tx {
                        let _ = tx.send(phrase);
                    }
                }
                ChunkerOutput::UnclearSegment {
                    seq_id,
                    segment_end_ms,
                    segment_duration_ms,
                    rms_db,
                    reason,
                } => {
                    act.scheduler.mark_unclear(
                        seq_id,
                        segment_end_ms,
                        segment_duration_ms,
                        rms_db,
                        reason,
                    );
                }
            }
        }
        Ok(())
    }

    /// Drains all in-flight translation/TTS/playback work without wiping scrollback.
    /// Primarily useful for deterministic WAV-seam benchmarks before calling `stop()`.
    pub fn flush_workers(&self) {
        let handles = {
            let mut active_guard = self.active.lock().unwrap();
            let Some(act) = active_guard.as_mut() else {
                return;
            };
            act.phrase_tx.take();
            (act.mt_tts_handle.take(), act.playback_handle.take())
        };
        if let Some(h) = handles.0 {
            let _ = h.join();
        }
        if let Some(h) = handles.1 {
            let _ = h.join();
        }
    }

    /// Explicitly stops the session:
    /// - Stops capture and playback immediately.
    /// - Discards any queued audio and cancels in-flight workers.
    /// - Wipes all in-memory captions and scrollback.
    /// - Leaves zero recordings or transcripts persisted.
    pub fn stop(&self) -> Option<SessionCounters> {
        let mut act = {
            let mut active_guard = self.active.lock().unwrap();
            active_guard.take()?
        };

        act.cancel.store(true, Ordering::SeqCst);
        act.phrase_tx.take();
        let counters = act.scheduler.stop_and_wipe();

        if let Some(h) = act.mt_tts_handle.take() {
            let _ = h.join();
        }
        if let Some(h) = act.playback_handle.take() {
            let _ = h.join();
        }

        {
            let mut asr_guard = self.asr.lock().unwrap();
            asr_guard.reset();
        }

        self.metrics.record(MetricsEvent::SessionStopped {
            session_id: act.session_id,
            ts_ms: self.clock.now_ms(),
            counters,
        });

        Some(counters)
    }
}
