pub mod chunker;
pub mod ports;
pub mod scheduler;
pub mod session;
pub mod types;
pub mod unclear;

pub use ports::{
    AsrStepOutput, AudioPlayback, Clock, CoreError, MetricsSink, NullMetricsSink, NullUiSink,
    StreamingAsr, Synthesizer, SystemClock, Translator, UiSink,
};
pub use session::LiveSession;
pub use types::{
    AudioChunk, CaptionEntry, CaptionKind, CommittedPhrase, MetricsEvent, ReadyUtterance,
    SessionConfig, SessionCounters, SessionSnapshot, SessionState, SessionStateView, UiEvent,
    UnclearReasonCode,
};

#[cfg(test)]
mod integration_tests {
    use super::*;
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicI64, Ordering};
    use std::sync::{Arc, Mutex};

    struct FakeClock {
        now: AtomicI64,
    }
    impl FakeClock {
        fn new(start: i64) -> Self {
            Self {
                now: AtomicI64::new(start),
            }
        }
        fn set(&self, ms: i64) {
            self.now.store(ms, Ordering::SeqCst);
        }
        fn advance(&self, delta: i64) -> i64 {
            self.now.fetch_add(delta, Ordering::SeqCst) + delta
        }
    }
    impl Clock for FakeClock {
        fn now_ms(&self) -> i64 {
            self.now.load(Ordering::SeqCst)
        }
    }

    struct ScriptedAsr {
        steps: VecDeque<AsrStepOutput>,
    }
    impl ScriptedAsr {
        fn new(steps: Vec<AsrStepOutput>) -> Self {
            Self {
                steps: steps.into(),
            }
        }
    }
    impl StreamingAsr for ScriptedAsr {
        fn accept_audio(
            &mut self,
            _samples_16k: &[f32],
            _frame_end_ms: i64,
        ) -> Result<AsrStepOutput, CoreError> {
            Ok(self.steps.pop_front().unwrap_or_default())
        }
        fn reset(&mut self) {}
    }

    struct MapTranslator {
        clock: Arc<FakeClock>,
        delay_ms: i64,
    }
    impl Translator for MapTranslator {
        fn translate_pt_to_en(&self, pt_text: &str) -> Result<String, CoreError> {
            self.clock.advance(self.delay_ms);
            Ok(format!("EN:{pt_text}"))
        }
    }

    struct FakeTts {
        clock: Arc<FakeClock>,
        delay_ms: i64,
    }
    impl Synthesizer for FakeTts {
        fn synthesize_en(&self, _en_text: &str) -> Result<AudioChunk, CoreError> {
            self.clock.advance(self.delay_ms);
            Ok(AudioChunk {
                samples: vec![0.1; 1600],
                sample_rate: 16_000,
            })
        }
    }

    struct RecordingPlayback {
        clock: Arc<FakeClock>,
        onset_delay_ms: i64,
        play_duration_ms: i64,
        played_seq_ids: Mutex<Vec<u64>>,
    }
    impl RecordingPlayback {
        fn new(clock: Arc<FakeClock>, onset_delay_ms: i64, play_duration_ms: i64) -> Self {
            Self {
                clock,
                onset_delay_ms,
                play_duration_ms,
                played_seq_ids: Mutex::new(Vec::new()),
            }
        }
        fn played(&self) -> Vec<u64> {
            self.played_seq_ids.lock().unwrap().clone()
        }
    }
    impl AudioPlayback for RecordingPlayback {
        fn play_blocking(
            &self,
            seq_id: u64,
            _audio: AudioChunk,
            on_onset: Box<dyn FnOnce(i64) + Send>,
        ) -> Result<(), CoreError> {
            let onset = self.clock.advance(self.onset_delay_ms);
            self.played_seq_ids.lock().unwrap().push(seq_id);
            on_onset(onset);
            self.clock.advance(self.play_duration_ms);
            Ok(())
        }
        fn stop_and_flush(&self) {}
    }

    #[derive(Default)]
    struct VecMetrics(Mutex<Vec<MetricsEvent>>);
    impl MetricsSink for VecMetrics {
        fn record(&self, event: MetricsEvent) {
            self.0.lock().unwrap().push(event);
        }
    }

    #[derive(Default)]
    struct VecUi(Mutex<Vec<UiEvent>>);
    impl UiSink for VecUi {
        fn emit(&self, event: UiEvent) {
            self.0.lock().unwrap().push(event);
        }
    }

    fn asr_step(text: &str, vad: bool, endpoint: bool, last_tok_ms: Option<i64>) -> AsrStepOutput {
        AsrStepOutput {
            partial_text: text.to_string(),
            is_endpoint: endpoint,
            vad_speech_active: vad,
            confidence: Some(0.95),
            last_token_end_ms: last_tok_ms,
            rms_db: -18.0,
        }
    }

    #[test]
    fn ticket_01_02_05_caption_aligns_with_audio_onset_and_signed_overlap_preserved() {
        let clock = Arc::new(FakeClock::new(1000));
        let metrics = Arc::new(VecMetrics::default());
        let ui = Arc::new(VecUi::default());
        let playback = Arc::new(RecordingPlayback::new(Arc::clone(&clock), 20, 100));

        // Phrase ends at t=1500, but onset happens at t=1120 -> negative signed offset (-380ms).
        let asr = ScriptedAsr::new(vec![asr_step("bom dia pessoal", false, true, Some(1500))]);
        let session = LiveSession::new(
            SessionConfig::default(),
            Box::new(asr),
            Arc::new(MapTranslator {
                clock: Arc::clone(&clock),
                delay_ms: 40,
            }),
            Arc::new(FakeTts {
                clock: Arc::clone(&clock),
                delay_ms: 60,
            }),
            playback.clone(),
            clock.clone(),
            metrics.clone(),
            ui.clone(),
        );

        session.start();
        session.push_audio_frame(&[0.1; 320], 1000).unwrap();
        session.flush_workers();

        let snap = session.snapshot();
        assert_eq!(
            snap.current_caption.as_ref().unwrap().text,
            "EN:bom dia pessoal"
        );
        assert_eq!(snap.counters.phrases_spoken, 1);
        assert_eq!(playback.played(), vec![1]);

        let events = metrics.0.lock().unwrap();
        let played = events
            .iter()
            .find_map(|e| match e {
                MetricsEvent::PhrasePlayed {
                    end_to_onset_ms, ..
                } => Some(*end_to_onset_ms),
                _ => None,
            })
            .expect("PhrasePlayed metric");
        assert_eq!(played, -380, "signed negative overlap must be preserved");
    }

    #[test]
    fn ticket_03_stale_audio_is_never_played_but_caption_stays_in_scrollback_order() {
        let clock = Arc::new(FakeClock::new(1000));
        let metrics = Arc::new(VecMetrics::default());
        let ui = Arc::new(VecUi::default());
        // Make each played utterance take 3500ms so phrase 2 becomes stale (> 2000ms cutoff).
        let playback = Arc::new(RecordingPlayback::new(Arc::clone(&clock), 20, 3500));

        let mut cfg = SessionConfig::default();
        cfg.stale_cutoff_ms = 2000;

        let asr = ScriptedAsr::new(vec![
            asr_step("primeira frase", false, true, Some(1000)),
            asr_step("segunda frase atrasada", false, true, Some(1100)),
            asr_step("terceira frase atual", false, true, Some(5000)),
        ]);

        let session = LiveSession::new(
            cfg,
            Box::new(asr),
            Arc::new(MapTranslator {
                clock: Arc::clone(&clock),
                delay_ms: 30,
            }),
            Arc::new(FakeTts {
                clock: Arc::clone(&clock),
                delay_ms: 30,
            }),
            playback.clone(),
            clock.clone(),
            metrics.clone(),
            ui.clone(),
        );

        session.start();
        session.push_audio_frame(&[0.1; 320], 1000).unwrap();
        session.push_audio_frame(&[0.1; 320], 1100).unwrap();
        // Let phrase 1 finish playing (clock advances past 4500ms) and phrase 2 be dropped as stale.
        std::thread::sleep(std::time::Duration::from_millis(40));
        clock.set(5000);
        session.push_audio_frame(&[0.1; 320], 5000).unwrap();
        session.flush_workers();

        let snap = session.snapshot();
        // Phrase 2 was NEVER spoken; phrases 1 and 3 WERE spoken.
        assert_eq!(playback.played(), vec![1, 3]);
        assert_eq!(snap.counters.stale_audio_drops, 1);
        assert_eq!(snap.counters.phrases_spoken, 2);
        // Scrollback retains all 3 in conversational order 1, 2, 3.
        let seqs: Vec<(u64, CaptionKind)> = snap
            .scrollback
            .iter()
            .map(|e| (e.seq_id, e.kind.clone()))
            .collect();
        assert_eq!(
            seqs,
            vec![
                (1, CaptionKind::Spoken),
                (2, CaptionKind::StaleAudioSkipped),
                (3, CaptionKind::Spoken),
            ]
        );
        // Current line is phrase 3 (never the stale phrase 2).
        assert_eq!(
            snap.current_caption.as_ref().unwrap().text,
            "EN:terceira frase atual"
        );
    }

    #[test]
    fn ticket_04_unclear_speech_shows_visual_marker_no_audio_and_resumes() {
        let clock = Arc::new(FakeClock::new(1000));
        let metrics = Arc::new(VecMetrics::default());
        let ui = Arc::new(VecUi::default());
        let playback = Arc::new(RecordingPlayback::new(Arc::clone(&clock), 10, 50));

        let asr = ScriptedAsr::new(vec![
            AsrStepOutput {
                partial_text: String::new(),
                is_endpoint: false,
                vad_speech_active: true,
                confidence: None,
                last_token_end_ms: None,
                rms_db: -25.0,
            },
            AsrStepOutput {
                partial_text: String::new(),
                is_endpoint: false,
                vad_speech_active: true,
                confidence: None,
                last_token_end_ms: None,
                rms_db: -24.0,
            },
            AsrStepOutput {
                partial_text: String::new(),
                is_endpoint: true,
                vad_speech_active: false,
                confidence: None,
                last_token_end_ms: None,
                rms_db: -65.0,
            },
            asr_step("agora está claro", false, true, Some(2200)),
        ]);

        let session = LiveSession::new(
            SessionConfig::default(),
            Box::new(asr),
            Arc::new(MapTranslator {
                clock: Arc::clone(&clock),
                delay_ms: 20,
            }),
            Arc::new(FakeTts {
                clock: Arc::clone(&clock),
                delay_ms: 20,
            }),
            playback.clone(),
            clock.clone(),
            metrics.clone(),
            ui.clone(),
        );

        session.start();
        session.push_audio_frame(&[0.05; 320], 1000).unwrap();
        clock.set(1600);
        session.push_audio_frame(&[0.05; 320], 1600).unwrap();
        clock.set(2100);
        session.push_audio_frame(&[0.0; 320], 2100).unwrap();

        // Unclear marker recorded, ZERO audio played.
        assert!(playback.played().is_empty());
        assert_eq!(session.snapshot().counters.unclear_misses, 1);
        assert_eq!(session.snapshot().counters.stale_audio_drops, 0);
        assert_eq!(
            session.snapshot().unclear_banner.as_ref().unwrap().text,
            "Couldn't hear clearly"
        );

        // Next intelligible phrase resumes normally without restarting session.
        clock.set(2200);
        session.push_audio_frame(&[0.1; 320], 2200).unwrap();
        session.flush_workers();

        let snap = session.snapshot();
        assert_eq!(playback.played(), vec![2]);
        assert_eq!(snap.counters.phrases_spoken, 1);
        assert_eq!(snap.counters.unclear_misses, 1);
        assert!(snap.unclear_banner.is_none());
        assert_eq!(
            snap.current_caption.as_ref().unwrap().text,
            "EN:agora está claro"
        );
    }

    #[test]
    fn ticket_07_08_09_stop_clears_scrollback_and_idempotent_start_prevents_duplicates() {
        let clock = Arc::new(FakeClock::new(1000));
        let playback = Arc::new(RecordingPlayback::new(Arc::clone(&clock), 10, 20));
        let asr = ScriptedAsr::new(vec![asr_step("olá amigo", false, true, Some(1000))]);

        let session = LiveSession::new(
            SessionConfig::default(),
            Box::new(asr),
            Arc::new(MapTranslator {
                clock: Arc::clone(&clock),
                delay_ms: 10,
            }),
            Arc::new(FakeTts {
                clock: Arc::clone(&clock),
                delay_ms: 10,
            }),
            playback,
            clock,
            Arc::new(NullMetricsSink),
            Arc::new(NullUiSink),
        );

        let id1 = session.start();
        let id2 = session.start();
        assert_eq!(
            id1, id2,
            "calling start while listening must not restart or duplicate"
        );

        session.push_audio_frame(&[0.1; 320], 1000).unwrap();
        session.flush_workers();
        assert_eq!(session.snapshot().scrollback.len(), 1);

        // Stop wipes everything.
        let final_counters = session.stop().unwrap();
        assert_eq!(final_counters.phrases_spoken, 1);
        assert_eq!(session.state(), SessionState::Idle);
        assert!(session.snapshot().scrollback.is_empty());
        assert!(session.snapshot().current_caption.is_none());

        // Fresh session does not restore previous scrollback.
        let id3 = session.start();
        assert_ne!(id3, id1);
        assert!(session.snapshot().scrollback.is_empty());
        assert!(session.snapshot().current_caption.is_none());
        session.stop();
    }
}
