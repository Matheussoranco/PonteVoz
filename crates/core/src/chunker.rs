use crate::ports::AsrStepOutput;
use crate::types::{CommittedPhrase, SessionConfig, UnclearReasonCode};
use crate::unclear::{ClarityVerdict, assess_phrase_clarity, should_mark_unrecognized_speech};

/// Output produced by feeding one streaming ASR step into the phrase committer.
#[derive(Debug, Clone, PartialEq)]
pub enum ChunkerOutput {
    /// A committed Portuguese phrase ready to translate and speak.
    CommitPhrase(CommittedPhrase),
    /// An unintelligible speech segment that should produce a brief visual marker (never spoken).
    UnclearSegment {
        seq_id: u64,
        segment_end_ms: i64,
        segment_duration_ms: i64,
        rms_db: f32,
        reason: UnclearReasonCode,
    },
}

/// Converts incremental streaming ASR transcripts + VAD into committed short phrases.
///
/// Key invariants:
/// - Never emits provisional/flickering captions.
/// - Commits short stable clauses during long Portuguese turns while the speaker is still talking.
/// - Avoids splitting mid-turn right after a dangling Portuguese article/preposition.
/// - Never duplicates or revises words that have already been committed.
/// - Detects unclear speech segments and emits `UnclearSegment` without guessing.
pub struct PhraseCommitter {
    config: SessionConfig,
    next_seq_id: u64,
    committed_word_count: usize,
    prev_words: Vec<String>,
    word_stability: Vec<usize>,
    word_seen_ms: Vec<i64>,
    speech_start_ms: Option<i64>,
    last_speech_ms: Option<i64>,
    last_commit_ms: Option<i64>,
    segment_peak_rms_db: f32,
    committed_in_current_segment: bool,
}

impl PhraseCommitter {
    pub fn new(config: SessionConfig) -> Self {
        Self {
            config,
            next_seq_id: 1,
            committed_word_count: 0,
            prev_words: Vec::new(),
            word_stability: Vec::new(),
            word_seen_ms: Vec::new(),
            speech_start_ms: None,
            last_speech_ms: None,
            last_commit_ms: None,
            segment_peak_rms_db: -96.0,
            committed_in_current_segment: false,
        }
    }

    pub fn reset(&mut self) {
        self.reset_utterance_buffers();
        self.last_commit_ms = None;
    }

    pub fn alloc_seq_id(&mut self) -> u64 {
        let id = self.next_seq_id;
        self.next_seq_id += 1;
        id
    }

    /// Process one streaming ASR + VAD update at monotonic timestamp `now_ms`.
    pub fn on_asr_step(&mut self, step: &AsrStepOutput, now_ms: i64) -> Vec<ChunkerOutput> {
        let mut out = Vec::new();

        if step.vad_speech_active {
            if self.speech_start_ms.is_none() {
                self.speech_start_ms = Some(now_ms);
                self.segment_peak_rms_db = step.rms_db;
                self.committed_in_current_segment = false;
            } else {
                self.segment_peak_rms_db = self.segment_peak_rms_db.max(step.rms_db);
            }
            self.last_speech_ms = Some(now_ms);
        }

        let words: Vec<String> = step
            .partial_text
            .split_whitespace()
            .map(|w| w.to_string())
            .collect();

        let mut new_stability = Vec::with_capacity(words.len());
        let mut new_seen_ms = Vec::with_capacity(words.len());
        for (idx, word) in words.iter().enumerate() {
            if idx < self.prev_words.len() && self.prev_words[idx] == *word {
                new_stability.push(self.word_stability.get(idx).copied().unwrap_or(1) + 1);
                new_seen_ms.push(self.word_seen_ms.get(idx).copied().unwrap_or(now_ms));
            } else {
                new_stability.push(1);
                new_seen_ms.push(now_ms);
            }
        }
        self.prev_words = words;
        self.word_stability = new_stability;
        self.word_seen_ms = new_seen_ms;

        let pending_count = self
            .prev_words
            .len()
            .saturating_sub(self.committed_word_count);

        // 1) Mid-turn commit while speaker is still talking (longer turns).
        if !step.is_endpoint && pending_count >= self.config.min_mid_turn_words {
            if let Some(commit_end_idx) = self.find_mid_turn_split_index() {
                self.emit_slice(commit_end_idx, step, now_ms, true, &mut out);
            }
        }

        // 2) Short pause commit (VAD silence >= pause_commit_ms) even before full ASR endpoint.
        let silence_ms = self
            .last_speech_ms
            .map(|t| now_ms.saturating_sub(t))
            .unwrap_or(0);
        let pause_triggered = !step.vad_speech_active
            && self.speech_start_ms.is_some()
            && silence_ms >= self.config.pause_commit_ms;

        // 3) Full ASR endpoint or VAD pause closure.
        if step.is_endpoint || pause_triggered {
            if self.prev_words.len() > self.committed_word_count {
                let end_idx = self.prev_words.len();
                self.emit_slice(end_idx, step, now_ms, false, &mut out);
            } else if self.prev_words.is_empty() {
                let recently_committed = self
                    .last_commit_ms
                    .map(|t| now_ms.saturating_sub(t) < 900)
                    .unwrap_or(false);
                if !recently_committed {
                    if let Some(start_ms) = self.speech_start_ms {
                        let seg_end = self.last_speech_ms.unwrap_or(now_ms);
                        let seg_dur = seg_end.saturating_sub(start_ms);
                        if should_mark_unrecognized_speech(
                            seg_dur,
                            self.committed_in_current_segment,
                            &self.config,
                        ) {
                            let seq_id = self.alloc_seq_id();
                            let reason = if self.segment_peak_rms_db < self.config.min_speech_rms_db
                            {
                                UnclearReasonCode::LowSignalRms
                            } else {
                                UnclearReasonCode::EmptyTranscript
                            };
                            out.push(ChunkerOutput::UnclearSegment {
                                seq_id,
                                segment_end_ms: seg_end,
                                segment_duration_ms: seg_dur,
                                rms_db: self.segment_peak_rms_db,
                                reason,
                            });
                        }
                    }
                }
            }

            if step.is_endpoint {
                self.reset_utterance_buffers();
            } else if pause_triggered {
                self.speech_start_ms = None;
                self.last_speech_ms = None;
                self.segment_peak_rms_db = -96.0;
                self.committed_in_current_segment = false;
            }
        }

        out
    }

    fn find_mid_turn_split_index(&self) -> Option<usize> {
        let start = self.committed_word_count;
        let total = self.prev_words.len();
        if total <= start + 1 {
            return None;
        }
        // Leave the newest trailing word uncommitted mid-turn so streaming ASR can finish it.
        let safe_limit = total.saturating_sub(1);

        // Prefer committing right after a clause/sentence punctuation mark if stable.
        for idx in (start + self.config.min_mid_turn_words - 1)..safe_limit {
            let w = &self.prev_words[idx];
            let has_clause_punct = w.ends_with(',')
                || w.ends_with('.')
                || w.ends_with('?')
                || w.ends_with('!')
                || w.ends_with(';');
            let is_stable =
                self.word_stability.get(idx).copied().unwrap_or(0) >= self.config.stability_updates;
            if has_clause_punct && is_stable {
                return Some(idx + 1);
            }
        }

        let mut stable_end = start;
        while stable_end < safe_limit
            && self.word_stability.get(stable_end).copied().unwrap_or(0)
                >= self.config.stability_updates
        {
            stable_end += 1;
        }

        let candidate_end = if stable_end.saturating_sub(start) >= self.config.min_mid_turn_words {
            Some(stable_end)
        } else if total.saturating_sub(start) >= self.config.max_mid_turn_words {
            Some(safe_limit)
        } else {
            None
        }?;

        // Avoid ending a mid-turn chunk on a dangling Portuguese preposition/article/conjunction.
        let mut adjusted = candidate_end;
        while adjusted > start + self.config.min_mid_turn_words.saturating_sub(1)
            && is_pt_dangling_word(&self.prev_words[adjusted - 1])
        {
            adjusted -= 1;
        }

        if adjusted.saturating_sub(start) >= self.config.min_mid_turn_words.saturating_sub(1) {
            Some(adjusted)
        } else {
            None
        }
    }

    fn emit_slice(
        &mut self,
        end_idx: usize,
        step: &AsrStepOutput,
        now_ms: i64,
        mid_turn: bool,
        out: &mut Vec<ChunkerOutput>,
    ) {
        let slice = &self.prev_words[self.committed_word_count..end_idx];
        let phrase_text = slice.join(" ");
        let phrase_end_ms = if mid_turn {
            end_idx
                .checked_sub(1)
                .and_then(|i| self.word_seen_ms.get(i).copied())
                .unwrap_or(now_ms)
        } else {
            step.last_token_end_ms
                .or(self.last_speech_ms)
                .unwrap_or(now_ms)
        };
        let rms_db = self.segment_peak_rms_db.max(step.rms_db);
        self.committed_word_count = end_idx;

        match assess_phrase_clarity(&phrase_text, rms_db, step.confidence, &self.config) {
            ClarityVerdict::Usable => {
                self.committed_in_current_segment = true;
                self.last_commit_ms = Some(now_ms);
                let seq_id = self.alloc_seq_id();
                out.push(ChunkerOutput::CommitPhrase(CommittedPhrase {
                    seq_id,
                    source_pt: phrase_text,
                    source_phrase_end_ms: phrase_end_ms,
                    asr_commit_ms: now_ms,
                    mid_turn,
                    rms_db,
                }));
            }
            ClarityVerdict::Unclear(reason) => {
                let seg_start = self.speech_start_ms.unwrap_or(phrase_end_ms);
                let seg_dur = phrase_end_ms.saturating_sub(seg_start);
                if !mid_turn || seg_dur >= self.config.min_unclear_speech_ms {
                    let seq_id = self.alloc_seq_id();
                    out.push(ChunkerOutput::UnclearSegment {
                        seq_id,
                        segment_end_ms: phrase_end_ms,
                        segment_duration_ms: seg_dur,
                        rms_db,
                        reason,
                    });
                }
            }
        }
    }

    fn reset_utterance_buffers(&mut self) {
        self.committed_word_count = 0;
        self.prev_words.clear();
        self.word_stability.clear();
        self.word_seen_ms.clear();
        self.speech_start_ms = None;
        self.last_speech_ms = None;
        self.segment_peak_rms_db = -96.0;
        self.committed_in_current_segment = false;
    }
}

fn is_pt_dangling_word(word: &str) -> bool {
    let clean = word
        .trim_matches(|c: char| !c.is_alphabetic())
        .to_lowercase();
    matches!(
        clean.as_str(),
        "o" | "a"
            | "os"
            | "as"
            | "um"
            | "uma"
            | "uns"
            | "umas"
            | "de"
            | "do"
            | "da"
            | "dos"
            | "das"
            | "em"
            | "no"
            | "na"
            | "nos"
            | "nas"
            | "para"
            | "pra"
            | "pro"
            | "por"
            | "pelo"
            | "pela"
            | "com"
            | "que"
            | "e"
            | "ou"
            | "à"
            | "às"
            | "ao"
            | "aos"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn step(text: &str, vad: bool, endpoint: bool, rms_db: f32) -> AsrStepOutput {
        AsrStepOutput {
            partial_text: text.to_string(),
            is_endpoint: endpoint,
            vad_speech_active: vad,
            confidence: Some(0.9),
            last_token_end_ms: None,
            rms_db,
        }
    }

    #[test]
    fn commits_mid_turn_without_waiting_for_endpoint_and_avoids_dangling_articles() {
        let mut cfg = SessionConfig::default();
        cfg.stability_updates = 2;
        let mut committer = PhraseCommitter::new(cfg);

        let o1 = committer.on_asr_step(
            &step(
                "então a gente precisa conversar sobre o",
                true,
                false,
                -18.0,
            ),
            1000,
        );
        assert!(
            o1.is_empty(),
            "must wait for stability before mid-turn commit"
        );

        let o2 = committer.on_asr_step(
            &step(
                "então a gente precisa conversar sobre o projeto amanhã",
                true,
                false,
                -18.0,
            ),
            1200,
        );
        assert_eq!(o2.len(), 1);
        match &o2[0] {
            ChunkerOutput::CommitPhrase(p) => {
                assert_eq!(p.source_pt, "então a gente precisa conversar sobre");
                assert!(p.mid_turn);
            }
            other => panic!("expected CommitPhrase, got {other:?}"),
        }

        let o3 = committer.on_asr_step(
            &step(
                "então a gente precisa conversar sobre o projeto amanhã cedo",
                false,
                true,
                -18.0,
            ),
            2000,
        );
        assert_eq!(o3.len(), 1);
        match &o3[0] {
            ChunkerOutput::CommitPhrase(p) => {
                assert_eq!(p.source_pt, "o projeto amanhã cedo");
                assert!(!p.mid_turn);
            }
            other => panic!("expected CommitPhrase, got {other:?}"),
        }
    }

    #[test]
    fn emits_unclear_marker_for_unrecognized_speech_segment() {
        let mut committer = PhraseCommitter::new(SessionConfig::default());

        assert!(
            committer
                .on_asr_step(&step("", true, false, -24.0), 1000)
                .is_empty()
        );
        assert!(
            committer
                .on_asr_step(&step("", true, false, -22.0), 1700)
                .is_empty()
        );
        let o = committer.on_asr_step(&step("", false, false, -65.0), 2300);
        assert_eq!(o.len(), 1);
        assert!(matches!(
            o[0],
            ChunkerOutput::UnclearSegment {
                reason: UnclearReasonCode::EmptyTranscript,
                ..
            }
        ));
    }
}
