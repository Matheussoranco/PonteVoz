use crate::ports::AsrStepOutput;
use crate::types::{CommittedPhrase, SessionConfig, UnclearReasonCode};
use crate::unclear::{ClarityVerdict, assess_phrase_clarity, should_mark_unrecognized_speech};

#[derive(Debug, Clone, PartialEq)]
pub enum ChunkerOutput {
    CommitPhrase(CommittedPhrase),
    UnclearSegment {
        seq_id: u64,
        segment_end_ms: i64,
        segment_duration_ms: i64,
        rms_db: f32,
        reason: UnclearReasonCode,
    },
}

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

        if !step.is_endpoint && pending_count >= self.config.min_mid_turn_words {
            if let Some(commit_end_idx) = self.find_mid_turn_split_index() {
                self.emit_slice(commit_end_idx, step, now_ms, true, &mut out);
            }
        }

        let silence_ms = self
            .last_speech_ms
            .map(|t| now_ms.saturating_sub(t))
            .unwrap_or(0);
        let pause_triggered = !step.vad_speech_active
            && self.speech_start_ms.is_some()
            && silence_ms >= self.config.pause_commit_ms;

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
        let safe_limit = total.saturating_sub(1);

        let mut stable_end = start;
        while stable_end < safe_limit
            && self.word_stability[stable_end] >= self.config.stability_updates
        {
            stable_end += 1;
        }

        let max_end = start + self.config.max_mid_turn_words;
        let min_words = self.config.min_mid_turn_words.max(1);
        for idx in (start + min_words - 1)..stable_end.min(max_end) {
            if self.prev_words[idx].ends_with([',', '.', '?', '!', ';', ':']) {
                return Some(idx + 1);
            }
            if idx + 1 < stable_end
                && !is_pt_dangling_word(&self.prev_words[idx])
                && matches!(
                    self.prev_words[idx + 1].to_lowercase().as_str(),
                    "porque" | "mas" | "porém" | "embora"
                )
            {
                return Some(idx + 1);
            }
        }

        if stable_end < max_end || max_end <= start {
            return None;
        }

        let min_cut = start + min_words;
        if min_cut > max_end {
            return None;
        }
        let is_good_cut = |cut: usize| {
            !is_pt_dangling_word(&self.prev_words[cut - 1])
                && !is_pt_complement_linker(&self.prev_words[cut])
        };

        // Forced cut: best is just before a clause-opening conjunction, so each
        // half translates as a clause of its own.
        if let Some(cut) = (min_cut..=max_end)
            .rev()
            .find(|&cut| is_pt_clause_opener(&self.prev_words[cut]) && is_good_cut(cut))
        {
            return Some(cut);
        }

        // Keep "noun de X" complements together by absorbing them, if already stable.
        let mut cut = max_end;
        while is_pt_complement_linker(&self.prev_words[cut])
            && cut + 2 <= stable_end
            && cut + 2 <= max_end + MAX_COMPLEMENT_EXTENSION
        {
            cut += 2;
        }
        if is_good_cut(cut) {
            return Some(cut);
        }

        let mut cut = max_end;
        while cut > min_cut && !is_good_cut(cut) {
            cut -= 1;
        }
        is_good_cut(cut).then_some(cut)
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
            // The phrase ends where the next word starts. Without timestamps, fall
            // back to when its last word first appeared (later than the true end).
            let next_word_start = (step.word_start_ms.len() == self.prev_words.len())
                .then(|| step.word_start_ms.get(end_idx).copied())
                .flatten();
            next_word_start
                .or_else(|| {
                    end_idx
                        .checked_sub(1)
                        .and_then(|i| self.word_seen_ms.get(i).copied())
                })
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

const MAX_COMPLEMENT_EXTENSION: usize = 4;

fn clean_word(word: &str) -> String {
    word.trim_matches(|c: char| !c.is_alphabetic())
        .to_lowercase()
}

fn is_pt_clause_opener(word: &str) -> bool {
    matches!(
        clean_word(word).as_str(),
        "e" | "ou"
            | "mas"
            | "porque"
            | "pois"
            | "porém"
            | "embora"
            | "então"
            | "quando"
            | "enquanto"
    )
}

fn is_pt_complement_linker(word: &str) -> bool {
    matches!(
        clean_word(word).as_str(),
        "de" | "do" | "da" | "dos" | "das"
    )
}

fn is_pt_dangling_word(word: &str) -> bool {
    let clean = clean_word(word);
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
            | "sobre"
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
            word_start_ms: Vec::new(),
        }
    }

    #[test]
    fn commits_mid_turn_without_waiting_for_endpoint_and_avoids_dangling_articles() {
        let mut cfg = SessionConfig::default();
        cfg.stability_updates = 2;
        cfg.max_mid_turn_words = 7;
        let mut committer = PhraseCommitter::new(cfg);

        let o1 = committer.on_asr_step(
            &step("então a gente precisa conversar sobre", true, false, -18.0),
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
        assert!(o2.is_empty(), "new words must stabilize before committing");
        let stable = committer.on_asr_step(
            &step(
                "então a gente precisa conversar sobre o projeto amanhã",
                true,
                false,
                -18.0,
            ),
            1280,
        );
        assert_eq!(stable.len(), 1);
        match &stable[0] {
            ChunkerOutput::CommitPhrase(p) => {
                assert_eq!(p.source_pt, "então a gente precisa conversar");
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
                assert_eq!(p.source_pt, "sobre o projeto amanhã cedo");
                assert!(!p.mid_turn);
            }
            other => panic!("expected CommitPhrase, got {other:?}"),
        }
    }

    #[test]
    fn keeps_unpunctuated_clause_intact_until_a_stable_boundary() {
        let mut committer = PhraseCommitter::new(SessionConfig::default());
        let first_clause = "a gente precisa decidir o cronograma do projeto";
        for timestamp in [1000, 1080] {
            assert!(
                committer
                    .on_asr_step(&step(first_clause, true, false, -18.0), timestamp)
                    .is_empty()
            );
        }

        let continued = format!("{first_clause} porque o cliente pediu");
        assert!(
            committer
                .on_asr_step(&step(&continued, true, false, -18.0), 1160)
                .is_empty()
        );
        let out = committer.on_asr_step(&step(&continued, true, false, -18.0), 1240);
        assert!(matches!(
            out.as_slice(),
            [ChunkerOutput::CommitPhrase(phrase)] if phrase.mid_turn && phrase.source_pt == first_clause
        ));
    }

    fn forced_mid_turn_commit(text: &str) -> String {
        let mut committer = PhraseCommitter::new(SessionConfig::default());
        let mut out = Vec::new();
        for timestamp in [1000, 1080, 1160] {
            out.extend(committer.on_asr_step(&step(text, true, false, -18.0), timestamp));
        }
        match out.as_slice() {
            [ChunkerOutput::CommitPhrase(p)] if p.mid_turn => p.source_pt.clone(),
            other => panic!("expected one mid-turn commit, got {other:?}"),
        }
    }

    #[test]
    fn mid_turn_phrase_ends_where_the_next_word_starts_not_when_text_arrived() {
        let text = "porque o cliente pediu uma atualização ainda esta semana e o time de design já terminou as telas";
        let words = text.split_whitespace().count() as i64;
        let mut committer = PhraseCommitter::new(SessionConfig::default());
        let mut out = Vec::new();
        for timestamp in [5000, 5080, 5160] {
            let mut s = step(text, true, false, -18.0);
            // Recognizer timestamps: word i started at 1000 + 250*i ms, long before
            // the text reached the committer at ~5000 ms.
            s.word_start_ms = (0..words).map(|i| 1000 + 250 * i).collect();
            out.extend(committer.on_asr_step(&s, timestamp));
        }
        let [ChunkerOutput::CommitPhrase(p)] = out.as_slice() else {
            panic!("expected one mid-turn commit, got {out:?}");
        };
        assert_eq!(p.source_pt, "porque o cliente pediu uma atualização ainda esta semana");
        // "e" (word index 9) starts at 1000 + 250*9.
        assert_eq!(p.source_phrase_end_ms, 3250);
    }

    #[test]
    fn forced_split_of_long_clause_prefers_cutting_before_a_conjunction() {
        assert_eq!(
            forced_mid_turn_commit(
                "porque o cliente pediu uma atualização ainda esta semana e o time de design já terminou as telas"
            ),
            "porque o cliente pediu uma atualização ainda esta semana"
        );
    }

    #[test]
    fn forced_split_never_separates_a_noun_from_its_de_complement() {
        assert_eq!(
            forced_mid_turn_commit(
                "a gente revisou ontem à noite todo o material novo do time de design inteiro hoje cedo"
            ),
            "a gente revisou ontem à noite todo o material novo do time de design"
        );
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
