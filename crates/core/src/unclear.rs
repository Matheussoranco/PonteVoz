use crate::types::{SessionConfig, UnclearReasonCode};

/// Verdict from checking whether a speech segment or phrase is reliable enough to translate & voice.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClarityVerdict {
    Usable,
    Unclear(UnclearReasonCode),
}

/// Evaluates whether a recognized Portuguese phrase or completed speech segment is usable
/// or should be suppressed with a brief visual marker ("Couldn't hear clearly").
pub fn assess_phrase_clarity(
    pt_text: &str,
    rms_db: f32,
    confidence: Option<f32>,
    config: &SessionConfig,
) -> ClarityVerdict {
    let trimmed = pt_text.trim();
    if trimmed.is_empty() {
        return ClarityVerdict::Unclear(UnclearReasonCode::EmptyTranscript);
    }

    if let Some(conf) = confidence {
        if conf < config.min_asr_confidence {
            return ClarityVerdict::Unclear(UnclearReasonCode::LowConfidence);
        }
    }

    if rms_db < config.min_speech_rms_db {
        return ClarityVerdict::Unclear(UnclearReasonCode::LowSignalRms);
    }

    if is_non_lexical_noise(trimmed) {
        return ClarityVerdict::Unclear(UnclearReasonCode::NonLexicalNoise);
    }

    ClarityVerdict::Usable
}

/// Checks if a completed VAD speech segment yielded zero committed words (e.g. muffled speech,
/// heavy café overlap, or garbled noise) and warrants a brief visual unclear marker.
pub fn should_mark_unrecognized_speech(
    speech_duration_ms: i64,
    had_committed_phrase_in_segment: bool,
    config: &SessionConfig,
) -> bool {
    !had_committed_phrase_in_segment && speech_duration_ms >= config.min_unclear_speech_ms
}

/// Filters out single-character punctuation/filler glitches or repeated-character ASR hallucinations.
fn is_non_lexical_noise(text: &str) -> bool {
    let alpha_count = text.chars().filter(|c| c.is_alphabetic()).count();
    if alpha_count < 2 {
        return true;
    }

    // Detect degenerate single-character repetitions like "aaaa" or "hhhh".
    let lower: Vec<char> = text
        .chars()
        .filter(|c| c.is_alphabetic())
        .flat_map(|c| c.to_lowercase())
        .collect();
    if let Some(&first) = lower.first() {
        if lower.len() >= 3 && lower.iter().all(|&c| c == first) {
            return true;
        }
    }

    false
}

/// Computes RMS loudness in dBFS for a PCM float32 slice in [-1.0, 1.0].
pub fn compute_rms_db(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return -96.0;
    }
    let sum_sq: f64 = samples.iter().map(|&s| (s as f64) * (s as f64)).sum();
    let rms = (sum_sq / samples.len() as f64).sqrt();
    if rms <= 1e-6 {
        -96.0
    } else {
        (20.0 * rms.log10()).clamp(-96.0, 0.0) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_empty_low_confidence_low_rms_and_gibberish() {
        let cfg = SessionConfig::default();
        assert_eq!(
            assess_phrase_clarity("   ", -20.0, Some(0.9), &cfg),
            ClarityVerdict::Unclear(UnclearReasonCode::EmptyTranscript)
        );
        assert_eq!(
            assess_phrase_clarity("bom dia", -20.0, Some(0.12), &cfg),
            ClarityVerdict::Unclear(UnclearReasonCode::LowConfidence)
        );
        assert_eq!(
            assess_phrase_clarity("bom dia", -60.0, Some(0.9), &cfg),
            ClarityVerdict::Unclear(UnclearReasonCode::LowSignalRms)
        );
        assert_eq!(
            assess_phrase_clarity("...", -20.0, Some(0.9), &cfg),
            ClarityVerdict::Unclear(UnclearReasonCode::NonLexicalNoise)
        );
        assert_eq!(
            assess_phrase_clarity("aaaaaaa", -20.0, Some(0.9), &cfg),
            ClarityVerdict::Unclear(UnclearReasonCode::NonLexicalNoise)
        );
    }

    #[test]
    fn accepts_clear_portuguese_phrase() {
        let cfg = SessionConfig::default();
        assert_eq!(
            assess_phrase_clarity("vamos começar a reunião", -18.5, Some(0.82), &cfg),
            ClarityVerdict::Usable
        );
    }
}
