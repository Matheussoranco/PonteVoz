use crate::model_store::TtsModelPaths;
use crate::sherpa_ffi::{
    LtTtsHandle, lt_tts_create_supertonic, lt_tts_create_vits, lt_tts_destroy, lt_tts_generate,
    path_to_cstring, take_float_buf,
};
use anyhow::{Result, bail};
use live_translator_core::{AudioChunk, CoreError, Synthesizer};
use std::ffi::CString;
use std::sync::Mutex;

#[derive(Debug, Clone)]
pub struct TtsRuntimeConfig {
    pub num_threads: i32,
    pub speaker_id: i32,
    /// Slightly brisk speed (1.10..1.15) keeps live headphone playback caught up with speakers.
    pub speed: f32,
    /// Flow-matching steps for Supertonic (2..5; 3 gives a strong latency/quality balance on CPU).
    pub supertonic_steps: i32,
    /// Trim dead-air padding at start and end of synthesized phrases to reduce queue backlog.
    pub trim_silence: bool,
}

impl Default for TtsRuntimeConfig {
    fn default() -> Self {
        Self {
            num_threads: 2,
            speaker_id: 0,
            speed: 1.12,
            supertonic_steps: 3,
            trim_silence: true,
        }
    }
}

/// Offline TTS synthesizer backed by `sherpa-onnx` (Supertonic INT8 or Lexicon VITS).
pub struct SherpaSynthesizer {
    handle: Mutex<*mut LtTtsHandle>,
    cfg: TtsRuntimeConfig,
}

// Safety: access to the raw pointer is serialized through `Mutex`.
unsafe impl Send for SherpaSynthesizer {}
unsafe impl Sync for SherpaSynthesizer {}

impl SherpaSynthesizer {
    pub fn from_paths(paths: &TtsModelPaths, cfg: TtsRuntimeConfig) -> Result<Self> {
        let provider = CString::new("cpu")?;
        let handle = match paths {
            TtsModelPaths::Supertonic {
                duration_predictor,
                text_encoder,
                vector_estimator,
                vocoder,
                tts_json,
                unicode_indexer,
                voice_style,
            } => {
                let dp = path_to_cstring(duration_predictor)?;
                let te = path_to_cstring(text_encoder)?;
                let ve = path_to_cstring(vector_estimator)?;
                let vo = path_to_cstring(vocoder)?;
                let tj = path_to_cstring(tts_json)?;
                let ui = path_to_cstring(unicode_indexer)?;
                let vs = path_to_cstring(voice_style)?;
                unsafe {
                    lt_tts_create_supertonic(
                        dp.as_ptr(),
                        te.as_ptr(),
                        ve.as_ptr(),
                        vo.as_ptr(),
                        tj.as_ptr(),
                        ui.as_ptr(),
                        vs.as_ptr(),
                        cfg.num_threads,
                        provider.as_ptr(),
                    )
                }
            }
            TtsModelPaths::VitsLexicon {
                model,
                lexicon,
                tokens,
            } => {
                let m = path_to_cstring(model)?;
                let l = path_to_cstring(lexicon)?;
                let t = path_to_cstring(tokens)?;
                unsafe {
                    lt_tts_create_vits(
                        m.as_ptr(),
                        l.as_ptr(),
                        t.as_ptr(),
                        cfg.num_threads,
                        provider.as_ptr(),
                    )
                }
            }
        };

        if handle.is_null() {
            bail!("failed to initialize sherpa-onnx offline TTS");
        }
        Ok(Self {
            handle: Mutex::new(handle),
            cfg,
        })
    }

    /// Synthesize text with an explicit language code (e.g. `"en"` or `"pt"` for Supertonic fixture generation).
    pub fn synthesize_lang(&self, text: &str, lang: &str) -> Result<AudioChunk, CoreError> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Ok(AudioChunk {
                samples: Vec::new(),
                sample_rate: 16_000,
            });
        }
        let c_text = CString::new(trimmed)
            .map_err(|e| CoreError::Tts(format!("invalid UTF-8/NUL in TTS input: {e}")))?;
        let extra_json = CString::new(format!("{{\"lang\":\"{lang}\"}}"))
            .map_err(|e| CoreError::Tts(format!("invalid lang: {e}")))?;

        let guard = self.handle.lock().unwrap();
        let mut out_n: i32 = 0;
        let mut out_sr: i32 = 0;
        let ptr = unsafe {
            lt_tts_generate(
                *guard,
                c_text.as_ptr(),
                self.cfg.speaker_id,
                self.cfg.speed,
                self.cfg.supertonic_steps,
                extra_json.as_ptr(),
                &mut out_n,
                &mut out_sr,
            )
        };
        let mut samples = unsafe { take_float_buf(ptr, out_n) };
        if samples.is_empty() || out_sr <= 0 {
            return Err(CoreError::Tts("TTS produced empty waveform".to_string()));
        }
        let sr = out_sr as u32;
        if self.cfg.trim_silence {
            samples = trim_edge_silence(samples, sr, 0.008, 25);
        }
        Ok(AudioChunk {
            samples,
            sample_rate: sr,
        })
    }
}

impl Synthesizer for SherpaSynthesizer {
    fn synthesize_en(&self, en_text: &str) -> Result<AudioChunk, CoreError> {
        self.synthesize_lang(en_text, "en")
    }
}

impl Drop for SherpaSynthesizer {
    fn drop(&mut self) {
        let guard = self.handle.lock().unwrap();
        if !guard.is_null() {
            unsafe { lt_tts_destroy(*guard) };
        }
    }
}

/// Removes leading and trailing near-silence padding from TTS waveforms while keeping
/// a short natural margin (`margin_ms`) so consecutive spoken phrases stay tight and live.
fn trim_edge_silence(
    samples: Vec<f32>,
    sample_rate: u32,
    threshold: f32,
    margin_ms: u32,
) -> Vec<f32> {
    if samples.is_empty() {
        return samples;
    }
    let Some(first) = samples.iter().position(|&s| s.abs() >= threshold) else {
        return samples;
    };
    let last = samples
        .iter()
        .rposition(|&s| s.abs() >= threshold)
        .unwrap_or(samples.len() - 1);
    let margin = ((sample_rate as usize) * (margin_ms as usize)) / 1000;
    let start = first.saturating_sub(margin);
    let end = (last + 1 + margin).min(samples.len());
    samples[start..end].to_vec()
}
