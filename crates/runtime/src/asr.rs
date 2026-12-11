use crate::model_store::ModelBundle;
use crate::sherpa_ffi::{
    c_buf_to_string, lt_asr_accept_waveform, lt_asr_create_transducer, lt_asr_decode_ready,
    lt_asr_destroy, lt_asr_finish_utterance, lt_asr_get_result, lt_asr_get_word_starts, lt_asr_reset, lt_asr_set_stream_option, lt_denoiser_create,
    lt_denoiser_destroy, lt_denoiser_reset, lt_denoiser_run, lt_vad_accept_and_detected,
    lt_vad_create, lt_vad_destroy, lt_vad_reset, lt_vad_take_trailing_samples, opt_cstr_ptr, path_to_cstring, take_float_buf,
    LtAsrHandle, LtDenoiserHandle, LtVadHandle,
};
use anyhow::{bail, Result};
use live_translator_core::unclear::compute_rms_db;
use live_translator_core::{AsrStepOutput, CoreError, StreamingAsr};
use std::ffi::CString;

#[derive(Debug, Clone)]
pub struct AsrRuntimeConfig {
    pub num_threads: i32,
    /// "modified_beam_search" fixes greedy errors (e.g. "Bom dia" → "Bom dial")
    /// for a modest CPU cost; "greedy_search" is the fallback for very slow CPUs.
    pub decoding_method: String,
    pub enable_denoiser: bool,
    pub vad_threshold: f32,
    /// Silence (s) before VAD ends a speech segment, which flushes and commits the
    /// utterance. Too short splits phrases at natural mid-sentence hesitations.
    pub vad_min_silence_s: f32,
    pub rule1_min_trailing_silence: f32,
    pub rule2_min_trailing_silence: f32,
    pub rule3_min_utterance_length: f32,
    /// Silence fed to the recognizer when VAD detects a pause, so the final
    /// (partially buffered) encoder chunk is decoded before the phrase is committed.
    pub pause_flush_padding_ms: u32,
}

impl Default for AsrRuntimeConfig {
    fn default() -> Self {
        Self {
            num_threads: 2,
            decoding_method: "modified_beam_search".to_string(),
            enable_denoiser: false,
            vad_threshold: 0.45,
            vad_min_silence_s: 0.5,
            // Pauses are handled by the VAD flush, which sees the audio in real time.
            // sherpa's silence rules judge the lagged decoder view and cut mid-word
            // (e.g. "Pe" | "rfeito"), so they are effectively disabled; rule3 only
            // caps runaway utterances.
            rule1_min_trailing_silence: 30.0,
            rule2_min_trailing_silence: 30.0,
            rule3_min_utterance_length: 20.0,
            pause_flush_padding_ms: 1000,
        }
    }
}

pub struct SherpaStreamingAsr {
    asr: *mut LtAsrHandle,
    vad: *mut LtVadHandle,
    denoiser: *mut LtDenoiserHandle,
    stream_language: Option<CString>,
    utterance_origin_ms: Option<i64>,
    pause_flush_padding_samples: i32,
    vad_min_silence_ms: i64,
    vad_was_active: bool,
}

unsafe impl Send for SherpaStreamingAsr {}

impl SherpaStreamingAsr {
    pub fn from_bundle(bundle: &ModelBundle, cfg: AsrRuntimeConfig) -> Result<Self> {
        let enc = path_to_cstring(&bundle.asr.encoder)?;
        let dec = path_to_cstring(&bundle.asr.decoder)?;
        let join = path_to_cstring(&bundle.asr.joiner)?;
        let tok = path_to_cstring(&bundle.asr.tokens)?;
        let model_type = bundle
            .asr
            .model_type
            .as_deref()
            .map(CString::new)
            .transpose()?;
        let stream_language = bundle
            .asr
            .stream_language
            .as_deref()
            .map(CString::new)
            .transpose()?;
        let provider = CString::new("cpu")?;
        let decoding_method = CString::new(cfg.decoding_method.as_str())?;

        let asr = unsafe {
            lt_asr_create_transducer(
                enc.as_ptr(),
                dec.as_ptr(),
                join.as_ptr(),
                tok.as_ptr(),
                opt_cstr_ptr(&model_type),
                cfg.num_threads,
                provider.as_ptr(),
                decoding_method.as_ptr(),
                1,
                cfg.rule1_min_trailing_silence,
                cfg.rule2_min_trailing_silence,
                cfg.rule3_min_utterance_length,
            )
        };
        if asr.is_null() {
            bail!(
                "failed to initialize sherpa-onnx streaming ASR from {}",
                bundle.asr.encoder.display()
            );
        }

        if let Some(lang) = &stream_language {
            let key = CString::new("language")?;
            unsafe { lt_asr_set_stream_option(asr, key.as_ptr(), lang.as_ptr()) };
        }

        let vad_path = path_to_cstring(&bundle.vad_model)?;
        let vad = unsafe {
            lt_vad_create(
                vad_path.as_ptr(),
                cfg.vad_threshold,
                cfg.vad_min_silence_s,
                0.20,
                512,
                16000,
                1,
                provider.as_ptr(),
            )
        };
        if vad.is_null() {
            unsafe { lt_asr_destroy(asr) };
            bail!(
                "failed to initialize Silero VAD from {}",
                bundle.vad_model.display()
            );
        }

        let denoiser = if cfg.enable_denoiser {
            if let Some(enh_path) = &bundle.enhance_model {
                let enh_c = path_to_cstring(enh_path)?;
                let d = unsafe { lt_denoiser_create(enh_c.as_ptr(), 1, provider.as_ptr()) };
                if d.is_null() {
                    tracing::warn!("GTCRN denoiser failed to load; continuing without denoiser");
                }
                d
            } else {
                std::ptr::null_mut()
            }
        } else {
            std::ptr::null_mut()
        };

        Ok(Self {
            asr,
            vad,
            denoiser,
            stream_language,
            utterance_origin_ms: None,
            pause_flush_padding_samples: (cfg.pause_flush_padding_ms as i32) * 16,
            vad_min_silence_ms: (cfg.vad_min_silence_s * 1000.0).round() as i64,
            vad_was_active: false,
        })
    }
}

impl StreamingAsr for SherpaStreamingAsr {
    fn accept_audio(
        &mut self,
        samples_16k: &[f32],
        frame_end_ms: i64,
    ) -> Result<AsrStepOutput, CoreError> {
        if samples_16k.is_empty() {
            return Ok(AsrStepOutput::default());
        }

        let raw_rms_db = compute_rms_db(samples_16k);
        let frame_dur_ms = (samples_16k.len() as i64 * 1000) / 16_000;
        let frame_start_ms = frame_end_ms - frame_dur_ms;
        if self.utterance_origin_ms.is_none() {
            self.utterance_origin_ms = Some(frame_start_ms);
        }

        let denoised_buf: Vec<f32>;
        let feed: &[f32] = if !self.denoiser.is_null() {
            let mut out_n: i32 = 0;
            let mut out_sr: i32 = 16000;
            let ptr = unsafe {
                lt_denoiser_run(
                    self.denoiser,
                    samples_16k.as_ptr(),
                    samples_16k.len() as i32,
                    16000,
                    &mut out_n,
                    &mut out_sr,
                )
            };
            denoised_buf = unsafe { take_float_buf(ptr, out_n) };
            &denoised_buf
        } else {
            samples_16k
        };

        let vad_active =
            unsafe { lt_vad_accept_and_detected(self.vad, feed.as_ptr(), feed.len() as i32) } != 0;

        if !feed.is_empty() {
            unsafe {
                lt_asr_accept_waveform(self.asr, 16000, feed.as_ptr(), feed.len() as i32);
                lt_asr_decode_ready(self.asr);
            }
        }

        // VAD reports a pause only after min_silence has elapsed; take the real
        // speech end from the finished segment so latency is measured honestly.
        let trailing_samples = unsafe { lt_vad_take_trailing_samples(self.vad) };
        let pause_started = self.vad_was_active && !vad_active;
        self.vad_was_active = vad_active;
        if pause_started {
            let max_trailing = (self.vad_min_silence_ms + 1000) * 16;
            let speech_end_ms = if (0..=max_trailing).contains(&trailing_samples) {
                frame_end_ms - trailing_samples / 16
            } else {
                frame_end_ms - self.vad_min_silence_ms
            };
            return self.finish_utterance(vad_active, raw_rms_db, speech_end_ms);
        }

        let mut text_buf = vec![0u8; 4096];
        let mut is_endpoint: i32 = 0;
        let mut last_ts_sec: f32 = 0.0;
        let mut has_ts: i32 = 0;
        let len = unsafe {
            lt_asr_get_result(
                self.asr,
                text_buf.as_mut_ptr() as *mut std::ffi::c_char,
                text_buf.len() as i32,
                &mut is_endpoint,
                &mut last_ts_sec,
                &mut has_ts,
            )
        };
        if len < 0 {
            return Err(CoreError::Asr("lt_asr_get_result failed".to_string()));
        }

        let partial_text = c_buf_to_string(&text_buf).trim().to_string();
        let last_token_end_ms = if has_ts != 0 && last_ts_sec > 0.0 {
            self.utterance_origin_ms
                .map(|origin| origin + (last_ts_sec * 1000.0).round() as i64)
        } else {
            None
        };

        let word_start_ms = self.word_start_times(&partial_text);

        if is_endpoint != 0 {
            self.utterance_origin_ms = None;
            self.apply_stream_language();
        }

        Ok(AsrStepOutput {
            partial_text,
            is_endpoint: is_endpoint != 0,
            vad_speech_active: vad_active,
            confidence: None,
            last_token_end_ms,
            rms_db: raw_rms_db,
            word_start_ms,
        })
    }

    fn reset(&mut self) {
        self.utterance_origin_ms = None;
        self.vad_was_active = false;
        unsafe {
            lt_asr_reset(self.asr);
            lt_vad_reset(self.vad);
            if !self.denoiser.is_null() {
                lt_denoiser_reset(self.denoiser);
            }
        }
        self.apply_stream_language();
    }
}

impl SherpaStreamingAsr {
    fn apply_stream_language(&self) {
        if let Some(lang) = &self.stream_language {
            if let Ok(key) = CString::new("language") {
                unsafe { lt_asr_set_stream_option(self.asr, key.as_ptr(), lang.as_ptr()) };
            }
        }
    }

    /// Per-word start times on the session clock, or empty when the recognizer's
    /// tokens can't be matched to the words of `text`.
    fn word_start_times(&self, text: &str) -> Vec<i64> {
        let word_count = text.split_whitespace().count();
        let Some(origin) = self.utterance_origin_ms else {
            return Vec::new();
        };
        if word_count == 0 {
            return Vec::new();
        }
        let mut secs = vec![0f32; word_count + 8];
        let n = unsafe { lt_asr_get_word_starts(self.asr, secs.as_mut_ptr(), secs.len() as i32) };
        if n as usize != word_count {
            return Vec::new();
        }
        secs[..word_count]
            .iter()
            .map(|s| origin + (s * 1000.0).round() as i64)
            .collect()
    }

    fn finish_utterance(
        &mut self,
        vad_active: bool,
        rms_db: f32,
        speech_end_ms: i64,
    ) -> Result<AsrStepOutput, CoreError> {
        let mut text_buf = vec![0u8; 4096];
        let len = unsafe {
            lt_asr_finish_utterance(
                self.asr,
                self.pause_flush_padding_samples,
                text_buf.as_mut_ptr() as *mut std::ffi::c_char,
                text_buf.len() as i32,
            )
        };
        if len < 0 {
            return Err(CoreError::Asr("lt_asr_finish_utterance failed".to_string()));
        }
        self.utterance_origin_ms = None;
        self.apply_stream_language();
        Ok(AsrStepOutput {
            partial_text: c_buf_to_string(&text_buf).trim().to_string(),
            is_endpoint: true,
            vad_speech_active: vad_active,
            confidence: None,
            last_token_end_ms: Some(speech_end_ms),
            rms_db,
            word_start_ms: Vec::new(),
        })
    }
}

impl Drop for SherpaStreamingAsr {
    fn drop(&mut self) {
        unsafe {
            if !self.denoiser.is_null() {
                lt_denoiser_destroy(self.denoiser);
            }
            if !self.vad.is_null() {
                lt_vad_destroy(self.vad);
            }
            if !self.asr.is_null() {
                lt_asr_destroy(self.asr);
            }
        }
    }
}
