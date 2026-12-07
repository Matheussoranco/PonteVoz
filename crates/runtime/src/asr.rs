use crate::model_store::ModelBundle;
use crate::sherpa_ffi::{
    c_buf_to_string, lt_asr_accept_waveform, lt_asr_create_transducer, lt_asr_decode_ready,
    lt_asr_destroy, lt_asr_get_result, lt_asr_reset, lt_asr_set_stream_option, lt_denoiser_create,
    lt_denoiser_destroy, lt_denoiser_reset, lt_denoiser_run, lt_vad_accept_and_detected,
    lt_vad_create, lt_vad_destroy, lt_vad_reset, opt_cstr_ptr, path_to_cstring, take_float_buf,
    LtAsrHandle, LtDenoiserHandle, LtVadHandle,
};
use anyhow::{bail, Result};
use live_translator_core::unclear::compute_rms_db;
use live_translator_core::{AsrStepOutput, CoreError, StreamingAsr};
use std::ffi::CString;

/// Runtime configuration for the streaming Brazilian Portuguese ASR front-end.
#[derive(Debug, Clone)]
pub struct AsrRuntimeConfig {
    pub num_threads: i32,
    pub enable_denoiser: bool,
    pub vad_threshold: f32,
    pub rule1_min_trailing_silence: f32,
    pub rule2_min_trailing_silence: f32,
    pub rule3_min_utterance_length: f32,
}

impl Default for AsrRuntimeConfig {
    fn default() -> Self {
        Self {
            num_threads: 2,
            enable_denoiser: false,
            vad_threshold: 0.45,
            rule1_min_trailing_silence: 1.6,
            rule2_min_trailing_silence: 0.7,
            rule3_min_utterance_length: 12.0,
        }
    }
}

/// Real streaming PT-BR ASR combining optional GTCRN speech enhancement + Silero VAD +
/// `sherpa-onnx` streaming transducer (Kroko Zipformer2 or Nemotron 3.5 FastConformer).
pub struct SherpaStreamingAsr {
    asr: *mut LtAsrHandle,
    vad: *mut LtVadHandle,
    denoiser: *mut LtDenoiserHandle,
    stream_language: Option<CString>,
    utterance_origin_ms: Option<i64>,
}

// Safety: handles are exclusively owned by `SherpaStreamingAsr` and guarded by a Mutex in LiveSession.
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

        let asr = unsafe {
            lt_asr_create_transducer(
                enc.as_ptr(),
                dec.as_ptr(),
                join.as_ptr(),
                tok.as_ptr(),
                opt_cstr_ptr(&model_type),
                cfg.num_threads,
                provider.as_ptr(),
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
                0.35,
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

        // Optional GTCRN online speech enhancement for busy-café noise suppression.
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
            if denoised_buf.is_empty() {
                samples_16k
            } else {
                &denoised_buf
            }
        } else {
            samples_16k
        };

        let vad_active =
            unsafe { lt_vad_accept_and_detected(self.vad, feed.as_ptr(), feed.len() as i32) } != 0;

        unsafe {
            lt_asr_accept_waveform(self.asr, 16000, feed.as_ptr(), feed.len() as i32);
            lt_asr_decode_ready(self.asr);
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

        if is_endpoint != 0 {
            self.utterance_origin_ms = None;
            if let Some(lang) = &self.stream_language {
                if let Ok(key) = CString::new("language") {
                    unsafe { lt_asr_set_stream_option(self.asr, key.as_ptr(), lang.as_ptr()) };
                }
            }
        }

        Ok(AsrStepOutput {
            partial_text,
            is_endpoint: is_endpoint != 0,
            vad_speech_active: vad_active,
            confidence: None,
            last_token_end_ms,
            rms_db: raw_rms_db,
        })
    }

    fn reset(&mut self) {
        self.utterance_origin_ms = None;
        unsafe {
            lt_asr_reset(self.asr);
            lt_vad_reset(self.vad);
            if !self.denoiser.is_null() {
                lt_denoiser_reset(self.denoiser);
            }
        }
        if let Some(lang) = &self.stream_language {
            if let Ok(key) = CString::new("language") {
                unsafe { lt_asr_set_stream_option(self.asr, key.as_ptr(), lang.as_ptr()) };
            }
        }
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
