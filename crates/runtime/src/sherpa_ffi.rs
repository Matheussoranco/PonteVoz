use std::ffi::{CStr, CString, c_char};
use std::path::Path;
use std::ptr;

#[repr(C)]
pub struct LtAsrHandle {
    _private: [u8; 0],
}
#[repr(C)]
pub struct LtVadHandle {
    _private: [u8; 0],
}
#[repr(C)]
pub struct LtDenoiserHandle {
    _private: [u8; 0],
}
#[repr(C)]
pub struct LtTtsHandle {
    _private: [u8; 0],
}

unsafe extern "C" {
    pub fn lt_asr_create_transducer(
        encoder: *const c_char,
        decoder: *const c_char,
        joiner: *const c_char,
        tokens: *const c_char,
        model_type: *const c_char,
        num_threads: i32,
        provider: *const c_char,
        decoding_method: *const c_char,
        enable_endpoint: i32,
        rule1_min_trailing_silence: f32,
        rule2_min_trailing_silence: f32,
        rule3_min_utterance_length: f32,
    ) -> *mut LtAsrHandle;
    pub fn lt_asr_set_stream_option(h: *mut LtAsrHandle, key: *const c_char, value: *const c_char);
    pub fn lt_asr_accept_waveform(
        h: *mut LtAsrHandle,
        sample_rate: i32,
        samples: *const f32,
        n: i32,
    );
    pub fn lt_asr_decode_ready(h: *mut LtAsrHandle);
    pub fn lt_asr_get_result(
        h: *mut LtAsrHandle,
        out_utf8: *mut c_char,
        out_cap: i32,
        out_is_endpoint: *mut i32,
        out_last_ts_sec: *mut f32,
        out_has_ts: *mut i32,
    ) -> i32;
    pub fn lt_asr_get_word_starts(h: *mut LtAsrHandle, out_secs: *mut f32, cap: i32) -> i32;
    pub fn lt_asr_finish_utterance(
        h: *mut LtAsrHandle,
        tail_padding_samples: i32,
        out_utf8: *mut c_char,
        out_cap: i32,
    ) -> i32;
    pub fn lt_asr_reset(h: *mut LtAsrHandle);
    pub fn lt_asr_destroy(h: *mut LtAsrHandle);

    pub fn lt_vad_create(
        model_path: *const c_char,
        threshold: f32,
        min_silence_duration: f32,
        min_speech_duration: f32,
        window_size: i32,
        sample_rate: i32,
        num_threads: i32,
        provider: *const c_char,
    ) -> *mut LtVadHandle;
    pub fn lt_vad_accept_and_detected(h: *mut LtVadHandle, samples: *const f32, n: i32) -> i32;
    pub fn lt_vad_reset(h: *mut LtVadHandle);
    pub fn lt_vad_take_trailing_samples(h: *mut LtVadHandle) -> i64;
    pub fn lt_vad_destroy(h: *mut LtVadHandle);

    pub fn lt_denoiser_create(
        gtcrn_model_path: *const c_char,
        num_threads: i32,
        provider: *const c_char,
    ) -> *mut LtDenoiserHandle;
    pub fn lt_denoiser_run(
        h: *mut LtDenoiserHandle,
        samples: *const f32,
        n: i32,
        sample_rate: i32,
        out_n: *mut i32,
        out_sr: *mut i32,
    ) -> *mut f32;
    pub fn lt_denoiser_reset(h: *mut LtDenoiserHandle);
    pub fn lt_denoiser_destroy(h: *mut LtDenoiserHandle);

    pub fn lt_tts_create_supertonic(
        duration_predictor: *const c_char,
        text_encoder: *const c_char,
        vector_estimator: *const c_char,
        vocoder: *const c_char,
        tts_json: *const c_char,
        unicode_indexer: *const c_char,
        voice_style: *const c_char,
        num_threads: i32,
        provider: *const c_char,
    ) -> *mut LtTtsHandle;
    pub fn lt_tts_create_vits(
        model: *const c_char,
        lexicon: *const c_char,
        tokens: *const c_char,
        num_threads: i32,
        provider: *const c_char,
    ) -> *mut LtTtsHandle;
    pub fn lt_tts_generate(
        h: *mut LtTtsHandle,
        text: *const c_char,
        sid: i32,
        speed: f32,
        num_steps: i32,
        extra_json: *const c_char,
        out_n: *mut i32,
        out_sr: *mut i32,
    ) -> *mut f32;
    pub fn lt_tts_destroy(h: *mut LtTtsHandle);
    pub fn lt_free_float_buf(buf: *mut f32);
}

pub fn path_to_cstring(p: &Path) -> anyhow::Result<CString> {
    let s = p
        .to_str()
        .ok_or_else(|| anyhow::anyhow!("non-UTF-8 path: {}", p.display()))?;
    Ok(CString::new(s)?)
}

pub fn c_buf_to_string(buf: &[u8]) -> String {
    let nul_pos = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    CStr::from_bytes_until_nul(&buf[..=nul_pos.min(buf.len().saturating_sub(1))])
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|_| String::from_utf8_lossy(&buf[..nul_pos]).into_owned())
}

/// # Safety
/// `ptr` must be null or a buffer allocated by the C bridge (`malloc`) with at least `len` initialized `f32` elements, and must not be freed elsewhere.
pub unsafe fn take_float_buf(ptr: *mut f32, len: i32) -> Vec<f32> {
    if ptr.is_null() || len <= 0 {
        if !ptr.is_null() {
            unsafe { lt_free_float_buf(ptr) };
        }
        return Vec::new();
    }
    let slice = unsafe { std::slice::from_raw_parts(ptr, len as usize) };
    let out = slice.to_vec();
    unsafe { lt_free_float_buf(ptr) };
    out
}

pub fn opt_cstr_ptr(s: &Option<CString>) -> *const c_char {
    s.as_ref().map(|c| c.as_ptr()).unwrap_or(ptr::null())
}
