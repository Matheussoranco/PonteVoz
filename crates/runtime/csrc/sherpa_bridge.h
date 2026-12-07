#ifndef LIVE_TRANSLATOR_SHERPA_BRIDGE_H
#define LIVE_TRANSLATOR_SHERPA_BRIDGE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct LtAsrHandle LtAsrHandle;
typedef struct LtVadHandle LtVadHandle;
typedef struct LtDenoiserHandle LtDenoiserHandle;
typedef struct LtTtsHandle LtTtsHandle;

/* --- Streaming ASR (Online Transducer: Kroko Zipformer2 or Nemotron 3.5) --- */
LtAsrHandle *lt_asr_create_transducer(
    const char *encoder,
    const char *decoder,
    const char *joiner,
    const char *tokens,
    const char *model_type,
    int32_t num_threads,
    const char *provider,
    int32_t enable_endpoint,
    float rule1_min_trailing_silence,
    float rule2_min_trailing_silence,
    float rule3_min_utterance_length);

void lt_asr_set_stream_option(LtAsrHandle *h, const char *key, const char *value);
void lt_asr_accept_waveform(LtAsrHandle *h, int32_t sample_rate, const float *samples, int32_t n);
void lt_asr_decode_ready(LtAsrHandle *h);

/* Returns length written (excluding NUL), or -1 on error. */
int32_t lt_asr_get_result(
    LtAsrHandle *h,
    char *out_utf8,
    int32_t out_cap,
    int32_t *out_is_endpoint,
    float *out_last_ts_sec,
    int32_t *out_has_ts);

void lt_asr_reset(LtAsrHandle *h);
void lt_asr_destroy(LtAsrHandle *h);

/* --- Silero VAD --- */
LtVadHandle *lt_vad_create(
    const char *model_path,
    float threshold,
    float min_silence_duration,
    float min_speech_duration,
    int32_t window_size,
    int32_t sample_rate,
    int32_t num_threads,
    const char *provider);

int32_t lt_vad_accept_and_detected(LtVadHandle *h, const float *samples, int32_t n);
void lt_vad_reset(LtVadHandle *h);
void lt_vad_destroy(LtVadHandle *h);

/* --- Online Speech Denoiser (GTCRN) --- */
LtDenoiserHandle *lt_denoiser_create(
    const char *gtcrn_model_path,
    int32_t num_threads,
    const char *provider);

float *lt_denoiser_run(
    LtDenoiserHandle *h,
    const float *samples,
    int32_t n,
    int32_t sample_rate,
    int32_t *out_n,
    int32_t *out_sr);

void lt_denoiser_reset(LtDenoiserHandle *h);
void lt_denoiser_destroy(LtDenoiserHandle *h);

/* --- Offline TTS (Supertonic or Lexicon VITS) --- */
LtTtsHandle *lt_tts_create_supertonic(
    const char *duration_predictor,
    const char *text_encoder,
    const char *vector_estimator,
    const char *vocoder,
    const char *tts_json,
    const char *unicode_indexer,
    const char *voice_style,
    int32_t num_threads,
    const char *provider);

LtTtsHandle *lt_tts_create_vits(
    const char *model,
    const char *lexicon,
    const char *tokens,
    int32_t num_threads,
    const char *provider);

/* Returns newly heap-allocated float buffer (free with lt_free_float_buf).
   `extra_json` may be NULL (defaults to "{\"lang\":\"en\"}" for Supertonic). */
float *lt_tts_generate(
    LtTtsHandle *h,
    const char *text,
    int32_t sid,
    float speed,
    int32_t num_steps,
    const char *extra_json,
    int32_t *out_n,
    int32_t *out_sr);

void lt_tts_destroy(LtTtsHandle *h);

void lt_free_float_buf(float *buf);

#ifdef __cplusplus
}
#endif

#endif
