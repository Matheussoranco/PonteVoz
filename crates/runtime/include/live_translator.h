#ifndef LIVE_TRANSLATOR_C_API_H
#define LIVE_TRANSLATOR_C_API_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct LtEngine LtEngine;

/* UI event kinds matching live_translator_core::UiEvent. */
#define LT_UI_STATE_IDLE        0
#define LT_UI_STATE_LISTENING   1
#define LT_UI_ACTIVE_CAPTION    2
#define LT_UI_STALE_CAPTION     3
#define LT_UI_UNCLEAR_MARKER    4
#define LT_UI_SESSION_CLEARED   5

typedef void (*LtUiCallback)(
    void *user_data,
    int32_t event_kind,
    uint64_t seq_id,
    int64_t timestamp_ms,
    const char *text_utf8);

/* Called by the core playback worker when a fresh English utterance is ready to play.
   The platform audio layer MUST invoke `onset_cb(onset_ctx, actual_onset_ms)` precisely
   when audio starts playing through the headphones, and block until playback finishes
   or is interrupted by `stop_cb`. */
typedef void (*LtOnsetCallback)(void *onset_ctx, int64_t actual_onset_ms);

typedef int32_t (*LtPlayAudioCallback)(
    void *user_data,
    uint64_t seq_id,
    const float *samples,
    int32_t sample_count,
    int32_t sample_rate,
    LtOnsetCallback onset_cb,
    void *onset_ctx);

typedef void (*LtStopAudioCallback)(void *user_data);

/* Numeric-only JSONL telemetry callback (never contains speech or text). */
typedef void (*LtMetricsCallback)(void *user_data, const char *json_line_utf8);

typedef struct LtEngineConfig {
    const char *models_dir;
    const char *asr_profile;        /* NULL for manifest default (e.g. "kroko_64l") */
    int32_t num_threads;            /* e.g. 2 for entry-level Android, 4 for Windows PC */
    int32_t enable_denoiser;        /* 1 to enable GTCRN online denoiser (busy cafe) */
    int64_t stale_cutoff_ms;        /* <= 0 uses default 2500ms */
    int32_t supertonic_steps;       /* <= 0 uses default 3 */
} LtEngineConfig;

/* Checks whether all required offline model files exist in `models_dir`.
   Returns 1 if offline-ready, 0 otherwise. */
int32_t lt_check_offline_ready(const char *models_dir, const char *asr_profile);

LtEngine *lt_engine_create(
    const LtEngineConfig *config,
    LtPlayAudioCallback play_cb,
    LtStopAudioCallback stop_cb,
    LtUiCallback ui_cb,
    LtMetricsCallback metrics_cb,
    void *user_data);

/* Returns monotonic session ID (idempotent if already listening). */
uint64_t lt_engine_start(LtEngine *engine);

/* Feed 16 kHz mono PCM float32 microphone samples in [-1.0, 1.0]. */
int32_t lt_engine_push_audio(
    LtEngine *engine,
    const float *samples_16k,
    int32_t sample_count);

/* Stops capture/playback, discards queued audio, and wipes all in-memory captions. */
void lt_engine_stop(LtEngine *engine);

/* Monotonic clock in ms matching the engine's internal timestamps. */
int64_t lt_engine_now_ms(const LtEngine *engine);

void lt_engine_destroy(LtEngine *engine);

#ifdef __cplusplus
}
#endif

#endif
