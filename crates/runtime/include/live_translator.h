#ifndef LIVE_TRANSLATOR_C_API_H
#define LIVE_TRANSLATOR_C_API_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct LtEngine LtEngine;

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

typedef void (*LtMetricsCallback)(void *user_data, const char *json_line_utf8);

typedef struct LtEngineConfig {
    const char *models_dir;
    const char *asr_profile;
    int32_t num_threads;
    int32_t enable_denoiser;
    int64_t stale_cutoff_ms;
    int32_t supertonic_steps;
} LtEngineConfig;

int32_t lt_check_offline_ready(const char *models_dir, const char *asr_profile);

LtEngine *lt_engine_create(
    const LtEngineConfig *config,
    LtPlayAudioCallback play_cb,
    LtStopAudioCallback stop_cb,
    LtUiCallback ui_cb,
    LtMetricsCallback metrics_cb,
    void *user_data);

uint64_t lt_engine_start(LtEngine *engine);

int32_t lt_engine_push_audio(
    LtEngine *engine,
    const float *samples_16k,
    int32_t sample_count);

void lt_engine_stop(LtEngine *engine);

int64_t lt_engine_now_ms(const LtEngine *engine);

void lt_engine_destroy(LtEngine *engine);

#ifdef __cplusplus
}
#endif

#endif
