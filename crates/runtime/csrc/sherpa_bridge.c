#include "sherpa_bridge.h"

#include <stdlib.h>
#include <string.h>

#include "sherpa-onnx/c-api/c-api.h"

struct LtAsrHandle {
    const SherpaOnnxOnlineRecognizer *recognizer;
    const SherpaOnnxOnlineStream *stream;
};

LtAsrHandle *lt_asr_create_transducer(
    const char *encoder,
    const char *decoder,
    const char *joiner,
    const char *tokens,
    const char *model_type,
    int32_t num_threads,
    const char *provider,
    const char *decoding_method,
    int32_t enable_endpoint,
    float rule1_min_trailing_silence,
    float rule2_min_trailing_silence,
    float rule3_min_utterance_length) {
    SherpaOnnxOnlineRecognizerConfig cfg;
    memset(&cfg, 0, sizeof(cfg));

    cfg.feat_config.sample_rate = 16000;
    cfg.feat_config.feature_dim = 80;

    cfg.model_config.transducer.encoder = encoder;
    cfg.model_config.transducer.decoder = decoder;
    cfg.model_config.transducer.joiner = joiner;
    cfg.model_config.tokens = tokens;
    cfg.model_config.num_threads = num_threads > 0 ? num_threads : 2;
    cfg.model_config.provider = (provider && provider[0]) ? provider : "cpu";
    cfg.model_config.debug = 0;
    if (model_type && model_type[0]) {
        cfg.model_config.model_type = model_type;
    }

    cfg.decoding_method =
        (decoding_method && decoding_method[0]) ? decoding_method : "greedy_search";
    cfg.max_active_paths = 4;
    cfg.enable_endpoint = enable_endpoint;
    cfg.rule1_min_trailing_silence = rule1_min_trailing_silence;
    cfg.rule2_min_trailing_silence = rule2_min_trailing_silence;
    cfg.rule3_min_utterance_length = rule3_min_utterance_length;

    const SherpaOnnxOnlineRecognizer *rec = SherpaOnnxCreateOnlineRecognizer(&cfg);
    if (!rec) {
        return NULL;
    }
    const SherpaOnnxOnlineStream *stream = SherpaOnnxCreateOnlineStream(rec);
    if (!stream) {
        SherpaOnnxDestroyOnlineRecognizer(rec);
        return NULL;
    }

    LtAsrHandle *h = (LtAsrHandle *)calloc(1, sizeof(LtAsrHandle));
    if (!h) {
        SherpaOnnxDestroyOnlineStream(stream);
        SherpaOnnxDestroyOnlineRecognizer(rec);
        return NULL;
    }
    h->recognizer = rec;
    h->stream = stream;
    return h;
}

void lt_asr_set_stream_option(LtAsrHandle *h, const char *key, const char *value) {
    if (!h || !h->stream || !key || !value) {
        return;
    }
    SherpaOnnxOnlineStreamSetOption(h->stream, key, value);
}

void lt_asr_accept_waveform(LtAsrHandle *h, int32_t sample_rate, const float *samples, int32_t n) {
    if (!h || !h->stream || !samples || n <= 0) {
        return;
    }
    SherpaOnnxOnlineStreamAcceptWaveform(h->stream, sample_rate, samples, n);
}

void lt_asr_decode_ready(LtAsrHandle *h) {
    if (!h || !h->recognizer || !h->stream) {
        return;
    }
    while (SherpaOnnxIsOnlineStreamReady(h->recognizer, h->stream)) {
        SherpaOnnxDecodeOnlineStream(h->recognizer, h->stream);
    }
}

int32_t lt_asr_get_result(
    LtAsrHandle *h,
    char *out_utf8,
    int32_t out_cap,
    int32_t *out_is_endpoint,
    float *out_last_ts_sec,
    int32_t *out_has_ts) {
    if (!h || !h->recognizer || !h->stream || !out_utf8 || out_cap <= 0) {
        return -1;
    }

    const SherpaOnnxOnlineRecognizerResult *res =
        SherpaOnnxGetOnlineStreamResult(h->recognizer, h->stream);
    if (!res) {
        out_utf8[0] = '\0';
        if (out_is_endpoint) *out_is_endpoint = 0;
        if (out_has_ts) *out_has_ts = 0;
        return 0;
    }

    const char *text = res->text ? res->text : "";
    size_t len = strlen(text);
    if ((int32_t)len >= out_cap) {
        len = (size_t)(out_cap - 1);
    }
    memcpy(out_utf8, text, len);
    out_utf8[len] = '\0';

    if (out_has_ts && out_last_ts_sec) {
        if (res->timestamps && res->count > 0) {
            *out_has_ts = 1;
            *out_last_ts_sec = res->timestamps[res->count - 1];
        } else {
            *out_has_ts = 0;
            *out_last_ts_sec = 0.0f;
        }
    }

    SherpaOnnxDestroyOnlineRecognizerResult(res);

    int32_t is_ep = SherpaOnnxOnlineStreamIsEndpoint(h->recognizer, h->stream);
    if (out_is_endpoint) {
        *out_is_endpoint = is_ep;
    }
    if (is_ep) {
        SherpaOnnxOnlineStreamReset(h->recognizer, h->stream);
    }

    return (int32_t)len;
}

/* Streaming transducers only emit text once a full encoder chunk (≈1.3 s for Kroko)
 * is buffered, so at a pause the last words are still undecoded. Pad with silence,
 * mark input finished, decode everything, then replace the stream (an online stream
 * cannot accept audio after InputFinished). */
int32_t lt_asr_finish_utterance(
    LtAsrHandle *h,
    int32_t tail_padding_samples,
    char *out_utf8,
    int32_t out_cap) {
    if (!h || !h->recognizer || !h->stream || !out_utf8 || out_cap <= 0) {
        return -1;
    }
    out_utf8[0] = '\0';

    if (tail_padding_samples > 0) {
        float *zeros = (float *)calloc((size_t)tail_padding_samples, sizeof(float));
        if (zeros) {
            SherpaOnnxOnlineStreamAcceptWaveform(h->stream, 16000, zeros, tail_padding_samples);
            free(zeros);
        }
    }
    SherpaOnnxOnlineStreamInputFinished(h->stream);
    while (SherpaOnnxIsOnlineStreamReady(h->recognizer, h->stream)) {
        SherpaOnnxDecodeOnlineStream(h->recognizer, h->stream);
    }

    int32_t len = 0;
    const SherpaOnnxOnlineRecognizerResult *res =
        SherpaOnnxGetOnlineStreamResult(h->recognizer, h->stream);
    if (res) {
        const char *text = res->text ? res->text : "";
        size_t n = strlen(text);
        if ((int32_t)n >= out_cap) {
            n = (size_t)(out_cap - 1);
        }
        memcpy(out_utf8, text, n);
        out_utf8[n] = '\0';
        len = (int32_t)n;
        SherpaOnnxDestroyOnlineRecognizerResult(res);
    }

    const SherpaOnnxOnlineStream *fresh = SherpaOnnxCreateOnlineStream(h->recognizer);
    if (fresh) {
        SherpaOnnxDestroyOnlineStream(h->stream);
        h->stream = fresh;
    } else {
        SherpaOnnxOnlineStreamReset(h->recognizer, h->stream);
    }
    return len;
}

/* Start time (s, relative to the stream) of each whitespace-separated word in the
 * current result. A token starting with U+2581 ("▁") begins a new word. Returns the
 * word count, or 0 when the model gives no timestamps. */
int32_t lt_asr_get_word_starts(LtAsrHandle *h, float *out_secs, int32_t cap) {
    if (!h || !h->recognizer || !h->stream || !out_secs || cap <= 0) {
        return 0;
    }
    const SherpaOnnxOnlineRecognizerResult *res =
        SherpaOnnxGetOnlineStreamResult(h->recognizer, h->stream);
    if (!res) {
        return 0;
    }
    int32_t words = 0;
    if (res->timestamps && res->tokens_arr) {
        for (int32_t i = 0; i < res->count && words < cap; ++i) {
            const char *tok = res->tokens_arr[i];
            if (!tok || !tok[0]) {
                continue;
            }
            int bpe_mark = (unsigned char)tok[0] == 0xE2 && (unsigned char)tok[1] == 0x96 &&
                           (unsigned char)tok[2] == 0x81;
            int starts_word = bpe_mark || tok[0] == ' ';
            if (starts_word || words == 0) {
                /* A bare word marker at the very end is not a word yet. */
                const char *rest = tok + (bpe_mark ? 3 : 1);
                if (starts_word && rest[0] == '\0' && i + 1 >= res->count) {
                    continue;
                }
                out_secs[words++] = res->timestamps[i];
            }
        }
    }
    SherpaOnnxDestroyOnlineRecognizerResult(res);
    return words;
}

void lt_asr_reset(LtAsrHandle *h) {
    if (!h || !h->recognizer || !h->stream) {
        return;
    }
    SherpaOnnxOnlineStreamReset(h->recognizer, h->stream);
}

void lt_asr_destroy(LtAsrHandle *h) {
    if (!h) {
        return;
    }
    if (h->stream) {
        SherpaOnnxDestroyOnlineStream(h->stream);
    }
    if (h->recognizer) {
        SherpaOnnxDestroyOnlineRecognizer(h->recognizer);
    }
    free(h);
}

struct LtVadHandle {
    const SherpaOnnxVoiceActivityDetector *vad;
    int32_t window_size;
    float *pending;
    int32_t pending_len;
    int64_t fed_total;     /* samples handed to the detector since create/reset */
    int64_t last_seg_end;  /* end sample of the most recently finished segment, or -1 */
};

LtVadHandle *lt_vad_create(
    const char *model_path,
    float threshold,
    float min_silence_duration,
    float min_speech_duration,
    int32_t window_size,
    int32_t sample_rate,
    int32_t num_threads,
    const char *provider) {
    SherpaOnnxVadModelConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.silero_vad.model = model_path;
    cfg.silero_vad.threshold = threshold > 0.0f ? threshold : 0.45f;
    cfg.silero_vad.min_silence_duration = min_silence_duration > 0.0f ? min_silence_duration : 0.35f;
    cfg.silero_vad.min_speech_duration = min_speech_duration > 0.0f ? min_speech_duration : 0.20f;
    cfg.silero_vad.window_size = window_size > 0 ? window_size : 512;
    cfg.silero_vad.max_speech_duration = 15.0f;
    cfg.sample_rate = sample_rate > 0 ? sample_rate : 16000;
    cfg.num_threads = num_threads > 0 ? num_threads : 1;
    cfg.provider = (provider && provider[0]) ? provider : "cpu";
    cfg.debug = 0;

    const SherpaOnnxVoiceActivityDetector *vad = SherpaOnnxCreateVoiceActivityDetector(&cfg, 10.0f);
    if (!vad) {
        return NULL;
    }

    LtVadHandle *h = (LtVadHandle *)calloc(1, sizeof(LtVadHandle));
    if (!h) {
        SherpaOnnxDestroyVoiceActivityDetector(vad);
        return NULL;
    }
    h->vad = vad;
    h->window_size = cfg.silero_vad.window_size;
    h->pending = (float *)calloc((size_t)h->window_size, sizeof(float));
    h->pending_len = 0;
    h->fed_total = 0;
    h->last_seg_end = -1;
    return h;
}

int32_t lt_vad_accept_and_detected(LtVadHandle *h, const float *samples, int32_t n) {
    if (!h || !h->vad || !samples || n <= 0) {
        return 0;
    }
    int32_t offset = 0;
    int32_t ws = h->window_size;

    while (offset < n) {
        int32_t need = ws - h->pending_len;
        int32_t avail = n - offset;
        int32_t take = avail < need ? avail : need;
        memcpy(h->pending + h->pending_len, samples + offset, (size_t)take * sizeof(float));
        h->pending_len += take;
        offset += take;

        if (h->pending_len == ws) {
            SherpaOnnxVoiceActivityDetectorAcceptWaveform(h->vad, h->pending, ws);
            h->pending_len = 0;
            h->fed_total += ws;
            while (!SherpaOnnxVoiceActivityDetectorEmpty(h->vad)) {
                const SherpaOnnxSpeechSegment *seg = SherpaOnnxVoiceActivityDetectorFront(h->vad);
                if (seg) {
                    if (seg->start >= 0) {
                        h->last_seg_end = seg->start + seg->n;
                    }
                    SherpaOnnxDestroySpeechSegment(seg);
                }
                SherpaOnnxVoiceActivityDetectorPop(h->vad);
            }
        }
    }

    return SherpaOnnxVoiceActivityDetectorDetected(h->vad);
}

void lt_vad_reset(LtVadHandle *h) {
    if (!h || !h->vad) {
        return;
    }
    SherpaOnnxVoiceActivityDetectorReset(h->vad);
    h->pending_len = 0;
    h->fed_total = 0;
    h->last_seg_end = -1;
}

/* Samples of audio received after the end of the speech segment that most recently
 * finished, or -1 if none finished since the last call. The detector only reports a
 * segment once min_silence_duration has elapsed, so this recovers the true speech end. */
int64_t lt_vad_take_trailing_samples(LtVadHandle *h) {
    if (!h || h->last_seg_end < 0) {
        return -1;
    }
    int64_t trailing = h->fed_total + h->pending_len - h->last_seg_end;
    h->last_seg_end = -1;
    return trailing;
}

void lt_vad_destroy(LtVadHandle *h) {
    if (!h) {
        return;
    }
    if (h->vad) {
        SherpaOnnxDestroyVoiceActivityDetector(h->vad);
    }
    free(h->pending);
    free(h);
}

struct LtDenoiserHandle {
    const SherpaOnnxOnlineSpeechDenoiser *sd;
};

LtDenoiserHandle *lt_denoiser_create(
    const char *gtcrn_model_path,
    int32_t num_threads,
    const char *provider) {
    SherpaOnnxOnlineSpeechDenoiserConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.model.gtcrn.model = gtcrn_model_path;
    cfg.model.num_threads = num_threads > 0 ? num_threads : 1;
    cfg.model.provider = (provider && provider[0]) ? provider : "cpu";
    cfg.model.debug = 0;

    const SherpaOnnxOnlineSpeechDenoiser *sd = SherpaOnnxCreateOnlineSpeechDenoiser(&cfg);
    if (!sd) {
        return NULL;
    }
    LtDenoiserHandle *h = (LtDenoiserHandle *)calloc(1, sizeof(LtDenoiserHandle));
    if (!h) {
        SherpaOnnxDestroyOnlineSpeechDenoiser(sd);
        return NULL;
    }
    h->sd = sd;
    return h;
}

float *lt_denoiser_run(
    LtDenoiserHandle *h,
    const float *samples,
    int32_t n,
    int32_t sample_rate,
    int32_t *out_n,
    int32_t *out_sr) {
    if (!h || !h->sd || !samples || n <= 0) {
        if (out_n) *out_n = 0;
        if (out_sr) *out_sr = sample_rate;
        return NULL;
    }
    const SherpaOnnxDenoisedAudio *res =
        SherpaOnnxOnlineSpeechDenoiserRun(h->sd, samples, n, sample_rate);
    if (!res || !res->samples || res->n <= 0) {
        if (res) SherpaOnnxDestroyDenoisedAudio(res);
        if (out_n) *out_n = 0;
        if (out_sr) *out_sr = sample_rate;
        return NULL;
    }
    float *copy = (float *)malloc((size_t)res->n * sizeof(float));
    if (copy) {
        memcpy(copy, res->samples, (size_t)res->n * sizeof(float));
        if (out_n) *out_n = res->n;
        if (out_sr) *out_sr = res->sample_rate;
    } else {
        if (out_n) *out_n = 0;
        if (out_sr) *out_sr = sample_rate;
    }
    SherpaOnnxDestroyDenoisedAudio(res);
    return copy;
}

void lt_denoiser_reset(LtDenoiserHandle *h) {
    if (!h || !h->sd) {
        return;
    }
    SherpaOnnxOnlineSpeechDenoiserReset(h->sd);
}

void lt_denoiser_destroy(LtDenoiserHandle *h) {
    if (!h) {
        return;
    }
    if (h->sd) {
        SherpaOnnxDestroyOnlineSpeechDenoiser(h->sd);
    }
    free(h);
}

struct LtTtsHandle {
    const SherpaOnnxOfflineTts *tts;
    int32_t is_supertonic;
};

LtTtsHandle *lt_tts_create_supertonic(
    const char *duration_predictor,
    const char *text_encoder,
    const char *vector_estimator,
    const char *vocoder,
    const char *tts_json,
    const char *unicode_indexer,
    const char *voice_style,
    int32_t num_threads,
    const char *provider) {
    SherpaOnnxOfflineTtsConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.model.supertonic.duration_predictor = duration_predictor;
    cfg.model.supertonic.text_encoder = text_encoder;
    cfg.model.supertonic.vector_estimator = vector_estimator;
    cfg.model.supertonic.vocoder = vocoder;
    cfg.model.supertonic.tts_json = tts_json;
    cfg.model.supertonic.unicode_indexer = unicode_indexer;
    cfg.model.supertonic.voice_style = voice_style;
    cfg.model.num_threads = num_threads > 0 ? num_threads : 2;
    cfg.model.provider = (provider && provider[0]) ? provider : "cpu";
    cfg.model.debug = 0;
    cfg.max_num_sentences = 1;
    cfg.silence_scale = 0.2f;

    const SherpaOnnxOfflineTts *tts = SherpaOnnxCreateOfflineTts(&cfg);
    if (!tts) {
        return NULL;
    }
    LtTtsHandle *h = (LtTtsHandle *)calloc(1, sizeof(LtTtsHandle));
    if (!h) {
        SherpaOnnxDestroyOfflineTts(tts);
        return NULL;
    }
    h->tts = tts;
    h->is_supertonic = 1;
    return h;
}

LtTtsHandle *lt_tts_create_vits(
    const char *model,
    const char *lexicon,
    const char *tokens,
    int32_t num_threads,
    const char *provider) {
    SherpaOnnxOfflineTtsConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.model.vits.model = model;
    cfg.model.vits.lexicon = lexicon;
    cfg.model.vits.tokens = tokens;
    cfg.model.vits.noise_scale = 0.667f;
    cfg.model.vits.noise_scale_w = 0.8f;
    cfg.model.vits.length_scale = 1.0f;
    cfg.model.num_threads = num_threads > 0 ? num_threads : 2;
    cfg.model.provider = (provider && provider[0]) ? provider : "cpu";
    cfg.model.debug = 0;
    cfg.max_num_sentences = 1;
    cfg.silence_scale = 0.2f;

    const SherpaOnnxOfflineTts *tts = SherpaOnnxCreateOfflineTts(&cfg);
    if (!tts) {
        return NULL;
    }
    LtTtsHandle *h = (LtTtsHandle *)calloc(1, sizeof(LtTtsHandle));
    if (!h) {
        SherpaOnnxDestroyOfflineTts(tts);
        return NULL;
    }
    h->tts = tts;
    h->is_supertonic = 0;
    return h;
}

float *lt_tts_generate(
    LtTtsHandle *h,
    const char *text,
    int32_t sid,
    float speed,
    int32_t num_steps,
    const char *extra_json,
    int32_t *out_n,
    int32_t *out_sr) {
    if (!h || !h->tts || !text || !text[0]) {
        if (out_n) *out_n = 0;
        if (out_sr) *out_sr = 0;
        return NULL;
    }
    SherpaOnnxGenerationConfig gcfg;
    memset(&gcfg, 0, sizeof(gcfg));
    gcfg.sid = sid;
    gcfg.speed = speed > 0.0f ? speed : 1.05f;
    gcfg.silence_scale = 0.15f;
    if (h->is_supertonic) {
        gcfg.num_steps = num_steps > 0 ? num_steps : 3;
        gcfg.extra = (extra_json && extra_json[0]) ? extra_json : "{\"lang\":\"en\"}";
    }

    const SherpaOnnxGeneratedAudio *audio =
        SherpaOnnxOfflineTtsGenerateWithConfig(h->tts, text, &gcfg, NULL, NULL);
    if (!audio || !audio->samples || audio->n <= 0) {
        if (audio) SherpaOnnxDestroyOfflineTtsGeneratedAudio(audio);
        if (out_n) *out_n = 0;
        if (out_sr) *out_sr = 0;
        return NULL;
    }

    float *copy = (float *)malloc((size_t)audio->n * sizeof(float));
    if (copy) {
        memcpy(copy, audio->samples, (size_t)audio->n * sizeof(float));
        if (out_n) *out_n = audio->n;
        if (out_sr) *out_sr = audio->sample_rate;
    } else {
        if (out_n) *out_n = 0;
        if (out_sr) *out_sr = audio->sample_rate;
    }
    SherpaOnnxDestroyOfflineTtsGeneratedAudio(audio);
    return copy;
}

void lt_tts_destroy(LtTtsHandle *h) {
    if (!h) {
        return;
    }
    if (h->tts) {
        SherpaOnnxDestroyOfflineTts(h->tts);
    }
    free(h);
}

void lt_free_float_buf(float *buf) {
    free(buf);
}
