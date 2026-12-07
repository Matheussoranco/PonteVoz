package com.livetranslator

/**
 * JNI bridge to the shared Rust + C++ core (`liblive_translator_runtime.so`).
 * All streaming ASR, mid-turn phrase commitment, staleness skipping, unclear speech gating,
 * PT->EN translation, and EN TTS run inside the shared native library.
 */
object NativeBridge {
    init {
        System.loadLibrary("onnxruntime")
        System.loadLibrary("sherpa-onnx-c-api")
        System.loadLibrary("live_translator_runtime")
    }

    interface Callback {
        fun onUiEvent(eventKind: Int, seqId: Long, timestampMs: Long, text: String)
        fun onMetricsJson(jsonLine: String)
        fun playAudioBlocking(seqId: Long, samples: FloatArray, sampleRate: Int, onsetPtr: Long)
        fun stopAudio()
    }

    const val UI_STATE_IDLE = 0
    const val UI_STATE_LISTENING = 1
    const val UI_ACTIVE_CAPTION = 2
    const val UI_STALE_CAPTION = 3
    const val UI_UNCLEAR_MARKER = 4
    const val UI_SESSION_CLEARED = 5

    external fun nativeCheckOfflineReady(modelsDir: String, asrProfile: String): Boolean

    external fun nativeCreate(
        modelsDir: String,
        asrProfile: String,
        numThreads: Int,
        enableDenoiser: Boolean,
        staleCutoffMs: Long,
        callback: Callback,
    ): Long

    external fun nativeStart(handle: Long): Long
    external fun nativePushAudio(handle: Long, pcm16k: FloatArray): Int
    external fun nativeNowMs(handle: Long): Long
    external fun nativeNotifyOnset(onsetPtr: Long, actualOnsetMs: Long)
    external fun nativeDropOnset(onsetPtr: Long)
    external fun nativeStop(handle: Long)
    external fun nativeDestroy(handle: Long)
}
