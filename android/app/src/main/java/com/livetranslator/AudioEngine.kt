package com.livetranslator

import android.annotation.SuppressLint
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.AudioTrack
import android.media.MediaRecorder
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Low-latency Android audio I/O:
 * - Captures 16 kHz mono float PCM in 80 ms chunks (1280 samples) from the device microphone.
 * - Plays synthesized English speech to connected headphones/earbuds via AudioTrack, notifying
 *   the native core at actual playback onset so the caption appears when audio starts.
 * - Immediate stop + flush discards queued samples cleanly on Stop.
 */
class AudioEngine(private val engineHandleProvider: () -> Long) {
    private val capturing = AtomicBoolean(false)
    private val playbackCancelled = AtomicBoolean(false)
    private var recordThread: Thread? = null

    @Volatile
    private var activeTrack: AudioTrack? = null

    @SuppressLint("MissingPermission")
    fun startCapture(onFrame: (FloatArray) -> Unit) {
        if (!capturing.compareAndSet(false, true)) return

        val sampleRate = 16_000
        val chunkSamples = 1280 // 80 ms
        val minBuf = AudioRecord.getMinBufferSize(
            sampleRate,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_FLOAT,
        ).coerceAtLeast(chunkSamples * 4 * 4)

        val recorder = AudioRecord(
            MediaRecorder.AudioSource.VOICE_RECOGNITION,
            sampleRate,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_FLOAT,
            minBuf,
        )

        recordThread = Thread({
            val buf = FloatArray(chunkSamples)
            try {
                recorder.startRecording()
                while (capturing.get()) {
                    val read = recorder.read(buf, 0, buf.size, AudioRecord.READ_BLOCKING)
                    if (read > 0 && capturing.get()) {
                        val slice = if (read == buf.size) buf.copyOf() else buf.copyOf(read)
                        onFrame(slice)
                    }
                }
            } finally {
                runCatching { recorder.stop() }
                runCatching { recorder.release() }
            }
        }, "lt-android-mic").apply {
            priority = Thread.MAX_PRIORITY
            start()
        }
    }

    fun stopCapture() {
        if (!capturing.compareAndSet(true, false)) return
        recordThread?.join(500)
        recordThread = null
    }

    fun playBlocking(samples: FloatArray, sampleRate: Int, onsetPtr: Long) {
        if (samples.isEmpty()) {
            if (onsetPtr != 0L) NativeBridge.nativeDropOnset(onsetPtr)
            return
        }
        playbackCancelled.set(false)

        val minBytes = AudioTrack.getMinBufferSize(
            sampleRate,
            AudioFormat.CHANNEL_OUT_MONO,
            AudioFormat.ENCODING_PCM_FLOAT,
        ).coerceAtLeast(4096)

        val track = AudioTrack.Builder()
            .setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_MEDIA)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                    .build()
            )
            .setAudioFormat(
                AudioFormat.Builder()
                    .setSampleRate(sampleRate)
                    .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                    .setEncoding(AudioFormat.ENCODING_PCM_FLOAT)
                    .build()
            )
            .setTransferMode(AudioTrack.MODE_STREAM)
            .setBufferSizeInBytes(minBytes)
            .build()

        activeTrack = track
        var onsetConsumed = false
        try {
            track.play()
            var offset = 0
            val primeChunk = (sampleRate / 25).coerceAtMost(samples.size) // ~40 ms

            while (offset < samples.size && !playbackCancelled.get()) {
                val count = (samples.size - offset).coerceAtMost(primeChunk)
                val written = track.write(samples, offset, count, AudioTrack.WRITE_BLOCKING)
                if (written <= 0) break

                if (!onsetConsumed) {
                    onsetConsumed = true
                    val h = engineHandleProvider()
                    val onsetMs = if (h != 0L) NativeBridge.nativeNowMs(h) else 0L
                    NativeBridge.nativeNotifyOnset(onsetPtr, onsetMs)
                }
                offset += written
            }
        } finally {
            if (!onsetConsumed && onsetPtr != 0L) {
                // Interrupted before first frame reached AudioTrack: free closure without firing onset.
                NativeBridge.nativeDropOnset(onsetPtr)
            }
            activeTrack = null
            runCatching {
                track.pause()
                track.flush()
                track.release()
            }
        }
    }

    fun stopAndFlushPlayback() {
        playbackCancelled.set(true)
        activeTrack?.let { t ->
            runCatching {
                t.pause()
                t.flush()
            }
        }
    }
}
