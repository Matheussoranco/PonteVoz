package com.livetranslator

import android.annotation.SuppressLint
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.AudioTimestamp
import android.media.AudioTrack
import android.media.MediaRecorder
import java.util.concurrent.atomic.AtomicBoolean

class AudioEngine(private val engineHandleProvider: () -> Long) {
    private val capturing = AtomicBoolean(false)
    private val playbackCancelled = AtomicBoolean(false)
    private var recordThread: Thread? = null

    @Volatile
    private var activeTrack: AudioTrack? = null

    private var activeRecorder: AudioRecord? = null

    @SuppressLint("MissingPermission")
    /** [onFrame] receives each 80 ms frame and how long ago its last sample was captured. */
    fun startCapture(onError: (String) -> Unit, onFrame: (FloatArray, Long) -> Unit) {
        if (capturing.get()) return

        val sampleRate = 16_000
        val chunkSamples = 1280
        val encoding = AudioFormat.ENCODING_PCM_16BIT
        val minBytes = AudioRecord.getMinBufferSize(sampleRate, AudioFormat.CHANNEL_IN_MONO, encoding)
        check(minBytes > 0) { "Microphone does not support 16 kHz mono recording ($minBytes)." }

        val recorder = AudioRecord(
            MediaRecorder.AudioSource.VOICE_RECOGNITION,
            sampleRate,
            AudioFormat.CHANNEL_IN_MONO,
            encoding,
            // ~3 s of headroom: ASR runs inline on this thread and decodes in bursts
            // (encoder chunks, pause flushes); a smaller buffer overruns and drops speech.
            minBytes.coerceAtLeast(sampleRate * Short.SIZE_BYTES * 3),
        )
        try {
            check(recorder.state == AudioRecord.STATE_INITIALIZED) { "Could not initialize microphone." }
            recorder.startRecording()
            check(recorder.recordingState == AudioRecord.RECORDSTATE_RECORDING) { "Could not start microphone." }
        } catch (e: Exception) {
            recorder.release()
            throw e
        }

        activeRecorder = recorder
        capturing.set(true)
        recordThread = Thread({
            val pcm = ShortArray(chunkSamples)
            val frame = FloatArray(chunkSamples)
            val ts = AudioTimestamp()
            var filled = 0
            var framesRead = 0L
            try {
                while (capturing.get()) {
                    val read = recorder.read(pcm, filled, pcm.size - filled, AudioRecord.READ_BLOCKING)
                    if (!capturing.get()) break
                    check(read > 0) { "Microphone read failed ($read)." }
                    filled += read
                    framesRead += read
                    if (filled == pcm.size) {
                        for (i in pcm.indices) frame[i] = pcm[i] / 32768f
                        onFrame(frame, captureAgeMs(recorder, ts, framesRead, sampleRate))
                        filled = 0
                    }
                }
            } catch (e: Exception) {
                if (capturing.get()) onError(e.message ?: "Microphone capture failed.")
            }
        }, "lt-android-mic").apply { start() }
    }

    /**
     * How long ago sample [framesRead] was captured. Reads return buffered audio
     * immediately when ASR has fallen behind, so "now" would make that audio look
     * newer than it is. Falls back to 0 (i.e. "now") if the device gives no timestamp.
     */
    private fun captureAgeMs(recorder: AudioRecord, ts: AudioTimestamp, framesRead: Long, sampleRate: Int): Long {
        if (recorder.getTimestamp(ts, AudioTimestamp.TIMEBASE_MONOTONIC) != AudioRecord.SUCCESS) return 0L
        val capturedAtNs = ts.nanoTime + (framesRead - ts.framePosition) * 1_000_000_000L / sampleRate
        return ((System.nanoTime() - capturedAtNs) / 1_000_000L).coerceIn(0L, 10_000L)
    }

    fun stopCapture() {
        if (!capturing.getAndSet(false)) return
        val recorder = activeRecorder
        runCatching { recorder?.stop() }
        recordThread?.join()
        recordThread = null
        recorder?.release()
        activeRecorder = null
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
        val ts = AudioTimestamp()

        // Report onset when the first sample is actually presented to the output
        // (AudioTrack timestamp), not when it was queued: device and Bluetooth
        // latency can add 100–300 ms. [force] falls back to "now" if the device
        // never reports a timestamp.
        fun reportOnset(force: Boolean) {
            if (onsetConsumed) return
            val h = engineHandleProvider()
            val nowMs = if (h != 0L) NativeBridge.nativeNowMs(h) else 0L
            val onsetMs = if (track.getTimestamp(ts) && ts.framePosition > 0) {
                val startedNs = ts.nanoTime - ts.framePosition * 1_000_000_000L / sampleRate
                nowMs - (System.nanoTime() - startedNs) / 1_000_000L
            } else if (force) {
                nowMs
            } else {
                return
            }
            onsetConsumed = true
            NativeBridge.nativeNotifyOnset(onsetPtr, onsetMs)
        }

        try {
            track.play()
            var offset = 0
            val primeChunk = (sampleRate / 25).coerceAtMost(samples.size)

            while (offset < samples.size && !playbackCancelled.get()) {
                val count = (samples.size - offset).coerceAtMost(primeChunk)
                val written = track.write(samples, offset, count, AudioTrack.WRITE_BLOCKING)
                if (written <= 0) break
                offset += written
                reportOnset(force = false)
            }
            if (!playbackCancelled.get() && offset > 0) {
                val played = track.playbackHeadPosition.toLong() and 0xffffffffL
                val remainingMs = (offset.toLong() - played).coerceAtLeast(0) * 1000 / sampleRate
                val deadline = android.os.SystemClock.elapsedRealtime() + remainingMs + 250
                while (!playbackCancelled.get() &&
                    (track.playbackHeadPosition.toLong() and 0xffffffffL) < offset.toLong() &&
                    android.os.SystemClock.elapsedRealtime() < deadline
                ) {
                    reportOnset(force = false)
                    android.os.SystemClock.sleep(10)
                }
                if (!playbackCancelled.get()) reportOnset(force = true)
            }
        } finally {
            if (!onsetConsumed && onsetPtr != 0L) {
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
