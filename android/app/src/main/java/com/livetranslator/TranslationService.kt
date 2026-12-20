package com.livetranslator

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.PowerManager
import androidx.core.app.NotificationCompat
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import java.io.File
import java.util.concurrent.Executors

enum class CaptionItemKind { SPOKEN, STALE_SKIPPED, UNCLEAR_MARKER }

data class CaptionItem(
    val seqId: Long,
    val kind: CaptionItemKind,
    val text: String,
    val timestampMs: Long,
)

data class SessionUiSnapshot(
    val listening: Boolean = false,
    val currentCaption: CaptionItem? = null,
    val unclearBanner: CaptionItem? = null,
    val scrollback: List<CaptionItem> = emptyList(),
    val lastMetricsJson: String? = null,
    val error: String? = null,
)

class TranslationService : Service(), NativeBridge.Callback {
    companion object {
        const val ACTION_START = "com.livetranslator.ACTION_START"
        const val ACTION_STOP = "com.livetranslator.ACTION_STOP"
        const val EXTRA_ENABLE_DENOISER = "enable_denoiser"
        const val EXTRA_STALE_CUTOFF_MS = "stale_cutoff_ms"

        private const val CHANNEL_ID = "live_translator_active"
        private const val NOTIFICATION_ID = 1001

        private val _uiState = MutableStateFlow(SessionUiSnapshot())
        val uiState: StateFlow<SessionUiSnapshot> = _uiState.asStateFlow()

        fun startSession(context: Context, enableDenoiser: Boolean, staleCutoffMs: Long) {
            val intent = Intent(context, TranslationService::class.java).apply {
                action = ACTION_START
                putExtra(EXTRA_ENABLE_DENOISER, enableDenoiser)
                putExtra(EXTRA_STALE_CUTOFF_MS, staleCutoffMs)
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                context.startForegroundService(intent)
            } else {
                context.startService(intent)
            }
        }

        fun stopSession(context: Context) {
            val intent = Intent(context, TranslationService::class.java).apply {
                action = ACTION_STOP
            }
            context.startService(intent)
        }
    }

    @Volatile
    private var engineHandle: Long = 0L

    @Volatile
    private var stopRequested = false
    private lateinit var audioEngine: AudioEngine
    private var wakeLock: PowerManager.WakeLock? = null

    // Every native engine lifecycle step (model discovery, loading ~350 MB of
    // ONNX weights, start, stop, destroy) runs on this single thread, never on
    // the main thread: a synchronous load would ANR the service, and the
    // single-threaded executor serializes start/stop without extra locking.
    private val lifecycleExecutor = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "lt-session-lifecycle")
    }

    override fun onCreate() {
        super.onCreate()
        audioEngine = AudioEngine { engineHandle }
        createNotificationChannel()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_START -> {
                // Promote to foreground immediately (system requirement for
                // startForegroundService); the heavy work follows off-main.
                stopRequested = false
                promoteToForeground()
                val denoiser = intent.getBooleanExtra(EXTRA_ENABLE_DENOISER, false)
                val staleCutoff = intent.getLongExtra(EXTRA_STALE_CUTOFF_MS, 2500L)
                lifecycleExecutor.execute { startSessionInternal(denoiser, staleCutoff) }
            }

            ACTION_STOP -> {
                stopRequested = true
                lifecycleExecutor.execute {
                    stopSessionInternal()
                    Handler(Looper.getMainLooper()).post { stopSelf() }
                }
            }
        }
        return START_NOT_STICKY
    }

    private fun promoteToForeground() {
        val notification = buildNotification()
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            startForeground(
                NOTIFICATION_ID,
                notification,
                ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE,
            )
        } else {
            startForeground(NOTIFICATION_ID, notification)
        }
    }

    /** Runs on [lifecycleExecutor], never on the main thread. */
    private fun startSessionInternal(enableDenoiser: Boolean, staleCutoffMs: Long) {
        if (engineHandle != 0L) return

        val modelsDir = ModelManager.modelsDir(this)
        if (!NativeBridge.nativeCheckOfflineReady(modelsDir.absolutePath, "kroko_64l")) {
            stopSessionInternal("Models are not prepared for offline use.")
            postStopSelf()
            return
        }

        val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
        wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "LiveTranslator::Session").apply {
            acquire(2 * 60 * 60 * 1000L)
        }

        // Loads the full offline model suite (~350 MB): strictly off the main
        // thread, or the service ANRs while the weights are read.
        val handle = NativeBridge.nativeCreate(
            modelsDir = modelsDir.absolutePath,
            asrProfile = "kroko_64l",
            numThreads = 2,
            enableDenoiser = enableDenoiser,
            staleCutoffMs = staleCutoffMs,
            callback = this,
        )
        if (stopRequested) {
            // A stop arrived while the models were loading: tear down at once;
            // the queued stop task finishes the UI/foreground cleanup.
            if (handle != 0L) NativeBridge.nativeDestroy(handle)
            releaseWakeLock()
            return
        }
        if (handle == 0L) {
            stopSessionInternal("Failed to initialize offline translation engine.")
            postStopSelf()
            return
        }

        engineHandle = handle
        NativeBridge.nativeStart(handle)
        try {
            audioEngine.startCapture(onError = { message ->
                // Microphone failure: tear down on the lifecycle thread too.
                runCatching {
                    lifecycleExecutor.execute {
                        stopSessionInternal(message)
                        postStopSelf()
                    }
                }
            }) { frame, frameAgeMs ->
                check(NativeBridge.nativePushAudio(handle, frame, frameAgeMs) == 0) {
                    "Could not process microphone audio."
                }
            }
        } catch (e: Exception) {
            stopSessionInternal(e.message ?: "Could not start microphone.")
            postStopSelf()
        }
    }

    /**
     * Runs on [lifecycleExecutor], never on the main thread: `nativeStop` joins
     * the MT/TTS/playback worker threads and can take seconds.
     */
    private fun stopSessionInternal(error: String? = null) {
        runCatching { audioEngine.stopCapture() }
        runCatching { audioEngine.stopAndFlushPlayback() }
        val h = engineHandle
        engineHandle = 0L
        if (h != 0L) {
            runCatching { NativeBridge.nativeStop(h) }
            runCatching { NativeBridge.nativeDestroy(h) }
        }
        releaseWakeLock()
        _uiState.value = SessionUiSnapshot(error = error)
        // A Service has no runOnUiThread; post to the main looper instead
        // (same pattern as postStopSelf).
        Handler(Looper.getMainLooper()).post { stopForeground(STOP_FOREGROUND_REMOVE) }
    }

    private fun releaseWakeLock() {
        wakeLock?.let { if (it.isHeld) it.release() }
        wakeLock = null
    }

    private fun postStopSelf() {
        Handler(Looper.getMainLooper()).post { stopSelf() }
    }

    override fun onDestroy() {
        // Never tear the engine down synchronously here: onDestroy runs on the
        // main thread and nativeStop can block for seconds.
        stopRequested = true
        runCatching { lifecycleExecutor.execute { stopSessionInternal() } }
        lifecycleExecutor.shutdown()
        super.onDestroy()
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onUiEvent(eventKind: Int, seqId: Long, timestampMs: Long, text: String) {
        when (eventKind) {
            NativeBridge.UI_STATE_IDLE -> _uiState.update { it.copy(listening = false) }
            NativeBridge.UI_STATE_LISTENING -> _uiState.update { it.copy(listening = true, error = null) }
            NativeBridge.UI_ACTIVE_CAPTION -> {
                val item = CaptionItem(seqId, CaptionItemKind.SPOKEN, text, timestampMs)
                _uiState.update { st ->
                    st.copy(
                        currentCaption = item,
                        unclearBanner = null,
                        scrollback = insertOrdered(st.scrollback, item),
                    )
                }
            }

            NativeBridge.UI_STALE_CAPTION -> {
                val item = CaptionItem(seqId, CaptionItemKind.STALE_SKIPPED, text, timestampMs)
                _uiState.update { st ->
                    st.copy(scrollback = insertOrdered(st.scrollback, item))
                }
            }

            NativeBridge.UI_UNCLEAR_MARKER -> {
                val item = CaptionItem(seqId, CaptionItemKind.UNCLEAR_MARKER, text, timestampMs)
                _uiState.update { st ->
                    st.copy(
                        unclearBanner = item,
                        scrollback = insertOrdered(st.scrollback, item),
                    )
                }
            }

            NativeBridge.UI_SESSION_CLEARED -> {
                // Session wiped (Stop & Clear): reset captions and the listening
                // flag. There is no error to carry here — the previous code
                // referenced an `error` that does not exist in this scope, which
                // broke compilation of the whole Android module.
                _uiState.value = SessionUiSnapshot(listening = false)
            }
        }
    }

    override fun onMetricsJson(jsonLine: String) {
        _uiState.update { it.copy(lastMetricsJson = jsonLine) }
    }

    override fun playAudioBlocking(seqId: Long, samples: FloatArray, sampleRate: Int, onsetPtr: Long) {
        audioEngine.playBlocking(samples, sampleRate, onsetPtr)
    }

    override fun stopAudio() {
        audioEngine.stopAndFlushPlayback()
    }

    private fun insertOrdered(list: List<CaptionItem>, item: CaptionItem): List<CaptionItem> {
        val next = list.filterNot { it.seqId == item.seqId }.toMutableList()
        next.add(item)
        next.sortBy { it.seqId }
        return next
    }

    private fun createNotificationChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val ch = NotificationChannel(
                CHANNEL_ID,
                "Live Translation Session",
                NotificationManager.IMPORTANCE_LOW,
            ).apply {
                description = "Active indicator and quick Stop control while translating"
            }
            getSystemService(NotificationManager::class.java).createNotificationChannel(ch)
        }
    }

    private fun buildNotification(): Notification {
        val openIntent = PendingIntent.getActivity(
            this,
            0,
            Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )
        val stopIntent = PendingIntent.getService(
            this,
            1,
            Intent(this, TranslationService::class.java).apply { action = ACTION_STOP },
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )

        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setContentTitle("Live Translator Listening")
            .setContentText("PT-BR -> EN offline headphone translation active")
            .setSmallIcon(android.R.drawable.ic_btn_speak_now)
            .setOngoing(true)
            .setVisibility(NotificationCompat.VISIBILITY_PUBLIC)
            .setForegroundServiceBehavior(NotificationCompat.FOREGROUND_SERVICE_IMMEDIATE)
            .setContentIntent(openIntent)
            .addAction(android.R.drawable.ic_media_pause, "Stop & Clear", stopIntent)
            .build()
    }
}
