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
    private lateinit var audioEngine: AudioEngine
    private var wakeLock: PowerManager.WakeLock? = null

    override fun onCreate() {
        super.onCreate()
        audioEngine = AudioEngine { engineHandle }
        createNotificationChannel()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_START -> {
                val denoiser = intent.getBooleanExtra(EXTRA_ENABLE_DENOISER, false)
                val staleCutoff = intent.getLongExtra(EXTRA_STALE_CUTOFF_MS, 2500L)
                handleStart(denoiser, staleCutoff)
            }

            ACTION_STOP -> {
                handleStop()
                stopSelf()
            }
        }
        return START_NOT_STICKY
    }

    private fun handleStart(enableDenoiser: Boolean, staleCutoffMs: Long) {
        if (engineHandle != 0L) return

        // Started via startForegroundService(): promote before any early exit, or
        // Android kills the app for not calling startForeground() in time.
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

        val modelsDir = ModelManager.modelsDir(this)
        if (!NativeBridge.nativeCheckOfflineReady(modelsDir.absolutePath, "kroko_64l")) {
            handleStop("Models are not prepared for offline use.")
            stopSelf()
            return
        }

        val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
        wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "LiveTranslator::Session").apply {
            acquire(2 * 60 * 60 * 1000L)
        }

        val handle = NativeBridge.nativeCreate(
            modelsDir = modelsDir.absolutePath,
            asrProfile = "kroko_64l",
            numThreads = 2,
            enableDenoiser = enableDenoiser,
            staleCutoffMs = staleCutoffMs,
            callback = this,
        )
        if (handle == 0L) {
            handleStop("Failed to initialize offline translation engine.")
            stopSelf()
            return
        }

        engineHandle = handle
        NativeBridge.nativeStart(handle)
        try {
            audioEngine.startCapture(onError = { message ->
                Handler(Looper.getMainLooper()).post {
                    if (engineHandle == handle) {
                        handleStop(message)
                        stopSelf()
                    }
                }
            }) { frame, frameAgeMs ->
                check(NativeBridge.nativePushAudio(handle, frame, frameAgeMs) == 0) {
                    "Could not process microphone audio."
                }
            }
        } catch (e: Exception) {
            handleStop(e.message ?: "Could not start microphone.")
            stopSelf()
        }
    }

    private fun handleStop(error: String? = null) {
        audioEngine.stopCapture()
        audioEngine.stopAndFlushPlayback()
        val h = engineHandle
        engineHandle = 0L
        if (h != 0L) {
            NativeBridge.nativeStop(h)
            NativeBridge.nativeDestroy(h)
        }
        wakeLock?.let { if (it.isHeld) it.release() }
        wakeLock = null
        _uiState.value = SessionUiSnapshot(error = error)
        stopForeground(STOP_FOREGROUND_REMOVE)
    }

    override fun onDestroy() {
        if (engineHandle != 0L || wakeLock != null) handleStop()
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
                _uiState.value = SessionUiSnapshot(error = error)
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
            // Show the indicator and Stop action on the lock screen too.
            .setVisibility(NotificationCompat.VISIBILITY_PUBLIC)
            .setForegroundServiceBehavior(NotificationCompat.FOREGROUND_SERVICE_IMMEDIATE)
            .setContentIntent(openIntent)
            .addAction(android.R.drawable.ic_media_pause, "Stop & Clear", stopIntent)
            .build()
    }
}
