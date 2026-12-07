package com.livetranslator

import android.Manifest
import android.os.Build
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.launch

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            MaterialTheme(colorScheme = darkColorScheme()) {
                LiveTranslatorScreen()
            }
        }
    }
}

@Composable
fun LiveTranslatorScreen() {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val ui by TranslationService.uiState.collectAsState()

    var offlineReady by remember { mutableStateOf(ModelManager.isOfflineReady(context)) }
    var setupStatus by remember { mutableStateOf<String?>(null) }
    var downloading by remember { mutableStateOf(false) }
    var cafeDenoiser by remember { mutableStateOf(false) }

    val permissions = buildList {
        add(Manifest.permission.RECORD_AUDIO)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            add(Manifest.permission.POST_NOTIFICATIONS)
        }
    }.toTypedArray()

    val permLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) { granted ->
        if (granted[Manifest.permission.RECORD_AUDIO] == true) {
            TranslationService.startSession(context, cafeDenoiser, 2500L)
        }
    }

    val listState = rememberLazyListState()
    LaunchedEffect(ui.scrollback.size) {
        if (ui.scrollback.isNotEmpty()) {
            listState.animateScrollToItem(ui.scrollback.size - 1)
        }
    }

    Surface(modifier = Modifier.fillMaxSize()) {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Column {
                    Text("Live Translator", fontSize = 22.sp, fontWeight = FontWeight.Bold)
                    Text(
                        text = if (offlineReady) "Offline Ready (PT-BR -> EN)" else "Model Setup Needed",
                        color = if (offlineReady) Color(0xFF38B86A) else Color(0xFFE09F3E),
                        fontSize = 13.sp,
                    )
                }

                if (ui.listening) {
                    Button(
                        onClick = { TranslationService.stopSession(context) },
                        colors = ButtonDefaults.buttonColors(containerColor = Color(0xFFC62828)),
                    ) {
                        Text("STOP & CLEAR", fontWeight = FontWeight.Bold)
                    }
                } else {
                    Button(
                        enabled = offlineReady,
                        onClick = { permLauncher.launch(permissions) },
                        colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF2E7D32)),
                    ) {
                        Text("START", fontWeight = FontWeight.Bold)
                    }
                }
            }

            if (ui.listening) {
                Text(
                    text = "● LISTENING — safe to lock screen with headphones connected",
                    color = Color(0xFFEF5350),
                    fontWeight = FontWeight.SemiBold,
                    fontSize = 13.sp,
                )
            }

            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Switch(
                    checked = cafeDenoiser,
                    enabled = !ui.listening,
                    onCheckedChange = { cafeDenoiser = it },
                )
                Text("Busy Café Denoiser (GTCRN)", fontSize = 14.sp)
            }

            if (!offlineReady) {
                Card(modifier = Modifier.fillMaxWidth()) {
                    Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        Text("One-time Offline Setup", fontWeight = FontWeight.Bold)
                        Text(
                            "Prepare the local PT-BR -> EN models (~350 MB) once while online. After setup, turn on Airplane Mode and use fully offline.",
                            fontSize = 13.sp,
                        )
                        setupStatus?.let { Text(it, fontSize = 12.sp, color = Color(0xFFFFCA28)) }
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            Button(
                                enabled = !downloading,
                                onClick = {
                                    downloading = true
                                    scope.launch {
                                        try {
                                            ModelManager.downloadAllModels(context) { setupStatus = it }
                                        } catch (e: Exception) {
                                            setupStatus = "Download failed (check internet): ${e.message}"
                                        } finally {
                                            offlineReady = ModelManager.isOfflineReady(context)
                                            downloading = false
                                        }
                                    }
                                },
                            ) {
                                Text(if (downloading) "Downloading..." else "Download Offline Models")
                            }
                            OutlinedButton(
                                enabled = !downloading,
                                onClick = { offlineReady = ModelManager.isOfflineReady(context) },
                            ) {
                                Text("Recheck")
                            }
                        }
                    }
                }
            }

            ui.error?.let {
                Text(it, color = Color(0xFFEF5350), fontSize = 13.sp)
            }

            // Current aligned caption box (updated strictly when English headphone audio starts).
            Card(modifier = Modifier.fillMaxWidth()) {
                Column(modifier = Modifier.padding(16.dp)) {
                    Text("NOW SPEAKING", fontSize = 11.sp, color = Color.Gray)
                    Spacer(Modifier.height(6.dp))
                    val cap = ui.currentCaption
                    if (cap != null) {
                        Text(cap.text, fontSize = 24.sp, fontWeight = FontWeight.SemiBold)
                    } else {
                        Text(
                            if (ui.listening) "Listening for Portuguese..." else "Put on earbuds and tap START.",
                            fontSize = 17.sp,
                            fontStyle = FontStyle.Italic,
                            color = Color.Gray,
                        )
                    }
                    ui.unclearBanner?.let { banner ->
                        Spacer(Modifier.height(8.dp))
                        Text(
                            "⚠ ${banner.text}",
                            color = Color(0xFFFFB74D),
                            fontSize = 14.sp,
                            fontWeight = FontWeight.Medium,
                        )
                    }
                }
            }

            Text(
                "SESSION SCROLLBACK (in-memory only — cleared on Stop)",
                fontSize = 11.sp,
                color = Color.Gray,
            )

            LazyColumn(
                state = listState,
                modifier = Modifier
                    .weight(1f)
                    .fillMaxWidth()
                    .background(Color(0x11FFFFFF))
                    .padding(10.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                items(ui.scrollback, key = { it.seqId }) { entry ->
                    when (entry.kind) {
                        CaptionItemKind.SPOKEN -> Text(entry.text, fontSize = 16.sp)
                        CaptionItemKind.STALE_SKIPPED -> Text(
                            "${entry.text}  [audio skipped]",
                            fontSize = 15.sp,
                            color = Color(0xFF90A4AE),
                        )

                        CaptionItemKind.UNCLEAR_MARKER -> Text(
                            "— ${entry.text} —",
                            fontSize = 14.sp,
                            color = Color(0xFFFFB74D),
                        )
                    }
                }
            }
        }
    }
}
