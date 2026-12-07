package com.livetranslator

import android.content.Context
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.apache.commons.compress.archivers.tar.TarArchiveInputStream
import org.apache.commons.compress.compressors.bzip2.BZip2CompressorInputStream
import java.io.BufferedInputStream
import java.io.File
import java.net.HttpURLConnection
import java.net.URL

/**
 * Manages one-time offline model setup in app-private storage (`filesDir/models`).
 * Model artifacts are clearly separated from session data (which is never persisted).
 */
object ModelManager {
    private const val SUPERTONIC_STEM = "sherpa-onnx-supertonic-tts-int8-2026-03-06"
    private const val SUPERTONIC_TAR_URL =
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/sherpa-onnx-supertonic-tts-int8-2026-03-06.tar.bz2"

    fun modelsDir(context: Context): File = File(context.filesDir, "models")

    fun isOfflineReady(context: Context, asrProfile: String = "kroko_64l"): Boolean {
        val dir = modelsDir(context)
        return dir.exists() && NativeBridge.nativeCheckOfflineReady(dir.absolutePath, asrProfile)
    }

    private data class RemoteArtifact(val url: String, val relPath: String)

    private const val SUPERTONIC_TAR_URL =
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/sherpa-onnx-supertonic-tts-int8-2026-03-06.tar.bz2"

    private val requiredDirectFiles = listOf(
        RemoteArtifact(
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.int8.onnx",
            "vad/silero_vad.int8.onnx",
        ),
        RemoteArtifact(
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/gtcrn_simple.onnx",
            "enhance/gtcrn_simple.onnx",
        ),
        RemoteArtifact(
            "https://huggingface.co/hudaiapa88/sherpa-stt-onnx/resolve/main/pt/kroko_64l/encoder.int8.onnx",
            "asr/kroko_64l/encoder.int8.onnx",
        ),
        RemoteArtifact(
            "https://huggingface.co/hudaiapa88/sherpa-stt-onnx/resolve/main/pt/kroko_64l/decoder.int8.onnx",
            "asr/kroko_64l/decoder.int8.onnx",
        ),
        RemoteArtifact(
            "https://huggingface.co/hudaiapa88/sherpa-stt-onnx/resolve/main/pt/kroko_64l/joiner.int8.onnx",
            "asr/kroko_64l/joiner.int8.onnx",
        ),
        RemoteArtifact(
            "https://huggingface.co/hudaiapa88/sherpa-stt-onnx/resolve/main/pt/kroko_64l/tokens.txt",
            "asr/kroko_64l/tokens.txt",
        ),
        RemoteArtifact(
            "https://huggingface.co/OptimaMT/pt-en/resolve/main/config.json",
            "mt/optima-pt-en/config.json",
        ),
        RemoteArtifact(
            "https://huggingface.co/OptimaMT/pt-en/resolve/main/tokenizer.json",
            "mt/optima-pt-en/tokenizer.json",
        ),
        RemoteArtifact(
            "https://huggingface.co/OptimaMT/pt-en/resolve/main/onnx/encoder_model_quantized.onnx",
            "mt/optima-pt-en/onnx/encoder_model_quantized.onnx",
        ),
        RemoteArtifact(
            "https://huggingface.co/OptimaMT/pt-en/resolve/main/onnx/decoder_model_merged_quantized.onnx",
            "mt/optima-pt-en/onnx/decoder_model_merged_quantized.onnx",
        ),
    )

    suspend fun downloadAllModelsdownloadAllModels(
        context: Context,
        onProgress: (String) -> Unit,
    ) = withContext(Dispatchers.IO) {
        val root = modelsDir(context)
        root.mkdirs()
        val totalSteps = requiredDirectFiles.size + 1

        for ((idx, item) in requiredDirectFiles.withIndex()) {
            val dest = File(root, item.relPath)
            if (dest.exists() && dest.length() > 0) continue
            dest.parentFile?.mkdirs()
            onProgress("Downloading ${idx + 1}/$totalStepstotalSteps: ${dest.name}")
            downloadFile(item.url, dest)
        }

        val ttsDir = File(root, "tts/supertonic")
        val vocoderCheck = File(ttsDir, "vocoder.int8.onnx")
        if (!vocoderCheck.exists() || vocoderCheck.length() == 0L) {
            ttsDir.mkdirs()
            val archive = File(context.cacheDir, "supertonic_tts.tar.bz2")
            try {
                onProgress("Downloading $totalSteps/$totalSteps: English voice pack (Supertonic INT8)...")
                downloadFile(SUPERTONIC_TAR_URL, archive)
                onProgress("Extracting English voice pack...")
                extractTarBz2StripRoot(archive, ttsDir)
            } finally {
                archive.delete()
            }
        }

        onProgress("All offline models installed. You can now switch to Airplane Mode.")
    }

    private fun extractTarBz2StripRoot(archive: File, destDir: File) {
        val canonicalDest = destDir.canonicalPath
        archive.inputStream().use { fis ->
            BufferedInputStream(fis).use { bis ->
                BZip2CompressorInputStream(bis).use { bzIn ->
                    TarArchiveInputStream(bzIn).use { tarIn ->
                        var entry = tarIn.nextEntry
                        while (entry != null) {
                            val parts = entry.name.split('/').filter { it.isNotEmpty() }
                            if (parts.size > 1) {
                                val rel = parts.drop(1).joinToString("/")
                                val outFile = File(destDir, rel)
                                if (!outFile.canonicalPath.startsWith(canonicalDest)) {
                                    throw SecurityException("Blocked unsafe tar entry: ${entry.name}")
                                }
                                if (entry.isDirectory) {
                                    outFile.mkdirs()
                                } else {
                                    outFile.parentFile?.mkdirs()
                                    outFile.outputStream().use { out ->
                                        tarIn.copyTo(out, bufferSize = 64 * 1024)
                                    }
                                }
                            }
                            entry = tarIn.nextEntry
                        }
                    }
                }
            }
        }

        val ttsDir = File(root, "tts/$SUPERTONIC_STEM")
        val vocoderCheck = File(ttsDir, "vocoder.int8.onnx")
        if (!vocoderCheck.exists() || vocoderCheck.length() == 0L) {
            ttsDir.mkdirs()
            val archive = File(context.cacheDir, "supertonic_tts.tar.bz2")
            try {
                onProgress("Downloading $totalSteps/$totalSteps: English voice pack (Supertonic INT8)...")
                downloadFile(SUPERTONIC_TAR_URL, archive)
                onProgress("Extracting English voice pack...")
                extractTarBz2StripRoot(archive, ttsDir)
            } finally {
                archive.delete()
            }
        }

        val manifest = """
            {
              "schema_version": 1,
              "offline_ready": true,
              "asr_profile": "kroko_64l",
              "vad_model": "vad/silero_vad.int8.onnx",
              "enhance_model": "enhance/gtcrn_simple.onnx",
              "mt_dir": "mt/optima-pt-en",
              "tts_dir": "tts/$SUPERTONIC_STEM",
              "tts_kind": "supertonic"
            }
        """.trimIndent() + "\n"
        File(root, "manifest.json").writeText(manifest)

        onProgress("All offline models installed. You can now switch to Airplane Mode.")
    }

    private fun extractTarBz2StripRoot(archive: File, destDir: File) {
        val canonicalDest = destDir.canonicalPath
        archive.inputStream().use { fis ->
            BufferedInputStream(fis).use { bis ->
                BZip2CompressorInputStream(bis).use { bzIn ->
                    TarArchiveInputStream(bzIn).use { tarIn ->
                        var entry = tarIn.nextEntry
                        while (entry != null) {
                            val parts = entry.name.split('/').filter { it.isNotEmpty() }
                            if (parts.size > 1) {
                                val rel = parts.drop(1).joinToString("/")
                                val outFile = File(destDir, rel)
                                if (!outFile.canonicalPath.startsWith(canonicalDest)) {
                                    throw SecurityException("Blocked unsafe tar entry: ${entry.name}")
                                }
                                if (entry.isDirectory) {
                                    outFile.mkdirs()
                                } else {
                                    outFile.parentFile?.mkdirs()
                                    outFile.outputStream().use { out ->
                                        tarIn.copyTo(out, bufferSize = 64 * 1024)
                                    }
                                }
                            }
                            entry = tarIn.nextEntry
                        }
                    }
                }
            }
        }
    }

    private fun downloadFile(urlStr: String, dest: File) {
        val tmp = File(dest.parentFile, "${dest.name}.part")
        val conn = (URL(urlStr).openConnection() as HttpURLConnection).apply {
            instanceFollowRedirects = true
            connectTimeout = 15_000
            readTimeout = 60_00060_000
            setRequestProperty("User-Agent", "PonteVoz-Android/0.1")
        }
        try {
            conn.inputStream.use { input ->

                tmp.outputStream().use { output ->

                    input.copyTo(output, bufferSize = 64 * 1024)
                }
            }
            if (!tmp.renameTo(dest)) {
                tmp.copyTo(dest, overwrite = true)
                tmp.delete()
            }
        } catch (e: Exception) {
            tmp.delete()
            throw e
        }
    }
}
