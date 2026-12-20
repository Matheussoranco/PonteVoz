package com.livetranslator

import android.content.Context
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.apache.commons.compress.archivers.tar.TarArchiveInputStream
import org.apache.commons.compress.compressors.bzip2.BZip2CompressorInputStream
import java.io.BufferedInputStream
import java.io.File
import java.io.FileInputStream
import java.io.InputStream
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest

object ModelManager {
    private const val SUPERTONIC_STEM = "sherpa-onnx-supertonic-tts-int8-2026-03-06"
    private const val SUPERTONIC_TAR_URL =
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/sherpa-onnx-supertonic-tts-int8-2026-03-06.tar.bz2"

    // Supply-chain pins mirroring tools/download_models.py. HuggingFace
    // `resolve/main` URLs are mutable, so every downloaded model file is verified
    // against its SHA-256 before it is accepted; a mismatch fails setup instead of
    // silently installing different weights. Files without a pin are installed
    // unverified.
    // `const` is only allowed for primitives/String — this is a plain val.
    private val REQUIRED_SHA256: Map<String, String> = mapOf(
        "vad/silero_vad.int8.onnx" to "c36d490aff5ab924ca6c7aeec4d8f6bd3d22db6fa17611b9c5b17eae58ac3a20",
        "enhance/gtcrn_simple.onnx" to "e77603ac0c23dac3227dd2d7135b3a585cbee2679048aecfa886657d3ae1b534",
        "asr/kroko_64l/encoder.int8.onnx" to "a3b9fa84fdea2c562e2370c0a758babdfe9dbb58a9fc283a6fe39bbc93fd8b5f",
        "asr/kroko_64l/decoder.int8.onnx" to "b18f935596352cbf21665cad54b29bc2145522972c094dc5c2a8f4add8bf0818",
        "asr/kroko_64l/joiner.int8.onnx" to "b247fb370a722263696184dc55f90e3d05d2fb9d9cb182ffebb138b0c98f11db",
        "asr/kroko_64l/tokens.txt" to "e9b9b588c138558388c9a53385007082f58130a0ceddce8df6a4aed032162b3f",
        "mt/optima-pt-en/config.json" to "df1876a346b1852ef4590bc74c6e180eb2ba10193cf2bded24c31876f357d83c",
        "mt/optima-pt-en/tokenizer.json" to "34979cc78f4dfa92f7b39ad8f0d4068dc7d1be61940f09db5ac77818e013bd99",
        "mt/optima-pt-en/onnx/encoder_model_quantized.onnx" to "13750ba31ee80c88f6bbb28aa03320674c50394efb95f791d5c4f5c8894232bf",
        "mt/optima-pt-en/onnx/decoder_model_merged_quantized.onnx" to "f056609eacc1bc75f907ec1c4ab43f93783ce30ef5641b6641dbb8cf321ddb01",
    )

    private const val SUPERTONIC_TAR_SHA256 =
        "8c74359f63edd5045d47747f65331f0f6dbcbc91d7e898dd756d631295fe3259"

    fun modelsDir(context: Context): File = File(context.filesDir, "models")

    fun isOfflineReady(context: Context, asrProfile: String = "kroko_64l"): Boolean {
        val dir = modelsDir(context)
        return dir.exists() && NativeBridge.nativeCheckOfflineReady(dir.absolutePath, asrProfile)
    }

    private data class RemoteArtifact(val url: String, val relPath: String)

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

    suspend fun downloadAllModels(
        context: Context,
        onProgress: (String) -> Unit,
    ) = withContext(Dispatchers.IO) {
        val root = modelsDir(context)
        root.mkdirs()
        val totalSteps = requiredDirectFiles.size + 1

        for ((idx, item) in requiredDirectFiles.withIndex()) {
            val dest = File(root, item.relPath)
            if (dest.exists() && dest.length() > 0) {
                // Cached files are verified too: a truncated or swapped cache must
                // not pass as a healthy install.
                REQUIRED_SHA256[item.relPath]?.let { expected ->
                    verifySha256(dest, expected)
                }
                onProgress("Cached ${idx + 1}/$totalSteps: ${dest.name}")
                continue
            }
            dest.parentFile?.mkdirs()
            onProgress("Downloading ${idx + 1}/$totalSteps: ${dest.name}")
            downloadFile(item.url, dest)
            REQUIRED_SHA256[item.relPath]?.let { expected ->
                verifySha256(dest, expected)
            }
            onProgress("Cached ${idx + 1}/$totalSteps: ${dest.name}")
        }

        val ttsDir = File(root, "tts/$SUPERTONIC_STEM")
        val vocoderCheck = File(ttsDir, "vocoder.int8.onnx")
        if (!vocoderCheck.exists() || vocoderCheck.length() == 0L) {
            ttsDir.mkdirs()
            val archive = File(context.cacheDir, "supertonic_tts.tar.bz2")
            try {
                onProgress("Downloading $totalSteps/$totalSteps: English voice pack (Supertonic INT8)...")
                downloadFile(SUPERTONIC_TAR_URL, archive)
                // Verify the Supertonic tarball against its pin before extraction.
                verifySha256(archive, SUPERTONIC_TAR_SHA256)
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
            readTimeout = 60_000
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

    private fun verifySha256(file: File, expected: String) {
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buf = ByteArray(64 * 1024)
            while (true) {
                val n = input.read(buf)
                if (n <= 0) break
                digest.update(buf, 0, n)
            }
        }
        val actual = digest.digest().joinToString("") { "%02x".format(it) }
        if (actual != expected) {
            file.delete()
            throw RuntimeException(
                "SHA-256 mismatch for ${file.name}: expected $expected, got $actual. " +
                "Refusing to install the file (upstream change or tampering?)."
            )
        }
    }
}
