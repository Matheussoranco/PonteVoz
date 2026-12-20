use anyhow::{Context, Result, anyhow, bail};
use bzip2_rs::DecoderReader;
use std::fs::{self, File};
use std::io::{BufReader, Read, Write};
use std::path::Path;

const SUPERTONIC_STEM: &str = "sherpa-onnx-supertonic-tts-int8-2026-03-06";
const SUPERTONIC_URL: &str = "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/sherpa-onnx-supertonic-tts-int8-2026-03-06.tar.bz2";

// Supply-chain pins, mirroring tools/download_models.py. HuggingFace
// `resolve/main` URLs are mutable, so every downloaded model file is verified
// against its SHA-256 before it is accepted; a mismatch fails setup instead of
// silently installing different weights. Files without a pin (none in the
// default set) are installed unverified.
const EXPECTED_SHA256: &[(&str, &str)] = &[
    ("vad/silero_vad.int8.onnx", "c36d490aff5ab924ca6c7aeec4d8f6bd3d22db6fa17611b9c5b17eae58ac3a20"),
    ("enhance/gtcrn_simple.onnx", "e77603ac0c23dac3227dd2d7135b3a585cbee2679048aecfa886657d3ae1b534"),
    ("asr/kroko_64l/encoder.int8.onnx", "a3b9fa84fdea2c562e2370c0a758babdfe9dbb58a9fc283a6fe39bbc93fd8b5f"),
    ("asr/kroko_64l/decoder.int8.onnx", "b18f935596352cbf21665cad54b29bc2145522972c094dc5c2a8f4add8bf0818"),
    ("asr/kroko_64l/joiner.int8.onnx", "b247fb370a722263696184dc55f90e3d05d2fb9d9cb182ffebb138b0c98f11db"),
    ("asr/kroko_64l/tokens.txt", "e9b9b588c138558388c9a53385007082f58130a0ceddce8df6a4aed032162b3f"),
    ("mt/optima-pt-en/config.json", "df1876a346b1852ef4590bc74c6e180eb2ba10193cf2bded24c31876f357d83c"),
    ("mt/optima-pt-en/tokenizer.json", "34979cc78f4dfa92f7b39ad8f0d4068dc7d1be61940f09db5ac77818e013bd99"),
    ("mt/optima-pt-en/onnx/encoder_model_quantized.onnx", "13750ba31ee80c88f6bbb28aa03320674c50394efb95f791d5c4f5c8894232bf"),
    ("mt/optima-pt-en/onnx/decoder_model_merged_quantized.onnx", "f056609eacc1bc75f907ec1c4ab43f93783ce30ef5641b6641dbb8cf321ddb01"),
];

// SHA-256 of the Supertonic voice-pack tarball (keyed by its file name).
const SUPERTONIC_TAR_SHA256: &str =
    "8c74359f63edd5045d47747f65331f0f6dbcbc91d7e898dd756d631295fe3259";

fn expected_sha256_for(rel: &str) -> Option<&'static str> {
    EXPECTED_SHA256
        .iter()
        .find(|(path, _)| *path == rel)
        .map(|(_, hash)| *hash)
}

fn sha256_file(path: &Path) -> Result<String> {
    use ring::digest::{Context, SHA256};
    let file = File::open(path).with_context(|| format!("opening {} for hashing", path.display()))?;
    let mut reader = std::io::BufReader::new(file);
    let mut ctx = Context::new(&SHA256);
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        ctx.update(&buf[..n]);
    }
    let digest = ctx.finish();
    Ok(digest
        .as_ref()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

fn verify_sha256(path: &Path, expected: &str) -> Result<()> {
    let actual = sha256_file(path)?;
    if actual != expected {
        let _ = fs::remove_file(path);
        bail!(
            "SHA-256 mismatch for {}: expected {expected}, got {actual}. Refusing to install the file (upstream change or tampering?).",
            path.display()
        );
    }
    Ok(())
}

const DIRECT_FILES: &[(&str, &str)] = &[
    (
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.int8.onnx",
        "vad/silero_vad.int8.onnx",
    ),
    (
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/gtcrn_simple.onnx",
        "enhance/gtcrn_simple.onnx",
    ),
    (
        "https://huggingface.co/hudaiapa88/sherpa-stt-onnx/resolve/main/pt/kroko_64l/encoder.int8.onnx",
        "asr/kroko_64l/encoder.int8.onnx",
    ),
    (
        "https://huggingface.co/hudaiapa88/sherpa-stt-onnx/resolve/main/pt/kroko_64l/decoder.int8.onnx",
        "asr/kroko_64l/decoder.int8.onnx",
    ),
    (
        "https://huggingface.co/hudaiapa88/sherpa-stt-onnx/resolve/main/pt/kroko_64l/joiner.int8.onnx",
        "asr/kroko_64l/joiner.int8.onnx",
    ),
    (
        "https://huggingface.co/hudaiapa88/sherpa-stt-onnx/resolve/main/pt/kroko_64l/tokens.txt",
        "asr/kroko_64l/tokens.txt",
    ),
    (
        "https://huggingface.co/OptimaMT/pt-en/resolve/main/config.json",
        "mt/optima-pt-en/config.json",
    ),
    (
        "https://huggingface.co/OptimaMT/pt-en/resolve/main/tokenizer.json",
        "mt/optima-pt-en/tokenizer.json",
    ),
    (
        "https://huggingface.co/OptimaMT/pt-en/resolve/main/onnx/encoder_model_quantized.onnx",
        "mt/optima-pt-en/onnx/encoder_model_quantized.onnx",
    ),
    (
        "https://huggingface.co/OptimaMT/pt-en/resolve/main/onnx/decoder_model_merged_quantized.onnx",
        "mt/optima-pt-en/onnx/decoder_model_merged_quantized.onnx",
    ),
];

pub fn download_all_models<F>(models_dir: &Path, mut on_progress: F) -> Result<()>
where
    F: FnMut(String, f32),
{
    fs::create_dir_all(models_dir)
        .with_context(|| format!("creating models directory {}", models_dir.display()))?;

    let total_steps = (DIRECT_FILES.len() + 1) as f32;
    let agent = ureq::AgentBuilder::new().user_agent("PonteVoz/0.1").build();

    for (idx, (url, rel)) in DIRECT_FILES.iter().enumerate() {
        let dest = models_dir.join(rel);
        let step_base = idx as f32 / total_steps;
        if dest.exists() && fs::metadata(&dest).map(|m| m.len() > 0).unwrap_or(false) {
            // Cached files are verified too: a truncated or swapped cache must
            // not pass as a healthy install.
            if let Some(expected) = expected_sha256_for(rel) {
                verify_sha256(&dest, expected)?;
            }
            on_progress(
                format!("Cached ({}/{}): {}", idx + 1, DIRECT_FILES.len() + 1, rel),
                (idx + 1) as f32 / total_steps,
            );
            continue;
        }
        download_file(&agent, url, &dest, |done, total| {
            let frac = if total > 0 {
                (done as f32 / total as f32).clamp(0.0, 1.0)
            } else {
                0.5
            };
            let mb_done = done as f64 / (1024.0 * 1024.0);
            let msg = if total > 0 {
                let mb_total = total as f64 / (1024.0 * 1024.0);
                format!(
                    "Downloading ({}/{}): {} ({mb_done:.1} / {mb_total:.1} MB)",
                    idx + 1,
                    DIRECT_FILES.len() + 1,
                    dest.file_name().and_then(|n| n.to_str()).unwrap_or(rel)
                )
            } else {
                format!(
                    "Downloading ({}/{}): {} ({mb_done:.1} MB)",
                    idx + 1,
                    DIRECT_FILES.len() + 1,
                    dest.file_name().and_then(|n| n.to_str()).unwrap_or(rel)
                )
            };
            on_progress(msg, step_base + frac / total_steps);
        })?;

        // Fresh download: verify against pin before accepting.
        if let Some(expected) = expected_sha256_for(rel) {
            verify_sha256(&dest, expected)?;
        }
    }

    let tts_dir = models_dir.join("tts").join(SUPERTONIC_STEM);
    if !tts_dir.join("vocoder.int8.onnx").exists() {
        let dl_dir = models_dir.join("_downloads");
        fs::create_dir_all(&dl_dir)?;
        let archive = dl_dir.join(format!("{SUPERTONIC_STEM}.tar.bz2"));
        let step_base = DIRECT_FILES.len() as f32 / total_steps;

        download_file(&agent, SUPERTONIC_URL, &archive, |done, total| {
            let frac = if total > 0 {
                (done as f32 / total as f32).clamp(0.0, 1.0) * 0.8
            } else {
                0.4
            };
            let mb_done = done as f64 / (1024.0 * 1024.0);
            let mb_total = total as f64 / (1024.0 * 1024.0);
            let msg = if total > 0 {
                format!("Downloading English voice pack ({mb_done:.1} / {mb_total:.1} MB)...")
            } else {
                format!("Downloading English voice pack ({mb_done:.1} MB)...")
            };
            on_progress(msg, step_base + frac / total_steps);
        })?;

        // Verify the Supertonic tarball against its pin before extraction.
        verify_sha256(&archive, SUPERTONIC_TAR_SHA256)?;

        on_progress(
            "Extracting English voice pack...".to_string(),
            step_base + 0.85 / total_steps,
        );
        let tts_parent = models_dir.join("tts");
        fs::create_dir_all(&tts_parent)?;
        let file = File::open(&archive).context("opening Supertonic archive")?;
        let bz = DecoderReader::new(BufReader::new(file));
        let mut tar = tar::Archive::new(bz);
        tar.unpack(&tts_parent)
            .context("extracting Supertonic voice pack")?;

        let _ = fs::remove_file(&archive);
        let _ = fs::remove_dir(&dl_dir);
    }

    let manifest = serde_json::json!({
        "schema_version": 1,
        "offline_ready": true,
        "asr_profile": "kroko_64l",
        "vad_model": "vad/silero_vad.int8.onnx",
        "enhance_model": "enhance/gtcrn_simple.onnx",
        "mt_dir": "mt/optima-pt-en",
        "tts_dir": format!("tts/{SUPERTONIC_STEM}"),
        "tts_kind": "supertonic",
    });
    fs::write(
        models_dir.join("manifest.json"),
        serde_json::to_string_pretty(&manifest)? + "\n",
    )?;

    on_progress(
        "Offline models installed! You can disconnect from the internet now.".to_string(),
        1.0,
    );
    Ok(())
}

fn download_file<F>(agent: &ureq::Agent, url: &str, dest: &Path, mut on_bytes: F) -> Result<()>
where
    F: FnMut(u64, u64),
{
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = dest.with_extension("part");
    let resp = agent
        .get(url)
        .call()
        .map_err(|e| anyhow!("GET {url} failed: {e}"))?;
    let total: u64 = resp
        .header("Content-Length")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);

    let mut reader = resp.into_reader();
    let mut out = File::create(&tmp).with_context(|| format!("creating {}", tmp.display()))?;
    let mut buf = [0u8; 64 * 1024];
    let mut done = 0u64;
    let mut last_report = 0u64;

    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n])?;
        done += n as u64;
        if done - last_report >= 256 * 1024 || (total > 0 && done >= total) {
            last_report = done;
            on_bytes(done, total);
        }
    }
    out.flush()?;
    drop(out);

    if dest.exists() {
        let _ = fs::remove_file(dest);
    }
    fs::rename(&tmp, dest)
        .with_context(|| format!("moving {} -> {}", tmp.display(), dest.display()))?;
    Ok(())
}
