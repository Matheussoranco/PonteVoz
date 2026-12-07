use anyhow::{Context, Result, anyhow};
use bzip2_rs::DecoderReader;
use std::fs::{self, File};
use std::io::{BufReader, Read, Write};
use std::path::Path;

const SUPERTONIC_STEM: &str = "sherpa-onnx-supertonic-tts-int8-2026-03-06";
const SUPERTONIC_URL: &str = "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/sherpa-onnx-supertonic-tts-int8-2026-03-06.tar.bz2";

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

/// Downloads and unpacks all required offline models into `models_dir` without requiring Python.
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
