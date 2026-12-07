use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Resolved local paths for a complete offline PT-BR -> EN translation stack.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelBundle {
    pub root_dir: PathBuf,
    pub asr: AsrModelPaths,
    pub vad_model: PathBuf,
    pub enhance_model: Option<PathBuf>,
    pub mt_dir: PathBuf,
    pub tts: TtsModelPaths,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AsrModelPaths {
    pub profile: String,
    pub encoder: PathBuf,
    pub decoder: PathBuf,
    pub joiner: PathBuf,
    pub tokens: PathBuf,
    /// Optional explicit sherpa-onnx `model_type` (e.g. `"nemo_transducer"` for Nemotron 3.5).
    pub model_type: Option<String>,
    /// Optional stream language option (e.g. `"pt-BR"` for Nemotron 3.5).
    pub stream_language: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum TtsModelPaths {
    Supertonic {
        duration_predictor: PathBuf,
        text_encoder: PathBuf,
        vector_estimator: PathBuf,
        vocoder: PathBuf,
        tts_json: PathBuf,
        unicode_indexer: PathBuf,
        voice_style: PathBuf,
    },
    VitsLexicon {
        model: PathBuf,
        lexicon: PathBuf,
        tokens: PathBuf,
    },
}

/// Offline readiness report suitable for displaying in the UI before going offline.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OfflineReadiness {
    pub ready: bool,
    pub missing_files: Vec<PathBuf>,
    pub total_bytes: u64,
    pub summary: String,
}

#[derive(Debug, Deserialize)]
struct ManifestJson {
    asr_profile: Option<String>,
    vad_model: String,
    enhance_model: Option<String>,
    mt_dir: String,
    tts_dir: String,
    tts_kind: Option<String>,
}

impl ModelBundle {
    /// Discovers and validates an offline model bundle inside `models_dir` with zero network access.
    pub fn discover(models_dir: &Path, asr_override: Option<&str>) -> Result<Self> {
        let manifest_path = models_dir.join("manifest.json");
        let manifest: Option<ManifestJson> = if manifest_path.exists() {
            let raw = std::fs::read_to_string(&manifest_path)
                .with_context(|| format!("reading {}", manifest_path.display()))?;
            Some(serde_json::from_str(&raw).context("parsing manifest.json")?)
        } else {
            None
        };

        let asr_profile = asr_override
            .map(String::from)
            .or_else(|| manifest.as_ref().and_then(|m| m.asr_profile.clone()))
            .unwrap_or_else(|| "kroko_64l".to_string());

        let asr = resolve_asr(models_dir, &asr_profile)?;

        let vad_model = manifest
            .as_ref()
            .map(|m| models_dir.join(&m.vad_model))
            .unwrap_or_else(|| models_dir.join("vad/silero_vad.int8.onnx"));

        let enhance_candidate = manifest
            .as_ref()
            .and_then(|m| m.enhance_model.as_ref())
            .map(|p| models_dir.join(p))
            .unwrap_or_else(|| models_dir.join("enhance/gtcrn_simple.onnx"));
        let enhance_model = if enhance_candidate.exists() {
            Some(enhance_candidate)
        } else {
            None
        };

        let mt_dir = manifest
            .as_ref()
            .map(|m| models_dir.join(&m.mt_dir))
            .unwrap_or_else(|| models_dir.join("mt/optima-pt-en"));

        let tts_dir = manifest
            .as_ref()
            .map(|m| models_dir.join(&m.tts_dir))
            .unwrap_or_else(|| {
                let primary = models_dir.join("tts/sherpa-onnx-supertonic-tts-int8-2026-03-06");
                if primary.join("tts.json").exists() {
                    primary
                } else {
                    let alt = models_dir.join("tts/supertonic");
                    if alt.join("tts.json").exists() {
                        alt
                    } else {
                        primary
                    }
                }
            });
        let tts_kind = manifest
            .as_ref()
            .and_then(|m| m.tts_kind.as_deref())
            .unwrap_or_else(|| {
                if tts_dir.join("tts.json").exists() {
                    "supertonic"
                } else {
                    "vits"
                }
            });

        let tts = resolve_tts(&tts_dir, tts_kind)?;

        Ok(Self {
            root_dir: models_dir.to_path_buf(),
            asr,
            vad_model,
            enhance_model,
            mt_dir,
            tts,
        })
    }

    /// Checks whether every required offline model artifact exists and is non-empty.
    pub fn check_readiness(&self) -> OfflineReadiness {
        let mut required = vec![
            self.asr.encoder.clone(),
            self.asr.decoder.clone(),
            self.asr.joiner.clone(),
            self.asr.tokens.clone(),
            self.vad_model.clone(),
            self.mt_dir.join("onnx/encoder_model_quantized.onnx"),
            self.mt_dir.join("onnx/decoder_model_merged_quantized.onnx"),
            self.mt_dir.join("tokenizer.json"),
            self.mt_dir.join("config.json"),
        ];
        if let Some(enh) = &self.enhance_model {
            required.push(enh.clone());
        }
        match &self.tts {
            TtsModelPaths::Supertonic {
                duration_predictor,
                text_encoder,
                vector_estimator,
                vocoder,
                tts_json,
                unicode_indexer,
                voice_style,
            } => {
                required.extend([
                    duration_predictor.clone(),
                    text_encoder.clone(),
                    vector_estimator.clone(),
                    vocoder.clone(),
                    tts_json.clone(),
                    unicode_indexer.clone(),
                    voice_style.clone(),
                ]);
            }
            TtsModelPaths::VitsLexicon {
                model,
                lexicon,
                tokens,
            } => {
                required.extend([model.clone(), lexicon.clone(), tokens.clone()]);
            }
        }

        let mut missing = Vec::new();
        let mut total_bytes = 0u64;
        for p in &required {
            match std::fs::metadata(p) {
                Ok(meta) if meta.len() > 0 => total_bytes += meta.len(),
                _ => missing.push(p.clone()),
            }
        }

        let ready = missing.is_empty();
        let summary = if ready {
            format!(
                "Offline Ready ({}, {:.1} MB verified)",
                self.asr.profile,
                total_bytes as f64 / (1024.0 * 1024.0)
            )
        } else {
            format!(
                "Setup incomplete: {} required model file(s) missing",
                missing.len()
            )
        };

        OfflineReadiness {
            ready,
            missing_files: missing,
            total_bytes,
            summary,
        }
    }
}

fn resolve_asr(models_dir: &Path, profile: &str) -> Result<AsrModelPaths> {
    match profile {
        "kroko_64l" | "kroko_128l" => {
            let dir = models_dir.join("asr").join(profile);
            Ok(AsrModelPaths {
                profile: profile.to_string(),
                encoder: dir.join("encoder.int8.onnx"),
                decoder: dir.join("decoder.int8.onnx"),
                joiner: dir.join("joiner.int8.onnx"),
                tokens: dir.join("tokens.txt"),
                model_type: None,
                stream_language: None,
            })
        }
        "nemotron_160ms" | "nemotron_560ms" => {
            let chunk = profile.trim_start_matches("nemotron_");
            let dir = models_dir.join("asr").join(format!(
                "sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-{chunk}-int8-2026-06-11"
            ));
            Ok(AsrModelPaths {
                profile: profile.to_string(),
                encoder: dir.join("encoder.int8.onnx"),
                decoder: dir.join("decoder.int8.onnx"),
                joiner: dir.join("joiner.int8.onnx"),
                tokens: dir.join("tokens.txt"),
                model_type: Some("nemo_transducer".to_string()),
                stream_language: Some("pt-BR".to_string()),
            })
        }
        other => bail!(
            "Unknown ASR profile '{other}'. Expected kroko_64l, kroko_128l, nemotron_160ms, or nemotron_560ms."
        ),
    }
}

fn resolve_tts(tts_dir: &Path, tts_kind: &str) -> Result<TtsModelPaths> {
    if tts_kind == "supertonic" {
        Ok(TtsModelPaths::Supertonic {
            duration_predictor: tts_dir.join("duration_predictor.int8.onnx"),
            text_encoder: tts_dir.join("text_encoder.int8.onnx"),
            vector_estimator: tts_dir.join("vector_estimator.int8.onnx"),
            vocoder: tts_dir.join("vocoder.int8.onnx"),
            tts_json: tts_dir.join("tts.json"),
            unicode_indexer: tts_dir.join("unicode_indexer.bin"),
            voice_style: tts_dir.join("voice.bin"),
        })
    } else {
        Ok(TtsModelPaths::VitsLexicon {
            model: tts_dir.join("vits-ljs.onnx"),
            lexicon: tts_dir.join("lexicon.txt"),
            tokens: tts_dir.join("tokens.txt"),
        })
    }
}
