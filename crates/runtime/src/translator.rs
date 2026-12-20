use anyhow::{Context, Result};
use live_translator_core::{CoreError, Translator};
use ndarray::{Array1, Array2, Array4};
use ort::environment::Environment;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::{Session, SessionInputValue};
use ort::value::Tensor;
use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use tokenizers::Tokenizer;

static ORT_ENV: OnceLock<Result<Environment, String>> = OnceLock::new();

#[derive(Debug, Clone)]
pub struct MtRuntimeConfig {
    pub num_threads: usize,
    pub max_new_tokens: usize,
    pub ort_dylib_path: Option<PathBuf>,
}

impl Default for MtRuntimeConfig {
    fn default() -> Self {
        Self {
            num_threads: 2,
            max_new_tokens: 96,
            ort_dylib_path: None,
        }
    }
}

#[derive(Debug, Deserialize)]
struct MarianConfig {
    decoder_layers: usize,
    decoder_attention_heads: usize,
    d_model: usize,
    decoder_start_token_id: i64,
    eos_token_id: i64,
    pad_token_id: i64,
}

pub struct OptimaMtTranslator {
    tokenizer: Tokenizer,
    config: MarianConfig,
    max_new_tokens: usize,
    sessions: Mutex<MtSessions>,
}

struct MtSessions {
    encoder: Session,
    decoder: Session,
}

fn ort_err<T: std::fmt::Display>(err: T) -> anyhow::Error {
    anyhow::anyhow!("{err}")
}

fn load_marian_tokenizer(path: &Path) -> Result<Tokenizer> {
    let raw =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut val: serde_json::Value =
        serde_json::from_str(&raw).context("parsing tokenizer.json")?;
    if let Some(norm) = val.get("normalizer").and_then(|v| v.as_object()) {
        if norm.get("type").and_then(|v| v.as_str()) == Some("Precompiled")
            && norm
                .get("precompiled_charsmap")
                .map(|v| v.is_null())
                .unwrap_or(false)
        {
            val["normalizer"] = serde_json::Value::Null;
        }
    }
    let patched = serde_json::to_vec(&val)?;
    Tokenizer::from_bytes(&patched)
        .map_err(|e| anyhow::anyhow!("loading tokenizer from {}: {e}", path.display()))
}

impl OptimaMtTranslator {
    pub fn from_dir(mt_dir: &Path, cfg: MtRuntimeConfig) -> Result<Self> {
        let env = ensure_ort_initialized(cfg.ort_dylib_path.as_deref())?;

        let cfg_raw = std::fs::read_to_string(mt_dir.join("config.json"))
            .with_context(|| format!("reading {}/config.json", mt_dir.display()))?;
        let marian_cfg: MarianConfig =
            serde_json::from_str(&cfg_raw).context("parsing MarianMT config.json")?;

        let tokenizer = load_marian_tokenizer(&mt_dir.join("tokenizer.json"))?;

        let encoder_path = mt_dir.join("onnx/encoder_model_quantized.onnx");
        let decoder_path = mt_dir.join("onnx/decoder_model_merged_quantized.onnx");

        let encoder = Session::builder(env)
            .map_err(ort_err)?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(ort_err)?
            .with_intra_threads(cfg.num_threads)
            .map_err(ort_err)?
            .with_config_entry("session.disable_quant_qdq", "1")
            .map_err(ort_err)?
            .commit_from_file(&encoder_path)
            .map_err(ort_err)
            .with_context(|| format!("loading encoder {}", encoder_path.display()))?;

        let decoder = Session::builder(env)
            .map_err(ort_err)?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(ort_err)?
            .with_intra_threads(cfg.num_threads)
            .map_err(ort_err)?
            .with_config_entry("session.disable_quant_qdq", "1")
            .map_err(ort_err)?
            .commit_from_file(&decoder_path)
            .map_err(ort_err)
            .with_context(|| format!("loading decoder {}", decoder_path.display()))?;

        Ok(Self {
            tokenizer,
            config: marian_cfg,
            max_new_tokens: cfg.max_new_tokens,
            sessions: Mutex::new(MtSessions { encoder, decoder }),
        })
    }

    fn translate_inner(&self, pt_text: &str) -> Result<String> {
        let trimmed = pt_text.trim();
        if trimmed.is_empty() {
            return Ok(String::new());
        }

        let encoding = self
            .tokenizer
            .encode(trimmed, false)
            .map_err(|e| anyhow::anyhow!("tokenize failed: {e}"))?;

        let mut src_ids: Vec<i64> = encoding.get_ids().iter().map(|&id| id as i64).collect();
        if src_ids.last().copied() != Some(self.config.eos_token_id) {
            src_ids.push(self.config.eos_token_id);
        }
        let src_len = src_ids.len();
        let mut guard = self.sessions.lock().unwrap();

        let enc_input_ids =
            Tensor::from_array(Array2::from_shape_vec((1, src_len), src_ids)?).map_err(ort_err)?;
        let attention_mask =
            Tensor::from_array(Array2::<i64>::ones((1, src_len))).map_err(ort_err)?;
        let encoder_hidden = guard
            .encoder
            .run(ort::inputs![
                "input_ids" => enc_input_ids,
                "attention_mask" => &attention_mask,
            ])
            .map_err(ort_err)?
            .remove("last_hidden_state")
            .context("missing encoder hidden state")?;

        let num_layers = self.config.decoder_layers;
        let num_heads = self.config.decoder_attention_heads;
        let head_dim = self.config.d_model / num_heads;
        let mut cache = Vec::with_capacity(num_layers * 4);
        for layer in 0..num_layers {
            for (side, component) in [
                ("decoder", "key"),
                ("decoder", "value"),
                ("encoder", "key"),
                ("encoder", "value"),
            ] {
                let name = format!("{layer}.{side}.{component}");
                let empty = Tensor::from_array(Array4::<f32>::zeros((1, num_heads, 0, head_dim)))
                    .map_err(ort_err)?
                    .into_dyn();
                cache.push((
                    format!("past_key_values.{name}"),
                    format!("present.{name}"),
                    side == "encoder",
                    empty,
                ));
            }
        }

        let mut next_token = self.config.decoder_start_token_id;
        let mut generated: Vec<u32> = Vec::with_capacity(self.max_new_tokens);
        // Greedy decoding can fall into repetition loops and burn the full
        // max_new_tokens budget (each step is a full decoder run on CPU, which
        // blows the staleness cutoff). Standard repetition penalty (Fan et al.
        // 2018) applied to already-generated token ids: O(1) per candidate.
        let repetition_penalty: f32 = 1.5;
        let mut seen_tokens: Vec<u8> = Vec::new();

        for step in 0..self.max_new_tokens {
            let use_cache = step > 0;
            let input_ids =
                Tensor::from_array(Array2::from_elem((1, 1), next_token)).map_err(ort_err)?;
            let use_cache_branch =
                Tensor::from_array(Array1::from_vec(vec![use_cache])).map_err(ort_err)?;
            let mut inputs: Vec<(&str, SessionInputValue<'_>)> =
                Vec::with_capacity(4 + cache.len());
            inputs.extend([
                ("input_ids", (&input_ids).into()),
                ("encoder_attention_mask", (&attention_mask).into()),
                ("encoder_hidden_states", (&encoder_hidden).into()),
                ("use_cache_branch", (&use_cache_branch).into()),
            ]);
            inputs.extend(
                cache
                    .iter()
                    .map(|(name, _, _, value)| (name.as_str(), value.into())),
            );

            let mut dec_out = guard.decoder.run(inputs).map_err(ort_err)?;
            let logits = dec_out["logits"]
                .try_extract_array::<f32>()
                .map_err(ort_err)?;
            let vocab = logits.shape()[2];

            if seen_tokens.len() < vocab {
                seen_tokens.resize(vocab, 0);
            }
            let mut best_id: usize = 0;
            let mut best_val = f32::NEG_INFINITY;
            let pad_id = self.config.pad_token_id as usize;
            let slice = logits.as_slice().context("decoder logits not contiguous")?;
            let row_offset = slice.len() - vocab;
            for (tok_id, &val) in slice[row_offset..].iter().enumerate() {
                if tok_id == pad_id {
                    continue;
                }
                // Repetition penalty: suppress tokens already emitted so greedy
                // decoding cannot lock into a loop until max_new_tokens.
                let penalized = if seen_tokens[tok_id] != 0 {
                    if val > 0.0 {
                        val / repetition_penalty
                    } else {
                        val * repetition_penalty
                    }
                } else {
                    val
                };
                if penalized > best_val {
                    best_val = penalized;
                    best_id = tok_id;
                }
            }

            let picked = best_id as i64;
            if picked == self.config.eos_token_id {
                break;
            }
            seen_tokens[best_id] = 1;
            generated.push(best_id as u32);
            next_token = picked;

            for (_, output_name, is_encoder_cache, value) in &mut cache {
                if !*is_encoder_cache || !use_cache {
                    *value = dec_out
                        .remove(output_name.as_str())
                        .with_context(|| format!("missing decoder output {output_name}"))?;
                }
            }
        }

        let decoded = self
            .tokenizer
            .decode(&generated, true)
            .map_err(|e| anyhow::anyhow!("decode failed: {e}"))?;
        Ok(decoded.trim().to_string())
    }
}

impl Translator for OptimaMtTranslator {
    fn translate_pt_to_en(&self, pt_text: &str) -> Result<String, CoreError> {
        self.translate_inner(pt_text)
            .map_err(|e| CoreError::Translation(e.to_string()))
    }
}

pub fn ensure_ort_initialized(explicit_dylib: Option<&Path>) -> Result<&'static Environment> {
    let res = ORT_ENV.get_or_init(|| {
        let candidate = explicit_dylib
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("ORT_DYLIB_PATH").map(PathBuf::from))
            .or_else(find_bundled_ort_dylib);

        let builder = match candidate {
            Some(path) => match ort::init_from(&path) {
                Ok(b) => b,
                Err(e) => return Err(format!("ort::init_from({}) failed: {e}", path.display())),
            },
            None => ort::init(),
        };
        builder
            .with_name("live-translator")
            .build()
            .map_err(|e| format!("ort environment build failed: {e}"))
    });

    match res {
        Ok(env) => Ok(env),
        Err(msg) => Err(anyhow::anyhow!("{msg}")),
    }
}

fn find_bundled_ort_dylib() -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    const LIB_NAME: &str = "onnxruntime.dll";
    #[cfg(target_os = "macos")]
    const LIB_NAME: &str = "libonnxruntime.dylib";
    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    const LIB_NAME: &str = "libonnxruntime.so";

    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let p = dir.join(LIB_NAME);
            if p.exists() {
                return Some(p);
            }
        }
    }

    let rel_candidates = [
        format!("third_party/sherpa-onnx-linux-x64/lib/{LIB_NAME}"),
        format!("third_party/sherpa-onnx-win-x64/lib/{LIB_NAME}"),
        format!("third_party/sherpa-onnx-win-x64/bin/{LIB_NAME}"),
    ];
    for rel in rel_candidates {
        let p = PathBuf::from(&rel);
        if p.exists() {
            return Some(p);
        }
    }

    Some(PathBuf::from(LIB_NAME))
}
