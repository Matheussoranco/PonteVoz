use anyhow::{Context, Result};
use live_translator_core::{CoreError, Translator};
use ndarray::{Array1, Array2, Array4, ArrayD};
use ort::environment::Environment;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::{Tensor, Value};
use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use tokenizers::Tokenizer;

static ORT_ENV: OnceLock<Result<Environment, String>> = OnceLock::new();

#[derive(Debug, Clone)]
pub struct MtRuntimeConfig {
    pub num_threads: usize,
    pub max_new_tokens: usize,
    /// Optional explicit path to `libonnxruntime.so` / `onnxruntime.dll`.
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

/// Offline Brazilian Portuguese -> English translator backed by `OptimaMT/pt-en`
/// (INT8 MarianMT encoder + merged KV-cache decoder with `session.disable_quant_qdq = 1`).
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

/// Loads Hugging Face `tokenizer.json`, handling Marian exports where
/// `"normalizer": {"type": "Precompiled", "precompiled_charsmap": null}` has a null charsmap.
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
        let attn_mask: Vec<i64> = vec![1; src_len];

        let mut guard = self.sessions.lock().unwrap();

        // 1) Run encoder once.
        let enc_input_ids =
            Tensor::from_array(Array2::from_shape_vec((1, src_len), src_ids)?).map_err(ort_err)?;
        let enc_attn_mask =
            Tensor::from_array(Array2::from_shape_vec((1, src_len), attn_mask.clone())?)
                .map_err(ort_err)?;

        let encoder_hidden: ArrayD<f32> = {
            let enc_out = guard
                .encoder
                .run(ort::inputs![
                    "input_ids" => enc_input_ids,
                    "attention_mask" => enc_attn_mask,
                ])
                .map_err(ort_err)?;
            enc_out["last_hidden_state"]
                .try_extract_array::<f32>()
                .map_err(ort_err)?
                .to_owned()
        };

        // 2) Autoregressive greedy decoding with merged KV-cache.
        let num_layers = self.config.decoder_layers;
        let num_heads = self.config.decoder_attention_heads;
        let head_dim = self.config.d_model / num_heads;

        let mut past_dec_k: Vec<ArrayD<f32>> = (0..num_layers)
            .map(|_| Array4::<f32>::zeros((1, num_heads, 0, head_dim)).into_dyn())
            .collect();
        let mut past_dec_v: Vec<ArrayD<f32>> = (0..num_layers)
            .map(|_| Array4::<f32>::zeros((1, num_heads, 0, head_dim)).into_dyn())
            .collect();
        let mut past_enc_k: Vec<ArrayD<f32>> = (0..num_layers)
            .map(|_| Array4::<f32>::zeros((1, num_heads, 0, head_dim)).into_dyn())
            .collect();
        let mut past_enc_v: Vec<ArrayD<f32>> = (0..num_layers)
            .map(|_| Array4::<f32>::zeros((1, num_heads, 0, head_dim)).into_dyn())
            .collect();

        let mut next_token = self.config.decoder_start_token_id;
        let mut generated: Vec<u32> = Vec::with_capacity(self.max_new_tokens);

        for step in 0..self.max_new_tokens {
            let use_cache = step > 0;
            let mut inputs: Vec<(String, Value)> = Vec::with_capacity(4 + num_layers * 4);
            inputs.push((
                "input_ids".to_string(),
                Tensor::from_array(Array2::from_shape_vec((1, 1), vec![next_token])?)
                    .map_err(ort_err)?
                    .into_dyn(),
            ));
            inputs.push((
                "encoder_attention_mask".to_string(),
                Tensor::from_array(Array2::from_shape_vec((1, src_len), attn_mask.clone())?)
                    .map_err(ort_err)?
                    .into_dyn(),
            ));
            inputs.push((
                "encoder_hidden_states".to_string(),
                Tensor::from_array(encoder_hidden.clone())
                    .map_err(ort_err)?
                    .into_dyn(),
            ));
            inputs.push((
                "use_cache_branch".to_string(),
                Tensor::from_array(Array1::from_vec(vec![use_cache]))
                    .map_err(ort_err)?
                    .into_dyn(),
            ));

            for layer in 0..num_layers {
                inputs.push((
                    format!("past_key_values.{layer}.decoder.key"),
                    Tensor::from_array(past_dec_k[layer].clone())
                        .map_err(ort_err)?
                        .into_dyn(),
                ));
                inputs.push((
                    format!("past_key_values.{layer}.decoder.value"),
                    Tensor::from_array(past_dec_v[layer].clone())
                        .map_err(ort_err)?
                        .into_dyn(),
                ));
                inputs.push((
                    format!("past_key_values.{layer}.encoder.key"),
                    Tensor::from_array(past_enc_k[layer].clone())
                        .map_err(ort_err)?
                        .into_dyn(),
                ));
                inputs.push((
                    format!("past_key_values.{layer}.encoder.value"),
                    Tensor::from_array(past_enc_v[layer].clone())
                        .map_err(ort_err)?
                        .into_dyn(),
                ));
            }

            let dec_out = guard.decoder.run(inputs).map_err(ort_err)?;
            let logits = dec_out["logits"]
                .try_extract_array::<f32>()
                .map_err(ort_err)?;
            let vocab = logits.shape()[2];

            // Greedy argmax while forbidding pad_token_id (bad_words_ids = [[65000]]).
            let mut best_id: usize = 0;
            let mut best_val = f32::NEG_INFINITY;
            let pad_id = self.config.pad_token_id as usize;
            let slice = logits.as_slice().context("decoder logits not contiguous")?;
            let row_offset = slice.len() - vocab;
            for (tok_id, &val) in slice[row_offset..].iter().enumerate() {
                if tok_id == pad_id {
                    continue;
                }
                if val > best_val {
                    best_val = val;
                    best_id = tok_id;
                }
            }

            let picked = best_id as i64;
            if picked == self.config.eos_token_id {
                break;
            }
            generated.push(best_id as u32);
            next_token = picked;

            // Update KV cache for the next decoding step.
            for layer in 0..num_layers {
                past_dec_k[layer] = dec_out[format!("present.{layer}.decoder.key").as_str()]
                    .try_extract_array::<f32>()
                    .map_err(ort_err)?
                    .to_owned();
                past_dec_v[layer] = dec_out[format!("present.{layer}.decoder.value").as_str()]
                    .try_extract_array::<f32>()
                    .map_err(ort_err)?
                    .to_owned();
                if step == 0 {
                    past_enc_k[layer] = dec_out[format!("present.{layer}.encoder.key").as_str()]
                        .try_extract_array::<f32>()
                        .map_err(ort_err)?
                        .to_owned();
                    past_enc_v[layer] = dec_out[format!("present.{layer}.encoder.value").as_str()]
                        .try_extract_array::<f32>()
                        .map_err(ort_err)?
                        .to_owned();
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

/// Initializes ONNX Runtime dynamic loader once, reusing the exact `libonnxruntime` bundled
/// alongside `sherpa-onnx` so there is never a duplicate ORT runtime.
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

    // 1) Same directory as executable (packaged app layout).
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let p = dir.join(LIB_NAME);
            if p.exists() {
                return Some(p);
            }
        }
    }

    // 2) Workspace third_party directory (local dev layout).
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

    // 3) Fallback to dynamic linker search path (e.g. Android JNI nativeLibraryDir).
    Some(PathBuf::from(LIB_NAME))
}
