//! inference.rs -- The Built-In Mini-Brain (Local ONNX Engine)
//!
//! What it does: Loads the quantized `all-MiniLM-L6-v2` AI model using ONNX
//! Runtime on the CPU. It chops sentences into tokens (word pieces), runs
//! neural network math on batched tensors, and outputs an embedding (a unit
//! vector of 384 floats representing the sentence's meaning).
//!
//! Why it matters: Gives Contexon the ability to understand sentence meaning
//! locally in ~15 ms with zero external network calls.
//!
//! Mechanics: `InferenceEngine` directly owns both `ort::Session` and
//! `tokenizers::Tokenizer` (no Mutex) and runs exclusively inside the dynamic
//! micro-batcher's `spawn_blocking` worker to amortize FFI overhead across
//! `[batch_size, seq_len]` batches.

use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::Tensor;
use thiserror::Error;
use tokenizers::{PaddingParams, Tokenizer, TruncationParams};

use crate::config::InferenceConfig;

/// Errors returned by ONNX Runtime initialization, tokenization, or inference.
#[derive(Debug, Error)]
pub enum InferenceError {
    #[error("ONNX Runtime error: {0}")]
    Ort(#[from] ort::Error),
    #[error("tokenizer error: {0}")]
    Tokenizer(String),
}

/// Owns the compiled ONNX Runtime session and configured Hugging Face tokenizer.
pub struct InferenceEngine {
    session: Session,
    tokenizer: Tokenizer,
}

/// Initializes the ONNX Runtime environment and builds an optimized CPU session.
///
/// Wrapped in a dedicated helper returning `ort::Result<Session>` so `ort::Error<R>`
/// builder errors collapse into `ort::Error` via `?`.
fn build_session(cfg: &InferenceConfig) -> ort::Result<Session> {
    // Initialize the explicit ONNX Runtime environment required by ort 2.0.0-rc.14+.
    let env = ort::init().build()?;

    // Enable Level3 graph optimizations (operator fusion/layout transforms) and bind
    // intra-op / inter-op thread pools to match the configured CPU topology.
    let session = Session::builder(&env)?
        .with_optimization_level(GraphOptimizationLevel::Level3)?
        .with_intra_threads(cfg.intra_op_threads)?
        .with_inter_threads(cfg.inter_op_threads)?
        .commit_from_file(&cfg.model_path)?;
    Ok(session)
}

impl InferenceEngine {
    /// Loads the ONNX model and tokenizer, enabling both truncation and batch padding.
    pub fn new(cfg: &InferenceConfig) -> Result<Self, InferenceError> {
        let session = build_session(cfg)?;

        // Load tokenizer.json and clamp sequences at `max_seq_len` so inputs fit model bounds.
        let mut tokenizer = Tokenizer::from_file(&cfg.tokenizer_path)
            .map_err(|e| InferenceError::Tokenizer(e.to_string()))?;
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length: cfg.max_seq_len,
                ..Default::default()
            }))
            .map_err(|e| InferenceError::Tokenizer(e.to_string()))?;

        // Enable default right-padding so `encode_batch` aligns every item in a batch
        // to the longest sequence length in that batch for rectangular tensor construction.
        tokenizer.with_padding(Some(PaddingParams::default()));

        Ok(Self { session, tokenizer })
    }

    /// Encodes a batch of texts into L2-normalized 384-dimensional sentence embeddings.
    pub fn embed_batch(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>, InferenceError> {
        if texts.is_empty() {
            return Ok(vec![]);
        }

        // Tokenize all texts in one call, adding `[CLS]`/`[SEP]` special tokens and padding
        // shorter sequences with attention_mask = 0 so padded positions are ignored in pooling.
        let encodings = self
            .tokenizer
            .encode_batch(texts.to_vec(), true)
            .map_err(|e| InferenceError::Tokenizer(e.to_string()))?;

        let batch_size = encodings.len();
        let seq_len = encodings[0].len();
        let total = batch_size * seq_len;

        // Flatten per-sequence u32 vectors into contiguous row-major `i64` buffers of
        // shape `[batch_size, seq_len]` expected by the ONNX model's input nodes.
        let mut input_ids = Vec::with_capacity(total);
        let mut attention_mask = Vec::with_capacity(total);
        let mut token_type_ids = Vec::with_capacity(total);

        for encoding in &encodings {
            input_ids.extend(encoding.get_ids().iter().map(|&id| id as i64));
            attention_mask.extend(encoding.get_attention_mask().iter().map(|&m| m as i64));
            token_type_ids.extend(encoding.get_type_ids().iter().map(|&t| t as i64));
        }

        // Construct owned ONNX tensors; keep a clone of `attention_mask` for mean pooling
        // after `attention_mask_tensor` moves into `session.run`.
        let input_shape = [batch_size, seq_len];
        let input_ids_tensor = Tensor::from_array((input_shape, input_ids.into_boxed_slice()))?;
        let attention_mask_tensor =
            Tensor::from_array((input_shape, attention_mask.clone().into_boxed_slice()))?;
        let token_type_ids_tensor =
            Tensor::from_array((input_shape, token_type_ids.into_boxed_slice()))?;

        // Execute the batched forward pass; output[0] is `last_hidden_state` with shape
        // `[batch_size, seq_len, hidden_size]` (hidden_size = 384 for MiniLM-L6-v2).
        let outputs = self.session.run(ort::inputs![
            "input_ids" => input_ids_tensor,
            "attention_mask" => attention_mask_tensor,
            "token_type_ids" => token_type_ids_tensor,
        ])?;

        let (out_shape, data) = outputs[0].try_extract_tensor::<f32>()?;
        let out_seq_len = out_shape[1] as usize;
        let hidden_size = out_shape[2] as usize;
        let valid_seq_len = seq_len.min(out_seq_len);

        // Compute attention-masked mean pooling followed by L2 normalization for each
        // item in the batch so cosine similarity reduces to a simple dot product.
        let mut results = Vec::with_capacity(batch_size);
        for b in 0..batch_size {
            let mut embedding = vec![0.0_f32; hidden_size];
            let mut mask_sum = 0.0_f32;
            let mask_base = b * seq_len;
            let data_base = b * out_seq_len * hidden_size;

            // Accumulate hidden states only across non-padding tokens (mask != 0).
            for t in 0..valid_seq_len {
                let mask = attention_mask[mask_base + t];
                if mask == 0 {
                    continue;
                }
                let weight = mask as f32;
                mask_sum += weight;
                let offset = data_base + t * hidden_size;
                for (acc, &val) in embedding
                    .iter_mut()
                    .zip(&data[offset..offset + hidden_size])
                {
                    *acc += val * weight;
                }
            }

            // Divide by total active token weight to obtain the mean token representation.
            if mask_sum > 0.0 {
                for val in &mut embedding {
                    *val /= mask_sum;
                }
            }

            // L2-normalize to unit length, guarding against zero-norm vectors.
            let norm: f32 = embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
            if norm > 0.0 {
                for val in &mut embedding {
                    *val /= norm;
                }
            }

            results.push(embedding);
        }

        Ok(results)
    }
}
