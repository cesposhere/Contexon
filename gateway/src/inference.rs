use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::Tensor;
use thiserror::Error;
use tokenizers::{PaddingParams, Tokenizer, TruncationParams};

use crate::config::InferenceConfig;

#[derive(Debug, Error)]
pub enum InferenceError {
    #[error("ONNX Runtime error: {0}")]
    Ort(#[from] ort::Error),
    #[error("tokenizer error: {0}")]
    Tokenizer(String),
}

pub struct InferenceEngine {
    session: Session,
    tokenizer: Tokenizer,
}

fn build_session(cfg: &InferenceConfig) -> ort::Result<Session> {
    let env = ort::init().build()?;
    let session = Session::builder(&env)?
        .with_optimization_level(GraphOptimizationLevel::Level3)?
        .with_intra_threads(cfg.intra_op_threads)?
        .with_inter_threads(cfg.inter_op_threads)?
        .commit_from_file(&cfg.model_path)?;
    Ok(session)
}

impl InferenceEngine {
    pub fn new(cfg: &InferenceConfig) -> Result<Self, InferenceError> {
        let session = build_session(cfg)?;

        let mut tokenizer = Tokenizer::from_file(&cfg.tokenizer_path)
            .map_err(|e| InferenceError::Tokenizer(e.to_string()))?;
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length: cfg.max_seq_len,
                ..Default::default()
            }))
            .map_err(|e| InferenceError::Tokenizer(e.to_string()))?;
        tokenizer.with_padding(Some(PaddingParams::default()));

        Ok(Self { session, tokenizer })
    }

    pub fn embed_batch(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>, InferenceError> {
        if texts.is_empty() {
            return Ok(vec![]);
        }

        let encodings = self
            .tokenizer
            .encode_batch(texts.to_vec(), true)
            .map_err(|e| InferenceError::Tokenizer(e.to_string()))?;

        let batch_size = encodings.len();
        let seq_len = encodings[0].len();
        let total = batch_size * seq_len;

        let mut input_ids = Vec::with_capacity(total);
        let mut attention_mask = Vec::with_capacity(total);
        let mut token_type_ids = Vec::with_capacity(total);

        for encoding in &encodings {
            input_ids.extend(encoding.get_ids().iter().map(|&id| id as i64));
            attention_mask.extend(encoding.get_attention_mask().iter().map(|&m| m as i64));
            token_type_ids.extend(encoding.get_type_ids().iter().map(|&t| t as i64));
        }

        let input_shape = [batch_size, seq_len];
        let input_ids_tensor = Tensor::from_array((input_shape, input_ids.into_boxed_slice()))?;
        let attention_mask_tensor =
            Tensor::from_array((input_shape, attention_mask.clone().into_boxed_slice()))?;
        let token_type_ids_tensor =
            Tensor::from_array((input_shape, token_type_ids.into_boxed_slice()))?;

        let outputs = self.session.run(ort::inputs![
            "input_ids" => input_ids_tensor,
            "attention_mask" => attention_mask_tensor,
            "token_type_ids" => token_type_ids_tensor,
        ])?;

        let (out_shape, data) = outputs[0].try_extract_tensor::<f32>()?;
        let out_seq_len = out_shape[1] as usize;
        let hidden_size = out_shape[2] as usize;
        let valid_seq_len = seq_len.min(out_seq_len);

        let mut results = Vec::with_capacity(batch_size);
        for b in 0..batch_size {
            let mut embedding = vec![0.0_f32; hidden_size];
            let mut mask_sum = 0.0_f32;
            let mask_base = b * seq_len;
            let data_base = b * out_seq_len * hidden_size;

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

            if mask_sum > 0.0 {
                for val in &mut embedding {
                    *val /= mask_sum;
                }
            }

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
