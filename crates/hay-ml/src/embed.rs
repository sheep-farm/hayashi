//! Deterministic, offline text embeddings and similarity.
//!
//! This is feature hashing over lowercase word tokens (and optionally adjacent
//! token bigrams): no model file, network access or random state is involved.
//! The output is L2-normalised, so `cosine` is directly comparable across
//! texts.

use arrow::array::{Array, StringArray};
use hay_plugin_api::{PluginTable, PluginValue};
use std::collections::BTreeMap;

use crate::{arg, as_text, option_bool, option_text, option_usize, reject_unknown_options};

const MAX_DIMS: usize = 4096;

pub(crate) fn tokenize(text: &str) -> Vec<String> {
    text.split(|ch: char| !ch.is_alphanumeric())
        .filter(|part| !part.is_empty())
        .map(|part| part.to_lowercase())
        .collect()
}

/// FNV-1a 64-bit: small, deterministic and stable across Rust versions.
fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn hashed_counts(text: &str, dims: usize, ngrams: usize) -> Vec<f64> {
    let tokens = tokenize(text);
    let mut out = vec![0.0_f64; dims];
    if tokens.is_empty() {
        return out;
    }
    let mut features: Vec<String> = tokens.clone();
    if ngrams >= 2 {
        for pair in tokens.windows(2) {
            features.push(format!("{} {}", pair[0], pair[1]));
        }
    }
    for feature in &features {
        let hash = fnv1a(feature.as_bytes());
        // One bit chooses the signed bucket; the remaining bits choose the index.
        let index = ((hash >> 1) % dims as u64) as usize;
        let sign = if hash & 1 == 0 { 1.0 } else { -1.0 };
        out[index] += sign;
    }
    out
}

pub(crate) fn embed_text(text: &str, dims: usize, ngrams: usize) -> Vec<f64> {
    let mut out = hashed_counts(text, dims, ngrams);
    let norm = out.iter().map(|value| value * value).sum::<f64>().sqrt();
    if norm > 0.0 {
        for value in &mut out {
            *value /= norm;
        }
    }
    out
}

fn embedding_options(options: &BTreeMap<String, PluginValue>) -> Result<(usize, usize), String> {
    let dims = option_usize(options, "dims", 64)?;
    if dims == 0 || dims > MAX_DIMS {
        return Err(format!("dims must be between 1 and {MAX_DIMS}"));
    }
    let ngrams = option_usize(options, "ngrams", 2)?;
    if !(1..=2).contains(&ngrams) {
        return Err("ngrams must be 1 or 2".into());
    }
    Ok((dims, ngrams))
}

pub(crate) fn handle_tokenize(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &[])?;
    let text = as_text(arg(args, 0, "text")?, "text")?;
    Ok(PluginValue::string_array(tokenize(text)))
}

pub(crate) fn handle_embed(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["dims", "ngrams"])?;
    let text = arg(args, 0, "text")?;
    let text = as_text(text, "text")?;
    let (dims, ngrams) = embedding_options(options)?;
    Ok(PluginValue::float_array(embed_text(text, dims, ngrams)))
}

pub(crate) fn handle_embed_table(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["dims", "ngrams", "prefix", "normalize"])?;
    let table = args
        .first()
        .ok_or_else(|| "embed_table: missing table argument".to_string())?
        .as_table()
        .ok_or_else(|| "embed_table: first argument must be a DataFrame/table".to_string())?;
    let column_name = as_text(arg(args, 1, "text column")?, "text column")?;
    let (dims, ngrams) = embedding_options(options)?;
    let prefix = option_text(options, "prefix", "emb")?;
    if prefix.is_empty() {
        return Err("embed_table: prefix cannot be empty".into());
    }
    let normalize = option_bool(options, "normalize", true)?;
    let values = table
        .column(column_name)
        .ok_or_else(|| format!("embed_table: column '{column_name}' not found"))?;
    let strings = values
        .as_any()
        .downcast_ref::<StringArray>()
        .ok_or_else(|| {
            format!(
                "embed_table: column '{column_name}' must be a string column (Arrow type {:?})",
                values.data_type()
            )
        })?;
    let rows = strings.len();
    let mut columns: Vec<(String, Vec<f64>)> = (0..dims)
        .map(|dim| (format!("{prefix}_{dim}"), vec![0.0; rows]))
        .collect();
    let texts: Vec<&str> = (0..rows)
        .map(|row| {
            if strings.is_null(row) {
                ""
            } else {
                strings.value(row)
            }
        })
        .collect();
    for (row, text) in texts.iter().enumerate() {
        let vector = if normalize {
            embed_text(text, dims, ngrams)
        } else {
            hashed_counts(text, dims, ngrams)
        };
        for (dim, (_, column)) in columns.iter_mut().enumerate() {
            column[row] = vector[dim];
        }
    }
    let table = PluginTable::from_f64_columns(columns).map_err(|error| error.to_string())?;
    Ok(PluginValue::Table(table))
}

pub(crate) fn handle_cosine(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &[])?;
    let left = crate::numeric_vec(arg(args, 0, "a")?, "a")?;
    let right = crate::numeric_vec(arg(args, 1, "b")?, "b")?;
    if left.len() != right.len() {
        return Err(format!(
            "cosine: vectors have different lengths ({} vs {})",
            left.len(),
            right.len()
        ));
    }
    if left.is_empty() {
        return Err("cosine: vectors cannot be empty".into());
    }
    if left.iter().any(|value| !value.is_finite()) || right.iter().any(|value| !value.is_finite()) {
        return Err("cosine: vectors must contain only finite values".into());
    }
    let dot: f64 = left.iter().zip(&right).map(|(a, b)| a * b).sum();
    let norm_left = left.iter().map(|v| v * v).sum::<f64>().sqrt();
    let norm_right = right.iter().map(|v| v * v).sum::<f64>().sqrt();
    if norm_left == 0.0 || norm_right == 0.0 {
        return Ok(PluginValue::Float(0.0));
    }
    Ok(PluginValue::Float(
        (dot / (norm_left * norm_right)).clamp(-1.0, 1.0),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokens_are_lowercase_and_split_on_punctuation() {
        assert_eq!(tokenize("Hello, WORLD! 42"), vec!["hello", "world", "42"]);
    }

    #[test]
    fn embeddings_are_deterministic_and_normalised() {
        let first = embed_text("local ML in Hayashi", 16, 2);
        let second = embed_text("local ML in Hayashi", 16, 2);
        assert_eq!(first, second);
        assert_eq!(first.len(), 16);
        let norm = first.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!((norm - 1.0).abs() < 1e-12, "norm={norm}");
        let zero = embed_text("", 16, 2);
        assert!(zero.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn cosine_matches_identical_and_distinct_texts() {
        let a = embed_text("portfolio risk", 32, 2);
        let b = embed_text("portfolio risk", 32, 2);
        let c = embed_text("completely different words", 32, 2);
        let same: f64 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        let other: f64 = a.iter().zip(&c).map(|(x, y)| x * y).sum();
        assert!((same - 1.0).abs() < 1e-12);
        assert!(other.abs() < 0.5);
    }
}
