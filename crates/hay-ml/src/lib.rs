//! Local, offline AI primitives plugin for Hayashi.
//!
//! This crate is deliberately independent of Hayashi internals, Greeners and
//! Frenchrs. It depends only on `hay-plugin-api` and Arrow arrays, performs no
//! network access, filesystem access or model download, and is small enough to
//! compile into the official static/WASM hosts.
//!
//! Namespace: `ml`. Current primitives:
//! - `embed`, `embed_table`, `tokenize`, `cosine` — deterministic hashed text
//!   embeddings for local search and feature engineering;
//! - `standardize`/`scale`, `scaler_fit`, `scaler_apply` — numeric
//!   standardisation;
//! - `metrics` — classification and regression metrics;
//! - `mlp_train`, `mlp_predict`, `mlp_info` — a tiny deterministic pure-Rust
//!   MLP for regression and binary classification;
//! - `knn_train`, `knn_predict`, `knn_info`, `knn_score`, `knn_export`,
//!   `knn_import` — k-nearest-neighbours models backed by smartcore;
//! - `tree_train`, `tree_predict`, `tree_info`, `forest_train`,
//!   `forest_predict`, `forest_info` — decision trees and random forests;
//! - `info` — plugin/backends metadata.

use arrow::array::{Array, Float64Array, Int64Array, StringArray};
use hay_plugin_api::{Plugin, PluginError, PluginModel, PluginTable, PluginValue};
use std::collections::BTreeMap;

mod embed;
mod metrics;
mod mlp;
mod scale;
mod smartcore_knn;
mod trees;

/// Local ML in-process plugin.
#[derive(Default)]
pub struct MlPlugin;

impl MlPlugin {
    pub fn new() -> Self {
        Self
    }
}

impl Plugin for MlPlugin {
    fn name(&self) -> &str {
        "ml"
    }

    fn version(&self) -> &str {
        env!("CARGO_PKG_VERSION")
    }

    fn description(&self) -> Option<&str> {
        Some("Local offline ML: embeddings, scaling, metrics, MLP, KNN, trees and forests")
    }

    fn clone_box(&self) -> Option<Box<dyn Plugin>> {
        Some(Box::new(Self))
    }

    fn call(&mut self, func: &str, args: &[PluginValue]) -> Result<PluginValue, PluginError> {
        self.call_with_options(func, args, &BTreeMap::new())
    }

    fn call_with_options(
        &mut self,
        func: &str,
        args: &[PluginValue],
        options: &BTreeMap<String, PluginValue>,
    ) -> Result<PluginValue, PluginError> {
        let result = match func {
            "info" => handle_info(options),
            "embed" => embed::handle_embed(args, options),
            "embed_table" => embed::handle_embed_table(args, options),
            "tokenize" => embed::handle_tokenize(args, options),
            "cosine" => embed::handle_cosine(args, options),
            "standardize" | "scale" => scale::handle_standardize(args, options),
            "scaler_fit" => scale::handle_scaler_fit(args, options),
            "scaler_apply" => scale::handle_scaler_apply(args, options),
            "metrics" => metrics::handle_metrics(args, options),
            "mlp_train" => mlp::handle_mlp_train(args, options),
            "mlp_predict" => mlp::handle_mlp_predict(args, options),
            "mlp_info" => mlp::handle_mlp_info(args, options),
            "knn_train" => smartcore_knn::handle_knn_train(args, options),
            "knn_predict" => smartcore_knn::handle_knn_predict(args, options),
            "knn_info" => smartcore_knn::handle_knn_info(args, options),
            "knn_score" => smartcore_knn::handle_knn_score(args, options),
            "knn_export" => smartcore_knn::handle_knn_export(args, options),
            "knn_import" => smartcore_knn::handle_knn_import(args, options),
            "tree_train" => trees::handle_tree_train(args, options),
            "tree_predict" => trees::handle_tree_predict(args, options),
            "tree_info" => trees::handle_tree_info(args, options),
            "tree_export" => trees::handle_tree_export(args, options),
            "tree_import" => trees::handle_tree_import(args, options),
            "forest_train" => trees::handle_forest_train(args, options),
            "forest_predict" => trees::handle_forest_predict(args, options),
            "forest_info" => trees::handle_forest_info(args, options),
            "forest_export" => trees::handle_forest_export(args, options),
            "forest_import" => trees::handle_forest_import(args, options),
            other => Err(format!("unknown function '{other}'")),
        };
        result.map_err(PluginError::new)
    }
}

fn handle_info(options: &BTreeMap<String, PluginValue>) -> Result<PluginValue, String> {
    reject_unknown_options(options, &[])?;
    Ok(PluginValue::dict(vec![
        ("plugin", PluginValue::Text("hay-ml".into())),
        ("namespace", PluginValue::Text("ml".into())),
        (
            "version",
            PluginValue::Text(env!("CARGO_PKG_VERSION").into()),
        ),
        (
            "description",
            PluginValue::Text(
                "Local offline ML: embeddings, scaling, metrics, MLP, KNN, trees and forests"
                    .into(),
            ),
        ),
        ("pure_rust", PluginValue::Bool(true)),
        ("offline", PluginValue::Bool(true)),
        (
            "backends",
            PluginValue::string_array(vec![
                "smartcore".into(),
                "builtin-embedding".into(),
                "builtin-mlp".into(),
                "builtin-metrics".into(),
                "builtin-scaler".into(),
            ]),
        ),
        (
            "functions",
            PluginValue::string_array(vec![
                "info".into(),
                "embed".into(),
                "embed_table".into(),
                "tokenize".into(),
                "cosine".into(),
                "standardize".into(),
                "scale".into(),
                "scaler_fit".into(),
                "scaler_apply".into(),
                "metrics".into(),
                "mlp_train".into(),
                "mlp_predict".into(),
                "mlp_info".into(),
                "knn_train".into(),
                "knn_predict".into(),
                "knn_info".into(),
                "knn_score".into(),
                "knn_export".into(),
                "knn_import".into(),
                "tree_train".into(),
                "tree_predict".into(),
                "tree_info".into(),
                "tree_export".into(),
                "tree_import".into(),
                "forest_train".into(),
                "forest_predict".into(),
                "forest_info".into(),
                "forest_export".into(),
                "forest_import".into(),
            ]),
        ),
    ]))
}

pub(crate) fn dict_field<'a>(value: &'a PluginValue, key: &str) -> Result<&'a PluginValue, String> {
    value
        .as_dict()
        .ok_or_else(|| "expected a dict".to_string())?
        .get(key)
        .ok_or_else(|| format!("missing field '{key}'"))
}

pub(crate) fn arg<'a>(
    args: &'a [PluginValue],
    index: usize,
    name: &str,
) -> Result<&'a PluginValue, String> {
    args.get(index)
        .ok_or_else(|| format!("missing argument '{name}'"))
}

pub(crate) fn as_text<'a>(value: &'a PluginValue, what: &str) -> Result<&'a str, String> {
    value
        .as_str()
        .ok_or_else(|| format!("{what}: expected a string"))
}

pub(crate) fn reject_unknown_options(
    options: &BTreeMap<String, PluginValue>,
    allowed: &[&str],
) -> Result<(), String> {
    for key in options.keys() {
        if !allowed.iter().any(|allowed_key| *allowed_key == key) {
            return Err(format!("unknown option '{key}'"));
        }
    }
    Ok(())
}

pub(crate) fn option_usize(
    options: &BTreeMap<String, PluginValue>,
    key: &str,
    default: usize,
) -> Result<usize, String> {
    match options.get(key) {
        None | Some(PluginValue::Nil) => Ok(default),
        Some(PluginValue::Int(value)) if *value >= 0 => Ok(*value as usize),
        Some(PluginValue::Float(value)) if value.is_finite() && *value >= 0.0 => {
            Ok(*value as usize)
        }
        Some(_) => Err(format!("option '{key}' must be a non-negative integer")),
    }
}

pub(crate) fn option_u64(
    options: &BTreeMap<String, PluginValue>,
    key: &str,
    default: u64,
) -> Result<u64, String> {
    match options.get(key) {
        None | Some(PluginValue::Nil) => Ok(default),
        Some(PluginValue::Int(value)) if *value >= 0 => Ok(*value as u64),
        Some(PluginValue::Float(value)) if value.is_finite() && *value >= 0.0 => Ok(*value as u64),
        Some(_) => Err(format!("option '{key}' must be a non-negative integer")),
    }
}

pub(crate) fn option_f64(
    options: &BTreeMap<String, PluginValue>,
    key: &str,
    default: f64,
) -> Result<f64, String> {
    match options.get(key) {
        None | Some(PluginValue::Nil) => Ok(default),
        Some(value) => value
            .as_f64()
            .ok_or_else(|| format!("option '{key}' must be numeric")),
    }
}

pub(crate) fn option_text(
    options: &BTreeMap<String, PluginValue>,
    key: &str,
    default: &str,
) -> Result<String, String> {
    match options.get(key) {
        None | Some(PluginValue::Nil) => Ok(default.to_string()),
        Some(value) => value
            .as_str()
            .map(str::to_string)
            .ok_or_else(|| format!("option '{key}' must be a string")),
    }
}

pub(crate) fn option_bool(
    options: &BTreeMap<String, PluginValue>,
    key: &str,
    default: bool,
) -> Result<bool, String> {
    match options.get(key) {
        None | Some(PluginValue::Nil) => Ok(default),
        Some(PluginValue::Bool(value)) => Ok(*value),
        Some(_) => Err(format!("option '{key}' must be true or false")),
    }
}

fn unwrap_series_values(value: &PluginValue) -> &PluginValue {
    if let PluginValue::Dict(map) = value {
        if let Some(values) = map.get("values") {
            return unwrap_series_values(values);
        }
    }
    value
}

pub(crate) fn numeric_vec(value: &PluginValue, what: &str) -> Result<Vec<f64>, String> {
    unwrap_series_values(value)
        .to_f64_vec()
        .map_err(|error| format!("{what}: {error}"))
}

pub(crate) fn string_list(value: &PluginValue, what: &str) -> Result<Vec<String>, String> {
    match unwrap_series_values(value) {
        PluginValue::Array(array) => {
            if let Some(strings) = array.as_any().downcast_ref::<StringArray>() {
                Ok((0..strings.len())
                    .map(|index| {
                        if strings.is_null(index) {
                            String::new()
                        } else {
                            strings.value(index).to_string()
                        }
                    })
                    .collect())
            } else {
                Err(format!(
                    "{what}: expected a list of strings, got Arrow type {:?}",
                    array.data_type()
                ))
            }
        }
        PluginValue::List(items) => items
            .iter()
            .map(|item| {
                item.as_str()
                    .map(str::to_string)
                    .ok_or_else(|| format!("{what}: expected a list of strings"))
            })
            .collect(),
        PluginValue::Text(text) => Ok(text
            .split(',')
            .map(str::trim)
            .filter(|part| !part.is_empty())
            .map(str::to_string)
            .collect()),
        _ => Err(format!(
            "{what}: expected a list of strings (or comma-separated names)"
        )),
    }
}

pub(crate) fn numeric_column(table: &PluginTable, name: &str) -> Result<Vec<f64>, String> {
    let column = table
        .column(name)
        .ok_or_else(|| format!("column '{name}' not found in DataFrame"))?;
    if let Some(values) = column.as_any().downcast_ref::<Float64Array>() {
        return Ok((0..values.len())
            .map(|index| {
                if values.is_null(index) {
                    f64::NAN
                } else {
                    values.value(index)
                }
            })
            .collect());
    }
    if let Some(values) = column.as_any().downcast_ref::<Int64Array>() {
        return Ok((0..values.len())
            .map(|index| {
                if values.is_null(index) {
                    f64::NAN
                } else {
                    values.value(index) as f64
                }
            })
            .collect());
    }
    Err(format!(
        "column '{name}' must be numeric (Arrow type {:?})",
        column.data_type()
    ))
}

#[allow(dead_code)]
fn _model_extras_roundtrip_marker(_: &PluginModel) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn helper_parses_comma_separated_names() {
        let names = string_list(&PluginValue::Text("x1, x2,,x3".into()), "columns").unwrap();
        assert_eq!(names, vec!["x1", "x2", "x3"]);
    }

    #[test]
    fn helper_parses_numeric_lists() {
        let values = numeric_vec(&PluginValue::float_array(vec![1.0, 2.5]), "v").unwrap();
        assert_eq!(values, vec![1.0, 2.5]);
    }
}
