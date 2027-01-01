//! Classification and regression metrics for local ML models and scripts.

use crate::{arg, as_text, numeric_vec, reject_unknown_options};
use arrow::array::{ArrayRef, Float64Array, Int64Array};
use hay_plugin_api::{PluginTable, PluginValue};
use std::collections::BTreeMap;
use std::sync::Arc;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum MetricTask {
    Regression,
    Classification,
}

fn parse_task(value: &str) -> Result<Option<MetricTask>, String> {
    match value.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(None),
        "regression" | "reg" => Ok(Some(MetricTask::Regression)),
        "classification" | "class" | "binary" | "multiclass" => {
            Ok(Some(MetricTask::Classification))
        }
        other => Err(format!(
            "task: unknown value '{other}' (use auto, regression or classification)"
        )),
    }
}

fn all_integer_valued(values: &[f64]) -> bool {
    values.iter().all(|value| {
        value.is_finite()
            && (value - value.round()).abs() <= 1e-12
            && *value >= i64::MIN as f64
            && *value <= i64::MAX as f64
    })
}

fn labels_from(values: &[f64], what: &str) -> Result<Vec<i64>, String> {
    if !all_integer_valued(values) {
        return Err(format!(
            "{what}: classification labels must be finite integer values"
        ));
    }
    Ok(values.iter().map(|value| value.round() as i64).collect())
}

pub(crate) fn infer_task(y_true: &[f64], y_pred: &[f64]) -> MetricTask {
    if all_integer_valued(y_true) && all_integer_valued(y_pred) {
        MetricTask::Classification
    } else {
        MetricTask::Regression
    }
}

pub(crate) fn metrics_dict(
    y_true: &[f64],
    y_pred: &[f64],
    task: Option<MetricTask>,
) -> Result<PluginValue, String> {
    if y_true.is_empty() {
        return Err("metrics: vectors cannot be empty".into());
    }
    if y_true.len() != y_pred.len() {
        return Err(format!(
            "metrics: vectors have different lengths ({} vs {})",
            y_true.len(),
            y_pred.len()
        ));
    }
    if y_true.iter().any(|value| !value.is_finite())
        || y_pred.iter().any(|value| !value.is_finite())
    {
        return Err("metrics: vectors must contain only finite values".into());
    }
    let task = task.unwrap_or_else(|| infer_task(y_true, y_pred));
    match task {
        MetricTask::Regression => {
            let n = y_true.len();
            let mean = y_true.iter().sum::<f64>() / n as f64;
            let mut sse = 0.0;
            let mut sae = 0.0;
            let mut sst = 0.0;
            for (truth, prediction) in y_true.iter().zip(y_pred) {
                let error = truth - prediction;
                sse += error * error;
                sae += error.abs();
                sst += (truth - mean).powi(2);
            }
            let mse = sse / n as f64;
            let r2 = if sst <= 1e-12 {
                if sse <= 1e-12 {
                    1.0
                } else {
                    0.0
                }
            } else {
                1.0 - sse / sst
            };
            Ok(PluginValue::dict(vec![
                ("task", PluginValue::Text("regression".into())),
                ("n", PluginValue::Int(n as i64)),
                ("mse", PluginValue::Float(mse)),
                ("rmse", PluginValue::Float(mse.sqrt())),
                ("mae", PluginValue::Float(sae / n as f64)),
                ("r2", PluginValue::Float(r2)),
                ("backend", PluginValue::Text("builtin-metrics".into())),
            ]))
        }
        MetricTask::Classification => {
            let truth = labels_from(y_true, "metrics.y_true")?;
            let predicted = labels_from(y_pred, "metrics.y_pred")?;
            let mut labels = truth.clone();
            labels.extend(predicted.iter().copied());
            labels.sort_unstable();
            labels.dedup();
            let n_classes = labels.len();
            let index_of = |label: i64| labels.binary_search(&label).expect("label exists");
            let mut confusion = vec![vec![0i64; n_classes]; n_classes];
            let mut correct = 0i64;
            for (actual, forecast) in truth.iter().zip(&predicted) {
                let actual_index = index_of(*actual);
                let forecast_index = index_of(*forecast);
                confusion[actual_index][forecast_index] += 1;
                if actual == forecast {
                    correct += 1;
                }
            }
            let n = truth.len() as f64;
            let accuracy = correct as f64 / n;
            let mut precision = Vec::with_capacity(n_classes);
            let mut recall = Vec::with_capacity(n_classes);
            let mut f1 = Vec::with_capacity(n_classes);
            let mut support = Vec::with_capacity(n_classes);
            for class_index in 0..n_classes {
                let tp = confusion[class_index][class_index] as f64;
                let predicted_total: i64 =
                    (0..n_classes).map(|row| confusion[row][class_index]).sum();
                let actual_total: i64 = confusion[class_index].iter().sum();
                let p = if predicted_total > 0 {
                    tp / predicted_total as f64
                } else {
                    0.0
                };
                let r = if actual_total > 0 {
                    tp / actual_total as f64
                } else {
                    0.0
                };
                let f = if p + r > 0.0 {
                    2.0 * p * r / (p + r)
                } else {
                    0.0
                };
                precision.push(p);
                recall.push(r);
                f1.push(f);
                support.push(actual_total);
            }
            let macro_p = precision.iter().sum::<f64>() / n_classes as f64;
            let macro_r = recall.iter().sum::<f64>() / n_classes as f64;
            let macro_f = f1.iter().sum::<f64>() / n_classes as f64;
            let per_class = PluginTable::try_new(vec![
                (
                    "label".into(),
                    Arc::new(Int64Array::from(labels.clone())) as ArrayRef,
                ),
                (
                    "support".into(),
                    Arc::new(Int64Array::from(support)) as ArrayRef,
                ),
                (
                    "precision".into(),
                    Arc::new(Float64Array::from(precision)) as ArrayRef,
                ),
                (
                    "recall".into(),
                    Arc::new(Float64Array::from(recall)) as ArrayRef,
                ),
                ("f1".into(), Arc::new(Float64Array::from(f1)) as ArrayRef),
            ])
            .map_err(|error| format!("metrics: {error}"))?;
            let confusion_value =
                PluginValue::List(confusion.into_iter().map(PluginValue::int_array).collect());
            Ok(PluginValue::dict(vec![
                ("task", PluginValue::Text("classification".into())),
                ("n", PluginValue::Int(truth.len() as i64)),
                ("accuracy", PluginValue::Float(accuracy)),
                ("precision_macro", PluginValue::Float(macro_p)),
                ("recall_macro", PluginValue::Float(macro_r)),
                ("f1_macro", PluginValue::Float(macro_f)),
                ("labels", PluginValue::int_array(labels)),
                ("confusion", confusion_value),
                ("per_class", PluginValue::Table(per_class)),
                ("backend", PluginValue::Text("builtin-metrics".into())),
            ]))
        }
    }
}

pub(crate) fn handle_metrics(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["task"])?;
    let y_true = numeric_vec(arg(args, 0, "y_true")?, "y_true")?;
    let y_pred = numeric_vec(arg(args, 1, "y_pred")?, "y_pred")?;
    let task = match options.get("task") {
        None | Some(PluginValue::Nil) => None,
        Some(value) => parse_task(as_text(value, "task")?)?,
    };
    metrics_dict(&y_true, &y_pred, task)
}
