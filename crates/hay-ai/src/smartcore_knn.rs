//! K-nearest-neighbours models backed by the crates.io `smartcore` crate.
//!
//! This module is intentionally thin: Hayashi's neutral values/tables are
//! translated to smartcore's `DenseMatrix`/vectors, the third-party model is
//! trained and evaluated inside smartcore, and the opaque handle travels back
//! to the language as a `PluginObject`. No smartcore type leaks into the core
//! or into `hay-plugin-api`.

use hay_plugin_api::{PluginObject, PluginTable, PluginValue};
use smartcore::algorithm::neighbour::KNNAlgorithmName;
use smartcore::linalg::basic::matrix::DenseMatrix;
use smartcore::metrics::distance::euclidian::Euclidian;
use smartcore::neighbors::knn_classifier::{KNNClassifier, KNNClassifierParameters};
use smartcore::neighbors::knn_regressor::{KNNRegressor, KNNRegressorParameters};
use smartcore::neighbors::KNNWeightFunction;
use std::collections::BTreeMap;

use crate::{
    arg, as_text, numeric_column, option_text, option_usize, reject_unknown_options, string_list,
};

type ClassifierModel = KNNClassifier<f64, i64, DenseMatrix<f64>, Vec<i64>, Euclidian<f64>>;
type RegressorModel = KNNRegressor<f64, f64, DenseMatrix<f64>, Vec<f64>, Euclidian<f64>>;

#[derive(Clone, Copy, PartialEq, Eq)]
enum KnnTask {
    Regression,
    Classification,
}

impl KnnTask {
    fn as_str(self) -> &'static str {
        match self {
            Self::Regression => "regression",
            Self::Classification => "classification",
        }
    }

    fn parse(value: &str) -> Result<Option<Self>, String> {
        match value.to_ascii_lowercase().as_str() {
            "auto" => Ok(None),
            "regression" | "reg" => Ok(Some(Self::Regression)),
            "classification" | "class" | "multiclass" | "binary" => Ok(Some(Self::Classification)),
            other => Err(format!(
                "knn_train: task '{other}' unknown (use auto, regression or classification)"
            )),
        }
    }
}

enum KnnModel {
    Classifier(ClassifierModel),
    Regressor(RegressorModel),
}

struct KnnHandle {
    feature_names: Vec<String>,
    task: KnnTask,
    k: usize,
    weight: String,
    algorithm: String,
    classes: Vec<i64>,
    n_train: usize,
    model: KnnModel,
}

fn weight_option(options: &BTreeMap<String, PluginValue>) -> Result<String, String> {
    let value = option_text(options, "weight", "uniform")?.to_ascii_lowercase();
    match value.as_str() {
        "uniform" | "distance" => Ok(value),
        other => Err(format!(
            "knn_train: weight '{other}' unknown (use uniform or distance)"
        )),
    }
}

fn algorithm_option(options: &BTreeMap<String, PluginValue>) -> Result<String, String> {
    let value = option_text(options, "algorithm", "covertree")?.to_ascii_lowercase();
    match value.as_str() {
        "covertree" | "cover_tree" | "linear" | "linearsearch" | "linear_search" => Ok(value),
        other => Err(format!(
            "knn_train: algorithm '{other}' unknown (use covertree or linear)"
        )),
    }
}

fn feature_columns(table: &PluginTable, feature_names: &[String]) -> Result<Vec<Vec<f64>>, String> {
    let mut columns = Vec::with_capacity(feature_names.len());
    for name in feature_names {
        let column = numeric_column(table, name)?;
        if column.iter().any(|value| !value.is_finite()) {
            return Err(format!(
                "knn: feature column '{name}' contains non-finite values"
            ));
        }
        columns.push(column);
    }
    Ok(columns)
}

fn matrix_from_columns(columns: &[Vec<f64>], rows: usize) -> Result<DenseMatrix<f64>, String> {
    let mut data = Vec::with_capacity(rows * columns.len());
    for row in 0..rows {
        for column in columns {
            data.push(column[row]);
        }
    }
    DenseMatrix::new(rows, columns.len(), data, false)
        .map_err(|error| format!("knn: could not build smartcore matrix: {error}"))
}

fn classification_labels(y: &[f64]) -> Result<Vec<i64>, String> {
    let mut labels = Vec::with_capacity(y.len());
    for &value in y {
        if !value.is_finite()
            || (value - value.round()).abs() > 1e-12
            || !(i64::MIN as f64..=i64::MAX as f64).contains(&value)
        {
            return Err("knn_train: classification requires integer-valued finite y labels".into());
        }
        labels.push(value.round() as i64);
    }
    Ok(labels)
}

fn params_for_classifier(
    k: usize,
    weight: &str,
    algorithm: &str,
) -> KNNClassifierParameters<f64, Euclidian<f64>> {
    let mut parameters = KNNClassifierParameters::<f64, Euclidian<f64>>::default().with_k(k);
    if weight == "distance" {
        parameters = parameters.with_weight(KNNWeightFunction::Distance);
    }
    if matches!(algorithm, "linear" | "linearsearch" | "linear_search") {
        parameters = parameters.with_algorithm(KNNAlgorithmName::LinearSearch);
    }
    parameters
}

fn params_for_regressor(
    k: usize,
    weight: &str,
    algorithm: &str,
) -> KNNRegressorParameters<f64, Euclidian<f64>> {
    let mut parameters = KNNRegressorParameters::<f64, Euclidian<f64>>::default().with_k(k);
    if weight == "distance" {
        parameters = parameters.with_weight(KNNWeightFunction::Distance);
    }
    if matches!(algorithm, "linear" | "linearsearch" | "linear_search") {
        parameters = parameters.with_algorithm(KNNAlgorithmName::LinearSearch);
    }
    parameters
}

pub(crate) fn handle_knn_train(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["k", "task", "weight", "algorithm"])?;
    let table = arg(args, 0, "data")?
        .as_table()
        .ok_or_else(|| "knn_train: first argument must be a DataFrame/table".to_string())?;
    let y_name = as_text(arg(args, 1, "y column")?, "y column")?;
    let feature_names = string_list(arg(args, 2, "x columns")?, "x columns")?;
    if feature_names.is_empty() {
        return Err("knn_train: x columns cannot be empty".into());
    }
    let rows = table.num_rows();
    if rows == 0 {
        return Err("knn_train: table has no rows".into());
    }
    let k = option_usize(options, "k", 3)?;
    if k == 0 || k > rows {
        return Err(format!(
            "knn_train: k must be between 1 and the number of rows ({rows})"
        ));
    }
    let weight = weight_option(options)?;
    let algorithm = algorithm_option(options)?;
    let requested_task = match options.get("task") {
        Some(value) => KnnTask::parse(as_text(value, "task")?)?,
        None => None,
    };

    let y = numeric_column(table, y_name)?;
    if y.iter().any(|value| !value.is_finite()) {
        return Err(format!(
            "knn_train: y column '{y_name}' contains non-finite values"
        ));
    }
    let task = match requested_task {
        Some(task) => task,
        None => {
            let binary = y.iter().all(|value| *value == 0.0 || *value == 1.0);
            if binary {
                KnnTask::Classification
            } else {
                KnnTask::Regression
            }
        }
    };
    let feature_data = feature_columns(table, &feature_names)?;
    let x = matrix_from_columns(&feature_data, rows)?;

    let (model, classes) = match task {
        KnnTask::Classification => {
            let labels = classification_labels(&y)?;
            let mut classes = labels.clone();
            classes.sort_unstable();
            classes.dedup();
            if classes.len() < 2 {
                return Err("knn_train: classification requires at least two classes".into());
            }
            let parameters = params_for_classifier(k, &weight, &algorithm);
            let model = ClassifierModel::fit(&x, &labels, parameters)
                .map_err(|error| format!("knn_train: smartcore classifier failed: {error}"))?;
            (KnnModel::Classifier(model), classes)
        }
        KnnTask::Regression => {
            let parameters = params_for_regressor(k, &weight, &algorithm);
            let model = RegressorModel::fit(&x, &y, parameters)
                .map_err(|error| format!("knn_train: smartcore regressor failed: {error}"))?;
            (KnnModel::Regressor(model), Vec::new())
        }
    };
    let handle = KnnHandle {
        feature_names,
        task,
        k,
        weight,
        algorithm,
        classes,
        n_train: rows,
        model,
    };
    Ok(PluginValue::Object(PluginObject::new(
        "ai.smartcore.knn",
        handle,
    )))
}

fn extract_handle(value: &PluginValue) -> Result<&KnnHandle, String> {
    let object = value
        .as_object()
        .ok_or_else(|| "knn: expected an ai::knn_train model object".to_string())?;
    object
        .downcast_ref::<KnnHandle>()
        .ok_or_else(|| "knn: expected an ai::knn_train model object".to_string())
}

pub(crate) fn handle_knn_predict(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &[])?;
    let handle = extract_handle(arg(args, 0, "model")?)?;
    let table = arg(args, 1, "data")?
        .as_table()
        .ok_or_else(|| "knn_predict: second argument must be a DataFrame/table".to_string())?;
    let rows = table.num_rows();
    let feature_data = feature_columns(table, &handle.feature_names)?;
    let columns = match &handle.model {
        KnnModel::Regressor(model) => {
            let predictions = if rows == 0 {
                Vec::new()
            } else {
                let x = matrix_from_columns(&feature_data, rows)?;
                model
                    .predict(&x)
                    .map_err(|error| format!("knn_predict: smartcore failed: {error}"))?
            };
            vec![("prediction".to_string(), predictions)]
        }
        KnnModel::Classifier(model) => {
            let (predictions, probabilities) = if rows == 0 {
                (Vec::new(), Vec::new())
            } else {
                let x = matrix_from_columns(&feature_data, rows)?;
                let predictions = model
                    .predict(&x)
                    .map_err(|error| format!("knn_predict: smartcore failed: {error}"))?;
                let probabilities = model
                    .predict_proba(&x)
                    .map_err(|error| format!("knn_predict: smartcore failed: {error}"))?;
                (
                    predictions.into_iter().map(|value| value as f64).collect(),
                    probabilities,
                )
            };
            let mut columns = vec![("prediction".to_string(), predictions)];
            if handle.classes.len() == 2 {
                let positive = probabilities
                    .iter()
                    .map(|row| row.get(1).copied().unwrap_or(f64::NAN))
                    .collect();
                columns.push(("probability".to_string(), positive));
            } else {
                for (class_index, class_label) in handle.classes.iter().enumerate() {
                    let values = probabilities
                        .iter()
                        .map(|row| row.get(class_index).copied().unwrap_or(f64::NAN))
                        .collect();
                    columns.push((format!("probability_{class_label}"), values));
                }
            }
            columns
        }
    };
    let table = PluginTable::from_f64_columns(columns).map_err(|error| error.to_string())?;
    Ok(PluginValue::Table(table))
}

pub(crate) fn handle_knn_info(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &[])?;
    let handle = extract_handle(arg(args, 0, "model")?)?;
    let mut fields = vec![
        ("backend", PluginValue::Text("smartcore".into())),
        ("task", PluginValue::Text(handle.task.as_str().into())),
        ("k", PluginValue::Int(handle.k as i64)),
        ("weight", PluginValue::Text(handle.weight.clone())),
        ("algorithm", PluginValue::Text(handle.algorithm.clone())),
        ("n_train", PluginValue::Int(handle.n_train as i64)),
        (
            "n_features",
            PluginValue::Int(handle.feature_names.len() as i64),
        ),
        (
            "feature_names",
            PluginValue::string_array(handle.feature_names.clone()),
        ),
    ];
    if handle.task == KnnTask::Classification {
        fields.push(("classes", PluginValue::int_array(handle.classes.clone())));
    }
    Ok(PluginValue::dict(fields))
}
