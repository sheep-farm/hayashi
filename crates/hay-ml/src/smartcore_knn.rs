//! K-nearest-neighbours models backed by the crates.io `smartcore` crate.
//!
//! This module is intentionally thin: Hayashi's neutral values/tables are
//! translated to smartcore's `DenseMatrix`/vectors, the third-party model is
//! trained and evaluated inside smartcore, and the opaque handle travels back
//! to the language as a `PluginObject`. No smartcore type leaks into the core
//! or into `hay-plugin-api`.
//!
//! The handle also keeps the training matrix/labels and optional scaler
//! parameters so it can be exported to a neutral dict (`knn_export`) and
//! rebuilt (`knn_import`) without filesystem access.

use hay_plugin_api::{PluginObject, PluginTable, PluginValue};
use smartcore::algorithm::neighbour::KNNAlgorithmName;
use smartcore::linalg::basic::matrix::DenseMatrix;
use smartcore::metrics::distance::euclidian::Euclidian;
use smartcore::neighbors::knn_classifier::{KNNClassifier, KNNClassifierParameters};
use smartcore::neighbors::knn_regressor::{KNNRegressor, KNNRegressorParameters};
use smartcore::neighbors::KNNWeightFunction;
use std::collections::BTreeMap;

use crate::metrics::{metrics_dict, MetricTask};
use crate::scale::fit_scaler;
use crate::{
    arg, as_text, dict_field, numeric_column, numeric_vec, option_bool, option_text, option_usize,
    reject_unknown_options, string_list,
};

type ClassifierModel = KNNClassifier<f64, i64, DenseMatrix<f64>, Vec<i64>, Euclidian<f64>>;
type RegressorModel = KNNRegressor<f64, f64, DenseMatrix<f64>, Vec<f64>, Euclidian<f64>>;

const FORMAT: &str = "ml.knn.v1";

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
    means: Vec<f64>,
    scales: Vec<f64>,
    train_x: Vec<Vec<f64>>,
    train_y: Vec<f64>,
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

fn infer_task(y: &[f64]) -> KnnTask {
    let all_integer = y.iter().all(|value| {
        value.is_finite()
            && (value - value.round()).abs() <= 1e-12
            && *value >= i64::MIN as f64
            && *value <= i64::MAX as f64
    });
    if !all_integer {
        return KnnTask::Regression;
    }
    let mut labels: Vec<i64> = y.iter().map(|value| value.round() as i64).collect();
    labels.sort_unstable();
    labels.dedup();
    if (2..=20).contains(&labels.len()) {
        KnnTask::Classification
    } else {
        KnnTask::Regression
    }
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

fn scaled_columns(
    columns: &[Vec<f64>],
    means: &[f64],
    scales: &[f64],
    rows: usize,
) -> Result<Vec<Vec<f64>>, String> {
    if means.is_empty() {
        return Ok(columns.to_vec());
    }
    if means.len() != columns.len() || scales.len() != columns.len() {
        return Err("knn: scaler metadata does not match feature columns".into());
    }
    let mut out = Vec::with_capacity(columns.len());
    for (index, column) in columns.iter().enumerate() {
        if !means[index].is_finite() || !scales[index].is_finite() || scales[index].abs() < 1e-12 {
            return Err("knn: invalid scaler metadata".into());
        }
        let mut scaled = Vec::with_capacity(rows);
        for value in column {
            scaled.push((*value - means[index]) / scales[index]);
        }
        out.push(scaled);
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn fit_knn(
    task: KnnTask,
    k: usize,
    weight: &str,
    algorithm: &str,
    feature_names: Vec<String>,
    train_x: Vec<Vec<f64>>,
    train_y: Vec<f64>,
    scale: bool,
) -> Result<KnnHandle, String> {
    let rows = train_x.len();
    if rows == 0 {
        return Err("knn_train: training data cannot be empty".into());
    }
    if feature_names.is_empty() {
        return Err("knn_train: x columns cannot be empty".into());
    }
    if k == 0 || k > rows {
        return Err(format!(
            "knn_train: k must be between 1 and the number of rows ({rows})"
        ));
    }
    if train_y.len() != rows {
        return Err("knn_train: x and y lengths differ".into());
    }
    let features = feature_names.len();
    for (row_index, row) in train_x.iter().enumerate() {
        if row.len() != features {
            return Err(format!(
                "knn_train: row {row_index} has {} features, expected {features}",
                row.len()
            ));
        }
        if row.iter().any(|value| !value.is_finite()) {
            return Err(format!(
                "knn_train: row {row_index} contains non-finite features"
            ));
        }
    }
    if train_y.iter().any(|value| !value.is_finite()) {
        return Err("knn_train: y contains non-finite values".into());
    }

    let (means, scales) = if scale {
        let columns: Vec<(String, Vec<f64>)> = feature_names
            .iter()
            .enumerate()
            .map(|(feature_index, name)| {
                let values = train_x.iter().map(|row| row[feature_index]).collect();
                (name.clone(), values)
            })
            .collect();
        fit_scaler(&columns)
    } else {
        (Vec::new(), Vec::new())
    };
    let mut columns: Vec<Vec<f64>> = vec![Vec::with_capacity(rows); features];
    for row in &train_x {
        for (feature_index, value) in row.iter().enumerate() {
            columns[feature_index].push(*value);
        }
    }
    let columns = scaled_columns(&columns, &means, &scales, rows)?;
    let x = matrix_from_columns(&columns, rows)?;

    let (model, classes) = match task {
        KnnTask::Classification => {
            let labels = classification_labels(&train_y)?;
            let mut classes = labels.clone();
            classes.sort_unstable();
            classes.dedup();
            if classes.len() < 2 {
                return Err("knn_train: classification requires at least two classes".into());
            }
            let parameters = params_for_classifier(k, weight, algorithm);
            let model = ClassifierModel::fit(&x, &labels, parameters)
                .map_err(|error| format!("knn_train: smartcore classifier failed: {error}"))?;
            (KnnModel::Classifier(model), classes)
        }
        KnnTask::Regression => {
            let parameters = params_for_regressor(k, weight, algorithm);
            let model = RegressorModel::fit(&x, &train_y, parameters)
                .map_err(|error| format!("knn_train: smartcore regressor failed: {error}"))?;
            (KnnModel::Regressor(model), Vec::new())
        }
    };
    Ok(KnnHandle {
        feature_names,
        task,
        k,
        weight: weight.to_string(),
        algorithm: algorithm.to_string(),
        classes,
        n_train: rows,
        means,
        scales,
        train_x,
        train_y,
        model,
    })
}

pub(crate) fn handle_knn_train(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["k", "task", "weight", "algorithm", "scale"])?;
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
    let scale = option_bool(options, "scale", false)?;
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
    let task = requested_task.unwrap_or_else(|| infer_task(&y));
    let feature_data = feature_columns(table, &feature_names)?;
    let mut train_x = Vec::with_capacity(rows);
    for row in 0..rows {
        train_x.push(
            feature_data
                .iter()
                .map(|column| column[row])
                .collect::<Vec<f64>>(),
        );
    }
    let handle = fit_knn(
        task,
        k,
        &weight,
        &algorithm,
        feature_names,
        train_x,
        y,
        scale,
    )?;
    Ok(PluginValue::Object(PluginObject::new(
        "ml.smartcore.knn",
        handle,
    )))
}

fn extract_handle(value: &PluginValue) -> Result<&KnnHandle, String> {
    let object = value
        .as_object()
        .ok_or_else(|| "knn: expected an ml::knn_train model object".to_string())?;
    object
        .downcast_ref::<KnnHandle>()
        .ok_or_else(|| "knn: expected an ml::knn_train model object".to_string())
}

fn prepared_matrix(
    handle: &KnnHandle,
    table: &PluginTable,
) -> Result<Option<DenseMatrix<f64>>, String> {
    let rows = table.num_rows();
    if rows == 0 {
        return Ok(None);
    }
    let feature_data = feature_columns(table, &handle.feature_names)?;
    let columns = scaled_columns(&feature_data, &handle.means, &handle.scales, rows)?;
    matrix_from_columns(&columns, rows).map(Some)
}

fn predictions_for(handle: &KnnHandle, table: &PluginTable) -> Result<Vec<f64>, String> {
    let rows = table.num_rows();
    if rows == 0 {
        return Ok(Vec::new());
    }
    let matrix = prepared_matrix(handle, table)?
        .ok_or_else(|| "knn: could not build prediction matrix".to_string())?;
    match &handle.model {
        KnnModel::Regressor(model) => model
            .predict(&matrix)
            .map_err(|error| format!("knn_predict: smartcore failed: {error}")),
        KnnModel::Classifier(model) => model
            .predict(&matrix)
            .map(|values| values.into_iter().map(|value| value as f64).collect())
            .map_err(|error| format!("knn_predict: smartcore failed: {error}")),
    }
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
    let matrix = prepared_matrix(handle, table)?;
    let columns = match &handle.model {
        KnnModel::Regressor(model) => {
            let predictions = match &matrix {
                Some(matrix) => model
                    .predict(matrix)
                    .map_err(|error| format!("knn_predict: smartcore failed: {error}"))?,
                None => Vec::new(),
            };
            vec![("prediction".to_string(), predictions)]
        }
        KnnModel::Classifier(model) => {
            let (predictions, probabilities) = match &matrix {
                Some(matrix) => {
                    let predictions = model
                        .predict(matrix)
                        .map_err(|error| format!("knn_predict: smartcore failed: {error}"))?;
                    let probabilities = model
                        .predict_proba(matrix)
                        .map_err(|error| format!("knn_predict: smartcore failed: {error}"))?;
                    (
                        predictions
                            .into_iter()
                            .map(|value| value as f64)
                            .collect::<Vec<f64>>(),
                        probabilities,
                    )
                }
                None => (Vec::new(), Vec::new()),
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
        ("scale", PluginValue::Bool(!handle.means.is_empty())),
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

pub(crate) fn handle_knn_score(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &[])?;
    let handle = extract_handle(arg(args, 0, "model")?)?;
    let table = arg(args, 1, "data")?
        .as_table()
        .ok_or_else(|| "knn_score: second argument must be a DataFrame/table".to_string())?;
    let y_name = as_text(arg(args, 2, "y column")?, "y column")?;
    let y = numeric_column(table, y_name)?;
    if y.iter().any(|value| !value.is_finite()) {
        return Err(format!(
            "knn_score: y column '{y_name}' contains non-finite values"
        ));
    }
    let predictions = predictions_for(handle, table)?;
    let task = match handle.task {
        KnnTask::Classification => MetricTask::Classification,
        KnnTask::Regression => MetricTask::Regression,
    };
    metrics_dict(&y, &predictions, Some(task))
}

pub(crate) fn handle_knn_export(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &[])?;
    let handle = extract_handle(arg(args, 0, "model")?)?;
    let x = PluginValue::List(
        handle
            .train_x
            .iter()
            .map(|row| PluginValue::float_array(row.clone()))
            .collect(),
    );
    let mut fields = vec![
        ("format", PluginValue::Text(FORMAT.into())),
        ("task", PluginValue::Text(handle.task.as_str().into())),
        ("k", PluginValue::Int(handle.k as i64)),
        ("weight", PluginValue::Text(handle.weight.clone())),
        ("algorithm", PluginValue::Text(handle.algorithm.clone())),
        ("scale", PluginValue::Bool(!handle.means.is_empty())),
        (
            "feature_names",
            PluginValue::string_array(handle.feature_names.clone()),
        ),
        ("means", PluginValue::float_array(handle.means.clone())),
        ("scales", PluginValue::float_array(handle.scales.clone())),
        ("x", x),
        ("y", PluginValue::float_array(handle.train_y.clone())),
        ("backend", PluginValue::Text("smartcore".into())),
    ];
    if handle.task == KnnTask::Classification {
        fields.push(("classes", PluginValue::int_array(handle.classes.clone())));
    }
    Ok(PluginValue::dict(fields))
}

fn parse_matrix_value(value: &PluginValue, what: &str) -> Result<Vec<Vec<f64>>, String> {
    match value {
        PluginValue::Table(table) => {
            if table.num_columns() == 0 || table.num_rows() == 0 {
                return Err(format!("{what}: matrix cannot be empty"));
            }
            let columns = table
                .to_f64_columns()
                .map_err(|error| format!("{what}: {error}"))?;
            let rows = table.num_rows();
            let mut out = Vec::with_capacity(rows);
            for row in 0..rows {
                out.push(columns.iter().map(|(_, values)| values[row]).collect());
            }
            Ok(out)
        }
        PluginValue::List(rows) => {
            if rows.is_empty() {
                return Err(format!("{what}: matrix cannot be empty"));
            }
            let mut out = Vec::with_capacity(rows.len());
            let mut width = None;
            for (row_index, row) in rows.iter().enumerate() {
                let values = numeric_vec(row, &format!("{what} row {row_index}"))?;
                if let Some(expected) = width {
                    if values.len() != expected {
                        return Err(format!(
                            "{what}: row {row_index} has {} columns, expected {expected}",
                            values.len()
                        ));
                    }
                } else {
                    width = Some(values.len());
                }
                out.push(values);
            }
            Ok(out)
        }
        _ => Err(format!(
            "{what}: expected a 2-D matrix (list of rows or a DataFrame)"
        )),
    }
}

pub(crate) fn handle_knn_import(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &[])?;
    let spec = arg(args, 0, "model")?;
    if spec.as_dict().is_none() {
        return Err("knn_import: argument must be an ml::knn_export dict".into());
    }
    let format = as_text(dict_field(spec, "format")?, "format")?;
    if format != FORMAT {
        return Err(format!(
            "knn_import: unsupported model format '{format}' (expected '{FORMAT}')"
        ));
    }
    let task = KnnTask::parse(as_text(dict_field(spec, "task")?, "task")?)?
        .ok_or_else(|| "knn_import: task cannot be auto".to_string())?;
    let k = dict_field(spec, "k")?
        .as_i64()
        .ok_or_else(|| "knn_import: k must be an integer".to_string())?;
    if k <= 0 {
        return Err("knn_import: k must be positive".into());
    }
    let weight = as_text(dict_field(spec, "weight")?, "weight")?.to_ascii_lowercase();
    let algorithm = as_text(dict_field(spec, "algorithm")?, "algorithm")?.to_ascii_lowercase();
    match weight.as_str() {
        "uniform" | "distance" => {}
        other => {
            return Err(format!(
                "knn_import: weight '{other}' unknown (use uniform or distance)"
            ))
        }
    }
    match algorithm.as_str() {
        "covertree" | "cover_tree" | "linear" | "linearsearch" | "linear_search" => {}
        other => {
            return Err(format!(
                "knn_import: algorithm '{other}' unknown (use covertree or linear)"
            ))
        }
    }
    let feature_names = string_list(dict_field(spec, "feature_names")?, "feature_names")?;
    let train_x = parse_matrix_value(dict_field(spec, "x")?, "knn_import.x")?;
    let train_y = numeric_vec(dict_field(spec, "y")?, "knn_import.y")?;
    let scale = match spec.as_dict().and_then(|map| map.get("scale")) {
        None | Some(PluginValue::Nil) => false,
        Some(value) => match value {
            PluginValue::Bool(flag) => *flag,
            _ => return Err("knn_import: field 'scale' must be true or false".into()),
        },
    };
    let handle = fit_knn(
        task,
        k as usize,
        &weight,
        &algorithm,
        feature_names,
        train_x,
        train_y,
        scale,
    )?;
    Ok(PluginValue::Object(PluginObject::new(
        "ml.smartcore.knn",
        handle,
    )))
}
