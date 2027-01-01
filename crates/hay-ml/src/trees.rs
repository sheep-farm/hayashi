//! Decision trees and random forests backed by the crates.io `smartcore`
//! crate. Models are opaque in-process handles; features are neutral Arrow
//! tables and no smartcore type leaks into the core or plugin API.

use crate::{
    arg, as_text, numeric_column, option_text, option_u64, option_usize, reject_unknown_options,
    string_list,
};
use hay_plugin_api::{PluginObject, PluginTable, PluginValue};
use smartcore::ensemble::max_features::MaxFeatures;
use smartcore::ensemble::random_forest_classifier::{
    RandomForestClassifier, RandomForestClassifierParameters,
};
use smartcore::ensemble::random_forest_regressor::{
    RandomForestRegressor, RandomForestRegressorParameters,
};
use smartcore::linalg::basic::arrays::Array;
use smartcore::linalg::basic::matrix::DenseMatrix;
use smartcore::tree::decision_tree_classifier::{
    DecisionTreeClassifier, DecisionTreeClassifierParameters, SplitCriterion,
};
use smartcore::tree::decision_tree_regressor::{
    DecisionTreeRegressor, DecisionTreeRegressorParameters,
};
use std::collections::BTreeMap;

type TreeClassifierModel = DecisionTreeClassifier<f64, i64, DenseMatrix<f64>, Vec<i64>>;
type TreeRegressorModel = DecisionTreeRegressor<f64, f64, DenseMatrix<f64>, Vec<f64>>;
type ForestClassifierModel = RandomForestClassifier<f64, i64, DenseMatrix<f64>, Vec<i64>>;
type ForestRegressorModel = RandomForestRegressor<f64, f64, DenseMatrix<f64>, Vec<f64>>;

#[derive(Clone, Copy, PartialEq, Eq)]
enum TreeTask {
    Regression,
    Classification,
}

impl TreeTask {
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
                "task '{other}' unknown (use auto, regression or classification)"
            )),
        }
    }
}

enum EstimatorModel {
    TreeClassifier(TreeClassifierModel),
    TreeRegressor(TreeRegressorModel),
    ForestClassifier(ForestClassifierModel),
    ForestRegressor(ForestRegressorModel),
}

struct TreeHandle {
    family: &'static str,
    feature_names: Vec<String>,
    task: TreeTask,
    classes: Vec<i64>,
    n_train: usize,
    max_depth: Option<u16>,
    min_samples_leaf: usize,
    min_samples_split: usize,
    n_trees: Option<usize>,
    seed: u64,
    estimator: EstimatorModel,
}

fn classification_labels(y: &[f64], what: &str) -> Result<Vec<i64>, String> {
    let mut labels = Vec::with_capacity(y.len());
    for &value in y {
        if !value.is_finite()
            || (value - value.round()).abs() > 1e-12
            || !(i64::MIN as f64..=i64::MAX as f64).contains(&value)
        {
            return Err(format!(
                "{what}: classification requires integer-valued finite y labels"
            ));
        }
        labels.push(value.round() as i64);
    }
    Ok(labels)
}

fn infer_task(y: &[f64]) -> TreeTask {
    let all_integer = y.iter().all(|value| {
        value.is_finite()
            && (value - value.round()).abs() <= 1e-12
            && *value >= i64::MIN as f64
            && *value <= i64::MAX as f64
    });
    if !all_integer {
        return TreeTask::Regression;
    }
    let mut labels: Vec<i64> = y.iter().map(|value| value.round() as i64).collect();
    labels.sort_unstable();
    labels.dedup();
    if (2..=20).contains(&labels.len()) {
        TreeTask::Classification
    } else {
        TreeTask::Regression
    }
}

fn parse_max_depth(options: &BTreeMap<String, PluginValue>) -> Result<Option<u16>, String> {
    match options.get("max_depth") {
        None | Some(PluginValue::Nil) => Ok(None),
        Some(_) => {
            let depth = option_usize(options, "max_depth", 0)?;
            if depth > u16::MAX as usize {
                return Err(format!("max_depth must be at most {}", u16::MAX));
            }
            Ok(Some(depth as u16))
        }
    }
}

fn parse_criterion(options: &BTreeMap<String, PluginValue>) -> Result<SplitCriterion, String> {
    let value = option_text(options, "criterion", "gini")?.to_ascii_lowercase();
    match value.as_str() {
        "gini" => Ok(SplitCriterion::Gini),
        "entropy" => Ok(SplitCriterion::Entropy),
        "classification_error" | "classification-error" | "error" | "misclassification" => {
            Ok(SplitCriterion::ClassificationError)
        }
        other => Err(format!(
            "criterion '{other}' unknown (use gini, entropy or classification_error)"
        )),
    }
}

fn parse_max_features(options: &BTreeMap<String, PluginValue>) -> Result<MaxFeatures, String> {
    match options.get("max_features") {
        None | Some(PluginValue::Nil) => Ok(MaxFeatures::Sqrt),
        Some(PluginValue::Text(text)) => match text.trim().to_ascii_lowercase().as_str() {
            "sqrt" | "auto" => Ok(MaxFeatures::Sqrt),
            "all" => Ok(MaxFeatures::All),
            other => other
                .parse::<f64>()
                .map(parse_max_features_number)
                .map_err(|_| {
                    format!("max_features '{other}' unknown (use sqrt, all, a count or a fraction)")
                })?,
        },
        Some(value) => {
            if let Some(count) = value.as_i64() {
                if count <= 0 {
                    return Err("max_features count must be positive".into());
                }
                Ok(MaxFeatures::Count(count as usize))
            } else if let Some(fraction) = value.as_f64() {
                parse_max_features_number(fraction)
            } else {
                Err("max_features must be a string or number".into())
            }
        }
    }
}

fn parse_max_features_number(value: f64) -> Result<MaxFeatures, String> {
    if !value.is_finite() || value <= 0.0 {
        return Err("max_features must be positive".into());
    }
    if value <= 1.0 {
        Ok(MaxFeatures::Fraction(value))
    } else if value.fract() == 0.0 {
        Ok(MaxFeatures::Count(value as usize))
    } else {
        Err("max_features must be a count or a fraction in (0, 1]".into())
    }
}

fn feature_matrix(
    table: &PluginTable,
    feature_names: &[String],
) -> Result<DenseMatrix<f64>, String> {
    let rows = table.num_rows();
    if rows == 0 {
        return Err("table has no rows".into());
    }
    let mut columns = Vec::with_capacity(feature_names.len());
    for name in feature_names {
        let column = numeric_column(table, name)?;
        if column.iter().any(|value| !value.is_finite()) {
            return Err(format!(
                "feature column '{name}' contains non-finite values"
            ));
        }
        columns.push(column);
    }
    let mut data = Vec::with_capacity(rows * columns.len());
    for row in 0..rows {
        for column in &columns {
            data.push(column[row]);
        }
    }
    DenseMatrix::new(rows, columns.len(), data, false)
        .map_err(|error| format!("could not build smartcore matrix: {error}"))
}

fn fit_estimator(
    family: &'static str,
    forest: bool,
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    let prefix = if forest { "forest_train" } else { "tree_train" };
    let table = arg(args, 0, "data")?
        .as_table()
        .ok_or_else(|| format!("{prefix}: first argument must be a DataFrame/table"))?;
    let y_name = as_text(arg(args, 1, "y column")?, "y column")?;
    let feature_names = string_list(arg(args, 2, "x columns")?, "x columns")?;
    if feature_names.is_empty() {
        return Err(format!("{prefix}: x columns cannot be empty"));
    }
    if table.num_rows() == 0 {
        return Err(format!("{prefix}: table has no rows"));
    }
    let y = numeric_column(table, y_name)?;
    if y.iter().any(|value| !value.is_finite()) {
        return Err(format!(
            "{prefix}: y column '{y_name}' contains non-finite values"
        ));
    }
    let requested_task = match options.get("task") {
        Some(value) => TreeTask::parse(as_text(value, "task")?)?,
        None => None,
    };
    let task = requested_task.unwrap_or_else(|| infer_task(&y));
    if task == TreeTask::Regression
        && options
            .get("criterion")
            .is_some_and(|value| !matches!(value, PluginValue::Nil))
    {
        return Err(format!(
            "{prefix}: criterion is only supported for classification"
        ));
    }
    let max_depth = parse_max_depth(options)?;
    let min_samples_leaf = option_usize(options, "min_samples_leaf", 1)?;
    if min_samples_leaf == 0 {
        return Err(format!("{prefix}: min_samples_leaf must be positive"));
    }
    let min_samples_split = option_usize(options, "min_samples_split", 2)?;
    if min_samples_split < 2 {
        return Err(format!("{prefix}: min_samples_split must be at least 2"));
    }
    let seed = option_u64(options, "seed", 42)?;
    let n_trees = if forest {
        let trees = option_usize(options, "n_trees", 100)?;
        if trees == 0 || trees > 10_000 {
            return Err(format!("{prefix}: n_trees must be between 1 and 10000"));
        }
        Some(trees)
    } else {
        if options
            .get("n_trees")
            .is_some_and(|value| !matches!(value, PluginValue::Nil))
        {
            return Err("tree_train: n_trees is only valid for forest_train".into());
        }
        None
    };
    if !forest
        && options
            .get("max_features")
            .is_some_and(|value| !matches!(value, PluginValue::Nil))
    {
        return Err("tree_train: max_features is only valid for forest_train".into());
    }
    let max_features = if forest {
        parse_max_features(options)?
    } else {
        MaxFeatures::All
    };
    let criterion = if task == TreeTask::Classification {
        parse_criterion(options)?
    } else {
        SplitCriterion::Gini
    };

    let x = feature_matrix(table, &feature_names)?;
    let (estimator, classes) = match (forest, task) {
        (false, TreeTask::Classification) => {
            let labels = classification_labels(&y, prefix)?;
            let mut classes = labels.clone();
            classes.sort_unstable();
            classes.dedup();
            if classes.len() < 2 {
                return Err(format!(
                    "{prefix}: classification requires at least two classes"
                ));
            }
            let mut params = DecisionTreeClassifierParameters::default()
                .with_min_samples_leaf(min_samples_leaf)
                .with_min_samples_split(min_samples_split)
                .with_criterion(criterion)
                .with_seed(seed);
            if let Some(depth) = max_depth {
                params = params.with_max_depth(depth);
            }
            let model = TreeClassifierModel::fit(&x, &labels, params)
                .map_err(|error| format!("{prefix}: smartcore decision tree failed: {error}"))?;
            (EstimatorModel::TreeClassifier(model), classes)
        }
        (false, TreeTask::Regression) => {
            let mut params = DecisionTreeRegressorParameters::default()
                .with_min_samples_leaf(min_samples_leaf)
                .with_min_samples_split(min_samples_split)
                .with_seed(seed);
            if let Some(depth) = max_depth {
                params = params.with_max_depth(depth);
            }
            let model = TreeRegressorModel::fit(&x, &y, params)
                .map_err(|error| format!("{prefix}: smartcore decision tree failed: {error}"))?;
            (EstimatorModel::TreeRegressor(model), Vec::new())
        }
        (true, TreeTask::Classification) => {
            let labels = classification_labels(&y, prefix)?;
            let mut classes = labels.clone();
            classes.sort_unstable();
            classes.dedup();
            if classes.len() < 2 {
                return Err(format!(
                    "{prefix}: classification requires at least two classes"
                ));
            }
            let trees = n_trees.expect("forest n_trees");
            if trees > u16::MAX as usize {
                return Err(format!("{prefix}: n_trees must be at most {}", u16::MAX));
            }
            let mut params = RandomForestClassifierParameters::default()
                .with_min_samples_leaf(min_samples_leaf)
                .with_min_samples_split(min_samples_split)
                .with_criterion(criterion)
                .with_n_trees(trees as u16)
                .with_m(max_features)
                .with_seed(seed);
            if let Some(depth) = max_depth {
                params = params.with_max_depth(depth);
            }
            let model = ForestClassifierModel::fit(&x, &labels, params)
                .map_err(|error| format!("{prefix}: smartcore random forest failed: {error}"))?;
            (EstimatorModel::ForestClassifier(model), classes)
        }
        (true, TreeTask::Regression) => {
            let mut params = RandomForestRegressorParameters::default()
                .with_min_samples_leaf(min_samples_leaf)
                .with_min_samples_split(min_samples_split)
                .with_n_trees(n_trees.expect("forest n_trees"))
                .with_m(max_features)
                .with_seed(seed);
            if let Some(depth) = max_depth {
                params = params.with_max_depth(depth);
            }
            let model = ForestRegressorModel::fit(&x, &y, params)
                .map_err(|error| format!("{prefix}: smartcore random forest failed: {error}"))?;
            (EstimatorModel::ForestRegressor(model), Vec::new())
        }
    };
    let handle = TreeHandle {
        family,
        feature_names,
        task,
        classes,
        n_train: table.num_rows(),
        max_depth,
        min_samples_leaf,
        min_samples_split,
        n_trees,
        seed,
        estimator,
    };
    Ok(PluginValue::Object(PluginObject::new(
        if forest {
            "ml.smartcore.forest"
        } else {
            "ml.smartcore.tree"
        },
        handle,
    )))
}

fn extract_handle(value: &PluginValue) -> Result<&TreeHandle, String> {
    let object = value
        .as_object()
        .ok_or_else(|| "tree: expected a smartcore tree/forest model object".to_string())?;
    object
        .downcast_ref::<TreeHandle>()
        .ok_or_else(|| "tree: expected a smartcore tree/forest model object".to_string())
}

fn predict_handle(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
    what: &str,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &[])?;
    let handle = extract_handle(arg(args, 0, "model")?)?;
    let table = arg(args, 1, "data")?
        .as_table()
        .ok_or_else(|| format!("{what}: second argument must be a DataFrame/table"))?;
    let rows = table.num_rows();
    let matrix = if rows == 0 {
        None
    } else {
        Some(feature_matrix(table, &handle.feature_names)?)
    };
    let columns = match &handle.estimator {
        EstimatorModel::TreeRegressor(model) => {
            let predictions = match &matrix {
                Some(matrix) => model
                    .predict(matrix)
                    .map_err(|error| format!("{what}: smartcore failed: {error}"))?,
                None => Vec::new(),
            };
            vec![("prediction".to_string(), predictions)]
        }
        EstimatorModel::ForestRegressor(model) => {
            let predictions = match &matrix {
                Some(matrix) => model
                    .predict(matrix)
                    .map_err(|error| format!("{what}: smartcore failed: {error}"))?,
                None => Vec::new(),
            };
            vec![("prediction".to_string(), predictions)]
        }
        EstimatorModel::TreeClassifier(model) => {
            let (predictions, probabilities) = match &matrix {
                Some(matrix) => {
                    let predictions = model
                        .predict(matrix)
                        .map_err(|error| format!("{what}: smartcore failed: {error}"))?
                        .into_iter()
                        .map(|value| value as f64)
                        .collect::<Vec<f64>>();
                    let probabilities = model
                        .predict_proba(matrix)
                        .map_err(|error| format!("{what}: smartcore failed: {error}"))?;
                    (predictions, Some(probabilities))
                }
                None => (Vec::new(), None),
            };
            classification_columns(handle, predictions, probabilities)
        }
        EstimatorModel::ForestClassifier(model) => {
            let (predictions, probabilities) = match &matrix {
                Some(matrix) => {
                    let predictions = model
                        .predict(matrix)
                        .map_err(|error| format!("{what}: smartcore failed: {error}"))?
                        .into_iter()
                        .map(|value| value as f64)
                        .collect::<Vec<f64>>();
                    let probabilities = model
                        .predict_proba(matrix)
                        .map_err(|error| format!("{what}: smartcore failed: {error}"))?;
                    (predictions, Some(probabilities))
                }
                None => (Vec::new(), None),
            };
            classification_columns(handle, predictions, probabilities)
        }
    };
    let table = PluginTable::from_f64_columns(columns).map_err(|error| error.to_string())?;
    Ok(PluginValue::Table(table))
}

fn dense_rows(matrix: &DenseMatrix<f64>) -> Vec<Vec<f64>> {
    let (rows, cols) = matrix.shape();
    let mut out = Vec::with_capacity(rows);
    for row in 0..rows {
        let mut values = Vec::with_capacity(cols);
        for col in 0..cols {
            values.push(*matrix.get((row, col)));
        }
        out.push(values);
    }
    out
}

fn classification_columns(
    handle: &TreeHandle,
    predictions: Vec<f64>,
    probabilities: Option<DenseMatrix<f64>>,
) -> Vec<(String, Vec<f64>)> {
    let mut columns = vec![("prediction".to_string(), predictions)];
    let Some(probabilities) = probabilities else {
        return columns;
    };
    let rows = dense_rows(&probabilities);
    if handle.classes.len() == 2 {
        let positive = rows
            .iter()
            .map(|row| row.as_slice().get(1).copied().unwrap_or(f64::NAN))
            .collect();
        columns.push(("probability".to_string(), positive));
    } else {
        for (class_index, class_label) in handle.classes.iter().enumerate() {
            let values = rows
                .iter()
                .map(|row| row.as_slice().get(class_index).copied().unwrap_or(f64::NAN))
                .collect();
            columns.push((format!("probability_{class_label}"), values));
        }
    }
    columns
}

fn info_handle(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &[])?;
    let handle = extract_handle(arg(args, 0, "model")?)?;
    let mut fields = vec![
        ("backend", PluginValue::Text("smartcore".into())),
        ("model", PluginValue::Text(handle.family.into())),
        ("task", PluginValue::Text(handle.task.as_str().into())),
        (
            "feature_names",
            PluginValue::string_array(handle.feature_names.clone()),
        ),
        (
            "n_features",
            PluginValue::Int(handle.feature_names.len() as i64),
        ),
        ("n_train", PluginValue::Int(handle.n_train as i64)),
        (
            "max_depth",
            handle
                .max_depth
                .map(|depth| PluginValue::Int(depth as i64))
                .unwrap_or(PluginValue::Nil),
        ),
        (
            "min_samples_leaf",
            PluginValue::Int(handle.min_samples_leaf as i64),
        ),
        (
            "min_samples_split",
            PluginValue::Int(handle.min_samples_split as i64),
        ),
        ("seed", PluginValue::Int(handle.seed as i64)),
    ];
    if let Some(trees) = handle.n_trees {
        fields.push(("n_trees", PluginValue::Int(trees as i64)));
    }
    if handle.task == TreeTask::Classification {
        fields.push(("classes", PluginValue::int_array(handle.classes.clone())));
    }
    Ok(PluginValue::dict(fields))
}

pub(crate) fn handle_tree_train(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(
        options,
        &[
            "task",
            "max_depth",
            "min_samples_leaf",
            "min_samples_split",
            "criterion",
            "seed",
        ],
    )?;
    fit_estimator("tree", false, args, options)
}

pub(crate) fn handle_tree_predict(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    predict_handle(args, options, "tree_predict")
}

pub(crate) fn handle_tree_info(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    info_handle(args, options)
}

pub(crate) fn handle_forest_train(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(
        options,
        &[
            "task",
            "max_depth",
            "min_samples_leaf",
            "min_samples_split",
            "criterion",
            "seed",
            "n_trees",
            "max_features",
        ],
    )?;
    fit_estimator("forest", true, args, options)
}

pub(crate) fn handle_forest_predict(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    predict_handle(args, options, "forest_predict")
}

pub(crate) fn handle_forest_info(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    info_handle(args, options)
}
