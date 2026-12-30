//! In-process adapter for the neutral `hay-plugin-api` contract.
//!
//! First-party Rust plugins implement [`hay_plugin_api::Plugin`] and are
//! registered into the interpreter with `Interpreter::register_plugin`. They
//! do not depend on Hayashi internals, Greeners or Frenchrs result types: the
//! adapter below is the only place where neutral [`PluginValue`] values are
//! converted to/from Hayashi [`Value`]s.

use super::{
    arrow_to_column, arrow_to_dataframe, column_to_arrow, column_to_value, list_to_column,
    HayashiPlugin,
};
use crate::lang::interpreter::model::{GenericModel, Model};
use crate::lang::interpreter::model_view::ModelView;
use crate::lang::interpreter::value::Value;
use hay_plugin_api::{Plugin, PluginMetadata, PluginModel, PluginTable, PluginValue};
use indexmap::IndexMap;
use ndarray::{Array1, Array2};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

/// Adapter from a neutral in-process [`Plugin`] to the interpreter's internal
/// [`HayashiPlugin`] trait.
pub struct InProcessPlugin {
    inner: Box<dyn Plugin>,
}

impl InProcessPlugin {
    pub fn new(plugin: Box<dyn Plugin>) -> Result<Self, String> {
        let version = plugin.api_version();
        if version != hay_plugin_api::PLUGIN_API_VERSION {
            return Err(format!(
                "plugin '{}' implements API version {} but host expects {}",
                plugin.name(),
                version,
                hay_plugin_api::PLUGIN_API_VERSION
            ));
        }
        Ok(Self { inner: plugin })
    }

    pub fn plugin_metadata(&self) -> PluginMetadata {
        self.inner.metadata()
    }
}

impl HayashiPlugin for InProcessPlugin {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn api_version(&self) -> u32 {
        self.inner.api_version()
    }

    fn metadata(&self) -> PluginMetadata {
        self.inner.metadata()
    }

    fn builtins(&self) -> &'static [hay_plugin_api::PluginBuiltin] {
        self.inner.builtins()
    }

    fn clone_for_thread(&self) -> Option<Box<dyn HayashiPlugin>> {
        let inner = self.inner.clone_box()?;
        let adapter = InProcessPlugin::new(inner).ok()?;
        Some(Box::new(adapter))
    }

    fn call(&mut self, func_name: &str, args: &[Value]) -> Result<Value, String> {
        self.call_with_options(func_name, args, &HashMap::new())
    }

    fn call_with_options(
        &mut self,
        func_name: &str,
        args: &[Value],
        options: &HashMap<String, Value>,
    ) -> Result<Value, String> {
        let mut plugin_args = Vec::with_capacity(args.len());
        for arg in args {
            plugin_args.push(value_to_plugin_value(arg)?);
        }
        let mut plugin_options = BTreeMap::new();
        for (key, value) in options {
            plugin_options.insert(key.clone(), value_to_plugin_value(value)?);
        }
        let result = self
            .inner
            .call_with_options(func_name, &plugin_args, &plugin_options)
            .map_err(|error| format!("plugin '{}': {error}", self.inner.name()))?;
        plugin_value_to_value(result)
    }
}

fn plugin_table_to_dataframe(table: &PluginTable) -> Result<hay_data::DataFrame, String> {
    let mut columns: IndexMap<String, hay_data::Column> = IndexMap::new();
    for (name, array) in &table.columns {
        columns.insert(name.clone(), arrow_to_column(array)?);
    }
    hay_data::DataFrame::from_columns(columns).map_err(|error| error.to_string())
}

fn dataframe_to_plugin_table(df: &hay_data::DataFrame) -> Result<PluginTable, String> {
    let mut columns = Vec::new();
    for name in df.column_names() {
        if let Ok(column) = df.get_column(&name) {
            columns.push((name, column_to_arrow(column)));
        }
    }
    PluginTable::try_new(columns).map_err(|error| error.to_string())
}

fn plugin_array_to_value(array: &arrow::array::ArrayRef) -> Result<Value, String> {
    if matches!(array.data_type(), arrow::datatypes::DataType::Struct(_)) {
        let df = arrow_to_dataframe(array)?;
        return Ok(Value::DataFrame(Arc::new(df)));
    }
    let column = arrow_to_column(array)?;
    Ok(column_to_value(&column))
}

fn value_to_plugin_value(value: &Value) -> Result<PluginValue, String> {
    match value {
        Value::Nil => Ok(PluginValue::Nil),
        Value::Bool(flag) => Ok(PluginValue::Bool(*flag)),
        Value::Int(number) => Ok(PluginValue::Int(*number)),
        Value::Float(number) => Ok(PluginValue::Float(*number)),
        Value::Str(text) => Ok(PluginValue::Text(text.clone())),
        Value::Object(object) => Ok(PluginValue::Object(object.clone())),
        Value::DataFrame(df) => Ok(PluginValue::Table(dataframe_to_plugin_table(df)?)),
        Value::List(items) => {
            if !items.is_empty() {
                if let Some(column) = list_to_column(items) {
                    return Ok(PluginValue::Array(column_to_arrow(&column)));
                }
            }
            let mut out = Vec::with_capacity(items.len());
            for item in items.iter() {
                out.push(value_to_plugin_value(item)?);
            }
            Ok(PluginValue::List(out))
        }
        Value::Dict(map) => {
            let mut out = BTreeMap::new();
            for (key, item) in map.iter() {
                out.insert(key.clone(), value_to_plugin_value(item)?);
            }
            Ok(PluginValue::Dict(out))
        }
        Value::Series(series) => {
            let values = value_to_plugin_value(&Value::List(Arc::new(series.values.clone())))?;
            Ok(PluginValue::dict(vec![
                ("name", PluginValue::Text(series.name.clone())),
                ("values", values),
            ]))
        }
        other => {
            if let Some(view) = other.to_model_view() {
                return Ok(PluginValue::Model(model_view_to_plugin_model(&view)?));
            }
            Err(format!(
                "value type '{}' is not supported by the in-process plugin API yet",
                crate::lang::host_api::value_kind(other)
            ))
        }
    }
}

fn resize_f64(values: Vec<f64>, len: usize) -> Array1<f64> {
    let mut values = values;
    values.resize(len, f64::NAN);
    Array1::from_vec(values)
}

fn resize_terms(terms: Vec<String>, len: usize) -> Vec<String> {
    let mut terms = terms;
    if terms.len() < len {
        for index in terms.len()..len {
            terms.push(format!("x{index}"));
        }
    }
    terms.truncate(len);
    terms
}

fn array2_to_plugin_table(x: &Array2<f64>, names: &[String]) -> Result<PluginTable, String> {
    let mut columns = Vec::with_capacity(x.ncols());
    for col in 0..x.ncols() {
        let values: Vec<f64> = x.column(col).iter().copied().collect();
        let array: arrow::array::ArrayRef = Arc::new(arrow::array::Float64Array::from(values));
        let name = names.get(col).cloned().unwrap_or_else(|| format!("x{col}"));
        columns.push((name, array));
    }
    PluginTable::try_new(columns).map_err(|error| error.to_string())
}

fn plugin_table_to_array2(table: &PluginTable) -> Result<Array2<f64>, String> {
    let columns = table.to_f64_columns().map_err(|error| error.to_string())?;
    if columns.is_empty() {
        return Ok(Array2::zeros((0, 0)));
    }
    let rows = columns[0].1.len();
    let mut data = Vec::with_capacity(rows * columns.len());
    for row in 0..rows {
        for (_, values) in &columns {
            data.push(values[row]);
        }
    }
    Array2::from_shape_vec((rows, columns.len()), data).map_err(|error| error.to_string())
}

fn model_view_to_plugin_model(view: &ModelView) -> Result<PluginModel, String> {
    let mut fit = BTreeMap::new();
    for (key, value) in &view.fit {
        if let Some(number) = scalar_f64(value) {
            fit.insert(key.clone(), number);
        }
    }
    let mut extras = BTreeMap::new();
    for (key, value) in &view.extras {
        extras.insert(key.clone(), value_to_plugin_value(value)?);
    }
    let design_matrix = match &view.x {
        Some(x) => Some(array2_to_plugin_table(x, &view.variable_names)?),
        None => None,
    };
    Ok(PluginModel {
        type_name: view.type_name.clone(),
        summary: view.summary.clone(),
        display: None,
        terms: view.variable_names.clone(),
        estimates: view.params.to_vec(),
        std_errors: view.std_errors.to_vec(),
        test_values: view.test_values.to_vec(),
        p_values: view.p_values.to_vec(),
        conf_lower: view.conf_lower.as_ref().map(|values| values.to_vec()),
        conf_upper: view.conf_upper.as_ref().map(|values| values.to_vec()),
        fit,
        residuals: view.residuals.as_ref().map(|values| values.to_vec()),
        fitted_values: view.fitted_values.as_ref().map(|values| values.to_vec()),
        design_matrix,
        extras,
    })
}

fn scalar_f64(value: &Value) -> Option<f64> {
    match value {
        Value::Float(number) => Some(*number),
        Value::Int(number) => Some(*number as f64),
        _ => None,
    }
}

fn numeric_series(name: &str, values: &[f64]) -> Value {
    Value::Series(Arc::new(crate::lang::interpreter::Series::new(
        name,
        values.iter().map(|&v| Value::Float(v)).collect(),
    )))
}

fn variable_dataframe(terms: &[String], values: &[f64], column: &str) -> Result<Value, String> {
    let term_col: arrow::array::ArrayRef =
        Arc::new(arrow::array::StringArray::from(terms.to_vec()));
    let value_col: arrow::array::ArrayRef =
        Arc::new(arrow::array::Float64Array::from(values.to_vec()));
    let table = PluginTable::try_new(vec![
        ("variable".to_string(), term_col),
        (column.to_string(), value_col),
    ])
    .map_err(|error| error.to_string())?;
    let df = plugin_table_to_dataframe(&table)?;
    Ok(Value::DataFrame(Arc::new(df)))
}

fn coefficients_dataframe(
    terms: &[String],
    params: &[f64],
    std_errors: &[f64],
    test_values: &[f64],
    p_values: &[f64],
    conf_lower: Option<&[f64]>,
    conf_upper: Option<&[f64]>,
) -> Result<Value, String> {
    let term_col: arrow::array::ArrayRef =
        Arc::new(arrow::array::StringArray::from(terms.to_vec()));
    let float_col = |values: &[f64]| -> arrow::array::ArrayRef {
        Arc::new(arrow::array::Float64Array::from(values.to_vec()))
    };
    let mut columns = vec![
        ("variable".to_string(), term_col),
        ("coef".to_string(), float_col(params)),
        ("std_err".to_string(), float_col(std_errors)),
        ("t".to_string(), float_col(test_values)),
        ("p_value".to_string(), float_col(p_values)),
    ];
    if let Some(values) = conf_lower {
        columns.push(("conf_low".to_string(), float_col(values)));
    }
    if let Some(values) = conf_upper {
        columns.push(("conf_high".to_string(), float_col(values)));
    }
    let table = PluginTable::try_new(columns).map_err(|error| error.to_string())?;
    let df = plugin_table_to_dataframe(&table)?;
    Ok(Value::DataFrame(Arc::new(df)))
}

fn plugin_model_to_value(model: PluginModel) -> Result<Value, String> {
    hay_plugin_api::contracts::validate_model_extras(&model.type_name, &model.extras)
        .map_err(|error| format!("model contract: {error}"))?;
    let len = model.estimates.len();
    let type_name = model.type_name;
    let summary = model.summary;
    let display = model.display;
    let design_matrix = match model.design_matrix {
        Some(table) => Some(plugin_table_to_array2(&table)?),
        None => None,
    };
    let terms = resize_terms(model.terms, len);
    let params = resize_f64(model.estimates, len);
    let std_errors = resize_f64(model.std_errors, len);
    let test_values = resize_f64(model.test_values, len);
    let p_values = resize_f64(model.p_values, len);
    let conf_lower = model.conf_lower.map(|values| resize_f64(values, len));
    let conf_upper = model.conf_upper.map(|values| resize_f64(values, len));
    let residuals = model.residuals.map(Array1::from_vec);
    let fitted_values = model.fitted_values.map(Array1::from_vec);
    let fit: HashMap<String, Value> = model
        .fit
        .into_iter()
        .map(|(key, value)| (key, Value::Float(value)))
        .collect();
    let mut extras = HashMap::new();
    for (key, value) in model.extras {
        extras.insert(key, plugin_value_to_value(value)?);
    }
    let coef_df = variable_dataframe(&terms, params.as_slice().unwrap_or(&[]), "coef")?;
    let se_df = variable_dataframe(&terms, std_errors.as_slice().unwrap_or(&[]), "std_err")?;
    let t_df = variable_dataframe(&terms, test_values.as_slice().unwrap_or(&[]), "t")?;
    let p_df = variable_dataframe(&terms, p_values.as_slice().unwrap_or(&[]), "p_value")?;
    let coefficients_df = coefficients_dataframe(
        &terms,
        params.as_slice().unwrap_or(&[]),
        std_errors.as_slice().unwrap_or(&[]),
        test_values.as_slice().unwrap_or(&[]),
        p_values.as_slice().unwrap_or(&[]),
        conf_lower.as_ref().and_then(|values| values.as_slice()),
        conf_upper.as_ref().and_then(|values| values.as_slice()),
    )?;
    let conf_lower_df = match &conf_lower {
        Some(values) => Some(variable_dataframe(
            &terms,
            values.as_slice().unwrap_or(&[]),
            "conf_low",
        )?),
        None => None,
    };
    let mut fields = fit.clone();
    for (key, value) in &extras {
        if !key.starts_with('_') {
            fields.insert(key.clone(), value.clone());
        }
    }
    fields.insert(
        "terms".into(),
        Value::List(Arc::new(terms.iter().cloned().map(Value::Str).collect())),
    );
    fields.insert(
        "variable_names".into(),
        Value::List(Arc::new(terms.iter().cloned().map(Value::Str).collect())),
    );
    fields.insert("params".into(), coef_df.clone());
    fields.insert("coef".into(), coef_df.clone());
    fields.insert("coefficients".into(), coefficients_df);
    fields.insert("std_errors".into(), se_df.clone());
    fields.insert("se".into(), se_df.clone());
    fields.insert("std_err".into(), se_df);
    fields.insert("t_values".into(), t_df.clone());
    fields.insert("t".into(), t_df);
    fields.insert("p_values".into(), p_df.clone());
    fields.insert("p".into(), p_df);
    fields.insert("summary".into(), Value::Str(summary.clone()));
    fields.insert(
        "display".into(),
        Value::Str(display.clone().unwrap_or_else(|| summary.clone())),
    );
    fields.insert("type_name".into(), Value::Str(type_name.clone()));
    if let Some(df) = conf_lower_df {
        fields.insert("conf_lower".into(), df);
    }
    if let Some(ref values) = conf_upper {
        fields.insert(
            "conf_upper".into(),
            variable_dataframe(&terms, values.as_slice().unwrap_or(&[]), "conf_high")?,
        );
    }
    if let Some(ref values) = residuals {
        fields.insert(
            "residuals".into(),
            numeric_series("residuals", values.as_slice().unwrap_or(&[])),
        );
    }
    if let Some(ref values) = fitted_values {
        let fitted = numeric_series("fitted", values.as_slice().unwrap_or(&[]));
        fields.insert("fitted".into(), fitted.clone());
        fields.insert("fitted_values".into(), fitted);
    }
    // Legacy field aliases shared by OLS-like models.
    for (legacy, canonical) in [
        ("r_squared", "r2"),
        ("adj_r_squared", "adj_r2"),
        ("f_statistic", "f_stat"),
        ("log_likelihood", "log_lik"),
    ] {
        if let Some(value) = fields.get(canonical).cloned() {
            fields.entry(legacy.to_string()).or_insert(value);
        }
    }
    if let Some(value) = fields.get("n").cloned() {
        fields.entry("n_obs".to_string()).or_insert(value);
    }
    if let Some(value) = fields.get("n_obs").cloned() {
        fields.entry("n".to_string()).or_insert(value);
    }
    // Explicit plugin extras take precedence over generic field aliases such as
    // coefficient tables (`se`, `t`), so structured extras remain reachable.
    for (key, value) in &extras {
        if !key.starts_with('_') {
            fields.insert(key.clone(), value.clone());
        }
    }
    let view = ModelView {
        type_name,
        summary,
        variable_names: terms,
        params,
        std_errors,
        test_values,
        p_values,
        conf_lower,
        conf_upper,
        fit,
        residuals,
        fitted_values,
        x: design_matrix,
        extras,
    };
    let model: Arc<dyn Model> = Arc::new(GenericModel::new(view, fields).with_display(display));
    Ok(Value::Model(model))
}

fn plugin_value_to_value(value: PluginValue) -> Result<Value, String> {
    match value {
        PluginValue::Nil => Ok(Value::Nil),
        PluginValue::Bool(flag) => Ok(Value::Bool(flag)),
        PluginValue::Int(number) => Ok(Value::Int(number)),
        PluginValue::Float(number) => Ok(Value::Float(number)),
        PluginValue::Text(text) => Ok(Value::Str(text)),
        PluginValue::Array(array) => plugin_array_to_value(&array),
        PluginValue::Table(table) => {
            let df = plugin_table_to_dataframe(&table)?;
            Ok(Value::DataFrame(Arc::new(df)))
        }
        PluginValue::List(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(plugin_value_to_value(item)?);
            }
            Ok(Value::List(Arc::new(out)))
        }
        PluginValue::Dict(map) => {
            let mut out = HashMap::new();
            for (key, item) in map {
                out.insert(key, plugin_value_to_value(item)?);
            }
            Ok(Value::Dict(Arc::new(out)))
        }
        PluginValue::Model(model) => plugin_model_to_value(model),
        PluginValue::Object(object) => Ok(Value::Object(object)),
    }
}
