//! In-process Hayashi plugin for Greeners.
//!
//! First slice: OLS with a neutral Arrow/table interface and a generic
//! `PluginModel` result. The plugin depends only on `hay-plugin-api` and
//! `greeners`; the host converts neutral values to Hayashi values.

use arrow::array::{Array, ArrayRef, BooleanArray, Float64Array, Int64Array, StringArray};
use greeners::{CovarianceType, DataFrame, Formula, OLS};
use hay_plugin_api::{Plugin, PluginBuiltin, PluginError, PluginModel, PluginTable, PluginValue};
use indexmap::IndexMap;
use ndarray::{Array1, Array2};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Greeners in-process plugin.
#[derive(Default)]
pub struct GreenersPlugin;

impl GreenersPlugin {
    pub fn new() -> Self {
        Self
    }
}

impl Plugin for GreenersPlugin {
    fn name(&self) -> &str {
        "greeners"
    }

    fn version(&self) -> &str {
        env!("CARGO_PKG_VERSION")
    }

    fn description(&self) -> Option<&str> {
        Some("Greeners econometrics models (in-process slice)")
    }

    fn builtins(&self) -> &'static [PluginBuiltin] {
        &[PluginBuiltin {
            name: "fmb",
            function: "fmb",
        }]
    }

    fn call(&mut self, func_name: &str, args: &[PluginValue]) -> Result<PluginValue, PluginError> {
        match func_name {
            "ols" => handle_ols(args),
            "fmb" | "fama_macbeth" => handle_fmb(args),
            other => Err(PluginError::new(format!("unknown function '{other}'"))),
        }
    }

    fn call_with_options(
        &mut self,
        func_name: &str,
        args: &[PluginValue],
        options: &BTreeMap<String, PluginValue>,
    ) -> Result<PluginValue, PluginError> {
        if options.is_empty() {
            return self.call(func_name, args);
        }
        let mut args = args.to_vec();
        match func_name {
            "ols" => {
                reject_unknown_options(options, &["cov", "cov_type"])?;
                if let Some(cov) = options.get("cov").or_else(|| options.get("cov_type")) {
                    let is_table = matches!(args.first(), Some(PluginValue::Table(_)));
                    let cov_index = if is_table { 3 } else { 2 };
                    set_arg(&mut args, cov_index, cov.clone());
                }
            }
            "fmb" | "fama_macbeth" => {
                reject_unknown_options(options, &["time", "nw", "nw_lags"])?;
                if let Some(time) = options.get("time") {
                    set_arg(&mut args, 3, time.clone());
                }
                if let Some(nw) = options.get("nw").or_else(|| options.get("nw_lags")) {
                    set_arg(&mut args, 4, nw.clone());
                }
            }
            _ => return self.call(func_name, &args),
        }
        self.call(func_name, &args)
    }
}

fn arg<'a>(
    args: &'a [PluginValue],
    index: usize,
    name: &str,
) -> Result<&'a PluginValue, PluginError> {
    args.get(index)
        .ok_or_else(|| PluginError::new(format!("missing argument '{name}'")))
}

fn parse_cov_type(value: Option<&PluginValue>) -> Result<CovarianceType, PluginError> {
    let Some(value) = value else {
        return Ok(CovarianceType::HC3);
    };
    if matches!(value, PluginValue::Nil) {
        return Ok(CovarianceType::HC3);
    }
    let text = value
        .as_str()
        .ok_or_else(|| PluginError::new("cov_type must be a string"))?
        .to_lowercase();
    match text.replace(['_', '-', ' '], "").as_str() {
        "ols" | "nonrobust" | "none" | "classical" | "" => Ok(CovarianceType::NonRobust),
        "hc1" => Ok(CovarianceType::HC1),
        "hc2" => Ok(CovarianceType::HC2),
        "hc3" => Ok(CovarianceType::HC3),
        "hc4" => Ok(CovarianceType::HC4),
        other => Err(PluginError::new(format!(
            "unsupported covariance type '{other}' (use ols/nonrobust or HC1-HC4)"
        ))),
    }
}

fn column_f64(table: &PluginTable, name: &str) -> Result<Vec<f64>, PluginError> {
    let array = table
        .column(name)
        .ok_or_else(|| PluginError::new(format!("DataFrame has no column '{name}'")))?;
    if let Some(values) = array.as_any().downcast_ref::<Float64Array>() {
        return Ok(values.iter().map(|v| v.unwrap_or(f64::NAN)).collect());
    }
    if let Some(values) = array.as_any().downcast_ref::<Int64Array>() {
        return Ok(values.iter().map(|v| v.unwrap_or(0) as f64).collect());
    }
    Err(PluginError::new(format!(
        "column '{name}' is not numeric (Arrow type {:?})",
        array.data_type()
    )))
}

fn is_numeric_column(array: &ArrayRef) -> bool {
    array.as_any().is::<Float64Array>() || array.as_any().is::<Int64Array>()
}

fn string_list(value: Option<&PluginValue>) -> Result<Option<Vec<String>>, PluginError> {
    let Some(value) = value else {
        return Ok(None);
    };
    match value {
        PluginValue::Nil => Ok(None),
        PluginValue::Text(text) => Ok(Some(vec![text.clone()])),
        PluginValue::List(items) => {
            let mut names = Vec::with_capacity(items.len());
            for item in items {
                names.push(
                    item.as_str()
                        .ok_or_else(|| PluginError::new("column list must contain strings"))?
                        .to_string(),
                );
            }
            Ok(Some(names))
        }
        PluginValue::Array(array) => {
            if let Some(values) = array.as_any().downcast_ref::<StringArray>() {
                Ok(Some(
                    values
                        .iter()
                        .map(|value| value.unwrap_or("").to_string())
                        .collect(),
                ))
            } else {
                Err(PluginError::new("column list must be strings"))
            }
        }
        _ => Err(PluginError::new("column list must be strings or nil")),
    }
}

fn numeric_columns(table: &PluginTable) -> Result<Vec<(String, Vec<f64>)>, PluginError> {
    let mut out = Vec::new();
    for (name, array) in &table.columns {
        if !is_numeric_column(array) {
            continue;
        }
        out.push((name.clone(), column_f64(table, name)?));
    }
    if out.is_empty() {
        return Err(PluginError::new("OLS: no numeric columns found"));
    }
    Ok(out)
}

fn build_design(intercept: bool, columns: &[(String, Vec<f64>)]) -> (Vec<String>, Array2<f64>) {
    let rows = columns.first().map(|(_, values)| values.len()).unwrap_or(0);
    let cols = columns.len() + usize::from(intercept);
    let mut names = Vec::with_capacity(cols);
    let mut data = Vec::with_capacity(rows * cols);
    if intercept {
        names.push("_cons".to_string());
    }
    for (name, _) in columns {
        names.push(name.clone());
    }
    for row in 0..rows {
        if intercept {
            data.push(1.0);
        }
        for (_, values) in columns {
            data.push(values[row]);
        }
    }
    (
        names,
        Array2::from_shape_vec((rows, cols), data).expect("design matrix shape"),
    )
}

fn handle_ols(args: &[PluginValue]) -> Result<PluginValue, PluginError> {
    let (y, (terms, x), cov_type) = match arg(args, 0, "data")? {
        PluginValue::Table(table) => {
            let y_name = arg(args, 1, "y")?
                .as_str()
                .ok_or_else(|| PluginError::new("ols: y column must be a string"))?;
            let y_values = column_f64(table, y_name)?;
            let requested = string_list(args.get(2))?;
            let mut regressors = Vec::new();
            if let Some(names) = requested.filter(|names| !names.is_empty()) {
                for name in names {
                    regressors.push((name.clone(), column_f64(table, &name)?));
                }
            } else {
                for (name, values) in numeric_columns(table)? {
                    if name != y_name {
                        regressors.push((name, values));
                    }
                }
            }
            if regressors.is_empty() {
                return Err(PluginError::new(format!(
                    "ols: no regressors selected for '{y_name}'"
                )));
            }
            let (terms, x) = build_design(true, &regressors);
            let cov_type = parse_cov_type(args.get(3))?;
            (y_values, (terms, x), cov_type)
        }
        PluginValue::Array(_) | PluginValue::List(_) => {
            let y_values = args
                .first()
                .ok_or_else(|| PluginError::new("ols: missing y"))?
                .to_f64_vec()
                .map_err(|error| PluginError::new(format!("ols: y: {error}")))?;
            let matrix_value = arg(args, 1, "x")?;
            let regressors = match matrix_value {
                PluginValue::Table(table) => numeric_columns(table)?,
                PluginValue::List(items) => {
                    let mut cols = Vec::new();
                    for (index, item) in items.iter().enumerate() {
                        let values = item
                            .to_f64_vec()
                            .map_err(|error| PluginError::new(format!("ols: x: {error}")))?;
                        cols.push((format!("x{}", index + 1), values));
                    }
                    cols
                }
                _ => {
                    return Err(PluginError::new(
                        "ols: x must be a numeric table or list of numeric columns",
                    ))
                }
            };
            if regressors.is_empty() {
                return Err(PluginError::new("ols: no regressors"));
            }
            let (terms, x) = build_design(true, &regressors);
            let cov_type = parse_cov_type(args.get(2))?;
            (y_values, (terms, x), cov_type)
        }
        _ => {
            return Err(PluginError::new(
                "ols expects (DataFrame, y_col [, x_cols [, cov_type]]) or (y, x [, cov_type])",
            ))
        }
    };
    let y = Array1::from_vec(y.clone());
    if x.nrows() != y.len() || x.ncols() == 0 {
        return Err(PluginError::new(format!(
            "ols: y has {} observations but design matrix is {}x{}",
            y.len(),
            x.nrows(),
            x.ncols()
        )));
    }
    let result = OLS::fit(&y, &x, cov_type)
        .map_err(|error| PluginError::new(format!("OLS failed: {error}")))?;
    let display = result.to_string();
    let fitted = x.dot(&result.params);
    let residuals: Vec<f64> = y
        .iter()
        .zip(fitted.iter())
        .map(|(&yi, &fi)| yi - fi)
        .collect();
    let summary = format!(
        "OLS(k={}, n={}), R2={:.4}",
        result.params.len(),
        result.n_obs,
        result.r_squared
    );
    let mut model = PluginModel::new("OlsResult", summary)
        .with_coefficients(
            terms,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display);
    model.conf_lower = Some(result.conf_lower.to_vec());
    model.conf_upper = Some(result.conf_upper.to_vec());
    model.residuals = Some(residuals);
    model.fitted_values = Some(fitted.to_vec());
    model.fit.insert("r2".into(), result.r_squared);
    model.fit.insert("adj_r2".into(), result.adj_r_squared);
    model.fit.insert("n".into(), result.n_obs as f64);
    model.fit.insert("f_stat".into(), result.f_statistic);
    model.fit.insert("prob_f".into(), result.prob_f);
    model.fit.insert("log_lik".into(), result.log_likelihood);
    model.fit.insert("aic".into(), result.aic);
    model.fit.insert("bic".into(), result.bic);
    model.fit.insert("sigma".into(), result.sigma);
    Ok(PluginValue::Model(model))
}

fn plugin_table_to_dataframe(table: &PluginTable) -> Result<DataFrame, PluginError> {
    let mut columns: IndexMap<String, greeners::Column> = IndexMap::new();
    for (name, array) in &table.columns {
        let column = if let Some(values) = array.as_any().downcast_ref::<Float64Array>() {
            greeners::Column::Float(Array1::from(
                values
                    .iter()
                    .map(|v| v.unwrap_or(f64::NAN))
                    .collect::<Vec<_>>(),
            ))
        } else if let Some(values) = array.as_any().downcast_ref::<Int64Array>() {
            greeners::Column::Int(Array1::from(
                values.iter().map(|v| v.unwrap_or(0)).collect::<Vec<_>>(),
            ))
        } else if let Some(values) = array.as_any().downcast_ref::<BooleanArray>() {
            greeners::Column::Bool(Array1::from(
                values
                    .iter()
                    .map(|v| v.unwrap_or(false))
                    .collect::<Vec<_>>(),
            ))
        } else if let Some(values) = array.as_any().downcast_ref::<StringArray>() {
            greeners::Column::String(Array1::from(
                values
                    .iter()
                    .map(|v| v.unwrap_or("").to_string())
                    .collect::<Vec<_>>(),
            ))
        } else {
            return Err(PluginError::new(format!(
                "column '{name}' has unsupported Arrow type {:?}",
                array.data_type()
            )));
        };
        columns.insert(name.clone(), column);
    }
    DataFrame::from_columns(columns)
        .map_err(|error| PluginError::new(format!("DataFrame error: {error}")))
}

fn handle_fmb(args: &[PluginValue]) -> Result<PluginValue, PluginError> {
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "fmb: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("fmb: y column must be a string"))?;
    if table.column(y_name).is_none() {
        return Err(PluginError::new(format!(
            "fmb: DataFrame has no column '{y_name}'"
        )));
    }
    let x_names = string_list(args.get(2))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("fmb: regressor column list cannot be empty"))?;
    for name in &x_names {
        if table.column(name).is_none() {
            return Err(PluginError::new(format!(
                "fmb: DataFrame has no column '{name}'"
            )));
        }
    }
    let time_col = arg(args, 3, "time")?
        .as_str()
        .ok_or_else(|| PluginError::new("fmb: time column must be a string"))?
        .to_string();
    if table.column(&time_col).is_none() {
        return Err(PluginError::new(format!(
            "fmb: DataFrame has no time column '{time_col}'"
        )));
    }
    let nw_lags = match args.get(4) {
        None | Some(PluginValue::Nil) => 0usize,
        Some(value) => {
            let value = value
                .as_i64()
                .ok_or_else(|| PluginError::new("fmb: nw_lags must be an integer"))?;
            if value < 0 {
                return Err(PluginError::new("fmb: nw_lags must be non-negative"));
            }
            value as usize
        }
    };
    let formula_text = format!("{} ~ {}", y_name, x_names.join(" + "));
    let formula = Formula::parse(&formula_text)
        .map_err(|error| PluginError::new(format!("fmb: formula error: {error}")))?;
    let df = plugin_table_to_dataframe(table)?;
    let result = greeners::fama_macbeth::FamaMacBeth::fit(&formula, &df, &time_col, nw_lags)
        .map_err(|error| PluginError::new(format!("Fama-MacBeth failed: {error}")))?;
    let summary = format!(
        "FamaMacBeth(k={}, n_periods={}, n_obs_total={}), NWlags={}",
        result.params.len(),
        result.n_periods,
        result.n_obs_total,
        result.nw_lags
    );
    let display = result.to_string();
    let coefficients = coef_table(
        &result.variable_names,
        result.params.as_slice().unwrap_or(&[]),
        result.std_errors.as_slice().unwrap_or(&[]),
        result.t_values.as_slice().unwrap_or(&[]),
        result.p_values.as_slice().unwrap_or(&[]),
    )?;
    let mut model = PluginModel::new("FamaMacBethResult", summary)
        .with_coefficients(
            result.variable_names,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display);
    model
        .fit
        .insert("n_periods".into(), result.n_periods as f64);
    model
        .fit
        .insert("n_obs_total".into(), result.n_obs_total as f64);
    model.fit.insert("nw_lags".into(), result.nw_lags as f64);
    model
        .extras
        .insert("coefficients".into(), PluginValue::Table(coefficients));
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("n_periods", PluginValue::Int(result.n_periods as i64)),
            ("n_obs_total", PluginValue::Int(result.n_obs_total as i64)),
            ("nw_lags", PluginValue::Int(result.nw_lags as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn coef_table(
    names: &[String],
    params: &[f64],
    std_errors: &[f64],
    t_values: &[f64],
    p_values: &[f64],
) -> Result<PluginTable, PluginError> {
    let name_col: ArrayRef = Arc::new(StringArray::from(
        (0..params.len())
            .map(|index| {
                names
                    .get(index)
                    .cloned()
                    .unwrap_or_else(|| format!("x{index}"))
            })
            .collect::<Vec<_>>(),
    ));
    let float_col = |values: Vec<f64>| -> ArrayRef { Arc::new(Float64Array::from(values)) };
    PluginTable::try_new(vec![
        ("variable".to_string(), name_col),
        ("coef".to_string(), float_col(params.to_vec())),
        ("std_err".to_string(), float_col(std_errors.to_vec())),
        ("t".to_string(), float_col(t_values.to_vec())),
        ("p_value".to_string(), float_col(p_values.to_vec())),
    ])
}

fn set_arg(args: &mut Vec<PluginValue>, index: usize, value: PluginValue) {
    while args.len() <= index {
        args.push(PluginValue::Nil);
    }
    args[index] = value;
}

fn reject_unknown_options(
    options: &BTreeMap<String, PluginValue>,
    allowed: &[&str],
) -> Result<(), PluginError> {
    for key in options.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(PluginError::new(format!("unknown option '{key}'")));
        }
    }
    Ok(())
}
