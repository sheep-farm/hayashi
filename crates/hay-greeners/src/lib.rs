//! In-process Hayashi plugin for Greeners.
//!
//! First slice: OLS with a neutral Arrow/table interface and a generic
//! `PluginModel` result. The plugin depends only on `hay-plugin-api` and
//! `greeners`; the host converts neutral values to Hayashi values.

use arrow::array::{Array, ArrayRef, Float64Array, Int64Array, StringArray};
use greeners::{CovarianceType, OLS};
use hay_plugin_api::{Plugin, PluginError, PluginModel, PluginTable, PluginValue};
use ndarray::{Array1, Array2};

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

    fn call(&mut self, func_name: &str, args: &[PluginValue]) -> Result<PluginValue, PluginError> {
        match func_name {
            "ols" => handle_ols(args),
            other => Err(PluginError::new(format!("unknown function '{other}'"))),
        }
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
    let mut model = PluginModel::new("OlsResult", summary).with_coefficients(
        terms,
        result.params.to_vec(),
        result.std_errors.to_vec(),
        result.t_values.to_vec(),
        result.p_values.to_vec(),
    );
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
