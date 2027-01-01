//! Numeric standardisation helpers: fit on training data, apply to new data.

use crate::{
    arg, dict_field, numeric_column, numeric_vec, option_text, reject_unknown_options, string_list,
};
use hay_plugin_api::{PluginTable, PluginValue};
use std::collections::BTreeMap;

pub(crate) fn fit_scaler(columns: &[(String, Vec<f64>)]) -> (Vec<f64>, Vec<f64>) {
    let count = columns.first().map(|(_, values)| values.len()).unwrap_or(0) as f64;
    let mut means = Vec::with_capacity(columns.len());
    let mut scales = Vec::with_capacity(columns.len());
    for (_, values) in columns {
        let mean = values.iter().sum::<f64>() / count;
        let variance = values
            .iter()
            .map(|value| (value - mean).powi(2))
            .sum::<f64>()
            / count;
        let mut scale = variance.sqrt();
        if scale < 1e-12 {
            scale = 1.0;
        }
        means.push(mean);
        scales.push(scale);
    }
    (means, scales)
}

fn checked_columns(
    table: &PluginTable,
    names: &[String],
    what: &str,
) -> Result<Vec<(String, Vec<f64>)>, String> {
    if names.is_empty() {
        return Err(format!("{what}: columns cannot be empty"));
    }
    if table.num_rows() == 0 {
        return Err(format!("{what}: table has no rows"));
    }
    let mut columns = Vec::with_capacity(names.len());
    for name in names {
        let values = numeric_column(table, name).map_err(|error| format!("{what}: {error}"))?;
        if values.iter().any(|value| !value.is_finite()) {
            return Err(format!(
                "{what}: column '{name}' contains non-finite values"
            ));
        }
        columns.push((name.clone(), values));
    }
    Ok(columns)
}

fn scaled_table(
    columns: &[(String, Vec<f64>)],
    means: &[f64],
    scales: &[f64],
    prefix: &str,
    what: &str,
) -> Result<PluginTable, String> {
    if means.len() != columns.len() || scales.len() != columns.len() {
        return Err(format!(
            "{what}: scaler metadata does not match the requested columns"
        ));
    }
    let mut output: Vec<(String, Vec<f64>)> = Vec::with_capacity(columns.len());
    for (index, (name, values)) in columns.iter().enumerate() {
        if !means[index].is_finite() || !scales[index].is_finite() || scales[index].abs() < 1e-12 {
            return Err(format!(
                "{what}: invalid scaler parameters for column '{name}'"
            ));
        }
        let column_name = if prefix.is_empty() {
            name.clone()
        } else {
            format!("{prefix}{name}")
        };
        let transformed = values
            .iter()
            .map(|value| (value - means[index]) / scales[index])
            .collect();
        output.push((column_name, transformed));
    }
    PluginTable::from_f64_columns(output).map_err(|error| error.to_string())
}

pub(crate) fn handle_standardize(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["prefix"])?;
    let table = arg(args, 0, "data")?
        .as_table()
        .ok_or_else(|| "standardize: first argument must be a DataFrame/table".to_string())?;
    let names = string_list(arg(args, 1, "columns")?, "columns")?;
    let prefix = option_text(options, "prefix", "")?;
    let columns = checked_columns(table, &names, "standardize")?;
    let (means, scales) = fit_scaler(&columns);
    let output = scaled_table(&columns, &means, &scales, &prefix, "standardize")?;
    Ok(PluginValue::Table(output))
}

pub(crate) fn handle_scaler_fit(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &[])?;
    let table = arg(args, 0, "data")?
        .as_table()
        .ok_or_else(|| "scaler_fit: first argument must be a DataFrame/table".to_string())?;
    let names = string_list(arg(args, 1, "columns")?, "columns")?;
    let columns = checked_columns(table, &names, "scaler_fit")?;
    let (means, scales) = fit_scaler(&columns);
    Ok(PluginValue::dict(vec![
        ("columns", PluginValue::string_array(names.to_vec())),
        ("means", PluginValue::float_array(means)),
        ("scales", PluginValue::float_array(scales)),
        ("n", PluginValue::Int(table.num_rows() as i64)),
        ("backend", PluginValue::Text("builtin-scaler".into())),
    ]))
}

pub(crate) fn handle_scaler_apply(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["prefix"])?;
    let scaler = arg(args, 0, "scaler")?;
    if scaler.as_dict().is_none() {
        return Err("scaler_apply: first argument must be an ml::scaler_fit dict".into());
    }
    let columns_value = dict_field(scaler, "columns")?;
    let names = string_list(columns_value, "scaler.columns")?;
    let means = numeric_vec(dict_field(scaler, "means")?, "scaler.means")?;
    let scales = numeric_vec(dict_field(scaler, "scales")?, "scaler.scales")?;
    let table = arg(args, 1, "data")?
        .as_table()
        .ok_or_else(|| "scaler_apply: second argument must be a DataFrame/table".to_string())?;
    let prefix = option_text(options, "prefix", "")?;
    let columns = checked_columns(table, &names, "scaler_apply")?;
    let output = scaled_table(&columns, &means, &scales, &prefix, "scaler_apply")?;
    Ok(PluginValue::Table(output))
}
