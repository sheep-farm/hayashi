//! Shared argument, table and numeric helpers for `hay-num`.

use arrow::array::{Array, ArrayRef, BooleanArray, Float64Array, Int64Array, StringArray};
use hay_plugin_api::PluginValue;
use std::collections::BTreeMap;

pub(crate) fn arg<'a>(
    args: &'a [PluginValue],
    index: usize,
    name: &str,
) -> Result<&'a PluginValue, String> {
    args.get(index)
        .ok_or_else(|| format!("missing argument '{name}'"))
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
        Some(PluginValue::Text(text)) => text
            .trim()
            .parse::<usize>()
            .map_err(|_| format!("option '{key}' must be a non-negative integer")),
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

pub(crate) fn option_string(
    options: &BTreeMap<String, PluginValue>,
    key: &str,
) -> Result<Option<String>, String> {
    match options.get(key) {
        None | Some(PluginValue::Nil) => Ok(None),
        Some(value) => value
            .as_str()
            .map(|text| Some(text.to_string()))
            .ok_or_else(|| format!("option '{key}' must be a string")),
    }
}

pub(crate) fn numeric_arg(args: &[PluginValue], index: usize, name: &str) -> Result<f64, String> {
    let value = arg(args, index, name)?
        .as_f64()
        .ok_or_else(|| format!("{name} must be numeric"))?;
    if !value.is_finite() {
        return Err(format!("{name} must be finite"));
    }
    Ok(value)
}

fn column_f64(name: &str, array: &ArrayRef) -> Result<Vec<f64>, String> {
    if let Some(values) = array.as_any().downcast_ref::<Float64Array>() {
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
    if let Some(values) = array.as_any().downcast_ref::<Int64Array>() {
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
    if let Some(values) = array.as_any().downcast_ref::<BooleanArray>() {
        return Ok((0..values.len())
            .map(|index| {
                if values.is_null(index) {
                    f64::NAN
                } else if values.value(index) {
                    1.0
                } else {
                    0.0
                }
            })
            .collect());
    }
    Err(format!(
        "column '{name}' must be numeric (Arrow type {:?})",
        array.data_type()
    ))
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
    let values = unwrap_series_values(value)
        .to_f64_vec()
        .map_err(|error| format!("{what}: {error}"))?;
    if values.is_empty() {
        return Err(format!("{what}: vector must not be empty"));
    }
    if let Some((index, value)) = values
        .iter()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        return Err(format!("{what}[{index}] must be finite, got {value}"));
    }
    Ok(values)
}

pub(crate) fn numeric_matrix(value: &PluginValue, what: &str) -> Result<Vec<Vec<f64>>, String> {
    let matrix = match unwrap_series_values(value) {
        PluginValue::Table(table) => {
            if table.num_columns() == 0 {
                return Err(format!("{what}: matrix has no columns"));
            }
            let mut columns = Vec::with_capacity(table.num_columns());
            for (name, array) in &table.columns {
                columns.push(column_f64(name, array).map_err(|error| format!("{what}: {error}"))?);
            }
            let rows = table.num_rows();
            let mut out = Vec::with_capacity(rows);
            for row in 0..rows {
                out.push(columns.iter().map(|column| column[row]).collect());
            }
            out
        }
        PluginValue::List(items) => {
            if items.is_empty() {
                return Err(format!("{what}: matrix must not be empty"));
            }
            let mut rows: Vec<Vec<f64>> = Vec::with_capacity(items.len());
            let mut width: Option<usize> = None;
            for (index, item) in items.iter().enumerate() {
                if matches!(
                    item,
                    PluginValue::Float(_)
                        | PluginValue::Int(_)
                        | PluginValue::Bool(_)
                        | PluginValue::Text(_)
                ) {
                    return Err(format!(
                        "{what}: expected a 2-D matrix (list of rows or a DataFrame)"
                    ));
                }
                let row = numeric_vec(item, &format!("{what} row {index}"))?;
                if let Some(expected) = width {
                    if row.len() != expected {
                        return Err(format!(
                            "{what}: row {index} has {} columns, expected {expected}",
                            row.len()
                        ));
                    }
                } else {
                    width = Some(row.len());
                }
                rows.push(row);
            }
            rows
        }
        _ => {
            return Err(format!(
                "{what}: expected a 2-D matrix (list of rows or a DataFrame)"
            ))
        }
    };
    if matrix.is_empty() || matrix[0].is_empty() {
        return Err(format!("{what}: matrix must not be empty"));
    }
    if let Some((row, column, value)) = matrix
        .iter()
        .enumerate()
        .flat_map(|(row, values)| {
            values
                .iter()
                .enumerate()
                .map(move |(column, value)| (row, column, *value))
        })
        .find(|(_, _, value)| !value.is_finite())
    {
        return Err(format!(
            "{what}[{row}][{column}] must be finite, got {value}"
        ));
    }
    Ok(matrix)
}

pub(crate) fn string_vec(value: &PluginValue, what: &str) -> Result<Vec<String>, String> {
    match unwrap_series_values(value) {
        PluginValue::Array(array) => {
            if let Some(values) = array.as_any().downcast_ref::<StringArray>() {
                Ok((0..values.len())
                    .map(|index| {
                        if values.is_null(index) {
                            String::new()
                        } else {
                            values.value(index).to_string()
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
                    .map(|text| text.to_string())
                    .ok_or_else(|| format!("{what}: expected a list of strings"))
            })
            .collect(),
        PluginValue::Text(text) => Ok(vec![text.clone()]),
        _ => Err(format!("{what}: expected a list of strings")),
    }
}

pub(crate) fn matrix_value(rows: &[Vec<f64>]) -> PluginValue {
    PluginValue::List(
        rows.iter()
            .map(|row| PluginValue::float_array(row.clone()))
            .collect(),
    )
}

pub(crate) fn vector_value(values: &[f64]) -> PluginValue {
    PluginValue::float_array(values.to_vec())
}
