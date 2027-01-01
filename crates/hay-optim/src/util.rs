use arrow::array::{Array, ArrayRef, BooleanArray, Float64Array, Int64Array, StringArray};
use hay_plugin_api::{PluginTable, PluginValue};
use microlp::{ComparisonOp, SolveOptions};
use std::collections::BTreeMap;
use std::time::Duration;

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

pub(crate) fn option_bool(
    options: &BTreeMap<String, PluginValue>,
    key: &str,
    default: bool,
) -> Result<bool, String> {
    match options.get(key) {
        None | Some(PluginValue::Nil) => Ok(default),
        Some(PluginValue::Bool(value)) => Ok(*value),
        Some(PluginValue::Int(value)) => Ok(*value != 0),
        Some(PluginValue::Float(value)) => Ok(*value != 0.0),
        Some(PluginValue::Text(value)) => match value.to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" => Ok(true),
            "false" | "0" | "no" => Ok(false),
            _ => Err(format!("option '{key}' must be true or false")),
        },
        Some(_) => Err(format!("option '{key}' must be true or false")),
    }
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

pub(crate) fn numeric_column(table: &PluginTable, name: &str) -> Result<Vec<f64>, String> {
    let array = table
        .column(name)
        .ok_or_else(|| format!("column '{name}' not found in DataFrame"))?;
    column_f64(name, array)
}

pub(crate) fn string_column(table: &PluginTable, name: &str) -> Result<Vec<String>, String> {
    let array = table
        .column(name)
        .ok_or_else(|| format!("column '{name}' not found in DataFrame"))?;
    if let Some(values) = array.as_any().downcast_ref::<StringArray>() {
        return Ok((0..values.len())
            .map(|index| {
                if values.is_null(index) {
                    String::new()
                } else {
                    values.value(index).to_string()
                }
            })
            .collect());
    }
    Err(format!(
        "column '{name}' must be a string column (Arrow type {:?})",
        array.data_type()
    ))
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
        PluginValue::Text(text) => Ok(text
            .split(',')
            .map(str::trim)
            .filter(|part| !part.is_empty())
            .map(str::to_string)
            .collect()),
        _ => Err(format!(
            "{what}: expected a list of strings (or comma-separated text)"
        )),
    }
}

pub(crate) fn option_names(
    options: &BTreeMap<String, PluginValue>,
    key: &str,
    expected: usize,
    what: &str,
) -> Result<Option<Vec<String>>, String> {
    match options.get(key) {
        None | Some(PluginValue::Nil) => Ok(None),
        Some(value) => {
            let names = string_vec(value, what)?;
            if names.len() != expected {
                return Err(format!(
                    "{what}: expected {expected} names, got {}",
                    names.len()
                ));
            }
            Ok(Some(names))
        }
    }
}

pub(crate) fn numeric_matrix(value: &PluginValue, what: &str) -> Result<Vec<Vec<f64>>, String> {
    match unwrap_series_values(value) {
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
            Ok(out)
        }
        PluginValue::List(items) => {
            if items.is_empty() {
                return Ok(Vec::new());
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
                        "{what}: expected a 2-D matrix (list of rows or a DataFrame), got a 1-D list"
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
            Ok(rows)
        }
        _ => Err(format!(
            "{what}: expected a 2-D matrix (list of rows or a DataFrame)"
        )),
    }
}

pub(crate) fn require_finite(values: &[f64], what: &str) -> Result<(), String> {
    if let Some((index, value)) = values
        .iter()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        return Err(format!("{what}[{index}] must be finite, got {value}"));
    }
    Ok(())
}

pub(crate) fn require_finite_matrix(matrix: &[Vec<f64>], what: &str) -> Result<(), String> {
    for (row, values) in matrix.iter().enumerate() {
        require_finite(values, &format!("{what}[{row}]"))?;
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ConstraintOp {
    Le,
    Ge,
    Eq,
}

impl ConstraintOp {
    pub(crate) fn parse(text: &str) -> Result<Self, String> {
        match text.trim().to_ascii_lowercase().as_str() {
            "<=" | "<" | "le" | "lte" | "≤" => Ok(Self::Le),
            ">=" | ">" | "ge" | "gte" | "≥" => Ok(Self::Ge),
            "=" | "==" | "eq" => Ok(Self::Eq),
            other => Err(format!(
                "unknown constraint operator '{other}' (use <=, >= or =)"
            )),
        }
    }

    pub(crate) fn to_microlp(self) -> ComparisonOp {
        match self {
            Self::Le => ComparisonOp::Le,
            Self::Ge => ComparisonOp::Ge,
            Self::Eq => ComparisonOp::Eq,
        }
    }
}

pub(crate) fn parse_ops(
    options: &BTreeMap<String, PluginValue>,
    rows: usize,
) -> Result<Vec<ConstraintOp>, String> {
    match options.get("ops") {
        None | Some(PluginValue::Nil) => Ok(vec![ConstraintOp::Le; rows]),
        Some(value) => {
            let texts = string_vec(value, "ops")?;
            let ops = texts
                .iter()
                .map(|text| ConstraintOp::parse(text))
                .collect::<Result<Vec<_>, _>>()?;
            if ops.len() == rows {
                Ok(ops)
            } else if ops.len() == 1 && rows != 1 {
                Ok(vec![ops[0]; rows])
            } else if rows == 0 && ops.is_empty() {
                Ok(Vec::new())
            } else {
                Err(format!("ops: expected {rows} operators, got {}", ops.len()))
            }
        }
    }
}

pub(crate) fn parse_maximize(
    options: &BTreeMap<String, PluginValue>,
    default: bool,
) -> Result<bool, String> {
    let from_bool = match options.get("maximize") {
        None | Some(PluginValue::Nil) => None,
        Some(_) => Some(option_bool(options, "maximize", default)?),
    };
    let from_sense = match options.get("sense") {
        None | Some(PluginValue::Nil) => None,
        Some(value) => {
            let text = as_text(value, "sense")?.to_ascii_lowercase();
            match text.as_str() {
                "max" | "maximize" | "maximum" => Some(true),
                "min" | "minimize" | "minimum" => Some(false),
                _ => return Err(format!("sense: unknown value '{text}' (use min or max)")),
            }
        }
    };
    match (from_bool, from_sense) {
        (Some(a), Some(b)) if a != b => {
            Err("optim: options 'maximize' and 'sense' conflict".into())
        }
        (Some(a), _) => Ok(a),
        (_, Some(b)) => Ok(b),
        _ => Ok(default),
    }
}

fn parse_bound_text(text: &str, what: &str) -> Result<f64, String> {
    match text.trim().to_ascii_lowercase().as_str() {
        "inf" | "+inf" | "infinity" | "+infinity" => Ok(f64::INFINITY),
        "-inf" | "-infinity" => Ok(f64::NEG_INFINITY),
        "free" => Ok(if what == "lb" {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        }),
        other => other
            .parse::<f64>()
            .map_err(|_| format!("{what}: invalid bound '{other}'")),
    }
}

fn parse_bound_scalar(value: &PluginValue, what: &str) -> Result<Option<f64>, String> {
    match value {
        PluginValue::Float(value) => Ok(Some(*value)),
        PluginValue::Int(value) => Ok(Some(*value as f64)),
        PluginValue::Text(text) => parse_bound_text(text, what).map(Some),
        _ => Ok(None),
    }
}

fn parse_bound_vec(
    value: Option<&PluginValue>,
    n: usize,
    default: f64,
    what: &str,
) -> Result<Vec<f64>, String> {
    let Some(value) = value else {
        return Ok(vec![default; n]);
    };
    let value = unwrap_series_values(value);
    if matches!(value, PluginValue::Nil) {
        return Ok(vec![default; n]);
    }
    if let Some(scalar) = parse_bound_scalar(value, what)? {
        return Ok(vec![scalar; n]);
    }
    let out = match value {
        PluginValue::Array(array) => {
            if let Some(strings) = array.as_any().downcast_ref::<StringArray>() {
                (0..strings.len())
                    .map(|index| {
                        if strings.is_null(index) {
                            Err(format!("{what}: null bound at index {index}"))
                        } else {
                            parse_bound_text(strings.value(index), what)
                        }
                    })
                    .collect::<Result<Vec<_>, _>>()?
            } else {
                column_f64(what, array)?
            }
        }
        PluginValue::List(items) => items
            .iter()
            .map(|item| {
                parse_bound_scalar(item, what)?
                    .ok_or_else(|| format!("{what}: bound values must be numeric or text"))
            })
            .collect::<Result<Vec<_>, _>>()?,
        _ => return Err(format!("{what}: expected a scalar or a list of {n} bounds")),
    };
    if out.len() != n {
        return Err(format!("{what}: expected {n} bounds, got {}", out.len()));
    }
    Ok(out)
}

pub(crate) fn parse_bounds(
    options: &BTreeMap<String, PluginValue>,
    n: usize,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let lb = parse_bound_vec(options.get("lb"), n, 0.0, "lb")?;
    let ub = parse_bound_vec(options.get("ub"), n, f64::INFINITY, "ub")?;
    for index in 0..n {
        if lb[index].is_nan() || ub[index].is_nan() {
            return Err(format!("bounds for variable {index} cannot be NaN"));
        }
        if lb[index] == f64::INFINITY {
            return Err(format!("lb[{index}] cannot be +inf"));
        }
        if ub[index] == f64::NEG_INFINITY {
            return Err(format!("ub[{index}] cannot be -inf"));
        }
    }
    Ok((lb, ub))
}

pub(crate) fn parse_solve_options(
    options: &BTreeMap<String, PluginValue>,
) -> Result<SolveOptions, String> {
    let mut out = SolveOptions::default();
    if let Some(value) = options.get("time_limit") {
        if !matches!(value, PluginValue::Nil) {
            let seconds = value
                .as_f64()
                .ok_or_else(|| "time_limit must be numeric".to_string())?;
            if !seconds.is_finite() || seconds <= 0.0 {
                return Err("time_limit must be a positive number of seconds".into());
            }
            out.time_limit = Some(Duration::from_secs_f64(seconds));
        }
    }
    if let Some(value) = options.get("mip_gap") {
        if !matches!(value, PluginValue::Nil) {
            let gap = value
                .as_f64()
                .ok_or_else(|| "mip_gap must be numeric".to_string())?;
            if !gap.is_finite() || gap < 0.0 {
                return Err("mip_gap must be a finite non-negative number".into());
            }
            out.mip_gap = gap;
        }
    }
    if let Some(value) = options.get("node_limit") {
        if !matches!(value, PluginValue::Nil) {
            let limit = value
                .as_i64()
                .ok_or_else(|| "node_limit must be a positive integer".to_string())?;
            if limit <= 0 {
                return Err("node_limit must be a positive integer".into());
            }
            out.node_limit = Some(limit as u64);
        }
    }
    if let Some(value) = options.get("presolve") {
        if !matches!(value, PluginValue::Nil) {
            out.presolve = option_bool(options, "presolve", true)?;
        }
    }
    if let Some(value) = options.get("int_tol") {
        if !matches!(value, PluginValue::Nil) {
            let tolerance = value
                .as_f64()
                .ok_or_else(|| "int_tol must be numeric".to_string())?;
            if !tolerance.is_finite() || !(0.0..0.5).contains(&tolerance) {
                return Err("int_tol must be finite and in [0, 0.5)".into());
            }
            out.int_tol = tolerance;
        }
    }
    if let Some(value) = options.get("feasibility_tol") {
        if !matches!(value, PluginValue::Nil) {
            let tolerance = value
                .as_f64()
                .ok_or_else(|| "feasibility_tol must be numeric".to_string())?;
            if !tolerance.is_finite() || tolerance < 1e-10 {
                return Err("feasibility_tol must be finite and at least 1e-10".into());
            }
            out.tolerances.feasibility = tolerance;
        }
    }
    if let Some(value) = options.get("prune_epsilon") {
        if !matches!(value, PluginValue::Nil) {
            let tolerance = value
                .as_f64()
                .ok_or_else(|| "prune_epsilon must be numeric".to_string())?;
            if !tolerance.is_finite() || tolerance < 0.0 {
                return Err("prune_epsilon must be a finite non-negative number".into());
            }
            out.tolerances.prune_epsilon = tolerance;
        }
    }
    Ok(out)
}

pub(crate) struct ResultFields {
    pub status: String,
    pub termination: String,
    pub has_solution: bool,
    pub objective: Option<f64>,
    pub x: Vec<f64>,
    pub duals: Vec<f64>,
    pub reduced_costs: Vec<f64>,
    pub slacks: Vec<f64>,
    pub names: Option<Vec<String>>,
    pub n_vars: usize,
    pub n_constraints: usize,
    pub iterations: u64,
    pub nodes: u64,
    pub gap: Option<f64>,
    pub backend: &'static str,
}

pub(crate) fn result_pairs(fields: &ResultFields) -> Vec<(&'static str, PluginValue)> {
    let mut out = vec![
        ("status", PluginValue::Text(fields.status.clone())),
        ("termination", PluginValue::Text(fields.termination.clone())),
        ("has_solution", PluginValue::Bool(fields.has_solution)),
        (
            "objective",
            fields
                .objective
                .map(PluginValue::Float)
                .unwrap_or(PluginValue::Nil),
        ),
        ("x", PluginValue::float_array(fields.x.clone())),
        ("duals", PluginValue::float_array(fields.duals.clone())),
        (
            "reduced_costs",
            PluginValue::float_array(fields.reduced_costs.clone()),
        ),
        ("slacks", PluginValue::float_array(fields.slacks.clone())),
        ("n_vars", PluginValue::Int(fields.n_vars as i64)),
        (
            "n_constraints",
            PluginValue::Int(fields.n_constraints as i64),
        ),
        ("iterations", PluginValue::Int(fields.iterations as i64)),
        ("nodes", PluginValue::Int(fields.nodes as i64)),
        (
            "gap",
            fields
                .gap
                .map(PluginValue::Float)
                .unwrap_or(PluginValue::Nil),
        ),
        ("backend", PluginValue::Text(fields.backend.to_string())),
    ];
    if let Some(names) = &fields.names {
        out.push(("names", PluginValue::string_array(names.clone())));
    }
    out
}
