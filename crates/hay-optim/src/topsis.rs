//! TOPSIS multi-criteria decision analysis.

use crate::util::{
    arg, numeric_matrix, numeric_vec, option_names, reject_unknown_options, require_finite,
    require_finite_matrix,
};
use arrow::array::{ArrayRef, Float64Array, Int64Array, StringArray};
use hay_plugin_api::{PluginTable, PluginValue};
use std::collections::BTreeMap;
use std::sync::Arc;

fn parse_benefit(
    options: &BTreeMap<String, PluginValue>,
    criteria: usize,
) -> Result<Vec<bool>, String> {
    let Some(value) = options.get("benefit") else {
        return Ok(vec![true; criteria]);
    };
    if matches!(value, PluginValue::Nil) {
        return Ok(vec![true; criteria]);
    }
    let parse_token = |text: &str| -> Result<bool, String> {
        match text.trim().to_ascii_lowercase().as_str() {
            "+" | "benefit" | "max" | "maximize" | "1" | "true" => Ok(true),
            "-" | "cost" | "min" | "minimize" | "0" | "false" => Ok(false),
            other => Err(format!(
                "benefit: unknown criterion direction '{other}' (use benefit/+ or cost/-)"
            )),
        }
    };
    let flags = match value {
        PluginValue::List(items) => items
            .iter()
            .map(|item| match item {
                PluginValue::Bool(flag) => Ok(*flag),
                PluginValue::Text(text) => parse_token(text),
                PluginValue::Int(value) => Ok(*value != 0),
                PluginValue::Float(value) => Ok(*value != 0.0),
                _ => Err("benefit: entries must be booleans or '+/-' text".to_string()),
            })
            .collect::<Result<Vec<_>, _>>()?,
        PluginValue::Text(text) => {
            let tokens: Vec<&str> = text
                .split(',')
                .map(str::trim)
                .filter(|part| !part.is_empty())
                .collect();
            if tokens.len() == 1 {
                vec![parse_token(tokens[0])?; criteria]
            } else {
                tokens
                    .iter()
                    .map(|token| parse_token(token))
                    .collect::<Result<Vec<_>, _>>()?
            }
        }
        PluginValue::Bool(flag) => vec![*flag; criteria],
        _ => {
            return Err(
                "benefit: expected a list of booleans/directions or comma-separated +/- text"
                    .into(),
            )
        }
    };
    if flags.len() != criteria {
        return Err(format!(
            "benefit: expected {criteria} directions, got {}",
            flags.len()
        ));
    }
    Ok(flags)
}

pub(crate) fn handle_topsis(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["weights", "benefit", "names"])?;
    let matrix = numeric_matrix(arg(args, 0, "matrix")?, "matrix")?;
    if matrix.is_empty() || matrix[0].is_empty() {
        return Err("topsis: decision matrix cannot be empty".into());
    }
    let alternatives = matrix.len();
    let criteria = matrix[0].len();
    for (row_index, row) in matrix.iter().enumerate() {
        if row.len() != criteria {
            return Err(format!(
                "topsis: row {row_index} has {} columns, expected {criteria}",
                row.len()
            ));
        }
    }
    require_finite_matrix(&matrix, "matrix")?;
    let weights = match options.get("weights") {
        None | Some(PluginValue::Nil) => vec![1.0 / criteria as f64; criteria],
        Some(value) => {
            let raw = numeric_vec(value, "weights")?;
            if raw.len() != criteria {
                return Err(format!(
                    "topsis: weights has {} entries, expected {criteria}",
                    raw.len()
                ));
            }
            require_finite(&raw, "weights")?;
            if let Some((index, value)) = raw.iter().enumerate().find(|(_, value)| **value < 0.0) {
                return Err(format!(
                    "topsis: weights[{index}] must be non-negative, got {value}"
                ));
            }
            let total: f64 = raw.iter().sum();
            if total <= 1e-12 {
                return Err("topsis: weights sum must be positive".into());
            }
            raw.iter().map(|value| value / total).collect()
        }
    };
    let benefit = parse_benefit(options, criteria)?;
    let names = option_names(options, "names", alternatives, "names")?;

    let mut norms = vec![0.0f64; criteria];
    for row in &matrix {
        for (col, value) in row.iter().enumerate() {
            norms[col] += value * value;
        }
    }
    for (col, norm) in norms.iter_mut().enumerate() {
        *norm = norm.sqrt();
        if *norm <= 1e-15 {
            return Err(format!("topsis: criterion column {col} has zero norm"));
        }
    }
    let weighted: Vec<Vec<f64>> = matrix
        .iter()
        .map(|row| {
            row.iter()
                .enumerate()
                .map(|(col, value)| value / norms[col] * weights[col])
                .collect()
        })
        .collect();
    let mut ideal_best = vec![f64::NEG_INFINITY; criteria];
    let mut ideal_worst = vec![f64::INFINITY; criteria];
    for col in 0..criteria {
        for row in &weighted {
            if benefit[col] {
                ideal_best[col] = ideal_best[col].max(row[col]);
                ideal_worst[col] = ideal_worst[col].min(row[col]);
            } else {
                ideal_best[col] = ideal_best[col].min(row[col]);
                ideal_worst[col] = ideal_worst[col].max(row[col]);
            }
        }
    }
    let mut scores = Vec::with_capacity(alternatives);
    for row in &weighted {
        let mut d_best = 0.0;
        let mut d_worst = 0.0;
        for col in 0..criteria {
            d_best += (row[col] - ideal_best[col]).powi(2);
            d_worst += (row[col] - ideal_worst[col]).powi(2);
        }
        let d_best = d_best.sqrt();
        let d_worst = d_worst.sqrt();
        let denominator = d_best + d_worst;
        scores.push(if denominator > 1e-15 {
            d_worst / denominator
        } else {
            0.0
        });
    }
    let mut ranking: Vec<usize> = (0..alternatives).collect();
    ranking.sort_by(|&a, &b| {
        scores[b]
            .partial_cmp(&scores[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    let mut ranks = vec![0i64; alternatives];
    for (position, &alternative) in ranking.iter().enumerate() {
        ranks[alternative] = (position + 1) as i64;
    }

    let mut columns: Vec<(String, ArrayRef)> = vec![
        (
            "alternative".into(),
            Arc::new(Int64Array::from(
                (0..alternatives)
                    .map(|index| index as i64)
                    .collect::<Vec<_>>(),
            )) as ArrayRef,
        ),
        (
            "score".into(),
            Arc::new(Float64Array::from(scores.clone())) as ArrayRef,
        ),
        (
            "rank".into(),
            Arc::new(Int64Array::from(ranks.clone())) as ArrayRef,
        ),
    ];
    if let Some(names) = &names {
        columns.push((
            "name".into(),
            Arc::new(StringArray::from(names.clone())) as ArrayRef,
        ));
    }
    let table = PluginTable::try_new(columns).map_err(|error| format!("topsis: {error}"))?;
    let mut fields = vec![
        ("status", PluginValue::Text("optimal".into())),
        ("termination", PluginValue::Text("proven_optimal".into())),
        ("has_solution", PluginValue::Bool(true)),
        ("scores", PluginValue::float_array(scores)),
        (
            "ranking",
            PluginValue::int_array(
                ranking
                    .iter()
                    .map(|&index| index as i64)
                    .collect::<Vec<_>>(),
            ),
        ),
        ("ranks", PluginValue::int_array(ranks)),
        (
            "best",
            PluginValue::Int(ranking.first().map(|&index| index as i64).unwrap_or(-1)),
        ),
        ("weights", PluginValue::float_array(weights)),
        (
            "benefit",
            PluginValue::int_array(
                benefit
                    .iter()
                    .map(|&flag| if flag { 1 } else { 0 })
                    .collect(),
            ),
        ),
        ("table", PluginValue::Table(table)),
        ("n_alternatives", PluginValue::Int(alternatives as i64)),
        ("n_criteria", PluginValue::Int(criteria as i64)),
        ("backend", PluginValue::Text("builtin-topsis".into())),
    ];
    if let Some(names) = names {
        fields.push(("names", PluginValue::string_array(names)));
    }
    Ok(PluginValue::dict(fields))
}
