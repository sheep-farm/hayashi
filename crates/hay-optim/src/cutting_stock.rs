//! One-dimensional cutting-stock heuristic (first-fit decreasing over piece
//! types expanded by their integer demands).

use crate::util::{arg, numeric_vec, reject_unknown_options, require_finite};
use arrow::array::{ArrayRef, Float64Array, Int64Array};
use hay_plugin_api::{PluginTable, PluginValue};
use std::collections::BTreeMap;
use std::sync::Arc;

pub(crate) fn handle_cutting_stock(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &[])?;
    let lengths = numeric_vec(arg(args, 0, "lengths")?, "lengths")?;
    let demands = numeric_vec(arg(args, 1, "demands")?, "demands")?;
    if lengths.is_empty() {
        return Err("cutting_stock: lengths cannot be empty".into());
    }
    if lengths.len() != demands.len() {
        return Err(format!(
            "cutting_stock: demands has {} entries, expected {}",
            demands.len(),
            lengths.len()
        ));
    }
    require_finite(&lengths, "lengths")?;
    require_finite(&demands, "demands")?;
    let stock_length = arg(args, 2, "stock_length")?
        .as_f64()
        .ok_or_else(|| "cutting_stock: stock_length must be numeric".to_string())?;
    if !stock_length.is_finite() || stock_length <= 0.0 {
        return Err("cutting_stock: stock_length must be a finite positive number".into());
    }
    let mut piece_types: Vec<usize> = Vec::new();
    for (index, (&length, &demand)) in lengths.iter().zip(&demands).enumerate() {
        if length <= 0.0 {
            return Err(format!(
                "cutting_stock: length[{index}] must be positive, got {length}"
            ));
        }
        if length > stock_length + 1e-9 {
            return Err(format!(
                "cutting_stock: length[{index}] ({length}) exceeds stock_length {stock_length}"
            ));
        }
        if demand < 0.0 || (demand - demand.round()).abs() > 1e-12 {
            return Err(format!(
                "cutting_stock: demand[{index}] must be a non-negative integer, got {demand}"
            ));
        }
        let count = demand.round() as usize;
        piece_types.extend(std::iter::repeat_n(index, count));
    }
    if piece_types.len() > 1_000_000 {
        return Err("cutting_stock: total demand exceeds 1000000 pieces".into());
    }
    piece_types.sort_by(|&a, &b| {
        lengths[b]
            .partial_cmp(&lengths[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    let mut remaining: Vec<f64> = Vec::new();
    let mut cuts: Vec<(i64, i64, f64)> = Vec::with_capacity(piece_types.len());
    for piece_type in piece_types {
        let length = lengths[piece_type];
        let mut placed = None;
        for (bar, free) in remaining.iter_mut().enumerate() {
            if *free >= length - 1e-12 {
                *free -= length;
                placed = Some(bar);
                break;
            }
        }
        let bar = match placed {
            Some(bar) => bar,
            None => {
                remaining.push(stock_length - length);
                remaining.len() - 1
            }
        };
        cuts.push((bar as i64, piece_type as i64, length));
    }
    let used: f64 = cuts.iter().map(|&(_, _, length)| length).sum();
    let lower_bound = (used / stock_length - 1e-12).ceil().max(1.0) as i64;
    let table_columns: Vec<(String, ArrayRef)> = vec![
        (
            "bar".into(),
            Arc::new(Int64Array::from(
                cuts.iter().map(|&(bar, _, _)| bar).collect::<Vec<_>>(),
            )) as ArrayRef,
        ),
        (
            "piece".into(),
            Arc::new(Int64Array::from(
                cuts.iter().map(|&(_, piece, _)| piece).collect::<Vec<_>>(),
            )) as ArrayRef,
        ),
        (
            "length".into(),
            Arc::new(Float64Array::from(
                cuts.iter()
                    .map(|&(_, _, length)| length)
                    .collect::<Vec<_>>(),
            )) as ArrayRef,
        ),
    ];
    let table =
        PluginTable::try_new(table_columns).map_err(|error| format!("cutting_stock: {error}"))?;
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("feasible".into())),
        ("optimal", PluginValue::Bool(false)),
        ("method", PluginValue::Text("first-fit-decreasing".into())),
        ("cuts", PluginValue::Table(table)),
        ("n_bars", PluginValue::Int(remaining.len() as i64)),
        ("lower_bound", PluginValue::Int(lower_bound)),
        ("stock_length", PluginValue::Float(stock_length)),
        ("used_length", PluginValue::Float(used)),
        ("waste", PluginValue::Float(remaining.iter().sum::<f64>())),
        ("n_pieces", PluginValue::Int(cuts.len() as i64)),
        ("backend", PluginValue::Text("builtin-cutting-stock".into())),
    ]))
}
