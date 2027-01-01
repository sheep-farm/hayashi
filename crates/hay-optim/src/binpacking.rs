//! Deterministic first-fit-decreasing bin packing heuristic.

use crate::util::{arg, numeric_vec, reject_unknown_options, require_finite};
use hay_plugin_api::PluginValue;
use std::collections::BTreeMap;

pub(crate) fn handle_bin_packing(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &[])?;
    let items = numeric_vec(arg(args, 0, "items")?, "items")?;
    require_finite(&items, "items")?;
    if items.is_empty() {
        return Err("bin_packing: items cannot be empty".into());
    }
    if let Some((index, value)) = items.iter().enumerate().find(|(_, value)| **value <= 0.0) {
        return Err(format!(
            "bin_packing: item {index} must be positive, got {value}"
        ));
    }
    let capacity = arg(args, 1, "capacity")?
        .as_f64()
        .ok_or_else(|| "bin_packing: capacity must be numeric".to_string())?;
    if !capacity.is_finite() || capacity <= 0.0 {
        return Err("bin_packing: capacity must be a finite positive number".into());
    }
    if let Some((index, value)) = items
        .iter()
        .enumerate()
        .find(|(_, value)| **value > capacity + 1e-12)
    {
        return Err(format!(
            "bin_packing: item {index} ({value}) exceeds capacity {capacity}"
        ));
    }

    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by(|&a, &b| {
        items[b]
            .partial_cmp(&items[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    let mut loads: Vec<f64> = Vec::new();
    let mut assignment = vec![0usize; items.len()];
    for item_index in order {
        let weight = items[item_index];
        let mut placed = None;
        for (bin_index, load) in loads.iter_mut().enumerate() {
            if *load + weight <= capacity + 1e-12 {
                *load += weight;
                assignment[item_index] = bin_index;
                placed = Some(bin_index);
                break;
            }
        }
        if placed.is_none() {
            assignment[item_index] = loads.len();
            loads.push(weight);
        }
    }
    let lower_bound = (items.iter().sum::<f64>() / capacity - 1e-12)
        .ceil()
        .max(1.0) as i64;
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("feasible".into())),
        ("optimal", PluginValue::Bool(false)),
        ("method", PluginValue::Text("first-fit-decreasing".into())),
        (
            "assignment",
            PluginValue::int_array(assignment.iter().map(|&bin| bin as i64).collect::<Vec<_>>()),
        ),
        ("n_bins", PluginValue::Int(loads.len() as i64)),
        ("bin_loads", PluginValue::float_array(loads)),
        ("lower_bound", PluginValue::Int(lower_bound)),
        ("backend", PluginValue::Text("builtin-bin-packing".into())),
    ]))
}
