//! Resource-constrained project scheduling (RCPSP) with a deterministic
//! serial schedule-generation heuristic.

use crate::util::{
    arg, numeric_column, numeric_vec, option_string, reject_unknown_options, require_finite,
    string_column, string_vec,
};
use arrow::array::{ArrayRef, Float64Array, StringArray};
use hay_plugin_api::{PluginTable, PluginValue};
use petgraph::algo::toposort;
use petgraph::graph::{DiGraph, NodeIndex};
use std::collections::BTreeMap;
use std::sync::Arc;

fn resource_feasible(
    start: f64,
    duration: f64,
    demands: &[f64],
    scheduled: &[(f64, f64, Vec<f64>)],
    capacities: &[f64],
) -> bool {
    let end = start + duration;
    for (resource, capacity) in capacities.iter().enumerate() {
        let mut usage = demands[resource];
        for (other_start, other_finish, other_demands) in scheduled {
            if *other_start < end - 1e-12 && *other_finish > start + 1e-12 {
                usage += other_demands[resource];
            }
        }
        if usage > capacity + 1e-9 {
            return false;
        }
    }
    true
}

pub(crate) fn handle_rcpsp(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["id", "duration", "predecessors", "resources"])?;
    let table = arg(args, 0, "activities")?
        .as_table()
        .ok_or_else(|| "rcpsp: first argument must be a DataFrame/table".to_string())?;
    let id_col = option_string(options, "id")?.unwrap_or_else(|| "id".into());
    let duration_col = option_string(options, "duration")?.unwrap_or_else(|| "duration".into());
    let pred_col = option_string(options, "predecessors")?.unwrap_or_else(|| "predecessors".into());
    let ids = string_column(table, &id_col)?;
    let durations = numeric_column(table, &duration_col)?;
    let predecessors = string_column(table, &pred_col)?;
    if ids.is_empty() {
        return Err("rcpsp: activities table has no rows".into());
    }
    if ids.len() != durations.len() || ids.len() != predecessors.len() {
        return Err("rcpsp: activity columns must have equal length".into());
    }
    require_finite(&durations, "duration")?;
    if let Some((index, value)) = durations
        .iter()
        .enumerate()
        .find(|(_, value)| **value < 0.0)
    {
        return Err(format!(
            "rcpsp: duration in row {} must be non-negative, got {value}",
            index + 1
        ));
    }
    let resource_names: Vec<String> = match options.get("resources") {
        None | Some(PluginValue::Nil) => {
            let mut names = Vec::new();
            for (name, array) in &table.columns {
                if *name == id_col || *name == duration_col || *name == pred_col {
                    continue;
                }
                if numeric_column(table, name).is_ok() {
                    let _ = array;
                    names.push(name.clone());
                }
            }
            if names.is_empty() {
                return Err(
                    "rcpsp: no resource columns found; pass resources=[...] explicitly".into(),
                );
            }
            names
        }
        Some(value) => string_vec(value, "resources")?,
    };
    if resource_names.is_empty() {
        return Err("rcpsp: resources cannot be empty".into());
    }
    let capacities = numeric_vec(arg(args, 1, "capacities")?, "capacities")?;
    if capacities.len() != resource_names.len() {
        return Err(format!(
            "rcpsp: capacities has {} entries, expected {} resources",
            capacities.len(),
            resource_names.len()
        ));
    }
    require_finite(&capacities, "capacities")?;
    if let Some((index, value)) = capacities
        .iter()
        .enumerate()
        .find(|(_, value)| **value < 0.0)
    {
        return Err(format!(
            "rcpsp: capacities[{index}] must be non-negative, got {value}"
        ));
    }
    let mut resource_columns = Vec::with_capacity(resource_names.len());
    for name in &resource_names {
        let column = numeric_column(table, name)?;
        if column
            .iter()
            .any(|value| !value.is_finite() || *value < 0.0)
        {
            return Err(format!(
                "rcpsp: resource column '{name}' must contain finite non-negative demands"
            ));
        }
        resource_columns.push(column);
    }

    let n = ids.len();
    let mut index_of: BTreeMap<String, usize> = BTreeMap::new();
    for (index, id) in ids.iter().enumerate() {
        let trimmed = id.trim();
        if trimmed.is_empty() {
            return Err(format!("rcpsp: activity id in row {} is empty", index + 1));
        }
        if index_of.insert(trimmed.to_string(), index).is_some() {
            return Err(format!("rcpsp: duplicate activity id '{trimmed}'"));
        }
    }
    for activity in 0..n {
        for (resource, capacity) in capacities.iter().enumerate() {
            let demand = resource_columns[resource][activity];
            if demand > capacity + 1e-9 {
                return Err(format!(
                    "rcpsp: activity '{}' demand {demand} exceeds capacity {capacity} for resource '{}'",
                    ids[activity], resource_names[resource]
                ));
            }
        }
    }
    let mut graph: DiGraph<usize, ()> = DiGraph::new();
    let nodes: Vec<NodeIndex> = (0..n).map(|index| graph.add_node(index)).collect();
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for activity in 0..n {
        let text = predecessors[activity].trim();
        if text.is_empty() {
            continue;
        }
        for part in text.split([';', ',']) {
            let pred_id = part.trim();
            if pred_id.is_empty() {
                continue;
            }
            let &pred = index_of.get(pred_id).ok_or_else(|| {
                format!(
                    "rcpsp: activity '{}' has unknown predecessor '{pred_id}'",
                    ids[activity]
                )
            })?;
            if pred == activity {
                return Err(format!(
                    "rcpsp: activity '{}' cannot depend on itself",
                    ids[activity]
                ));
            }
            graph.add_edge(nodes[pred], nodes[activity], ());
            preds[activity].push(pred);
        }
    }
    let order = toposort(&graph, None)
        .map_err(|_| "rcpsp: precedence graph contains a cycle".to_string())?;
    let mut scheduled: Vec<(f64, f64, Vec<f64>)> = Vec::with_capacity(n);
    let mut starts = vec![0.0f64; n];
    let mut finishes = vec![0.0f64; n];
    for node in order {
        let activity = graph[node];
        let demands: Vec<f64> = resource_columns
            .iter()
            .map(|column| column[activity])
            .collect();
        let earliest = preds[activity]
            .iter()
            .map(|&pred| finishes[pred])
            .fold(0.0f64, f64::max);
        let mut candidates = vec![earliest];
        for &(other_start, other_finish, _) in &scheduled {
            if other_start > earliest + 1e-12 {
                candidates.push(other_start);
            }
            if other_finish > earliest + 1e-12 {
                candidates.push(other_finish);
            }
        }
        candidates.sort_by(|a, b| a.total_cmp(b));
        candidates.dedup_by(|a, b| (*a - *b).abs() <= 1e-12);
        let mut chosen = None;
        for candidate in candidates {
            if resource_feasible(
                candidate,
                durations[activity],
                &demands,
                &scheduled,
                &capacities,
            ) {
                chosen = Some(candidate);
                break;
            }
        }
        let Some(start) = chosen else {
            return Err("rcpsp: could not find a feasible start time".into());
        };
        let finish = start + durations[activity];
        starts[activity] = start;
        finishes[activity] = finish;
        scheduled.push((start, finish, demands));
    }
    let makespan = finishes.iter().copied().fold(0.0f64, f64::max);
    let table = PluginTable::try_new(vec![
        (
            "id".into(),
            Arc::new(StringArray::from(ids.clone())) as ArrayRef,
        ),
        (
            "start".into(),
            Arc::new(Float64Array::from(starts)) as ArrayRef,
        ),
        (
            "finish".into(),
            Arc::new(Float64Array::from(finishes)) as ArrayRef,
        ),
    ])
    .map_err(|error| format!("rcpsp: {error}"))?;
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("feasible".into())),
        ("optimal", PluginValue::Bool(false)),
        ("method", PluginValue::Text("serial-sgs".into())),
        ("makespan", PluginValue::Float(makespan)),
        ("schedule", PluginValue::Table(table)),
        ("resources", PluginValue::string_array(resource_names)),
        ("capacities", PluginValue::float_array(capacities)),
        ("n_activities", PluginValue::Int(n as i64)),
        ("backend", PluginValue::Text("builtin-rcpsp".into())),
    ]))
}
