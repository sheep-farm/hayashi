use crate::util::{
    arg, numeric_column, option_string, reject_unknown_options, require_finite, string_column,
};
use arrow::array::{ArrayRef, Float64Array, StringArray};
use hay_plugin_api::{PluginTable, PluginValue};
use petgraph::algo::toposort;
use petgraph::graph::{DiGraph, NodeIndex};
use std::collections::BTreeMap;
use std::sync::Arc;

pub(crate) fn handle_cpm(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["id", "duration", "predecessors"])?;
    let table = arg(args, 0, "activities")?
        .as_table()
        .ok_or_else(|| "cpm: first argument must be a DataFrame/table".to_string())?;
    let id_col = option_string(options, "id")?.unwrap_or_else(|| "id".into());
    let duration_col = option_string(options, "duration")?.unwrap_or_else(|| "duration".into());
    let pred_col = option_string(options, "predecessors")?.unwrap_or_else(|| "predecessors".into());
    let ids = string_column(table, &id_col)?;
    let durations = numeric_column(table, &duration_col)?;
    let predecessors = string_column(table, &pred_col)?;
    if ids.is_empty() {
        return Err("cpm: activities table has no rows".into());
    }
    if ids.len() != durations.len() || ids.len() != predecessors.len() {
        return Err("cpm: activity columns must have equal length".into());
    }
    require_finite(&durations, "duration")?;
    if let Some((index, value)) = durations
        .iter()
        .enumerate()
        .find(|(_, value)| **value < 0.0)
    {
        return Err(format!(
            "cpm: duration in row {} must be non-negative, got {value}",
            index + 1
        ));
    }

    let n = ids.len();
    let mut index_of: BTreeMap<String, usize> = BTreeMap::new();
    for (index, id) in ids.iter().enumerate() {
        let trimmed = id.trim();
        if trimmed.is_empty() {
            return Err(format!("cpm: activity id in row {} is empty", index + 1));
        }
        if index_of.insert(trimmed.to_string(), index).is_some() {
            return Err(format!("cpm: duplicate activity id '{trimmed}'"));
        }
    }

    let mut graph: DiGraph<usize, ()> = DiGraph::new();
    let nodes: Vec<NodeIndex> = (0..n).map(|index| graph.add_node(index)).collect();
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut successors: Vec<Vec<usize>> = vec![Vec::new(); n];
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
                    "cpm: activity '{}' has unknown predecessor '{pred_id}'",
                    ids[activity]
                )
            })?;
            if pred == activity {
                return Err(format!(
                    "cpm: activity '{}' cannot depend on itself",
                    ids[activity]
                ));
            }
            graph.add_edge(nodes[pred], nodes[activity], ());
            preds[activity].push(pred);
            successors[pred].push(activity);
        }
    }

    let order =
        toposort(&graph, None).map_err(|_| "cpm: precedence graph contains a cycle".to_string())?;
    let mut earliest_start = vec![0.0f64; n];
    let mut earliest_finish = vec![0.0f64; n];
    for node in &order {
        let activity = graph[*node];
        let start = preds[activity]
            .iter()
            .map(|&pred| earliest_finish[pred])
            .fold(0.0f64, f64::max);
        earliest_start[activity] = start;
        earliest_finish[activity] = start + durations[activity];
    }
    let makespan = earliest_finish.iter().copied().fold(0.0f64, f64::max);
    let mut latest_start = vec![0.0f64; n];
    let mut latest_finish = vec![makespan; n];
    for node in order.iter().rev() {
        let activity = graph[*node];
        let finish = if successors[activity].is_empty() {
            makespan
        } else {
            successors[activity]
                .iter()
                .map(|&successor| latest_start[successor])
                .fold(f64::INFINITY, f64::min)
        };
        latest_finish[activity] = finish;
        latest_start[activity] = finish - durations[activity];
    }
    let mut slack = Vec::with_capacity(n);
    let mut critical_flags = Vec::with_capacity(n);
    for activity in 0..n {
        let value = latest_start[activity] - earliest_start[activity];
        let clean = if value.abs() < 1e-9 { 0.0 } else { value };
        slack.push(clean);
        critical_flags.push(if clean <= 1e-9 { 1.0 } else { 0.0 });
    }
    let critical_path: Vec<String> = order
        .iter()
        .filter_map(|node| {
            let activity = graph[*node];
            if critical_flags[activity] == 1.0 {
                Some(ids[activity].clone())
            } else {
                None
            }
        })
        .collect();

    let columns: Vec<(String, ArrayRef)> = vec![
        (
            "id".into(),
            Arc::new(StringArray::from(ids.clone())) as ArrayRef,
        ),
        (
            "duration".into(),
            Arc::new(Float64Array::from(durations)) as ArrayRef,
        ),
        (
            "earliest_start".into(),
            Arc::new(Float64Array::from(earliest_start)) as ArrayRef,
        ),
        (
            "earliest_finish".into(),
            Arc::new(Float64Array::from(earliest_finish)) as ArrayRef,
        ),
        (
            "latest_start".into(),
            Arc::new(Float64Array::from(latest_start)) as ArrayRef,
        ),
        (
            "latest_finish".into(),
            Arc::new(Float64Array::from(latest_finish)) as ArrayRef,
        ),
        (
            "slack".into(),
            Arc::new(Float64Array::from(slack)) as ArrayRef,
        ),
        (
            "critical".into(),
            Arc::new(Float64Array::from(critical_flags)) as ArrayRef,
        ),
    ];
    let activities = PluginTable::try_new(columns).map_err(|error| format!("cpm: {error}"))?;

    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("optimal".into())),
        ("termination", PluginValue::Text("proven_optimal".into())),
        ("has_solution", PluginValue::Bool(true)),
        ("makespan", PluginValue::Float(makespan)),
        ("activities", PluginValue::Table(activities)),
        ("critical_path", PluginValue::string_array(critical_path)),
        ("backend", PluginValue::Text("builtin-cpm".into())),
        ("n_activities", PluginValue::Int(n as i64)),
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn activity_table(ids: Vec<&str>, durations: Vec<f64>, preds: Vec<&str>) -> PluginTable {
        PluginTable::try_new(vec![
            (
                "id".into(),
                Arc::new(StringArray::from(
                    ids.into_iter().map(str::to_string).collect::<Vec<_>>(),
                )) as ArrayRef,
            ),
            (
                "duration".into(),
                Arc::new(Float64Array::from(durations)) as ArrayRef,
            ),
            (
                "predecessors".into(),
                Arc::new(StringArray::from(
                    preds.into_iter().map(str::to_string).collect::<Vec<_>>(),
                )) as ArrayRef,
            ),
        ])
        .unwrap()
    }

    #[test]
    fn cpm_computes_critical_path_and_slack() {
        let table = activity_table(
            vec!["A", "B", "C", "D"],
            vec![3.0, 4.0, 2.0, 1.0],
            vec!["", "A", "A", "B,C"],
        );
        let result =
            handle_cpm(&[PluginValue::Table(table)], &BTreeMap::new()).expect("cpm should solve");
        let dict = result.as_dict().unwrap();
        assert!((dict["makespan"].as_f64().unwrap() - 8.0).abs() < 1e-9);
        let path = dict["critical_path"].as_array().unwrap();
        assert_eq!(path.len(), 3);
        let activities = dict["activities"].as_table().unwrap();
        let slack = activities
            .column("slack")
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        assert!((slack.value(2) - 2.0).abs() < 1e-9);
    }

    #[test]
    fn cpm_rejects_cycles() {
        let table = activity_table(vec!["A", "B"], vec![1.0, 1.0], vec!["B", "A"]);
        let error = handle_cpm(&[PluginValue::Table(table)], &BTreeMap::new()).unwrap_err();
        assert!(error.contains("cycle"), "{error}");
    }
}
