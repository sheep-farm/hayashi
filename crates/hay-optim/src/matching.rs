//! Maximum-cardinality bipartite matching.

use crate::util::{arg, option_bool, option_string, reject_unknown_options, string_column};
use arrow::array::{ArrayRef, StringArray};
use hay_plugin_api::{PluginTable, PluginValue};
use petgraph::algo::maximum_matching;
use petgraph::graph::{NodeIndex, UnGraph};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

pub(crate) fn handle_matching(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["from", "to", "general"])?;
    let table = arg(args, 0, "edges")?
        .as_table()
        .ok_or_else(|| "matching: first argument must be a DataFrame/table".to_string())?;
    let from_col = option_string(options, "from")?.unwrap_or_else(|| "from".into());
    let to_col = option_string(options, "to")?.unwrap_or_else(|| "to".into());
    let froms = string_column(table, &from_col)?;
    let tos = string_column(table, &to_col)?;
    if froms.len() != tos.len() {
        return Err("matching: edge columns must have equal length".into());
    }
    let general = option_bool(options, "general", false)?;
    if general {
        let mut graph: UnGraph<String, ()> = UnGraph::new_undirected();
        let mut node_map: BTreeMap<String, NodeIndex> = BTreeMap::new();
        for (left, right) in froms.iter().zip(&tos) {
            if left.trim().is_empty() || right.trim().is_empty() {
                return Err("matching: node names cannot be empty".into());
            }
            if !node_map.contains_key(left) {
                let node = graph.add_node(left.clone());
                node_map.insert(left.clone(), node);
            }
            if !node_map.contains_key(right) {
                let node = graph.add_node(right.clone());
                node_map.insert(right.clone(), node);
            }
            let left_node = node_map[left];
            let right_node = node_map[right];
            if left_node != right_node {
                graph.add_edge(left_node, right_node, ());
            }
        }
        let matching = maximum_matching(&graph);
        let mut pairs: Vec<(String, String)> = matching
            .edges()
            .map(|(source, target)| {
                let left = graph[source].clone();
                let right = graph[target].clone();
                if left <= right {
                    (left, right)
                } else {
                    (right, left)
                }
            })
            .collect();
        pairs.sort();
        pairs.dedup();
        let left_values: Vec<String> = pairs.iter().map(|(left, _)| left.clone()).collect();
        let right_values: Vec<String> = pairs.iter().map(|(_, right)| right.clone()).collect();
        let table = PluginTable::try_new(vec![
            (
                "left".into(),
                Arc::new(StringArray::from(left_values.clone())) as ArrayRef,
            ),
            (
                "right".into(),
                Arc::new(StringArray::from(right_values.clone())) as ArrayRef,
            ),
        ])
        .map_err(|error| format!("matching: {error}"))?;
        let mut nodes: Vec<String> = node_map.keys().cloned().collect();
        nodes.sort();
        let node_count = nodes.len();
        return Ok(PluginValue::dict(vec![
            ("status", PluginValue::Text("optimal".into())),
            ("termination", PluginValue::Text("proven_optimal".into())),
            ("has_solution", PluginValue::Bool(true)),
            ("size", PluginValue::Int(pairs.len() as i64)),
            ("matching", PluginValue::Table(table)),
            ("matched_left", PluginValue::string_array(left_values)),
            ("matched_right", PluginValue::string_array(right_values)),
            ("nodes", PluginValue::string_array(nodes)),
            ("general", PluginValue::Bool(true)),
            ("backend", PluginValue::Text("petgraph".into())),
            ("n_nodes", PluginValue::Int(node_count as i64)),
        ]));
    }
    let mut left_nodes: BTreeSet<String> = BTreeSet::new();
    let mut right_nodes: BTreeSet<String> = BTreeSet::new();
    let mut adjacency: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for (left, right) in froms.iter().zip(&tos) {
        if left.trim().is_empty() || right.trim().is_empty() {
            return Err("matching: left and right node names cannot be empty".into());
        }
        left_nodes.insert(left.clone());
        right_nodes.insert(right.clone());
        adjacency
            .entry(left.clone())
            .or_default()
            .insert(right.clone());
    }

    fn augment(
        left: &str,
        adjacency: &BTreeMap<String, BTreeSet<String>>,
        seen: &mut BTreeSet<String>,
        match_right: &mut BTreeMap<String, String>,
    ) -> bool {
        let Some(neighbors) = adjacency.get(left) else {
            return false;
        };
        for right in neighbors {
            if !seen.insert(right.clone()) {
                continue;
            }
            let previous = match_right.get(right).cloned();
            let can_take = match previous {
                None => true,
                Some(previous_left) => augment(&previous_left, adjacency, seen, match_right),
            };
            if can_take {
                match_right.insert(right.clone(), left.to_string());
                return true;
            }
        }
        false
    }

    let mut match_right: BTreeMap<String, String> = BTreeMap::new();
    for left in &left_nodes {
        let mut seen = BTreeSet::new();
        augment(left, &adjacency, &mut seen, &mut match_right);
    }
    let mut pairs: Vec<(String, String)> = match_right
        .iter()
        .map(|(right, left)| (left.clone(), right.clone()))
        .collect();
    pairs.sort();

    let matched_left: Vec<String> = pairs.iter().map(|(left, _)| left.clone()).collect();
    let matched_right: Vec<String> = pairs.iter().map(|(_, right)| right.clone()).collect();
    let table = PluginTable::try_new(vec![
        (
            "left".into(),
            Arc::new(StringArray::from(matched_left.clone())) as ArrayRef,
        ),
        (
            "right".into(),
            Arc::new(StringArray::from(matched_right.clone())) as ArrayRef,
        ),
    ])
    .map_err(|error| format!("matching: {error}"))?;

    let n_left = left_nodes.len();
    let n_right = right_nodes.len();
    let all_left: Vec<String> = left_nodes.into_iter().collect();
    let all_right: Vec<String> = right_nodes.into_iter().collect();
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("optimal".into())),
        ("termination", PluginValue::Text("proven_optimal".into())),
        ("has_solution", PluginValue::Bool(true)),
        ("size", PluginValue::Int(pairs.len() as i64)),
        ("matching", PluginValue::Table(table)),
        ("matched_left", PluginValue::string_array(matched_left)),
        ("matched_right", PluginValue::string_array(matched_right)),
        ("left_nodes", PluginValue::string_array(all_left)),
        ("right_nodes", PluginValue::string_array(all_right)),
        ("backend", PluginValue::Text("builtin-matching".into())),
        ("n_left", PluginValue::Int(n_left as i64)),
        ("n_right", PluginValue::Int(n_right as i64)),
    ]))
}
