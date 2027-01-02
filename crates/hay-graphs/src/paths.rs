//! Shortest paths and distance matrices (rustworkx-core / petgraph).

use crate::util::{
    arg, build_directed, build_undirected, option_bool, option_f64, option_string, option_usize,
    parse_named_edges, reject_unknown_options,
};
use arrow::array::{ArrayRef, Float64Array, StringArray};
use hay_plugin_api::{PluginTable, PluginValue};
use petgraph::algo::k_shortest_path;
use petgraph::graph::NodeIndex;
use rustworkx_core::dictmap::DictMap;
use rustworkx_core::shortest_path::{bellman_ford, dijkstra, distance_matrix};
use std::collections::BTreeMap;
use std::sync::Arc;

fn node_index(edges: &crate::util::NamedEdges, name: &str, what: &str) -> Result<usize, String> {
    edges
        .names
        .iter()
        .position(|candidate| candidate == name)
        .ok_or_else(|| format!("{what}: node '{name}' not found in edges"))
}

pub(crate) fn handle_shortest_paths(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["from", "to", "weight", "directed", "algorithm"])?;
    let table = arg(args, 0, "edges")?
        .as_table()
        .ok_or_else(|| "shortest_paths: first argument must be a DataFrame/table".to_string())?;
    let source = arg(args, 1, "source")?
        .as_str()
        .ok_or_else(|| "shortest_paths: source must be a string".to_string())?;
    let edges = parse_named_edges(table, options, Some("weight"))?;
    if let Some((index, value)) = edges
        .weights
        .iter()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        return Err(format!(
            "shortest_paths: weight in row {} must be finite, got {value}",
            index + 1
        ));
    }
    let directed = option_bool(options, "directed", true)?;
    let requested = option_string(options, "algorithm")?
        .unwrap_or_else(|| "auto".into())
        .trim()
        .to_ascii_lowercase();
    let algorithm = match requested.as_str() {
        "auto" => {
            if edges.weights.iter().any(|weight| *weight < 0.0) {
                "bellman_ford"
            } else {
                "dijkstra"
            }
        }
        "dijkstra" => {
            if edges.weights.iter().any(|weight| *weight < 0.0) {
                return Err("shortest_paths: dijkstra requires non-negative edge weights".into());
            }
            "dijkstra"
        }
        "bellman_ford" | "bellman-ford" | "spfa" => "bellman_ford",
        other => {
            return Err(format!(
                "shortest_paths: algorithm '{other}' unknown (use auto, dijkstra or bellman_ford)"
            ))
        }
    };
    let source_index = node_index(&edges, source, "shortest_paths")?;
    let source_node = NodeIndex::new(source_index);
    let distances = if directed {
        let graph = build_directed(&edges);
        if algorithm == "dijkstra" {
            dijkstra(
                &graph,
                source_node,
                None,
                |edge| Ok::<f64, String>(*edge.weight()),
                None,
            )?
        } else {
            let result: Option<DictMap<NodeIndex, f64>> = bellman_ford(
                &graph,
                source_node,
                |edge| Ok::<f64, String>(*edge.weight()),
                None,
            )?;
            result.ok_or_else(|| "shortest_paths: negative cycle detected".to_string())?
        }
    } else {
        let graph = build_undirected(&edges);
        if algorithm == "dijkstra" {
            dijkstra(
                &graph,
                source_node,
                None,
                |edge| Ok::<f64, String>(*edge.weight()),
                None,
            )?
        } else {
            let result: Option<DictMap<NodeIndex, f64>> = bellman_ford(
                &graph,
                source_node,
                |edge| Ok::<f64, String>(*edge.weight()),
                None,
            )?;
            result.ok_or_else(|| "shortest_paths: negative cycle detected".to_string())?
        }
    };
    let values: Vec<f64> = (0..edges.names.len())
        .map(|index| {
            distances
                .get(&NodeIndex::new(index))
                .copied()
                .unwrap_or(f64::NAN)
        })
        .collect();
    let reachable: Vec<i64> = values
        .iter()
        .map(|value| if value.is_finite() { 1 } else { 0 })
        .collect();
    let table = PluginTable::try_new(vec![
        (
            "node".into(),
            Arc::new(StringArray::from(edges.names.clone())) as ArrayRef,
        ),
        (
            "distance".into(),
            Arc::new(Float64Array::from(values.clone())) as ArrayRef,
        ),
    ])
    .map_err(|error| format!("shortest_paths: {error}"))?;
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("optimal".into())),
        ("table", PluginValue::Table(table)),
        ("distances", PluginValue::float_array(values)),
        ("reachable", PluginValue::int_array(reachable)),
        ("nodes", PluginValue::string_array(edges.names.clone())),
        ("source", PluginValue::Text(source.to_string())),
        ("algorithm", PluginValue::Text(algorithm.into())),
        ("directed", PluginValue::Bool(directed)),
        ("n_nodes", PluginValue::Int(edges.names.len() as i64)),
        ("n_edges", PluginValue::Int(edges.from.len() as i64)),
        ("backend", PluginValue::Text("rustworkx-core".into())),
    ]))
}

pub(crate) fn handle_k_shortest_path(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["from", "to", "weight", "directed", "k"])?;
    let table = arg(args, 0, "edges")?
        .as_table()
        .ok_or_else(|| "k_shortest_path: first argument must be a DataFrame/table".to_string())?;
    let source = arg(args, 1, "source")?
        .as_str()
        .ok_or_else(|| "k_shortest_path: source must be a string".to_string())?;
    let target = arg(args, 2, "target")?
        .as_str()
        .ok_or_else(|| "k_shortest_path: target must be a string".to_string())?;
    let edges = parse_named_edges(table, options, Some("weight"))?;
    if let Some((index, value)) = edges
        .weights
        .iter()
        .enumerate()
        .find(|(_, value)| !value.is_finite() || **value < 0.0)
    {
        return Err(format!(
            "k_shortest_path: weight in row {} must be finite and non-negative, got {value}",
            index + 1
        ));
    }
    let k = option_usize(options, "k", 1)?;
    if k == 0 {
        return Err("k_shortest_path: k must be positive".into());
    }
    let directed = option_bool(options, "directed", true)?;
    let source_index = node_index(&edges, source, "k_shortest_path")?;
    let target_index = node_index(&edges, target, "k_shortest_path")?;
    let target_node = NodeIndex::new(target_index);
    let scores = if directed {
        let graph = build_directed(&edges);
        k_shortest_path(
            &graph,
            NodeIndex::new(source_index),
            Some(target_node),
            k,
            |edge| *edge.weight(),
        )
    } else {
        let graph = build_undirected(&edges);
        k_shortest_path(
            &graph,
            NodeIndex::new(source_index),
            Some(target_node),
            k,
            |edge| *edge.weight(),
        )
    };
    let distance = scores.get(&target_node).copied();
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("optimal".into())),
        ("found", PluginValue::Bool(distance.is_some())),
        (
            "distance",
            distance.map(PluginValue::Float).unwrap_or(PluginValue::Nil),
        ),
        ("k", PluginValue::Int(k as i64)),
        ("source", PluginValue::Text(source.to_string())),
        ("target", PluginValue::Text(target.to_string())),
        ("directed", PluginValue::Bool(directed)),
        ("n_nodes", PluginValue::Int(edges.names.len() as i64)),
        ("n_edges", PluginValue::Int(edges.from.len() as i64)),
        ("backend", PluginValue::Text("petgraph".into())),
    ]))
}

pub(crate) fn handle_distances(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(
        options,
        &["from", "to", "directed", "as_undirected", "null_value"],
    )?;
    let table = arg(args, 0, "edges")?
        .as_table()
        .ok_or_else(|| "distances: first argument must be a DataFrame/table".to_string())?;
    let edges = parse_named_edges(table, options, None)?;
    let directed = option_bool(options, "directed", false)?;
    let as_undirected = option_bool(options, "as_undirected", false)?;
    let null_value = option_f64(options, "null_value", -1.0)?;
    if !null_value.is_finite() {
        return Err("distances: null_value must be finite".into());
    }
    let matrix = if directed {
        let graph = build_directed(&edges);
        distance_matrix(&graph, usize::MAX, as_undirected, null_value)
    } else {
        let graph = build_undirected(&edges);
        distance_matrix(&graph, usize::MAX, as_undirected, null_value)
    };
    let shape = matrix.shape();
    let row_count = shape[0];
    let mut rows = Vec::with_capacity(row_count);
    let mut diameter = 0.0f64;
    for row_index in 0..row_count {
        let row: Vec<f64> = matrix.row(row_index).to_vec();
        for &value in &row {
            if (value - null_value).abs() > 1e-12 && value.is_finite() {
                diameter = diameter.max(value);
            }
        }
        rows.push(PluginValue::float_array(row));
    }
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("optimal".into())),
        ("matrix", PluginValue::List(rows)),
        ("nodes", PluginValue::string_array(edges.names.clone())),
        ("diameter", PluginValue::Float(diameter)),
        ("null_value", PluginValue::Float(null_value)),
        ("as_undirected", PluginValue::Bool(as_undirected)),
        ("directed", PluginValue::Bool(directed)),
        ("n_nodes", PluginValue::Int(edges.names.len() as i64)),
        ("n_edges", PluginValue::Int(edges.from.len() as i64)),
        ("backend", PluginValue::Text("rustworkx-core".into())),
    ]))
}
