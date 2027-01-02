//! Cliques, graph isomorphism, node colouring and bipartiteness.

use crate::util::{
    arg, build_directed, build_undirected, option_bool, option_string, parse_named_edges,
    reject_unknown_options,
};
use arrow::array::{ArrayRef, Int64Array, StringArray};
use hay_plugin_api::{PluginTable, PluginValue};
use petgraph::algo::{dsatur_coloring, is_isomorphic, maximal_cliques};
use petgraph::graph::NodeIndex;
use rustworkx_core::coloring::{greedy_node_color, two_color};
use rustworkx_core::dictmap::DictMap;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

fn validate_simple(edges: &crate::util::NamedEdges, directed: bool) -> Result<(), String> {
    let mut seen = BTreeSet::new();
    for edge in 0..edges.from.len() {
        let from = edges.from[edge];
        let to = edges.to[edge];
        if from == to {
            return Err("graph: simple graph must not contain self-loops".into());
        }
        let key = if directed || from < to {
            (from, to)
        } else {
            (to, from)
        };
        if !seen.insert(key) {
            return Err("graph: simple graph must not contain parallel edges".into());
        }
    }
    Ok(())
}

pub(crate) fn handle_maximal_cliques(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["from", "to"])?;
    let table = arg(args, 0, "edges")?
        .as_table()
        .ok_or_else(|| "maximal_cliques: first argument must be a DataFrame/table".to_string())?;
    let edges = parse_named_edges(table, options, None)?;
    validate_simple(&edges, false)?;
    let graph = build_undirected(&edges);
    let mut cliques: Vec<Vec<String>> = maximal_cliques(&graph)
        .into_iter()
        .map(|clique| {
            let mut names: Vec<String> = clique
                .into_iter()
                .map(|node| edges.names[node.index()].clone())
                .collect();
            names.sort();
            names
        })
        .collect();
    cliques.sort_by(|a, b| b.len().cmp(&a.len()).then(a.cmp(b)));
    let n_cliques = cliques.len();
    let max_size = cliques.iter().map(Vec::len).max().unwrap_or(0);
    let values: Vec<PluginValue> = cliques
        .iter()
        .map(|clique| PluginValue::string_array(clique.clone()))
        .collect();
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("optimal".into())),
        ("cliques", PluginValue::List(values)),
        ("n_cliques", PluginValue::Int(n_cliques as i64)),
        ("max_size", PluginValue::Int(max_size as i64)),
        ("n_nodes", PluginValue::Int(edges.names.len() as i64)),
        ("n_edges", PluginValue::Int(edges.from.len() as i64)),
        ("backend", PluginValue::Text("petgraph".into())),
    ]))
}

pub(crate) fn handle_isomorphic(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["from", "to", "directed"])?;
    let table_a = arg(args, 0, "edges_a")?
        .as_table()
        .ok_or_else(|| "isomorphic: first argument must be a DataFrame/table".to_string())?;
    let table_b = arg(args, 1, "edges_b")?
        .as_table()
        .ok_or_else(|| "isomorphic: second argument must be a DataFrame/table".to_string())?;
    let edges_a = parse_named_edges(table_a, options, None)?;
    let edges_b = parse_named_edges(table_b, options, None)?;
    let directed = option_bool(options, "directed", false)?;
    validate_simple(&edges_a, directed)?;
    validate_simple(&edges_b, directed)?;
    let isomorphic = if directed {
        let graph_a = build_directed(&edges_a);
        let graph_b = build_directed(&edges_b);
        is_isomorphic(&graph_a, &graph_b)
    } else {
        let graph_a = build_undirected(&edges_a);
        let graph_b = build_undirected(&edges_b);
        is_isomorphic(&graph_a, &graph_b)
    };
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("optimal".into())),
        ("isomorphic", PluginValue::Bool(isomorphic)),
        ("directed", PluginValue::Bool(directed)),
        ("n_nodes_a", PluginValue::Int(edges_a.names.len() as i64)),
        ("n_nodes_b", PluginValue::Int(edges_b.names.len() as i64)),
        ("n_edges_a", PluginValue::Int(edges_a.from.len() as i64)),
        ("n_edges_b", PluginValue::Int(edges_b.from.len() as i64)),
        ("backend", PluginValue::Text("petgraph".into())),
    ]))
}

pub(crate) fn handle_coloring(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["from", "to", "method", "directed"])?;
    let table = arg(args, 0, "edges")?
        .as_table()
        .ok_or_else(|| "coloring: first argument must be a DataFrame/table".to_string())?;
    let edges = parse_named_edges(table, options, None)?;
    validate_simple(&edges, false)?;
    let directed = option_bool(options, "directed", false)?;
    let method = option_string(options, "method")?
        .unwrap_or_else(|| "dsatur".into())
        .trim()
        .to_ascii_lowercase();
    let (colors, n_colors, backend) = match method.as_str() {
        "dsatur" => {
            let (colors, count) = if directed {
                let graph = build_directed(&edges);
                dsatur_coloring(&graph)
            } else {
                let graph = build_undirected(&edges);
                dsatur_coloring(&graph)
            };
            let mut values = vec![0i64; edges.names.len()];
            for (node, color) in colors {
                values[node.index()] = color as i64;
            }
            (values, count as i64, "petgraph")
        }
        "greedy" => {
            let colors: DictMap<NodeIndex, usize> = if directed {
                let graph = build_directed(&edges);
                greedy_node_color(&graph)
            } else {
                let graph = build_undirected(&edges);
                greedy_node_color(&graph)
            };
            let mut values = vec![0i64; edges.names.len()];
            let mut max_color = 0usize;
            for (index, value) in values.iter_mut().enumerate() {
                if let Some(&color) = colors.get(&NodeIndex::new(index)) {
                    *value = color as i64;
                    max_color = max_color.max(color);
                }
            }
            let count = if colors.is_empty() { 0 } else { max_color + 1 };
            (values, count as i64, "rustworkx-core")
        }
        other => {
            return Err(format!(
                "coloring: method '{other}' unknown (use dsatur or greedy)"
            ))
        }
    };
    let table = PluginTable::try_new(vec![
        (
            "node".into(),
            Arc::new(StringArray::from(edges.names.clone())) as ArrayRef,
        ),
        (
            "color".into(),
            Arc::new(Int64Array::from(colors.clone())) as ArrayRef,
        ),
    ])
    .map_err(|error| format!("coloring: {error}"))?;
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("optimal".into())),
        ("table", PluginValue::Table(table)),
        ("colors", PluginValue::int_array(colors)),
        ("n_colors", PluginValue::Int(n_colors)),
        ("method", PluginValue::Text(method)),
        ("directed", PluginValue::Bool(directed)),
        ("n_nodes", PluginValue::Int(edges.names.len() as i64)),
        ("n_edges", PluginValue::Int(edges.from.len() as i64)),
        ("backend", PluginValue::Text(backend.into())),
    ]))
}

pub(crate) fn handle_bipartite(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["from", "to", "directed"])?;
    let table = arg(args, 0, "edges")?
        .as_table()
        .ok_or_else(|| "bipartite: first argument must be a DataFrame/table".to_string())?;
    let edges = parse_named_edges(table, options, None)?;
    let directed = option_bool(options, "directed", false)?;
    let coloring = if directed {
        let graph = build_directed(&edges);
        two_color(&graph)
    } else {
        let graph = build_undirected(&edges);
        two_color(&graph)
    };
    let (is_bipartite, node_rows, side_rows) = match coloring {
        Some(colors) => {
            let sides: Vec<i64> = (0..edges.names.len())
                .map(|index| colors.get(&NodeIndex::new(index)).copied().unwrap_or(0) as i64)
                .collect();
            (true, edges.names.clone(), sides)
        }
        None => (false, Vec::new(), Vec::new()),
    };
    let table = PluginTable::try_new(vec![
        (
            "node".into(),
            Arc::new(StringArray::from(node_rows)) as ArrayRef,
        ),
        (
            "side".into(),
            Arc::new(Int64Array::from(side_rows.clone())) as ArrayRef,
        ),
    ])
    .map_err(|error| format!("bipartite: {error}"))?;
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("optimal".into())),
        ("is_bipartite", PluginValue::Bool(is_bipartite)),
        ("table", PluginValue::Table(table)),
        ("sides", PluginValue::int_array(side_rows)),
        ("directed", PluginValue::Bool(directed)),
        ("n_nodes", PluginValue::Int(edges.names.len() as i64)),
        ("n_edges", PluginValue::Int(edges.from.len() as i64)),
        ("backend", PluginValue::Text("rustworkx-core".into())),
    ]))
}
