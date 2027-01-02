//! Cycles, cuts, bridges, articulation points, core numbers and biconnected
//! components.

use crate::util::{
    arg, build_directed, build_undirected, option_bool, option_string, parse_named_edges,
    reject_unknown_options, score_table,
};
use arrow::array::{ArrayRef, Int64Array, StringArray};
use hay_plugin_api::{PluginTable, PluginValue};
use petgraph::graph::{NodeIndex, UnGraph};
use rustworkx_core::connectivity::{
    articulation_points as rx_articulation_points, bridges as rx_bridges,
    core_number as rx_core_number, cycle_basis, johnson_simple_cycles, stoer_wagner_min_cut,
};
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

pub(crate) fn handle_cycles(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["from", "to", "directed", "method"])?;
    let table = arg(args, 0, "edges")?
        .as_table()
        .ok_or_else(|| "cycles: first argument must be a DataFrame/table".to_string())?;
    let edges = parse_named_edges(table, options, None)?;
    let directed = option_bool(options, "directed", false)?;
    let method = option_string(options, "method")?
        .unwrap_or_else(|| "auto".into())
        .trim()
        .to_ascii_lowercase();
    let use_johnson = match method.as_str() {
        "auto" => directed,
        "johnson" | "simple" => {
            if !directed {
                return Err("cycles: johnson method requires directed=true".into());
            }
            true
        }
        "basis" | "cycle_basis" | "fundamental" => {
            if directed {
                return Err("cycles: basis method requires directed=false".into());
            }
            false
        }
        other => {
            return Err(format!(
                "cycles: method '{other}' unknown (use auto, basis or johnson)"
            ))
        }
    };
    let cycles: Vec<Vec<usize>> = if use_johnson {
        let mut graph = petgraph::graph::DiGraph::<usize, f64>::new();
        for index in 0..edges.names.len() {
            graph.add_node(index);
        }
        let mut self_cycles: Vec<NodeIndex> = Vec::new();
        for edge in 0..edges.from.len() {
            let from = edges.from[edge];
            let to = edges.to[edge];
            if from == to {
                self_cycles.push(NodeIndex::new(from));
            } else {
                graph.add_edge(
                    NodeIndex::new(from),
                    NodeIndex::new(to),
                    edges.weights[edge],
                );
            }
        }
        self_cycles.sort_unstable();
        self_cycles.dedup();
        let mut iterator = johnson_simple_cycles(
            &graph,
            if self_cycles.is_empty() {
                None
            } else {
                Some(self_cycles)
            },
        );
        let mut cycles = Vec::new();
        while let Some(cycle) = iterator.next(&graph) {
            cycles.push(cycle.into_iter().map(|node| node.index()).collect());
        }
        cycles
    } else {
        validate_simple(&edges, false)?;
        let graph = build_undirected(&edges);
        cycle_basis(&graph, None)
            .into_iter()
            .map(|cycle| cycle.into_iter().map(|node| node.index()).collect())
            .collect()
    };
    let mut named_cycles: Vec<(usize, Vec<String>)> = cycles
        .into_iter()
        .map(|cycle| {
            let names: Vec<String> = cycle
                .into_iter()
                .map(|node| edges.names[node].clone())
                .collect();
            let len = names.len();
            (len, names)
        })
        .collect();
    named_cycles.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
    let names_cycles: Vec<Vec<String>> = named_cycles.into_iter().map(|(_, names)| names).collect();
    let n_cycles = names_cycles.len();
    let values: Vec<PluginValue> = names_cycles
        .iter()
        .map(|cycle| PluginValue::string_array(cycle.to_vec()))
        .collect();
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("optimal".into())),
        ("cycles", PluginValue::List(values)),
        ("n_cycles", PluginValue::Int(n_cycles as i64)),
        (
            "method",
            PluginValue::Text(
                if use_johnson {
                    "johnson"
                } else {
                    "cycle-basis"
                }
                .into(),
            ),
        ),
        ("directed", PluginValue::Bool(directed)),
        ("n_nodes", PluginValue::Int(edges.names.len() as i64)),
        ("n_edges", PluginValue::Int(edges.from.len() as i64)),
        ("backend", PluginValue::Text("rustworkx-core".into())),
    ]))
}

pub(crate) fn handle_bridges(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["from", "to"])?;
    let table = arg(args, 0, "edges")?
        .as_table()
        .ok_or_else(|| "bridges: first argument must be a DataFrame/table".to_string())?;
    let edges = parse_named_edges(table, options, None)?;
    validate_simple(&edges, false)?;
    let graph = build_undirected(&edges);
    let mut bridges: Vec<(usize, usize)> = rx_bridges(&graph)
        .into_iter()
        .map(|(a, b)| {
            let (left, right) = (a.index(), b.index());
            if left <= right {
                (left, right)
            } else {
                (right, left)
            }
        })
        .collect();
    bridges.sort_unstable();
    let from_values: Vec<String> = bridges
        .iter()
        .map(|&(a, _)| edges.names[a].clone())
        .collect();
    let to_values: Vec<String> = bridges
        .iter()
        .map(|&(_, b)| edges.names[b].clone())
        .collect();
    let table = PluginTable::try_new(vec![
        (
            "from".into(),
            Arc::new(StringArray::from(from_values)) as ArrayRef,
        ),
        (
            "to".into(),
            Arc::new(StringArray::from(to_values)) as ArrayRef,
        ),
    ])
    .map_err(|error| format!("bridges: {error}"))?;
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("optimal".into())),
        ("bridges", PluginValue::Table(table)),
        ("n_bridges", PluginValue::Int(bridges.len() as i64)),
        ("n_nodes", PluginValue::Int(edges.names.len() as i64)),
        ("n_edges", PluginValue::Int(edges.from.len() as i64)),
        ("backend", PluginValue::Text("rustworkx-core".into())),
    ]))
}

pub(crate) fn handle_articulation_points(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["from", "to"])?;
    let table = arg(args, 0, "edges")?.as_table().ok_or_else(|| {
        "articulation_points: first argument must be a DataFrame/table".to_string()
    })?;
    let edges = parse_named_edges(table, options, None)?;
    validate_simple(&edges, false)?;
    let graph = build_undirected(&edges);
    let mut points: Vec<usize> = rx_articulation_points(&graph, None)
        .into_iter()
        .map(|node| node.index())
        .collect();
    points.sort_unstable();
    let names: Vec<String> = points
        .iter()
        .map(|&index| edges.names[index].clone())
        .collect();
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("optimal".into())),
        ("points", PluginValue::string_array(names)),
        ("n_points", PluginValue::Int(points.len() as i64)),
        ("n_nodes", PluginValue::Int(edges.names.len() as i64)),
        ("n_edges", PluginValue::Int(edges.from.len() as i64)),
        ("backend", PluginValue::Text("rustworkx-core".into())),
    ]))
}

pub(crate) fn handle_core_number(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["from", "to", "directed"])?;
    let table = arg(args, 0, "edges")?
        .as_table()
        .ok_or_else(|| "core_number: first argument must be a DataFrame/table".to_string())?;
    let edges = parse_named_edges(table, options, None)?;
    validate_simple(&edges, false)?;
    let directed = option_bool(options, "directed", false)?;
    let cores: rustworkx_core::dictmap::DictMap<NodeIndex, usize> = if directed {
        let graph = build_directed(&edges);
        rx_core_number(&graph)
    } else {
        let graph = build_undirected(&edges);
        rx_core_number(&graph)
    };
    let values: Vec<f64> = (0..edges.names.len())
        .map(|index| cores.get(&NodeIndex::new(index)).copied().unwrap_or(0) as f64)
        .collect();
    let table = score_table(&edges.names, &values)?;
    let max_core = values.iter().copied().fold(0.0f64, f64::max) as i64;
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("optimal".into())),
        ("table", PluginValue::Table(table)),
        (
            "core_numbers",
            PluginValue::int_array(values.iter().map(|&value| value as i64).collect()),
        ),
        ("max_core", PluginValue::Int(max_core)),
        ("directed", PluginValue::Bool(directed)),
        ("n_nodes", PluginValue::Int(edges.names.len() as i64)),
        ("n_edges", PluginValue::Int(edges.from.len() as i64)),
        ("backend", PluginValue::Text("rustworkx-core".into())),
    ]))
}

pub(crate) fn handle_min_cut(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["from", "to", "weight"])?;
    let table = arg(args, 0, "edges")?
        .as_table()
        .ok_or_else(|| "min_cut: first argument must be a DataFrame/table".to_string())?;
    let edges = parse_named_edges(table, options, Some("weight"))?;
    validate_simple(&edges, false)?;
    if edges.names.len() < 2 {
        return Err("min_cut: graph must have at least two nodes".into());
    }
    let mut weights = Vec::with_capacity(edges.weights.len());
    for (index, &weight) in edges.weights.iter().enumerate() {
        if !weight.is_finite() || weight < 0.0 || (weight - weight.round()).abs() > 1e-12 {
            return Err(format!(
                "min_cut: weight in row {} must be a non-negative integer (Stoer-Wagner uses integer costs)",
                index + 1
            ));
        }
        if weight > i64::MAX as f64 {
            return Err(format!("min_cut: weight in row {} is too large", index + 1));
        }
        weights.push(weight.round() as i64);
    }
    let mut graph: UnGraph<usize, i64> = UnGraph::new_undirected();
    for index in 0..edges.names.len() {
        graph.add_node(index);
    }
    for edge in 0..edges.from.len() {
        graph.add_edge(
            NodeIndex::new(edges.from[edge]),
            NodeIndex::new(edges.to[edge]),
            weights[edge],
        );
    }
    let result = stoer_wagner_min_cut(&graph, |edge| Ok::<i64, String>(*edge.weight()))?;
    let Some((value, partition)) = result else {
        return Err("min_cut: graph must have at least two nodes".into());
    };
    let mut partition_indices: Vec<usize> =
        partition.into_iter().map(|node| node.index()).collect();
    partition_indices.sort_unstable();
    let partition_set: BTreeSet<usize> = partition_indices.iter().copied().collect();
    let mut other_indices: Vec<usize> = (0..edges.names.len())
        .filter(|index| !partition_set.contains(index))
        .collect();
    other_indices.sort_unstable();
    let partition_names: Vec<String> = partition_indices
        .iter()
        .map(|&index| edges.names[index].clone())
        .collect();
    let other_names: Vec<String> = other_indices
        .iter()
        .map(|&index| edges.names[index].clone())
        .collect();
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("optimal".into())),
        ("min_cut", PluginValue::Float(value as f64)),
        ("partition", PluginValue::string_array(partition_names)),
        ("other_side", PluginValue::string_array(other_names)),
        ("n_nodes", PluginValue::Int(edges.names.len() as i64)),
        ("n_edges", PluginValue::Int(edges.from.len() as i64)),
        ("backend", PluginValue::Text("rustworkx-core".into())),
    ]))
}

pub(crate) fn handle_biconnected(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["from", "to"])?;
    let table = arg(args, 0, "edges")?
        .as_table()
        .ok_or_else(|| "biconnected: first argument must be a DataFrame/table".to_string())?;
    let edges = parse_named_edges(table, options, None)?;
    validate_simple(&edges, false)?;
    let graph = build_undirected(&edges);
    let mut components: hashbrown::HashMap<(NodeIndex, NodeIndex), usize> =
        hashbrown::HashMap::new();
    let mut points: Vec<usize> = rx_articulation_points(&graph, Some(&mut components))
        .into_iter()
        .map(|node| node.index())
        .collect();
    points.sort_unstable();
    let point_names: Vec<String> = points
        .iter()
        .map(|&index| edges.names[index].clone())
        .collect();
    let mut rows: Vec<(usize, usize, usize)> = components
        .iter()
        .map(|(&(a, b), &component)| {
            let (left, right) = (a.index(), b.index());
            if left <= right {
                (left, right, component)
            } else {
                (right, left, component)
            }
        })
        .collect();
    rows.sort_unstable();
    let from_values: Vec<String> = rows
        .iter()
        .map(|&(a, _, _)| edges.names[a].clone())
        .collect();
    let to_values: Vec<String> = rows
        .iter()
        .map(|&(_, b, _)| edges.names[b].clone())
        .collect();
    let component_values: Vec<i64> = rows.iter().map(|&(_, _, c)| c as i64).collect();
    let n_components = rows
        .iter()
        .map(|&(_, _, component)| component)
        .collect::<BTreeSet<_>>()
        .len();
    let table = PluginTable::try_new(vec![
        (
            "from".into(),
            Arc::new(StringArray::from(from_values)) as ArrayRef,
        ),
        (
            "to".into(),
            Arc::new(StringArray::from(to_values)) as ArrayRef,
        ),
        (
            "component".into(),
            Arc::new(Int64Array::from(component_values)) as ArrayRef,
        ),
    ])
    .map_err(|error| format!("biconnected: {error}"))?;
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("optimal".into())),
        ("edge_components", PluginValue::Table(table)),
        (
            "articulation_points",
            PluginValue::string_array(point_names),
        ),
        ("n_components", PluginValue::Int(n_components as i64)),
        ("n_nodes", PluginValue::Int(edges.names.len() as i64)),
        ("n_edges", PluginValue::Int(edges.from.len() as i64)),
        ("backend", PluginValue::Text("rustworkx-core".into())),
    ]))
}
