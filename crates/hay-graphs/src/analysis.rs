//! Components, communities, spanning trees, transitivity and topological sorts.

use crate::util::{
    arg, build_directed, build_undirected, option_bool, option_f64, option_string, option_u64,
    option_usize, parse_named_edges, reject_unknown_options,
};
use arrow::array::{ArrayRef, Float64Array, Int64Array, StringArray};
use hay_plugin_api::{PluginTable, PluginValue};
use leiden_rs::{Leiden, LeidenConfig, QualityType};
use petgraph::algo::{kosaraju_scc, min_spanning_tree, toposort};
use petgraph::data::Element;
use rustworkx_core::transitivity::{digraph_transitivity, graph_transitivity};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

fn component_table(names: &[String], membership: &[usize]) -> Result<PluginTable, String> {
    PluginTable::try_new(vec![
        (
            "node".into(),
            Arc::new(StringArray::from(names.to_vec())) as ArrayRef,
        ),
        (
            "component".into(),
            Arc::new(Int64Array::from(
                membership
                    .iter()
                    .map(|&value| value as i64)
                    .collect::<Vec<_>>(),
            )) as ArrayRef,
        ),
    ])
    .map_err(|error| format!("graph: {error}"))
}

pub(crate) fn handle_components(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["from", "to", "directed", "strong"])?;
    let table = arg(args, 0, "edges")?
        .as_table()
        .ok_or_else(|| "components: first argument must be a DataFrame/table".to_string())?;
    let edges = parse_named_edges(table, options, None)?;
    let directed = option_bool(options, "directed", false)?;
    let strong = option_bool(options, "strong", false)?;
    let n = edges.names.len();
    let mut components: Vec<Vec<usize>> = Vec::new();
    if directed && strong {
        let graph = build_directed(&edges);
        let mut sccs: Vec<Vec<usize>> = kosaraju_scc(&graph)
            .into_iter()
            .map(|component| {
                let mut nodes: Vec<usize> =
                    component.into_iter().map(|node| node.index()).collect();
                nodes.sort_unstable();
                nodes
            })
            .collect();
        sccs.sort_by_key(|component| component.first().copied().unwrap_or(usize::MAX));
        components = sccs;
    } else {
        let mut adjacency: Vec<Vec<usize>> = vec![Vec::new(); n];
        for edge in 0..edges.from.len() {
            let from = edges.from[edge];
            let to = edges.to[edge];
            if from != to {
                adjacency[from].push(to);
                adjacency[to].push(from);
            }
        }
        let mut visited = vec![false; n];
        for start in 0..n {
            if visited[start] {
                continue;
            }
            let mut component = Vec::new();
            let mut queue = VecDeque::new();
            visited[start] = true;
            queue.push_back(start);
            while let Some(node) = queue.pop_front() {
                component.push(node);
                for &next in &adjacency[node] {
                    if !visited[next] {
                        visited[next] = true;
                        queue.push_back(next);
                    }
                }
            }
            component.sort_unstable();
            components.push(component);
        }
    }
    let mut membership = vec![0usize; n];
    let mut sizes = Vec::with_capacity(components.len());
    for (component_index, component) in components.iter().enumerate() {
        sizes.push(component.len() as i64);
        for &node in component {
            membership[node] = component_index;
        }
    }
    let table = component_table(&edges.names, &membership)?;
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("optimal".into())),
        ("table", PluginValue::Table(table)),
        (
            "membership",
            PluginValue::int_array(membership.iter().map(|&value| value as i64).collect()),
        ),
        ("component_sizes", PluginValue::int_array(sizes)),
        ("n_components", PluginValue::Int(components.len() as i64)),
        ("n_nodes", PluginValue::Int(n as i64)),
        ("n_edges", PluginValue::Int(edges.from.len() as i64)),
        ("directed", PluginValue::Bool(directed)),
        ("strong", PluginValue::Bool(directed && strong)),
        ("backend", PluginValue::Text("petgraph".into())),
    ]))
}

fn parse_quality(options: &BTreeMap<String, PluginValue>) -> Result<QualityType, String> {
    let value = option_string(options, "quality")?
        .unwrap_or_else(|| "modularity".into())
        .trim()
        .to_ascii_lowercase();
    match value.as_str() {
        "modularity" | "mod" => Ok(QualityType::Modularity),
        "cpm" => Ok(QualityType::CPM),
        "rbconfiguration" | "rb_configuration" | "rb" => Ok(QualityType::RBConfiguration),
        "rber" => Ok(QualityType::RBER),
        other => Err(format!(
            "communities: unknown quality '{other}' (use modularity, cpm, rbconfiguration or rber)"
        )),
    }
}

pub(crate) fn handle_communities(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(
        options,
        &[
            "from",
            "to",
            "weight",
            "directed",
            "resolution",
            "seed",
            "max_iterations",
            "quality",
            "epsilon",
        ],
    )?;
    let table = arg(args, 0, "edges")?
        .as_table()
        .ok_or_else(|| "communities: first argument must be a DataFrame/table".to_string())?;
    let edges = parse_named_edges(table, options, Some("weight"))?;
    if let Some((index, value)) = edges
        .weights
        .iter()
        .enumerate()
        .find(|(_, value)| **value < 0.0)
    {
        return Err(format!(
            "communities: weight in row {} must be non-negative, got {value}",
            index + 1
        ));
    }
    let directed = option_bool(options, "directed", false)?;
    let resolution = option_f64(options, "resolution", 1.0)?;
    if !resolution.is_finite() || resolution < 0.0 {
        return Err("communities: resolution must be a finite non-negative number".into());
    }
    let max_iterations = option_usize(options, "max_iterations", 100)?;
    if max_iterations == 0 {
        return Err("communities: max_iterations must be positive".into());
    }
    let epsilon = option_f64(options, "epsilon", 1e-10)?;
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err("communities: epsilon must be a positive finite number".into());
    }
    let seed = option_u64(options, "seed", 42)?;
    let quality = parse_quality(options)?;
    let quality_label = option_string(options, "quality")?
        .unwrap_or_else(|| "modularity".into())
        .to_ascii_lowercase();
    let config = LeidenConfig {
        max_iterations,
        resolution,
        seed: Some(seed),
        quality,
        epsilon,
        ..Default::default()
    };
    let (names, membership, n_communities, score) = if directed {
        let graph = build_directed(&edges);
        let data = leiden_rs::from_petgraph(&graph)
            .map_err(|error| format!("communities: leiden conversion failed: {error}"))?;
        let output = Leiden::new(config)
            .run(&data)
            .map_err(|error| format!("communities: leiden failed: {error}"))?;
        (
            edges.names.clone(),
            output.partition.as_slice().to_vec(),
            output.partition.num_communities(),
            output.quality,
        )
    } else {
        let graph = build_undirected(&edges);
        let data = leiden_rs::from_petgraph(&graph)
            .map_err(|error| format!("communities: leiden conversion failed: {error}"))?;
        let output = Leiden::new(config)
            .run(&data)
            .map_err(|error| format!("communities: leiden failed: {error}"))?;
        (
            edges.names.clone(),
            output.partition.as_slice().to_vec(),
            output.partition.num_communities(),
            output.quality,
        )
    };
    let table = component_table(&names, &membership)?;
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("optimal".into())),
        ("table", PluginValue::Table(table)),
        (
            "membership",
            PluginValue::int_array(membership.iter().map(|&value| value as i64).collect()),
        ),
        ("n_communities", PluginValue::Int(n_communities as i64)),
        ("quality", PluginValue::Float(score)),
        ("quality_type", PluginValue::Text(quality_label)),
        ("resolution", PluginValue::Float(resolution)),
        ("seed", PluginValue::Int(seed as i64)),
        ("n_nodes", PluginValue::Int(names.len() as i64)),
        ("n_edges", PluginValue::Int(edges.from.len() as i64)),
        ("directed", PluginValue::Bool(directed)),
        ("backend", PluginValue::Text("leiden-rs".into())),
    ]))
}

pub(crate) fn handle_spanning_tree(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["from", "to", "weight"])?;
    let table = arg(args, 0, "edges")?
        .as_table()
        .ok_or_else(|| "spanning_tree: first argument must be a DataFrame/table".to_string())?;
    let edges = parse_named_edges(table, options, Some("weight"))?;
    let graph = build_undirected(&edges);
    let mut tree_from = Vec::new();
    let mut tree_to = Vec::new();
    let mut tree_weight = Vec::new();
    let mut total_weight = 0.0;
    for element in min_spanning_tree(&graph) {
        if let Element::Edge {
            source,
            target,
            weight,
        } = element
        {
            tree_from.push(edges.names[source].clone());
            tree_to.push(edges.names[target].clone());
            tree_weight.push(weight);
            total_weight += weight;
        }
    }
    let n_nodes = edges.names.len();
    let tree_edges = tree_from.len();
    let component_count = n_nodes.saturating_sub(tree_edges);
    let table = PluginTable::try_new(vec![
        (
            "from".into(),
            Arc::new(StringArray::from(tree_from)) as ArrayRef,
        ),
        (
            "to".into(),
            Arc::new(StringArray::from(tree_to)) as ArrayRef,
        ),
        (
            "weight".into(),
            Arc::new(Float64Array::from(tree_weight)) as ArrayRef,
        ),
    ])
    .map_err(|error| format!("spanning_tree: {error}"))?;
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("optimal".into())),
        ("tree", PluginValue::Table(table)),
        ("total_weight", PluginValue::Float(total_weight)),
        ("n_edges", PluginValue::Int(tree_edges as i64)),
        ("n_nodes", PluginValue::Int(n_nodes as i64)),
        (
            "connected",
            PluginValue::Bool(tree_edges == n_nodes.saturating_sub(1)),
        ),
        ("n_components", PluginValue::Int(component_count as i64)),
        ("backend", PluginValue::Text("petgraph".into())),
    ]))
}

pub(crate) fn handle_transitivity(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["from", "to", "directed"])?;
    let table = arg(args, 0, "edges")?
        .as_table()
        .ok_or_else(|| "transitivity: first argument must be a DataFrame/table".to_string())?;
    let edges = parse_named_edges(table, options, None)?;
    let directed = option_bool(options, "directed", false)?;
    let mut seen = BTreeSet::new();
    for edge in 0..edges.from.len() {
        let from = edges.from[edge];
        let to = edges.to[edge];
        if from == to {
            return Err("transitivity: graph must not contain self-loops".into());
        }
        let key = if directed || from < to {
            (from, to)
        } else {
            (to, from)
        };
        if !seen.insert(key) {
            return Err("transitivity: graph must not contain parallel edges".into());
        }
    }
    let value = if directed {
        let graph = build_directed(&edges);
        digraph_transitivity(&graph)
    } else {
        let graph = build_undirected(&edges);
        graph_transitivity(&graph)
    };
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("optimal".into())),
        ("transitivity", PluginValue::Float(value)),
        ("n_nodes", PluginValue::Int(edges.names.len() as i64)),
        ("n_edges", PluginValue::Int(edges.from.len() as i64)),
        ("directed", PluginValue::Bool(directed)),
        ("backend", PluginValue::Text("rustworkx-core".into())),
    ]))
}

pub(crate) fn handle_topological_sort(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["from", "to"])?;
    let table = arg(args, 0, "edges")?
        .as_table()
        .ok_or_else(|| "topological_sort: first argument must be a DataFrame/table".to_string())?;
    let edges = parse_named_edges(table, options, None)?;
    let graph = build_directed(&edges);
    let order = toposort(&graph, None)
        .map_err(|_| "topological_sort: graph contains a cycle".to_string())?;
    let order_names: Vec<String> = order
        .into_iter()
        .map(|node| edges.names[node.index()].clone())
        .collect();
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("optimal".into())),
        ("order", PluginValue::string_array(order_names.clone())),
        ("n_nodes", PluginValue::Int(edges.names.len() as i64)),
        ("n_edges", PluginValue::Int(edges.from.len() as i64)),
        ("backend", PluginValue::Text("petgraph".into())),
    ]))
}
