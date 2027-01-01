use crate::util::{
    arg, as_text, numeric_column, option_bool, option_string, reject_unknown_options,
    require_finite, string_column,
};
use arrow::array::{ArrayRef, Float64Array, StringArray};
use hay_plugin_api::{PluginTable, PluginValue};
use petgraph::algo::{astar, dinics};
use petgraph::graph::{DiGraph, EdgeIndex, NodeIndex};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

pub(crate) fn handle_max_flow(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["from", "to", "capacity"])?;
    let table = arg(args, 0, "edges")?
        .as_table()
        .ok_or_else(|| "max_flow: first argument must be a DataFrame/table".to_string())?;
    let source = as_text(arg(args, 1, "source")?, "source")?;
    let sink = as_text(arg(args, 2, "sink")?, "sink")?;
    if source == sink {
        return Err("max_flow: source and sink must be different nodes".into());
    }
    let from_col = option_string(options, "from")?.unwrap_or_else(|| "from".into());
    let to_col = option_string(options, "to")?.unwrap_or_else(|| "to".into());
    let capacity_col = option_string(options, "capacity")?.unwrap_or_else(|| "capacity".into());
    let froms = string_column(table, &from_col)?;
    let tos = string_column(table, &to_col)?;
    let capacities = numeric_column(table, &capacity_col)?;
    if froms.len() != tos.len() || froms.len() != capacities.len() {
        return Err("max_flow: edge columns must have equal length".into());
    }
    if let Some((index, value)) = capacities
        .iter()
        .enumerate()
        .find(|(_, value)| !value.is_finite() || **value < 0.0)
    {
        return Err(format!(
            "max_flow: capacity in row {} must be finite and non-negative, got {value}",
            index + 1
        ));
    }

    let mut all_nodes: BTreeSet<String> = BTreeSet::new();
    all_nodes.insert(source.to_string());
    all_nodes.insert(sink.to_string());
    for name in &froms {
        all_nodes.insert(name.clone());
    }
    for name in &tos {
        all_nodes.insert(name.clone());
    }
    let mut graph: DiGraph<usize, f64> = DiGraph::new();
    let mut indices: BTreeMap<String, NodeIndex> = BTreeMap::new();
    for (index, name) in all_nodes.into_iter().enumerate() {
        indices.insert(name, graph.add_node(index));
    }
    let mut edge_indices: Vec<Option<EdgeIndex>> = vec![None; froms.len()];
    for row in 0..froms.len() {
        let from = indices[&froms[row]];
        let to = indices[&tos[row]];
        if from == to || capacities[row] == 0.0 {
            continue;
        }
        edge_indices[row] = Some(graph.add_edge(from, to, capacities[row]));
    }
    let source_node = indices[source];
    let sink_node = indices[sink];
    let (max_flow_value, flows) = dinics(&graph, source_node, sink_node);

    let mut flow_values = Vec::with_capacity(froms.len());
    for edge in &edge_indices {
        let mut value = match edge {
            Some(edge) => flows.get(edge.index()).copied().unwrap_or(0.0),
            None => 0.0,
        };
        if value.abs() < 1e-12 {
            value = 0.0;
        }
        flow_values.push(value);
    }
    let columns: Vec<(String, ArrayRef)> = vec![
        (
            "from".into(),
            Arc::new(StringArray::from(froms.clone())) as ArrayRef,
        ),
        (
            "to".into(),
            Arc::new(StringArray::from(tos.clone())) as ArrayRef,
        ),
        (
            "capacity".into(),
            Arc::new(Float64Array::from(capacities.clone())) as ArrayRef,
        ),
        (
            "flow".into(),
            Arc::new(Float64Array::from(flow_values)) as ArrayRef,
        ),
    ];
    let flows_table =
        PluginTable::try_new(columns).map_err(|error| format!("max_flow: {error}"))?;
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("optimal".into())),
        ("termination", PluginValue::Text("proven_optimal".into())),
        ("has_solution", PluginValue::Bool(true)),
        ("max_flow", PluginValue::Float(max_flow_value)),
        ("flows", PluginValue::Table(flows_table)),
        ("backend", PluginValue::Text("petgraph".into())),
        ("source", PluginValue::Text(source.to_string())),
        ("sink", PluginValue::Text(sink.to_string())),
        ("n_nodes", PluginValue::Int(indices.len() as i64)),
        ("n_edges", PluginValue::Int(froms.len() as i64)),
    ]))
}

pub(crate) fn handle_min_cut(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["from", "to", "capacity"])?;
    let table = arg(args, 0, "edges")?
        .as_table()
        .ok_or_else(|| "min_cut: first argument must be a DataFrame/table".to_string())?;
    let source = as_text(arg(args, 1, "source")?, "source")?;
    let sink = as_text(arg(args, 2, "sink")?, "sink")?;
    if source == sink {
        return Err("min_cut: source and sink must be different nodes".into());
    }
    let from_col = option_string(options, "from")?.unwrap_or_else(|| "from".into());
    let to_col = option_string(options, "to")?.unwrap_or_else(|| "to".into());
    let capacity_col = option_string(options, "capacity")?.unwrap_or_else(|| "capacity".into());
    let froms = string_column(table, &from_col)?;
    let tos = string_column(table, &to_col)?;
    let capacities = numeric_column(table, &capacity_col)?;
    if froms.len() != tos.len() || froms.len() != capacities.len() {
        return Err("min_cut: edge columns must have equal length".into());
    }
    if let Some((index, value)) = capacities
        .iter()
        .enumerate()
        .find(|(_, value)| !value.is_finite() || **value < 0.0)
    {
        return Err(format!(
            "min_cut: capacity in row {} must be finite and non-negative, got {value}",
            index + 1
        ));
    }
    let mut all_nodes: BTreeSet<String> = BTreeSet::new();
    all_nodes.insert(source.to_string());
    all_nodes.insert(sink.to_string());
    for name in &froms {
        all_nodes.insert(name.clone());
    }
    for name in &tos {
        all_nodes.insert(name.clone());
    }
    let mut graph: DiGraph<usize, f64> = DiGraph::new();
    let mut indices: BTreeMap<String, NodeIndex> = BTreeMap::new();
    let mut reverse: BTreeMap<NodeIndex, String> = BTreeMap::new();
    for (index, name) in all_nodes.into_iter().enumerate() {
        let node = graph.add_node(index);
        indices.insert(name.clone(), node);
        reverse.insert(node, name);
    }
    let mut edge_indices: Vec<Option<EdgeIndex>> = vec![None; froms.len()];
    for row in 0..froms.len() {
        let from = indices[&froms[row]];
        let to = indices[&tos[row]];
        if from == to || capacities[row] == 0.0 {
            continue;
        }
        edge_indices[row] = Some(graph.add_edge(from, to, capacities[row]));
    }
    let source_node = indices[source];
    let sink_node = indices[sink];
    let (_, flows) = dinics(&graph, source_node, sink_node);
    let mut residual: Vec<Vec<usize>> = vec![Vec::new(); indices.len()];
    for row in 0..froms.len() {
        let Some(edge) = edge_indices[row] else {
            continue;
        };
        let flow = flows
            .get(edge.index())
            .copied()
            .unwrap_or(0.0)
            .clamp(0.0, capacities[row]);
        let from = indices[&froms[row]].index();
        let to = indices[&tos[row]].index();
        if capacities[row] - flow > 1e-9 {
            residual[from].push(to);
        }
        if flow > 1e-9 {
            residual[to].push(from);
        }
    }
    let mut reachable = vec![false; indices.len()];
    let mut queue = VecDeque::new();
    reachable[source_node.index()] = true;
    queue.push_back(source_node.index());
    while let Some(node) = queue.pop_front() {
        for &next in &residual[node] {
            if !reachable[next] {
                reachable[next] = true;
                queue.push_back(next);
            }
        }
    }
    let mut source_side = Vec::new();
    let mut sink_side = Vec::new();
    for (node, name) in &reverse {
        if reachable[node.index()] {
            source_side.push(name.clone());
        } else {
            sink_side.push(name.clone());
        }
    }
    let mut cut_from = Vec::new();
    let mut cut_to = Vec::new();
    let mut cut_capacity = Vec::new();
    let mut min_cut = 0.0;
    for row in 0..froms.len() {
        if edge_indices[row].is_none() {
            continue;
        }
        let from = indices[&froms[row]].index();
        let to = indices[&tos[row]].index();
        if reachable[from] && !reachable[to] {
            cut_from.push(froms[row].clone());
            cut_to.push(tos[row].clone());
            cut_capacity.push(capacities[row]);
            min_cut += capacities[row];
        }
    }
    let cut_table = PluginTable::try_new(vec![
        (
            "from".into(),
            Arc::new(StringArray::from(cut_from)) as ArrayRef,
        ),
        ("to".into(), Arc::new(StringArray::from(cut_to)) as ArrayRef),
        (
            "capacity".into(),
            Arc::new(Float64Array::from(cut_capacity)) as ArrayRef,
        ),
    ])
    .map_err(|error| format!("min_cut: {error}"))?;
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("optimal".into())),
        ("min_cut", PluginValue::Float(min_cut)),
        ("source_side", PluginValue::string_array(source_side)),
        ("sink_side", PluginValue::string_array(sink_side)),
        ("cut_edges", PluginValue::Table(cut_table)),
        ("backend", PluginValue::Text("petgraph".into())),
        ("source", PluginValue::Text(source.to_string())),
        ("sink", PluginValue::Text(sink.to_string())),
        ("n_nodes", PluginValue::Int(indices.len() as i64)),
        ("n_edges", PluginValue::Int(froms.len() as i64)),
    ]))
}

pub(crate) fn handle_shortest_path(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["from", "to", "weight", "directed"])?;
    let table = arg(args, 0, "edges")?
        .as_table()
        .ok_or_else(|| "shortest_path: first argument must be a DataFrame/table".to_string())?;
    let source = as_text(arg(args, 1, "source")?, "source")?;
    let target = as_text(arg(args, 2, "target")?, "target")?;
    let from_col = option_string(options, "from")?.unwrap_or_else(|| "from".into());
    let to_col = option_string(options, "to")?.unwrap_or_else(|| "to".into());
    let weight_col = option_string(options, "weight")?.unwrap_or_else(|| "weight".into());
    let directed = option_bool(options, "directed", true)?;
    let froms = string_column(table, &from_col)?;
    let tos = string_column(table, &to_col)?;
    let weights = numeric_column(table, &weight_col)?;
    if froms.len() != tos.len() || froms.len() != weights.len() {
        return Err("shortest_path: edge columns must have equal length".into());
    }
    require_finite(&weights, "weight")?;
    if let Some((index, value)) = weights.iter().enumerate().find(|(_, value)| **value < 0.0) {
        return Err(format!(
            "shortest_path: weight in row {} must be non-negative, got {value}",
            index + 1
        ));
    }
    let mut all_nodes: BTreeSet<String> = BTreeSet::new();
    all_nodes.insert(source.to_string());
    all_nodes.insert(target.to_string());
    for name in &froms {
        all_nodes.insert(name.clone());
    }
    for name in &tos {
        all_nodes.insert(name.clone());
    }
    let mut graph: DiGraph<usize, f64> = DiGraph::new();
    let mut indices: BTreeMap<String, NodeIndex> = BTreeMap::new();
    for (index, name) in all_nodes.into_iter().enumerate() {
        indices.insert(name, graph.add_node(index));
    }
    for row in 0..froms.len() {
        let from = indices[&froms[row]];
        let to = indices[&tos[row]];
        if from == to {
            continue;
        }
        graph.add_edge(from, to, weights[row]);
        if !directed {
            graph.add_edge(to, from, weights[row]);
        }
    }
    let source_node = indices[source];
    let target_node = indices[target];
    let found = astar(
        &graph,
        source_node,
        |node| node == target_node,
        |edge| *edge.weight(),
        |_| 0.0,
    );
    match found {
        Some((distance, path)) => {
            // Reconstruct names in path order rather than node order.
            let reverse: BTreeMap<NodeIndex, String> = indices
                .iter()
                .map(|(name, node)| (*node, name.clone()))
                .collect();
            let path_names: Vec<String> = path.iter().map(|node| reverse[node].clone()).collect();
            Ok(PluginValue::dict(vec![
                ("status", PluginValue::Text("optimal".into())),
                ("found", PluginValue::Bool(true)),
                ("distance", PluginValue::Float(distance)),
                ("path", PluginValue::string_array(path_names)),
                ("backend", PluginValue::Text("petgraph".into())),
                ("source", PluginValue::Text(source.to_string())),
                ("target", PluginValue::Text(target.to_string())),
            ]))
        }
        None => Ok(PluginValue::dict(vec![
            ("status", PluginValue::Text("infeasible".into())),
            ("found", PluginValue::Bool(false)),
            ("distance", PluginValue::Nil),
            ("path", PluginValue::string_array(Vec::new())),
            ("backend", PluginValue::Text("petgraph".into())),
            ("source", PluginValue::Text(source.to_string())),
            ("target", PluginValue::Text(target.to_string())),
        ])),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn edge_table(froms: &[&str], tos: &[&str], values: &[f64]) -> PluginTable {
        PluginTable::try_new(vec![
            (
                "from".into(),
                Arc::new(StringArray::from(
                    froms
                        .iter()
                        .map(|value| value.to_string())
                        .collect::<Vec<_>>(),
                )) as ArrayRef,
            ),
            (
                "to".into(),
                Arc::new(StringArray::from(
                    tos.iter()
                        .map(|value| value.to_string())
                        .collect::<Vec<_>>(),
                )) as ArrayRef,
            ),
            (
                "capacity".into(),
                Arc::new(Float64Array::from(values.to_vec())) as ArrayRef,
            ),
        ])
        .unwrap()
    }

    #[test]
    fn max_flow_matches_clrs_network() {
        let table = edge_table(
            &["s", "s", "a", "a", "b", "b", "c", "c", "d", "d"],
            &["a", "b", "b", "c", "a", "d", "b", "t", "c", "t"],
            &[16.0, 13.0, 10.0, 12.0, 4.0, 14.0, 9.0, 20.0, 7.0, 4.0],
        );
        let result = handle_max_flow(
            &[
                PluginValue::Table(table),
                PluginValue::Text("s".into()),
                PluginValue::Text("t".into()),
            ],
            &BTreeMap::new(),
        )
        .expect("max flow should solve");
        let dict = result.as_dict().unwrap();
        assert!((dict["max_flow"].as_f64().unwrap() - 23.0).abs() < 1e-9);
        let table = dict["flows"].as_table().unwrap();
        assert_eq!(table.num_rows(), 10);
        let from = table
            .column("from")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let flow = table
            .column("flow")
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        let outgoing: f64 = (0..table.num_rows())
            .filter(|&index| from.value(index) == "s")
            .map(|index| flow.value(index))
            .sum();
        assert!((outgoing - 23.0).abs() < 1e-9, "outgoing flow {outgoing}");
    }

    #[test]
    fn shortest_path_finds_path_and_reports_missing_path() {
        let table = PluginTable::try_new(vec![
            (
                "from".into(),
                Arc::new(StringArray::from(vec!["A", "B", "A", "C"])) as ArrayRef,
            ),
            (
                "to".into(),
                Arc::new(StringArray::from(vec!["B", "C", "C", "D"])) as ArrayRef,
            ),
            (
                "weight".into(),
                Arc::new(Float64Array::from(vec![1.0, 2.0, 10.0, 1.0])) as ArrayRef,
            ),
        ])
        .unwrap();
        let result = handle_shortest_path(
            &[
                PluginValue::Table(table.clone()),
                PluginValue::Text("A".into()),
                PluginValue::Text("D".into()),
            ],
            &BTreeMap::new(),
        )
        .expect("shortest path should solve");
        let dict = result.as_dict().unwrap();
        assert!(matches!(dict["found"], PluginValue::Bool(true)));
        assert!((dict["distance"].as_f64().unwrap() - 4.0).abs() < 1e-9);
        let path = dict["path"].as_array().unwrap();
        assert_eq!(path.len(), 4);

        let missing = handle_shortest_path(
            &[
                PluginValue::Table(table),
                PluginValue::Text("D".into()),
                PluginValue::Text("A".into()),
            ],
            &BTreeMap::new(),
        )
        .expect("missing path is a result");
        let dict = missing.as_dict().unwrap();
        assert!(matches!(dict["found"], PluginValue::Bool(false)));
        assert!(matches!(dict["distance"], PluginValue::Nil));
        assert_eq!(dict["path"].as_array().unwrap().len(), 0);
    }
}
