use arrow::array::{Array, ArrayRef, BooleanArray, Float64Array, Int64Array, StringArray};
use hay_plugin_api::{PluginTable, PluginValue};
use petgraph::graph::{DiGraph, NodeIndex, UnGraph};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

pub(crate) fn arg<'a>(
    args: &'a [PluginValue],
    index: usize,
    name: &str,
) -> Result<&'a PluginValue, String> {
    args.get(index)
        .ok_or_else(|| format!("missing argument '{name}'"))
}

pub(crate) fn reject_unknown_options(
    options: &BTreeMap<String, PluginValue>,
    allowed: &[&str],
) -> Result<(), String> {
    for key in options.keys() {
        if !allowed.iter().any(|allowed_key| *allowed_key == key) {
            return Err(format!("unknown option '{key}'"));
        }
    }
    Ok(())
}

pub(crate) fn option_bool(
    options: &BTreeMap<String, PluginValue>,
    key: &str,
    default: bool,
) -> Result<bool, String> {
    match options.get(key) {
        None | Some(PluginValue::Nil) => Ok(default),
        Some(PluginValue::Bool(value)) => Ok(*value),
        Some(PluginValue::Int(value)) => Ok(*value != 0),
        Some(PluginValue::Float(value)) => Ok(*value != 0.0),
        Some(PluginValue::Text(value)) => match value.to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" => Ok(true),
            "false" | "0" | "no" => Ok(false),
            _ => Err(format!("option '{key}' must be true or false")),
        },
        Some(_) => Err(format!("option '{key}' must be true or false")),
    }
}

pub(crate) fn option_usize(
    options: &BTreeMap<String, PluginValue>,
    key: &str,
    default: usize,
) -> Result<usize, String> {
    match options.get(key) {
        None | Some(PluginValue::Nil) => Ok(default),
        Some(PluginValue::Int(value)) if *value >= 0 => Ok(*value as usize),
        Some(PluginValue::Float(value)) if value.is_finite() && *value >= 0.0 => {
            Ok(*value as usize)
        }
        Some(PluginValue::Text(text)) => text
            .trim()
            .parse::<usize>()
            .map_err(|_| format!("option '{key}' must be a non-negative integer")),
        Some(_) => Err(format!("option '{key}' must be a non-negative integer")),
    }
}

pub(crate) fn option_u64(
    options: &BTreeMap<String, PluginValue>,
    key: &str,
    default: u64,
) -> Result<u64, String> {
    match options.get(key) {
        None | Some(PluginValue::Nil) => Ok(default),
        Some(PluginValue::Int(value)) if *value >= 0 => Ok(*value as u64),
        Some(PluginValue::Float(value)) if value.is_finite() && *value >= 0.0 => Ok(*value as u64),
        Some(PluginValue::Text(text)) => text
            .trim()
            .parse::<u64>()
            .map_err(|_| format!("option '{key}' must be a non-negative integer")),
        Some(_) => Err(format!("option '{key}' must be a non-negative integer")),
    }
}

pub(crate) fn option_f64(
    options: &BTreeMap<String, PluginValue>,
    key: &str,
    default: f64,
) -> Result<f64, String> {
    match options.get(key) {
        None | Some(PluginValue::Nil) => Ok(default),
        Some(value) => value
            .as_f64()
            .ok_or_else(|| format!("option '{key}' must be numeric")),
    }
}

pub(crate) fn option_string(
    options: &BTreeMap<String, PluginValue>,
    key: &str,
) -> Result<Option<String>, String> {
    match options.get(key) {
        None | Some(PluginValue::Nil) => Ok(None),
        Some(value) => value
            .as_str()
            .map(|text| Some(text.to_string()))
            .ok_or_else(|| format!("option '{key}' must be a string")),
    }
}

fn column_f64(name: &str, array: &ArrayRef) -> Result<Vec<f64>, String> {
    if let Some(values) = array.as_any().downcast_ref::<Float64Array>() {
        return Ok((0..values.len())
            .map(|index| {
                if values.is_null(index) {
                    f64::NAN
                } else {
                    values.value(index)
                }
            })
            .collect());
    }
    if let Some(values) = array.as_any().downcast_ref::<Int64Array>() {
        return Ok((0..values.len())
            .map(|index| {
                if values.is_null(index) {
                    f64::NAN
                } else {
                    values.value(index) as f64
                }
            })
            .collect());
    }
    if let Some(values) = array.as_any().downcast_ref::<BooleanArray>() {
        return Ok((0..values.len())
            .map(|index| {
                if values.is_null(index) {
                    f64::NAN
                } else if values.value(index) {
                    1.0
                } else {
                    0.0
                }
            })
            .collect());
    }
    Err(format!(
        "column '{name}' must be numeric (Arrow type {:?})",
        array.data_type()
    ))
}

pub(crate) fn numeric_column(table: &PluginTable, name: &str) -> Result<Vec<f64>, String> {
    let array = table
        .column(name)
        .ok_or_else(|| format!("column '{name}' not found in DataFrame"))?;
    column_f64(name, array)
}

pub(crate) fn string_column(table: &PluginTable, name: &str) -> Result<Vec<String>, String> {
    let array = table
        .column(name)
        .ok_or_else(|| format!("column '{name}' not found in DataFrame"))?;
    if let Some(values) = array.as_any().downcast_ref::<StringArray>() {
        return Ok((0..values.len())
            .map(|index| {
                if values.is_null(index) {
                    String::new()
                } else {
                    values.value(index).to_string()
                }
            })
            .collect());
    }
    Err(format!(
        "column '{name}' must be a string column (Arrow type {:?})",
        array.data_type()
    ))
}

pub(crate) struct NamedEdges {
    pub names: Vec<String>,
    pub from: Vec<usize>,
    pub to: Vec<usize>,
    pub weights: Vec<f64>,
}

pub(crate) fn parse_named_edges(
    table: &PluginTable,
    options: &BTreeMap<String, PluginValue>,
    default_weight: Option<&str>,
) -> Result<NamedEdges, String> {
    let from_col = option_string(options, "from")?.unwrap_or_else(|| "from".into());
    let to_col = option_string(options, "to")?.unwrap_or_else(|| "to".into());
    let from_names = string_column(table, &from_col)?;
    let to_names = string_column(table, &to_col)?;
    if from_names.len() != to_names.len() {
        return Err("graph: from/to columns must have equal length".into());
    }
    if from_names.is_empty() {
        return Err("graph: edge table has no rows".into());
    }
    for (index, name) in from_names.iter().chain(&to_names).enumerate() {
        if name.trim().is_empty() {
            return Err(format!("graph: node name in row {} is empty", index + 1));
        }
    }
    let weight_col = match option_string(options, "weight")? {
        Some(name) => Some(name),
        None => default_weight
            .filter(|name| table.column(name).is_some())
            .map(str::to_string),
    };
    let weights = match weight_col {
        Some(name) => {
            let values = numeric_column(table, &name)?;
            if values.len() != from_names.len() {
                return Err(format!(
                    "graph: weight column '{name}' has {} rows, expected {}",
                    values.len(),
                    from_names.len()
                ));
            }
            if let Some((index, value)) = values
                .iter()
                .enumerate()
                .find(|(_, value)| !value.is_finite())
            {
                return Err(format!(
                    "graph: weight in row {} must be finite, got {value}",
                    index + 1
                ));
            }
            values
        }
        None => vec![1.0; from_names.len()],
    };
    let mut all_nodes: BTreeSet<String> = BTreeSet::new();
    for name in &from_names {
        all_nodes.insert(name.clone());
    }
    for name in &to_names {
        all_nodes.insert(name.clone());
    }
    let names: Vec<String> = all_nodes.into_iter().collect();
    let index: BTreeMap<String, usize> = names
        .iter()
        .enumerate()
        .map(|(position, name)| (name.clone(), position))
        .collect();
    let from = from_names.iter().map(|name| index[name]).collect();
    let to = to_names.iter().map(|name| index[name]).collect();
    Ok(NamedEdges {
        names,
        from,
        to,
        weights,
    })
}

pub(crate) fn build_undirected(edges: &NamedEdges) -> UnGraph<usize, f64> {
    let mut graph = UnGraph::new_undirected();
    for index in 0..edges.names.len() {
        graph.add_node(index);
    }
    for edge in 0..edges.from.len() {
        graph.add_edge(
            NodeIndex::new(edges.from[edge]),
            NodeIndex::new(edges.to[edge]),
            edges.weights[edge],
        );
    }
    graph
}

pub(crate) fn build_directed(edges: &NamedEdges) -> DiGraph<usize, f64> {
    let mut graph = DiGraph::new();
    for index in 0..edges.names.len() {
        graph.add_node(index);
    }
    for edge in 0..edges.from.len() {
        graph.add_edge(
            NodeIndex::new(edges.from[edge]),
            NodeIndex::new(edges.to[edge]),
            edges.weights[edge],
        );
    }
    graph
}

pub(crate) fn score_table(names: &[String], scores: &[f64]) -> Result<PluginTable, String> {
    PluginTable::try_new(vec![
        (
            "node".into(),
            Arc::new(StringArray::from(names.to_vec())) as ArrayRef,
        ),
        (
            "score".into(),
            Arc::new(Float64Array::from(scores.to_vec())) as ArrayRef,
        ),
    ])
    .map_err(|error| format!("graph: {error}"))
}
