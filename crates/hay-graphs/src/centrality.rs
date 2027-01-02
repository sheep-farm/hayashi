//! Centrality measures and PageRank.

use crate::util::{
    arg, build_directed, build_undirected, option_bool, option_f64, option_string, option_usize,
    parse_named_edges, reject_unknown_options, score_table,
};
use hay_plugin_api::PluginValue;
use petgraph::algo::page_rank;
use rustworkx_core::centrality::{
    betweenness_centrality, closeness_centrality, degree_centrality, eigenvector_centrality,
};
use std::collections::BTreeMap;
use std::convert::Infallible;

fn option_measure(
    options: &BTreeMap<String, PluginValue>,
    default: &str,
) -> Result<String, String> {
    Ok(option_string(options, "measure")?
        .unwrap_or_else(|| default.into())
        .trim()
        .to_ascii_lowercase())
}

pub(crate) fn handle_centrality(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(
        options,
        &[
            "from",
            "to",
            "measure",
            "directed",
            "normalized",
            "include_endpoints",
            "wf_improved",
            "max_iter",
            "tolerance",
        ],
    )?;
    let table = arg(args, 0, "edges")?
        .as_table()
        .ok_or_else(|| "centrality: first argument must be a DataFrame/table".to_string())?;
    let edges = parse_named_edges(table, options, None)?;
    let measure = option_measure(options, "degree")?;
    let directed = option_bool(options, "directed", false)?;
    let normalized = option_bool(options, "normalized", true)?;
    let include_endpoints = option_bool(options, "include_endpoints", false)?;
    let wf_improved = option_bool(options, "wf_improved", true)?;
    let max_iter = option_usize(options, "max_iter", 100)?;
    let tolerance = option_f64(options, "tolerance", 1e-6)?;
    if max_iter == 0 {
        return Err("centrality: max_iter must be positive".into());
    }
    if !tolerance.is_finite() || tolerance <= 0.0 {
        return Err("centrality: tolerance must be a positive finite number".into());
    }
    let canonical = match measure.as_str() {
        "degree" | "degree_centrality" => "degree",
        "closeness" | "closeness_centrality" => "closeness",
        "betweenness" | "betweenness_centrality" => "betweenness",
        "eigenvector" | "eigenvector_centrality" => "eigenvector",
        other => {
            return Err(format!(
                "centrality: unknown measure '{other}' (use degree, closeness, betweenness or eigenvector)"
            ))
        }
    };
    let scores: Vec<f64> = match (canonical, directed) {
        ("degree", false) => {
            let graph = build_undirected(&edges);
            degree_centrality(&graph, None)
        }
        ("degree", true) => {
            let graph = build_directed(&edges);
            degree_centrality(&graph, None)
        }
        ("closeness", false) => {
            let graph = build_undirected(&edges);
            closeness_centrality(&graph, wf_improved, usize::MAX)
                .into_iter()
                .map(|value| value.unwrap_or(0.0))
                .collect()
        }
        ("closeness", true) => {
            let graph = build_directed(&edges);
            closeness_centrality(&graph, wf_improved, usize::MAX)
                .into_iter()
                .map(|value| value.unwrap_or(0.0))
                .collect()
        }
        ("betweenness", false) => {
            let graph = build_undirected(&edges);
            betweenness_centrality(&graph, include_endpoints, normalized, usize::MAX)
                .into_iter()
                .map(|value| value.unwrap_or(0.0))
                .collect()
        }
        ("betweenness", true) => {
            let graph = build_directed(&edges);
            betweenness_centrality(&graph, include_endpoints, normalized, usize::MAX)
                .into_iter()
                .map(|value| value.unwrap_or(0.0))
                .collect()
        }
        ("eigenvector", false) => {
            let graph = build_undirected(&edges);
            let result: Result<Option<Vec<f64>>, Infallible> =
                eigenvector_centrality(&graph, |_| Ok(1.0), Some(max_iter), Some(tolerance));
            match result {
                Ok(Some(values)) => values,
                Ok(None) => {
                    return Err("centrality: eigenvector centrality did not converge".into())
                }
                Err(never) => match never {},
            }
        }
        ("eigenvector", true) => {
            let graph = build_directed(&edges);
            let result: Result<Option<Vec<f64>>, Infallible> =
                eigenvector_centrality(&graph, |_| Ok(1.0), Some(max_iter), Some(tolerance));
            match result {
                Ok(Some(values)) => values,
                Ok(None) => {
                    return Err("centrality: eigenvector centrality did not converge".into())
                }
                Err(never) => match never {},
            }
        }
        _ => unreachable!("canonical measure checked above"),
    };
    let table = score_table(&edges.names, &scores)?;
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("optimal".into())),
        ("measure", PluginValue::Text(canonical.into())),
        ("table", PluginValue::Table(table)),
        ("scores", PluginValue::float_array(scores)),
        ("nodes", PluginValue::string_array(edges.names.clone())),
        ("n_nodes", PluginValue::Int(edges.names.len() as i64)),
        ("n_edges", PluginValue::Int(edges.from.len() as i64)),
        ("directed", PluginValue::Bool(directed)),
        ("backend", PluginValue::Text("rustworkx-core".into())),
    ]))
}

pub(crate) fn handle_pagerank(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["from", "to", "directed", "damping", "max_iter"])?;
    let table = arg(args, 0, "edges")?
        .as_table()
        .ok_or_else(|| "pagerank: first argument must be a DataFrame/table".to_string())?;
    let edges = parse_named_edges(table, options, None)?;
    let directed = option_bool(options, "directed", true)?;
    let damping = option_f64(options, "damping", 0.85)?;
    if !damping.is_finite() || !(0.0..=1.0).contains(&damping) {
        return Err("pagerank: damping must be in [0, 1]".into());
    }
    let max_iter = option_usize(options, "max_iter", 100)?;
    if max_iter == 0 {
        return Err("pagerank: max_iter must be positive".into());
    }
    let ranks = if directed {
        let graph = build_directed(&edges);
        page_rank(&graph, damping, max_iter)
    } else {
        let graph = build_undirected(&edges);
        page_rank(&graph, damping, max_iter)
    };
    let score_table = score_table(&edges.names, &ranks)?;
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("optimal".into())),
        ("table", PluginValue::Table(score_table)),
        ("scores", PluginValue::float_array(ranks)),
        ("nodes", PluginValue::string_array(edges.names.clone())),
        ("n_nodes", PluginValue::Int(edges.names.len() as i64)),
        ("n_edges", PluginValue::Int(edges.from.len() as i64)),
        ("directed", PluginValue::Bool(directed)),
        ("damping", PluginValue::Float(damping)),
        ("iterations", PluginValue::Int(max_iter as i64)),
        ("backend", PluginValue::Text("petgraph".into())),
    ]))
}
