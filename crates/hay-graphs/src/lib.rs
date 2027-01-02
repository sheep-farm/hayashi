//! Graph analytics plugin for Hayashi.
//!
//! The crate is an independent in-process plugin registered as `graph` by
//! the bundled hosts. It depends on neutral Arrow/plugin types plus pure-Rust
//! graph crates (`petgraph`, `rustworkx-core` and `leiden-rs`); it performs no
//! network or filesystem access.
//!
//! Namespace: `graph`. Functions:
//! - `centrality` — degree, closeness, betweenness and eigenvector centrality;
//! - `pagerank` — weighted/unweighted PageRank;
//! - `components` — connected, weakly connected and strongly connected components;
//! - `communities` — Leiden community detection;
//! - `spanning_tree` — minimum spanning forest;
//! - `transitivity` — global transitivity (undirected or directed);
//! - `topological_sort` — DAG topological ordering;
//! - `info` — plugin/backends metadata.

use hay_plugin_api::{Plugin, PluginError, PluginValue};
use std::collections::BTreeMap;

mod analysis;
mod centrality;
mod util;

/// Graph analytics in-process plugin.
#[derive(Default)]
pub struct GraphPlugin;

impl GraphPlugin {
    pub fn new() -> Self {
        Self
    }
}

impl Plugin for GraphPlugin {
    fn name(&self) -> &str {
        "graph"
    }

    fn version(&self) -> &str {
        env!("CARGO_PKG_VERSION")
    }

    fn description(&self) -> Option<&str> {
        Some("Graph analytics: centrality, PageRank, components, Leiden communities, spanning trees, transitivity and topological sort")
    }

    fn clone_box(&self) -> Option<Box<dyn Plugin>> {
        Some(Box::new(Self))
    }

    fn call(&mut self, func: &str, args: &[PluginValue]) -> Result<PluginValue, PluginError> {
        self.call_with_options(func, args, &BTreeMap::new())
    }

    fn call_with_options(
        &mut self,
        func: &str,
        args: &[PluginValue],
        options: &BTreeMap<String, PluginValue>,
    ) -> Result<PluginValue, PluginError> {
        let result = match func {
            "info" => handle_info(options),
            "centrality" => centrality::handle_centrality(args, options),
            "pagerank" => centrality::handle_pagerank(args, options),
            "components" => analysis::handle_components(args, options),
            "communities" => analysis::handle_communities(args, options),
            "spanning_tree" => analysis::handle_spanning_tree(args, options),
            "transitivity" => analysis::handle_transitivity(args, options),
            "topological_sort" => analysis::handle_topological_sort(args, options),
            other => Err(format!("unknown function '{other}'")),
        };
        result.map_err(PluginError::new)
    }
}

fn handle_info(options: &BTreeMap<String, PluginValue>) -> Result<PluginValue, String> {
    util::reject_unknown_options(options, &[])?;
    Ok(PluginValue::dict(vec![
        ("plugin", PluginValue::Text("hay-graphs".into())),
        ("namespace", PluginValue::Text("graph".into())),
        ("version", PluginValue::Text(env!("CARGO_PKG_VERSION").into())),
        (
            "description",
            PluginValue::Text(
                "Graph analytics: centrality, PageRank, components, Leiden communities, spanning trees, transitivity and topological sort"
                    .into(),
            ),
        ),
        ("pure_rust", PluginValue::Bool(true)),
        ("offline", PluginValue::Bool(true)),
        (
            "backends",
            PluginValue::string_array(vec![
                "petgraph".into(),
                "rustworkx-core".into(),
                "leiden-rs".into(),
                "builtin-pagerank".into(),
            ]),
        ),
        (
            "functions",
            PluginValue::string_array(vec![
                "info".into(),
                "centrality".into(),
                "pagerank".into(),
                "components".into(),
                "communities".into(),
                "spanning_tree".into(),
                "transitivity".into(),
                "topological_sort".into(),
            ]),
        ),
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn info_lists_graph_functions() {
        let mut plugin = GraphPlugin::new();
        let info = plugin.call("info", &[]).expect("info should succeed");
        let dict = info.as_dict().expect("info is a dict");
        assert_eq!(dict["namespace"].as_str(), Some("graph"));
        assert_eq!(dict["functions"].as_array().unwrap().len(), 8);
    }
}
