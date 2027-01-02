//! Operations-research plugin for Hayashi.
//!
//! The crate is an independent in-process plugin registered as `optim` by the
//! bundled hosts. It depends only on `hay-plugin-api`, Arrow and pure-Rust
//! crates (`microlp`, `clarabel`, `petgraph`); it performs no network access,
//! filesystem access or external solver invocation.
//!
//! Namespace: `optim`. Current functions:
//! - `lp`, `milp` — linear and mixed-integer programming (microlp), with
//!   bounds, constraint operators, SOS1/SOS2, solver tolerances and IIS
//!   diagnostics (`iis`);
//! - `qp`, `socp` — convex QP and second-order cone programming (clarabel);
//! - `transport`, `min_cost_flow` — transportation and network flow;
//! - `knapsack`, `bin_packing`, `cutting_stock` — packing/selection;
//! - `assignment`, `matching` — Hungarian assignment, bipartite and general
//!   matching (petgraph);
//! - `max_flow`, `min_cut`, `shortest_path` — network optimization;
//! - `tsp`, `vrp` — travelling salesman and capacitated vehicle routing;
//! - `cpm`, `flow_shop`, `job_shop`, `rcpsp` — project and scheduling;
//! - `topsis` — multi-criteria decision analysis;
//! - `cvar` — minimum-CVaR portfolio optimisation;
//! - `info` — plugin/backends metadata.

use hay_plugin_api::{Plugin, PluginError, PluginValue};
use std::collections::BTreeMap;

mod assignment;
mod binpacking;
mod cpm;
mod cutting_stock;
mod cvar;
mod flowshop;
mod graphs;
mod job_shop;
mod lp;
mod lp_diag;
mod matching;
mod mincost;
mod qp;
mod rcpsp;
mod socp;
mod topsis;
mod tsp;
mod util;
mod vrp;

/// Operations-research in-process plugin.
#[derive(Default)]
pub struct OptimPlugin;

impl OptimPlugin {
    pub fn new() -> Self {
        Self
    }
}

impl Plugin for OptimPlugin {
    fn name(&self) -> &str {
        "optim"
    }

    fn version(&self) -> &str {
        env!("CARGO_PKG_VERSION")
    }

    fn description(&self) -> Option<&str> {
        Some("Operations research: LP/MILP, QP/SOCP, networks, assignment, matching, packing, routing, scheduling, TOPSIS and CVaR")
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
            "lp" => lp::handle_lp(args, options),
            "milp" => lp::handle_milp(args, options),
            "qp" => qp::handle_qp(args, options),
            "iis" => lp_diag::handle_iis(args, options),
            "transport" => lp::handle_transport(args, options),
            "knapsack" => lp::handle_knapsack(args, options),
            "bin_packing" => binpacking::handle_bin_packing(args, options),
            "cutting_stock" => cutting_stock::handle_cutting_stock(args, options),
            "assignment" => assignment::handle_assignment(args, options),
            "matching" => matching::handle_matching(args, options),
            "max_flow" => graphs::handle_max_flow(args, options),
            "min_cut" => graphs::handle_min_cut(args, options),
            "min_cost_flow" => mincost::handle_min_cost_flow(args, options),
            "shortest_path" => graphs::handle_shortest_path(args, options),
            "tsp" => tsp::handle_tsp(args, options),
            "cpm" => cpm::handle_cpm(args, options),
            "flow_shop" => flowshop::handle_flow_shop(args, options),
            "job_shop" => job_shop::handle_job_shop(args, options),
            "vrp" => vrp::handle_vrp(args, options),
            "topsis" => topsis::handle_topsis(args, options),
            "cvar" => cvar::handle_cvar(args, options),
            "socp" => socp::handle_socp(args, options),
            "rcpsp" => rcpsp::handle_rcpsp(args, options),
            other => Err(format!("unknown function '{other}'")),
        };
        result.map_err(PluginError::new)
    }
}

fn handle_info(options: &BTreeMap<String, PluginValue>) -> Result<PluginValue, String> {
    util::reject_unknown_options(options, &[])?;
    Ok(PluginValue::dict(vec![
        ("plugin", PluginValue::Text("hay-optim".into())),
        ("namespace", PluginValue::Text("optim".into())),
        (
            "version",
            PluginValue::Text(env!("CARGO_PKG_VERSION").into()),
        ),
        (
            "description",
            PluginValue::Text(
                "Operations research: LP/MILP, QP/SOCP, networks, assignment, matching, packing, routing, scheduling, TOPSIS and CVaR"
                    .into(),
            ),
        ),
        ("pure_rust", PluginValue::Bool(true)),
        (
            "backends",
            PluginValue::string_array(vec![
                "microlp".into(),
                "clarabel".into(),
                "petgraph".into(),
                "hungarian".into(),
                "builtin-matching".into(),
                "builtin-tsp".into(),
                "builtin-bin-packing".into(),
                "builtin-cutting-stock".into(),
                "builtin-cpm".into(),
                "builtin-flow-shop".into(),
                "builtin-job-shop".into(),
                "builtin-vrp".into(),
                "builtin-topsis".into(),
                "builtin-rcpsp".into(),
            ]),
        ),
        (
            "functions",
            PluginValue::string_array(vec![
                "info".into(),
                "lp".into(),
                "milp".into(),
                "qp".into(),
                "iis".into(),
                "transport".into(),
                "min_cost_flow".into(),
                "knapsack".into(),
                "bin_packing".into(),
                "cutting_stock".into(),
                "assignment".into(),
                "matching".into(),
                "max_flow".into(),
                "min_cut".into(),
                "shortest_path".into(),
                "tsp".into(),
                "cpm".into(),
                "flow_shop".into(),
                "job_shop".into(),
                "vrp".into(),
                "topsis".into(),
                "cvar".into(),
                "socp".into(),
                "rcpsp".into(),
                "cutting_stock".into(),
            ]),
        ),
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn info_reports_pure_rust_backends() {
        let mut plugin = OptimPlugin::new();
        let info = plugin.call("info", &[]).expect("info should succeed");
        let dict = info.as_dict().expect("info is a dict");
        assert_eq!(dict["namespace"].as_str(), Some("optim"));
        assert!(matches!(dict["pure_rust"], PluginValue::Bool(true)));
    }
}
