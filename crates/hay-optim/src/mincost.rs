//! Minimum-cost flow on a directed network with node balances and capacities.
//!
//! The network problem is solved as a sparse linear program by `microlp`
//! (pure Rust). With finite capacities the LP is bounded and integral
//! capacities/balances give an integral optimal flow.

use crate::lp::run_microlp;
use crate::util::{
    arg, numeric_column, option_string, reject_unknown_options, require_finite, result_pairs,
    string_column, ResultFields,
};
use arrow::array::{ArrayRef, Float64Array, StringArray};
use hay_plugin_api::{PluginTable, PluginValue};
use microlp::{ComparisonOp, LinearExpr, OptimizationDirection, Problem};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

fn flows_table(
    froms: &[String],
    tos: &[String],
    capacities: &[f64],
    costs: &[f64],
    flows: &[f64],
) -> Result<PluginTable, String> {
    let columns: Vec<(String, ArrayRef)> = vec![
        (
            "from".into(),
            Arc::new(StringArray::from(froms.to_vec())) as ArrayRef,
        ),
        (
            "to".into(),
            Arc::new(StringArray::from(tos.to_vec())) as ArrayRef,
        ),
        (
            "capacity".into(),
            Arc::new(Float64Array::from(capacities.to_vec())) as ArrayRef,
        ),
        (
            "cost".into(),
            Arc::new(Float64Array::from(costs.to_vec())) as ArrayRef,
        ),
        (
            "flow".into(),
            Arc::new(Float64Array::from(flows.to_vec())) as ArrayRef,
        ),
    ];
    PluginTable::try_new(columns).map_err(|error| format!("min_cost_flow: {error}"))
}

#[allow(clippy::too_many_arguments)]
fn empty_outcome_dict(
    status: &str,
    termination: &str,
    message: Option<&str>,
    froms: &[String],
    tos: &[String],
    capacities: &[f64],
    costs: &[f64],
    node_names: &[String],
) -> Result<PluginValue, String> {
    let zero_flows = vec![0.0; froms.len()];
    let table = flows_table(froms, tos, capacities, costs, &zero_flows)?;
    let fields = ResultFields {
        status: status.to_string(),
        termination: termination.to_string(),
        has_solution: false,
        objective: None,
        x: Vec::new(),
        duals: Vec::new(),
        reduced_costs: Vec::new(),
        slacks: Vec::new(),
        names: None,
        n_vars: froms.len(),
        n_constraints: node_names.len(),
        iterations: 0,
        nodes: 0,
        gap: None,
        backend: "microlp",
    };
    let mut out = result_pairs(&fields);
    out.push(("flows", PluginValue::Table(table)));
    out.push(("node_names", PluginValue::string_array(node_names.to_vec())));
    out.push(("n_nodes", PluginValue::Int(node_names.len() as i64)));
    out.push(("n_edges", PluginValue::Int(froms.len() as i64)));
    if let Some(message) = message {
        out.push(("message", PluginValue::Text(message.to_string())));
    }
    Ok(PluginValue::dict(out))
}

pub(crate) fn handle_min_cost_flow(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(
        options,
        &[
            "from",
            "to",
            "capacity",
            "cost",
            "node",
            "balance",
            "time_limit",
            "mip_gap",
            "node_limit",
            "presolve",
            "int_tol",
            "feasibility_tol",
            "prune_epsilon",
        ],
    )?;
    let edges = arg(args, 0, "edges")?.as_table().ok_or_else(|| {
        "min_cost_flow: first argument must be an edge DataFrame/table".to_string()
    })?;
    let balances = arg(args, 1, "balances")?.as_table().ok_or_else(|| {
        "min_cost_flow: second argument must be a balances DataFrame/table".to_string()
    })?;
    let from_col = option_string(options, "from")?.unwrap_or_else(|| "from".into());
    let to_col = option_string(options, "to")?.unwrap_or_else(|| "to".into());
    let capacity_col = option_string(options, "capacity")?.unwrap_or_else(|| "capacity".into());
    let cost_col = option_string(options, "cost")?.unwrap_or_else(|| "cost".into());
    let node_col = option_string(options, "node")?.unwrap_or_else(|| "node".into());
    let balance_col = option_string(options, "balance")?.unwrap_or_else(|| "balance".into());

    let froms = string_column(edges, &from_col)?;
    let tos = string_column(edges, &to_col)?;
    let capacities = numeric_column(edges, &capacity_col)?;
    let costs = numeric_column(edges, &cost_col)?;
    if froms.len() != tos.len() || froms.len() != capacities.len() || froms.len() != costs.len() {
        return Err("min_cost_flow: edge columns must have equal length".into());
    }
    require_finite(&costs, "cost")?;
    if let Some((index, value)) = capacities
        .iter()
        .enumerate()
        .find(|(_, value)| !value.is_finite() || **value < 0.0)
    {
        return Err(format!(
            "min_cost_flow: capacity in row {} must be finite and non-negative, got {value}",
            index + 1
        ));
    }
    let balance_nodes = string_column(balances, &node_col)?;
    let balances_values = numeric_column(balances, &balance_col)?;
    require_finite(&balances_values, "balance")?;
    let mut node_balance: BTreeMap<String, f64> = BTreeMap::new();
    for (index, (node, balance)) in balance_nodes.iter().zip(balances_values.iter()).enumerate() {
        if node.trim().is_empty() {
            return Err(format!(
                "min_cost_flow: node in balance row {} is empty",
                index + 1
            ));
        }
        if node_balance.insert(node.clone(), *balance).is_some() {
            return Err(format!(
                "min_cost_flow: duplicate node '{node}' in balances"
            ));
        }
    }

    let mut all_nodes: BTreeSet<String> = BTreeSet::new();
    for name in &froms {
        all_nodes.insert(name.clone());
    }
    for name in &tos {
        all_nodes.insert(name.clone());
    }
    for name in node_balance.keys() {
        all_nodes.insert(name.clone());
    }
    let node_names: Vec<String> = all_nodes.iter().cloned().collect();
    let total_balance: f64 = node_balance.values().sum();
    let scale = node_balance
        .values()
        .map(|value| value.abs())
        .fold(1.0f64, f64::max);
    if total_balance.abs() > 1e-7 * scale {
        return empty_outcome_dict(
            "infeasible",
            "unbalanced",
            Some("sum of node balances must be zero"),
            &froms,
            &tos,
            &capacities,
            &costs,
            &node_names,
        );
    }

    if froms.is_empty() {
        let any_nonzero = node_balance.values().any(|balance| balance.abs() > 1e-9);
        return if any_nonzero {
            empty_outcome_dict(
                "infeasible",
                "infeasible",
                Some("network has no edges but non-zero balances"),
                &froms,
                &tos,
                &capacities,
                &costs,
                &node_names,
            )
        } else {
            let table = flows_table(&froms, &tos, &capacities, &costs, &[])?;
            let fields = ResultFields {
                status: "optimal".into(),
                termination: "proven_optimal".into(),
                has_solution: true,
                objective: Some(0.0),
                x: Vec::new(),
                duals: Vec::new(),
                reduced_costs: Vec::new(),
                slacks: Vec::new(),
                names: None,
                n_vars: 0,
                n_constraints: node_names.len(),
                iterations: 0,
                nodes: 0,
                gap: Some(0.0),
                backend: "microlp",
            };
            let mut out = result_pairs(&fields);
            out.push(("flows", PluginValue::Table(table)));
            out.push(("node_names", PluginValue::string_array(node_names)));
            out.push(("n_nodes", PluginValue::Int(all_nodes.len() as i64)));
            out.push(("n_edges", PluginValue::Int(0)));
            Ok(PluginValue::dict(out))
        };
    }

    let mut problem = Problem::new(OptimizationDirection::Minimize);
    let mut vars = Vec::with_capacity(froms.len());
    for index in 0..froms.len() {
        vars.push(problem.add_var(costs[index], (0.0, capacities[index])));
    }
    for node in &node_names {
        let mut expr = LinearExpr::empty();
        for edge_index in 0..froms.len() {
            if froms[edge_index] == tos[edge_index] {
                continue;
            }
            if froms[edge_index] == *node {
                expr.add(vars[edge_index], 1.0);
            } else if tos[edge_index] == *node {
                expr.add(vars[edge_index], -1.0);
            }
        }
        let balance = node_balance.get(node).copied().unwrap_or(0.0);
        problem.add_constraint(expr, ComparisonOp::Eq, balance);
    }

    let outcome = run_microlp("min_cost_flow", &problem, options, froms.len(), false)?;
    let mut flows = vec![0.0; froms.len()];
    if outcome.has_solution {
        for (index, value) in outcome.x.iter().enumerate() {
            flows[index] = if value.abs() < 1e-10 { 0.0 } else { *value };
        }
    }
    let table = flows_table(&froms, &tos, &capacities, &costs, &flows)?;
    let fields = ResultFields {
        status: outcome.status,
        termination: outcome.termination,
        has_solution: outcome.has_solution,
        objective: outcome.objective,
        x: outcome.x,
        duals: outcome.duals,
        reduced_costs: outcome.reduced_costs,
        slacks: Vec::new(),
        names: None,
        n_vars: froms.len(),
        n_constraints: node_names.len(),
        iterations: outcome.iterations,
        nodes: outcome.nodes,
        gap: outcome.gap,
        backend: "microlp",
    };
    let mut out = result_pairs(&fields);
    out.push(("flows", PluginValue::Table(table)));
    out.push(("node_names", PluginValue::string_array(node_names)));
    out.push(("n_nodes", PluginValue::Int(all_nodes.len() as i64)));
    out.push(("n_edges", PluginValue::Int(froms.len() as i64)));
    Ok(PluginValue::dict(out))
}
