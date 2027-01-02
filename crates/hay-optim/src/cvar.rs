//! Minimum-CVaR portfolio optimisation via the Rockafellar-Uryasev LP.

use crate::lp::run_microlp;
use crate::util::{
    arg, numeric_matrix, option_names, reject_unknown_options, require_finite,
    require_finite_matrix, result_pairs, ResultFields,
};
use hay_plugin_api::PluginValue;
use microlp::{ComparisonOp, LinearExpr, OptimizationDirection, Problem};
use std::collections::BTreeMap;

pub(crate) fn handle_cvar(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(
        options,
        &[
            "alpha",
            "target_return",
            "names",
            "time_limit",
            "mip_gap",
            "node_limit",
            "presolve",
            "int_tol",
            "feasibility_tol",
            "prune_epsilon",
        ],
    )?;
    let returns = numeric_matrix(arg(args, 0, "returns")?, "returns")?;
    if returns.is_empty() || returns[0].is_empty() {
        return Err("cvar: returns matrix cannot be empty".into());
    }
    let scenarios = returns.len();
    let assets = returns[0].len();
    for (row_index, row) in returns.iter().enumerate() {
        if row.len() != assets {
            return Err(format!(
                "cvar: scenario {row_index} has {} assets, expected {assets}",
                row.len()
            ));
        }
    }
    require_finite_matrix(&returns, "returns")?;
    let alpha = match options.get("alpha") {
        None | Some(PluginValue::Nil) => 0.95,
        Some(value) => value
            .as_f64()
            .ok_or_else(|| "cvar: alpha must be numeric".to_string())?,
    };
    if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
        return Err("cvar: alpha must be in (0, 1)".into());
    }
    let target_return = match options.get("target_return") {
        None | Some(PluginValue::Nil) => None,
        Some(value) => {
            let target = value
                .as_f64()
                .ok_or_else(|| "cvar: target_return must be numeric".to_string())?;
            if !target.is_finite() {
                return Err("cvar: target_return must be finite".into());
            }
            Some(target)
        }
    };
    let names = option_names(options, "names", assets, "names")?;
    let mean_returns: Vec<f64> = (0..assets)
        .map(|asset| returns.iter().map(|row| row[asset]).sum::<f64>() / scenarios as f64)
        .collect();
    require_finite(&mean_returns, "mean returns")?;

    let n_vars = assets + 1 + scenarios;
    let tail_weight = 1.0 / ((1.0 - alpha) * scenarios as f64);
    let mut problem = Problem::new(OptimizationDirection::Minimize);
    let mut weights = Vec::with_capacity(assets);
    for _ in 0..assets {
        weights.push(problem.add_var(0.0, (0.0, f64::INFINITY)));
    }
    let t_var = problem.add_var(1.0, (f64::NEG_INFINITY, f64::INFINITY));
    let mut excess = Vec::with_capacity(scenarios);
    for _ in 0..scenarios {
        excess.push(problem.add_var(tail_weight, (0.0, f64::INFINITY)));
    }
    let mut budget = LinearExpr::empty();
    for &weight in &weights {
        budget.add(weight, 1.0);
    }
    problem.add_constraint(budget, ComparisonOp::Eq, 1.0);
    for (scenario_index, row) in returns.iter().enumerate() {
        let mut expr = LinearExpr::empty();
        for (asset, &weight) in weights.iter().enumerate() {
            if row[asset] != 0.0 {
                expr.add(weight, -row[asset]);
            }
        }
        expr.add(t_var, -1.0);
        expr.add(excess[scenario_index], -1.0);
        problem.add_constraint(expr, ComparisonOp::Le, 0.0);
    }
    if let Some(target) = target_return {
        let mut expr = LinearExpr::empty();
        for (asset, &weight) in weights.iter().enumerate() {
            if mean_returns[asset] != 0.0 {
                expr.add(weight, -mean_returns[asset]);
            }
        }
        problem.add_constraint(expr, ComparisonOp::Le, -target);
    }

    let outcome = run_microlp("cvar", &problem, options, n_vars, false)?;
    let (portfolio_weights, value_at_risk, expected_return) = if outcome.has_solution {
        let weights: Vec<f64> = outcome.x[..assets]
            .iter()
            .map(|&value| if value.abs() < 1e-10 { 0.0 } else { value })
            .collect();
        let var = outcome.x[assets];
        let expected: f64 = weights
            .iter()
            .zip(&mean_returns)
            .map(|(weight, mean)| weight * mean)
            .sum();
        (weights, Some(var), Some(expected))
    } else {
        (Vec::new(), None, None)
    };
    let fields = ResultFields {
        status: outcome.status,
        termination: outcome.termination,
        has_solution: outcome.has_solution,
        objective: outcome.objective,
        x: outcome.x,
        duals: outcome.duals,
        reduced_costs: outcome.reduced_costs,
        slacks: Vec::new(),
        names: names.clone(),
        n_vars,
        n_constraints: 1 + scenarios + usize::from(target_return.is_some()),
        iterations: outcome.iterations,
        nodes: outcome.nodes,
        gap: outcome.gap,
        backend: "microlp",
    };
    let mut out = result_pairs(&fields);
    out.push(("cvar", {
        match fields.objective {
            Some(value) => PluginValue::Float(value),
            None => PluginValue::Nil,
        }
    }));
    out.push(("var", {
        value_at_risk
            .map(PluginValue::Float)
            .unwrap_or(PluginValue::Nil)
    }));
    out.push(("weights", PluginValue::float_array(portfolio_weights)));
    out.push((
        "expected_return",
        expected_return
            .map(PluginValue::Float)
            .unwrap_or(PluginValue::Nil),
    ));
    out.push(("alpha", PluginValue::Float(alpha)));
    out.push(("n_scenarios", PluginValue::Int(scenarios as i64)));
    out.push(("n_assets", PluginValue::Int(assets as i64)));
    Ok(PluginValue::dict(out))
}
