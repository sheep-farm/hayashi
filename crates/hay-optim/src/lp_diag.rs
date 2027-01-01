//! Linear-infeasibility diagnostics: irreducible infeasible subset (IIS) of
//! constraints via a deletion filter.

use crate::util::{
    arg, numeric_matrix, numeric_vec, parse_bounds, parse_ops, parse_solve_options,
    reject_unknown_options, require_finite, require_finite_matrix, ConstraintOp,
};
use hay_plugin_api::PluginValue;
use microlp::{
    ComparisonOp, Error as MicroError, LinearExpr, OptimizationDirection, Problem, SolveOutcome,
};
use std::collections::BTreeMap;

fn is_subset_feasible(
    a: &[Vec<f64>],
    b: &[f64],
    subset: &[usize],
    ops: &[ConstraintOp],
    lb: &[f64],
    ub: &[f64],
    options: &BTreeMap<String, PluginValue>,
) -> Result<bool, String> {
    let n = lb.len();
    if subset.is_empty() {
        return Ok((0..n).all(|index| lb[index] <= ub[index]));
    }
    let mut problem = Problem::new(OptimizationDirection::Minimize);
    let mut vars = Vec::with_capacity(n);
    for index in 0..n {
        vars.push(problem.add_var(0.0, (lb[index], ub[index])));
    }
    for &row_index in subset {
        let mut expr = LinearExpr::empty();
        for (var_index, coefficient) in a[row_index].iter().enumerate() {
            if *coefficient != 0.0 {
                expr.add(vars[var_index], *coefficient);
            }
        }
        let op = match ops[row_index] {
            ConstraintOp::Le => ComparisonOp::Le,
            ConstraintOp::Ge => ComparisonOp::Ge,
            ConstraintOp::Eq => ComparisonOp::Eq,
        };
        problem.add_constraint(expr, op, b[row_index]);
    }
    let solve_options = parse_solve_options(options)?;
    match problem.solve_with(solve_options) {
        Ok(SolveOutcome::Solution(_)) => Ok(true),
        Ok(SolveOutcome::Interrupted(_)) => {
            Err("iis: solver was interrupted before deciding feasibility".into())
        }
        Err(MicroError::Infeasible) | Err(MicroError::Unbounded) => Ok(false),
        Err(MicroError::InvalidOptions(message)) | Err(MicroError::InvalidOperation(message)) => {
            Err(format!("iis: {message}"))
        }
        Err(MicroError::InternalError(message)) => Err(format!("iis: solver failed: {message}")),
        Err(other) => Err(format!("iis: solver failed: {other}")),
    }
}

pub(crate) fn handle_iis(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(
        options,
        &[
            "ops",
            "lb",
            "ub",
            "time_limit",
            "mip_gap",
            "node_limit",
            "presolve",
            "int_tol",
            "feasibility_tol",
            "prune_epsilon",
        ],
    )?;
    let a = numeric_matrix(arg(args, 0, "A")?, "A")?;
    let b = numeric_vec(arg(args, 1, "b")?, "b")?;
    require_finite(&b, "b")?;
    require_finite_matrix(&a, "A")?;
    let m = a.len();
    if b.len() != m {
        return Err(format!(
            "iis: b has {} entries, expected {m} constraints",
            b.len()
        ));
    }
    let Some(first_row) = a.first() else {
        return Err("iis: constraint matrix A cannot be empty".into());
    };
    let n = first_row.len();
    if n == 0 {
        return Err("iis: constraint matrix must have at least one variable".into());
    }
    for (row_index, row) in a.iter().enumerate() {
        if row.len() != n {
            return Err(format!(
                "iis: constraint row {row_index} has {} coefficients, expected {n}",
                row.len()
            ));
        }
    }
    let ops = parse_ops(options, m)?;
    let (lb, ub) = parse_bounds(options, n)?;

    let all: Vec<usize> = (0..m).collect();
    let feasible = is_subset_feasible(&a, &b, &all, &ops, &lb, &ub, options)?;
    if feasible {
        return Ok(PluginValue::dict(vec![
            ("status", PluginValue::Text("feasible".into())),
            ("infeasible", PluginValue::Bool(false)),
            ("irreducible", PluginValue::Bool(false)),
            ("constraints", PluginValue::int_array(Vec::new())),
            ("removed", PluginValue::int_array(Vec::new())),
            ("n_constraints", PluginValue::Int(m as i64)),
            ("n_kept", PluginValue::Int(0)),
            ("backend", PluginValue::Text("microlp".into())),
        ]));
    }

    let mut kept: Vec<usize> = all;
    let mut removed: Vec<usize> = Vec::new();
    let mut index = 0usize;
    while index < kept.len() {
        let mut candidate = kept.clone();
        let removed_index = candidate.remove(index);
        if !is_subset_feasible(&a, &b, &candidate, &ops, &lb, &ub, options)? {
            kept = candidate;
            removed.push(removed_index);
        } else {
            index += 1;
        }
    }
    removed.sort_unstable();
    let kept_i64: Vec<i64> = kept.iter().map(|&value| value as i64).collect();
    let removed_i64: Vec<i64> = removed.iter().map(|&value| value as i64).collect();
    let kept_len = kept_i64.len();
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("infeasible".into())),
        ("infeasible", PluginValue::Bool(true)),
        ("irreducible", PluginValue::Bool(true)),
        ("constraints", PluginValue::int_array(kept_i64)),
        ("removed", PluginValue::int_array(removed_i64)),
        ("n_constraints", PluginValue::Int(m as i64)),
        ("n_kept", PluginValue::Int(kept_len as i64)),
        ("backend", PluginValue::Text("microlp".into())),
    ]))
}
