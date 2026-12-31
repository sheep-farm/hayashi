use crate::util::{
    arg, numeric_matrix, numeric_vec, option_names, option_usize, parse_bounds, parse_maximize,
    parse_ops, reject_unknown_options, require_finite, require_finite_matrix, result_pairs,
    ConstraintOp, ResultFields,
};
use clarabel::algebra::CscMatrix;
use clarabel::solver::{DefaultSettings, DefaultSolver, IPSolver, SolverStatus, SupportedConeT};
use hay_plugin_api::PluginValue;
use std::collections::BTreeMap;

pub(crate) fn handle_qp(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(
        options,
        &[
            "maximize",
            "sense",
            "ops",
            "lb",
            "ub",
            "time_limit",
            "max_iter",
            "names",
        ],
    )?;
    if parse_maximize(options, false)? {
        return Err(
            "qp: only convex minimization is supported; negate the objective for a concave maximization"
                .into(),
        );
    }

    let p = numeric_matrix(arg(args, 0, "P")?, "P")?;
    let q = numeric_vec(arg(args, 1, "q")?, "q")?;
    if q.is_empty() {
        return Err("qp: vector q cannot be empty".into());
    }
    require_finite(&q, "q")?;
    let n = q.len();
    if p.len() != n {
        return Err(format!(
            "qp: P has {} rows, expected {n} variables",
            p.len()
        ));
    }
    for (row_index, row) in p.iter().enumerate() {
        if row.len() != n {
            return Err(format!(
                "qp: P row {row_index} has {} columns, expected {n}",
                row.len()
            ));
        }
    }
    require_finite_matrix(&p, "P")?;
    for i in 0..n {
        for j in (i + 1)..n {
            let tolerance = 1e-9 * p[i][j].abs().max(p[j][i].abs()).max(1.0);
            if (p[i][j] - p[j][i]).abs() > tolerance {
                return Err(format!(
                    "qp: P must be symmetric (P[{i},{j}]={} != P[{j},{i}]={})",
                    p[i][j], p[j][i]
                ));
            }
        }
    }

    let a = numeric_matrix(arg(args, 2, "A")?, "A")?;
    let m = a.len();
    for (row_index, row) in a.iter().enumerate() {
        if row.len() != n {
            return Err(format!(
                "qp: constraint row {row_index} has {} coefficients, expected {n}",
                row.len()
            ));
        }
    }
    require_finite_matrix(&a, "A")?;
    let b = numeric_vec(arg(args, 3, "b")?, "b")?;
    if b.len() != m {
        return Err(format!(
            "qp: b has {} entries, expected {m} constraints",
            b.len()
        ));
    }
    require_finite(&b, "b")?;

    let ops = parse_ops(options, m)?;
    let (lb, ub) = parse_bounds(options, n)?;
    let names = option_names(options, "names", n, "names")?;

    let time_limit = match options.get("time_limit") {
        None | Some(PluginValue::Nil) => None,
        Some(value) => {
            let seconds = value
                .as_f64()
                .ok_or_else(|| "time_limit must be numeric".to_string())?;
            if !seconds.is_finite() || seconds <= 0.0 {
                return Err("time_limit must be a positive number of seconds".into());
            }
            Some(seconds)
        }
    };
    let max_iter = option_usize(options, "max_iter", 200)?;
    if max_iter == 0 || max_iter > u32::MAX as usize {
        return Err("max_iter must be between 1 and 4294967295".into());
    }

    let mut a_rows: Vec<Vec<f64>> = Vec::new();
    let mut b_values: Vec<f64> = Vec::new();
    let mut zero_cones: Vec<bool> = Vec::new();
    for row_index in 0..m {
        match ops[row_index] {
            ConstraintOp::Le => {
                a_rows.push(a[row_index].clone());
                b_values.push(b[row_index]);
                zero_cones.push(false);
            }
            ConstraintOp::Ge => {
                a_rows.push(a[row_index].iter().map(|value| -value).collect());
                b_values.push(-b[row_index]);
                zero_cones.push(false);
            }
            ConstraintOp::Eq => {
                a_rows.push(a[row_index].clone());
                b_values.push(b[row_index]);
                zero_cones.push(true);
            }
        }
    }
    for index in 0..n {
        if lb[index] > f64::NEG_INFINITY {
            let mut row = vec![0.0; n];
            row[index] = -1.0;
            a_rows.push(row);
            b_values.push(-lb[index]);
            zero_cones.push(false);
        }
        if ub[index] < f64::INFINITY {
            let mut row = vec![0.0; n];
            row[index] = 1.0;
            a_rows.push(row);
            b_values.push(ub[index]);
            zero_cones.push(false);
        }
    }

    let mut cones: Vec<SupportedConeT<f64>> = Vec::new();
    let mut position = 0usize;
    while position < zero_cones.len() {
        let is_zero = zero_cones[position];
        let mut count = 0usize;
        while position < zero_cones.len() && zero_cones[position] == is_zero {
            count += 1;
            position += 1;
        }
        cones.push(if is_zero {
            SupportedConeT::ZeroConeT(count)
        } else {
            SupportedConeT::NonnegativeConeT(count)
        });
    }

    let p_matrix = CscMatrix::from(&p);
    let a_matrix = if a_rows.is_empty() {
        CscMatrix::<f64>::zeros((0, n))
    } else {
        CscMatrix::from(&a_rows)
    };
    let settings = DefaultSettings::<f64> {
        verbose: false,
        max_iter: max_iter as u32,
        time_limit: time_limit.unwrap_or(f64::INFINITY),
        ..Default::default()
    };

    let mut solver = DefaultSolver::new(&p_matrix, &q, &a_matrix, &b_values, &cones, settings)
        .map_err(|error| format!("qp: clarabel could not set up the problem: {error}"))?;
    solver.solve();
    let solution = &solver.solution;

    let (status, termination, has_solution) = match solution.status {
        SolverStatus::Solved => ("optimal", "proven_optimal", true),
        SolverStatus::AlmostSolved => ("feasible", "almost_solved", true),
        SolverStatus::PrimalInfeasible => ("infeasible", "infeasible", false),
        SolverStatus::AlmostPrimalInfeasible => ("infeasible", "almost_infeasible", false),
        SolverStatus::DualInfeasible => ("unbounded", "unbounded", false),
        SolverStatus::AlmostDualInfeasible => ("unbounded", "almost_unbounded", false),
        SolverStatus::MaxIterations => ("interrupted", "max_iterations", false),
        SolverStatus::MaxTime => ("interrupted", "time_limit", false),
        SolverStatus::CallbackTerminated => ("interrupted", "callback", false),
        SolverStatus::NumericalError => return Err("qp: clarabel numerical error".into()),
        SolverStatus::InsufficientProgress => {
            return Err("qp: clarabel terminated due to insufficient progress".into())
        }
        SolverStatus::Unsolved => return Err("qp: clarabel did not solve the problem".into()),
    };

    let fields = ResultFields {
        status: status.into(),
        termination: termination.into(),
        has_solution,
        objective: if has_solution {
            Some(solution.obj_val)
        } else {
            None
        },
        x: if has_solution {
            solution.x.clone()
        } else {
            Vec::new()
        },
        duals: if has_solution {
            solution.z.clone()
        } else {
            Vec::new()
        },
        reduced_costs: Vec::new(),
        slacks: if has_solution {
            solution.s.clone()
        } else {
            Vec::new()
        },
        names,
        n_vars: n,
        n_constraints: a_rows.len(),
        iterations: solution.iterations as u64,
        nodes: 0,
        gap: if status == "optimal" { Some(0.0) } else { None },
        backend: "clarabel",
    };
    Ok(PluginValue::dict(result_pairs(&fields)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vec_val(values: &[f64]) -> PluginValue {
        PluginValue::float_array(values.to_vec())
    }

    fn mat_val(rows: &[&[f64]]) -> PluginValue {
        PluginValue::List(
            rows.iter()
                .map(|row| PluginValue::float_array(row.to_vec()))
                .collect(),
        )
    }

    #[test]
    fn qp_solves_convex_quadratic_minimization() {
        let result = handle_qp(
            &[
                mat_val(&[&[2.0, 0.0], &[0.0, 2.0]]),
                vec_val(&[-2.0, -4.0]),
                PluginValue::List(Vec::new()),
                PluginValue::List(Vec::new()),
            ],
            &BTreeMap::new(),
        )
        .expect("qp should solve");
        let dict = result.as_dict().unwrap();
        assert_eq!(dict["status"].as_str(), Some("optimal"));
        assert!((dict["objective"].as_f64().unwrap() + 5.0).abs() < 1e-6);
        let x = dict["x"].to_f64_vec().unwrap();
        assert!((x[0] - 1.0).abs() < 1e-5);
        assert!((x[1] - 2.0).abs() < 1e-5);
    }

    #[test]
    fn qp_handles_symmetric_off_diagonal_and_constraints() {
        let result = handle_qp(
            &[
                mat_val(&[&[2.0, 1.0], &[1.0, 2.0]]),
                vec_val(&[-3.0, -3.0]),
                PluginValue::List(Vec::new()),
                PluginValue::List(Vec::new()),
            ],
            &BTreeMap::new(),
        )
        .expect("qp should solve");
        let dict = result.as_dict().unwrap();
        assert_eq!(dict["status"].as_str(), Some("optimal"));
        assert!((dict["objective"].as_f64().unwrap() + 3.0).abs() < 1e-5);
        let x = dict["x"].to_f64_vec().unwrap();
        assert!((x[0] - 1.0).abs() < 1e-5 && (x[1] - 1.0).abs() < 1e-5);

        let constrained = handle_qp(
            &[
                mat_val(&[&[2.0, 0.0], &[0.0, 2.0]]),
                vec_val(&[-2.0, -4.0]),
                mat_val(&[&[1.0, 1.0]]),
                vec_val(&[2.0]),
            ],
            &BTreeMap::new(),
        )
        .expect("constrained qp should solve");
        let dict = constrained.as_dict().unwrap();
        assert_eq!(dict["status"].as_str(), Some("optimal"));
        assert!((dict["objective"].as_f64().unwrap() + 4.5).abs() < 1e-5);
        let x = dict["x"].to_f64_vec().unwrap();
        assert!((x[0] - 0.5).abs() < 1e-5 && (x[1] - 1.5).abs() < 1e-5);
    }
}
