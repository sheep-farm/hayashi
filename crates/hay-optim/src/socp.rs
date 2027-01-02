//! Second-order cone programs through Clarabel: minimize 1/2 x'Px + q'x
//! subject to A x + s = b with s in a composition of zero, nonnegative and
//! second-order cones.

use crate::util::{
    arg, numeric_matrix, numeric_vec, option_names, option_usize, reject_unknown_options,
    require_finite, require_finite_matrix, result_pairs, string_vec, ResultFields,
};
use clarabel::algebra::CscMatrix;
use clarabel::solver::{DefaultSettings, DefaultSolver, IPSolver, SolverStatus, SupportedConeT};
use hay_plugin_api::PluginValue;
use std::collections::BTreeMap;

fn parse_cone(token: &str) -> Result<(SupportedConeT<f64>, usize), String> {
    let (kind, dimension) = token
        .split_once(':')
        .or_else(|| token.split_once('='))
        .ok_or_else(|| {
            format!("socp: cone '{token}' must have the form type:dimension (e.g. soc:3)")
        })?;
    let dimension: usize = dimension
        .trim()
        .parse()
        .map_err(|_| format!("socp: invalid cone dimension in '{token}'"))?;
    if dimension == 0 {
        return Err(format!(
            "socp: cone dimension must be positive in '{token}'"
        ));
    }
    let cone = match kind.trim().to_ascii_lowercase().as_str() {
        "zero" | "eq" | "equality" => SupportedConeT::ZeroConeT(dimension),
        "nonneg" | "nonnegative" | "non-negative" | "pos" | "positive" => {
            SupportedConeT::NonnegativeConeT(dimension)
        }
        "soc" | "second_order" | "second-order" | "secondorder" => {
            SupportedConeT::SecondOrderConeT(dimension)
        }
        other => {
            return Err(format!(
                "socp: unsupported cone type '{other}' (use zero, nonnegative or soc)"
            ))
        }
    };
    Ok((cone, dimension))
}

pub(crate) fn handle_socp(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["cones", "time_limit", "max_iter", "names"])?;
    let p = numeric_matrix(arg(args, 0, "P")?, "P")?;
    let q = numeric_vec(arg(args, 1, "q")?, "q")?;
    if q.is_empty() {
        return Err("socp: vector q cannot be empty".into());
    }
    require_finite(&q, "q")?;
    let n = q.len();
    if p.len() != n {
        return Err(format!(
            "socp: P has {} rows, expected {n} variables",
            p.len()
        ));
    }
    for (row_index, row) in p.iter().enumerate() {
        if row.len() != n {
            return Err(format!(
                "socp: P row {row_index} has {} columns, expected {n}",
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
                    "socp: P must be symmetric (P[{i},{j}]={} != P[{j},{i}]={})",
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
                "socp: constraint row {row_index} has {} coefficients, expected {n}",
                row.len()
            ));
        }
    }
    require_finite_matrix(&a, "A")?;
    let b = numeric_vec(arg(args, 3, "b")?, "b")?;
    if b.len() != m {
        return Err(format!(
            "socp: b has {} entries, expected {m} constraints",
            b.len()
        ));
    }
    require_finite(&b, "b")?;
    let cone_value = match args.get(4) {
        Some(value) if !matches!(value, PluginValue::Nil) => value,
        _ => options
            .get("cones")
            .ok_or_else(|| "socp: missing cones argument".to_string())?,
    };
    let cone_tokens = string_vec(cone_value, "cones")?;
    if cone_tokens.is_empty() {
        return Err("socp: at least one cone is required".into());
    }
    let mut cones = Vec::with_capacity(cone_tokens.len());
    let mut total_rows = 0usize;
    for token in &cone_tokens {
        let (cone, dimension) = parse_cone(token)?;
        total_rows += dimension;
        cones.push(cone);
    }
    if total_rows != m {
        return Err(format!(
            "socp: cones cover {total_rows} rows, but A/b have {m} rows"
        ));
    }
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
    let p_matrix = CscMatrix::from(&p);
    let a_matrix = if a.is_empty() {
        CscMatrix::<f64>::zeros((0, n))
    } else {
        CscMatrix::from(&a)
    };
    let settings = DefaultSettings::<f64> {
        verbose: false,
        max_iter: max_iter as u32,
        time_limit: time_limit.unwrap_or(f64::INFINITY),
        ..Default::default()
    };
    let mut solver = DefaultSolver::new(&p_matrix, &q, &a_matrix, &b, &cones, settings)
        .map_err(|error| format!("socp: clarabel could not set up the problem: {error}"))?;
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
        SolverStatus::NumericalError => return Err("socp: clarabel numerical error".into()),
        SolverStatus::InsufficientProgress => {
            return Err("socp: clarabel terminated due to insufficient progress".into())
        }
        SolverStatus::Unsolved => return Err("socp: clarabel did not solve the problem".into()),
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
        n_constraints: m,
        iterations: solution.iterations as u64,
        nodes: 0,
        gap: if status == "optimal" { Some(0.0) } else { None },
        backend: "clarabel",
    };
    let mut out = result_pairs(&fields);
    out.push(("cones", PluginValue::string_array(cone_tokens)));
    Ok(PluginValue::dict(out))
}
