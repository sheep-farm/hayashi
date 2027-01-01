use crate::util::{
    arg, numeric_matrix, numeric_vec, option_names, parse_bounds, parse_maximize, parse_ops,
    parse_solve_options, reject_unknown_options, require_finite, require_finite_matrix,
    result_pairs, string_vec, ResultFields,
};
use arrow::array::{ArrayRef, Float64Array, StringArray};
use hay_plugin_api::{PluginTable, PluginValue};
use microlp::{
    Error as MicroError, LinearExpr, OptimizationDirection, Problem, SolutionStatus, SolveOutcome,
    TerminationReason, VarDomain,
};
use std::collections::BTreeMap;
use std::sync::Arc;

pub(crate) struct MicrolpOutcome {
    pub(crate) status: String,
    pub(crate) termination: String,
    pub(crate) has_solution: bool,
    pub(crate) objective: Option<f64>,
    pub(crate) x: Vec<f64>,
    pub(crate) duals: Vec<f64>,
    pub(crate) reduced_costs: Vec<f64>,
    pub(crate) iterations: u64,
    pub(crate) nodes: u64,
    pub(crate) gap: Option<f64>,
}

fn termination_name(reason: TerminationReason) -> &'static str {
    match reason {
        TerminationReason::ProvenOptimal => "proven_optimal",
        TerminationReason::MipGap => "mip_gap",
        TerminationReason::TimeLimit => "time_limit",
        TerminationReason::NodeLimit => "node_limit",
        _ => "unknown",
    }
}

pub(crate) fn run_microlp(
    func: &str,
    problem: &Problem,
    options: &BTreeMap<String, PluginValue>,
    n_vars: usize,
    round_integers: bool,
) -> Result<MicrolpOutcome, String> {
    let solve_options = parse_solve_options(options)?;
    match problem.solve_with(solve_options) {
        Ok(SolveOutcome::Solution(solution)) => {
            let status = match solution.status() {
                SolutionStatus::Optimal => "optimal",
                SolutionStatus::Feasible => "feasible",
            };
            let termination = termination_name(solution.termination_reason());
            let objective = Some(solution.objective());
            let duals_available = solution.duals().is_some();
            let duals = solution
                .duals()
                .map(|values| values.to_vec())
                .unwrap_or_default();
            let mut x = Vec::with_capacity(n_vars);
            let mut reduced_costs = Vec::new();
            if duals_available {
                reduced_costs.reserve(n_vars);
            }
            for (var, raw_value) in &solution {
                let mut value = raw_value;
                if round_integers
                    && matches!(
                        solution.var_domain(var),
                        VarDomain::Integer | VarDomain::Boolean
                    )
                {
                    let rounded = value.round();
                    if (value - rounded).abs() <= 1e-6 {
                        value = rounded + 0.0;
                    }
                }
                if value == 0.0 {
                    value = 0.0;
                }
                x.push(value);
                if duals_available {
                    reduced_costs.push(solution.reduced_cost(var).unwrap_or(f64::NAN));
                }
            }
            let stats = solution.stats();
            Ok(MicrolpOutcome {
                status: status.into(),
                termination: termination.into(),
                has_solution: true,
                objective,
                x,
                duals,
                reduced_costs,
                iterations: stats.lp_iterations,
                nodes: stats.nodes_solved,
                gap: stats.gap,
            })
        }
        Ok(SolveOutcome::Interrupted(interrupted)) => {
            let stats = interrupted.stats();
            Ok(MicrolpOutcome {
                status: "interrupted".into(),
                termination: termination_name(interrupted.termination_reason()).into(),
                has_solution: false,
                objective: None,
                x: Vec::new(),
                duals: Vec::new(),
                reduced_costs: Vec::new(),
                iterations: stats.lp_iterations,
                nodes: stats.nodes_solved,
                gap: stats.gap,
            })
        }
        Err(MicroError::Infeasible) => Ok(MicrolpOutcome {
            status: "infeasible".into(),
            termination: "infeasible".into(),
            has_solution: false,
            objective: None,
            x: Vec::new(),
            duals: Vec::new(),
            reduced_costs: Vec::new(),
            iterations: 0,
            nodes: 0,
            gap: None,
        }),
        Err(MicroError::Unbounded) => Ok(MicrolpOutcome {
            status: "unbounded".into(),
            termination: "unbounded".into(),
            has_solution: false,
            objective: None,
            x: Vec::new(),
            duals: Vec::new(),
            reduced_costs: Vec::new(),
            iterations: 0,
            nodes: 0,
            gap: None,
        }),
        Err(MicroError::InvalidOptions(message)) | Err(MicroError::InvalidOperation(message)) => {
            Err(format!("{func}: {message}"))
        }
        Err(MicroError::InternalError(message)) => Err(format!("{func}: solver failed: {message}")),
        Err(other) => Err(format!("{func}: solver failed: {other}")),
    }
}

fn compute_slacks(a: &[Vec<f64>], b: &[f64], x: &[f64]) -> Vec<f64> {
    a.iter()
        .zip(b.iter())
        .map(|(row, rhs)| {
            let lhs: f64 = row
                .iter()
                .zip(x.iter())
                .map(|(coefficient, value)| coefficient * value)
                .sum();
            rhs - lhs
        })
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VarKind {
    Continuous,
    Integer,
    Binary,
}

fn parse_kinds(options: &BTreeMap<String, PluginValue>, n: usize) -> Result<Vec<VarKind>, String> {
    let Some(value) = options.get("kinds") else {
        return Ok(vec![VarKind::Continuous; n]);
    };
    if matches!(value, PluginValue::Nil) {
        return Ok(vec![VarKind::Continuous; n]);
    }
    let items = string_vec(value, "kinds")?;
    let kinds = items
        .iter()
        .map(|item| match item.trim().to_ascii_lowercase().as_str() {
            "continuous" | "cont" | "real" | "float" | "c" => Ok(VarKind::Continuous),
            "integer" | "int" | "i" => Ok(VarKind::Integer),
            "binary" | "bool" | "boolean" | "b" => Ok(VarKind::Binary),
            other => Err(format!(
                "kinds: unknown variable kind '{other}' (use continuous, integer or binary)"
            )),
        })
        .collect::<Result<Vec<_>, _>>()?;
    if kinds.len() == n {
        Ok(kinds)
    } else if kinds.len() == 1 && n > 1 {
        Ok(vec![kinds[0]; n])
    } else {
        Err(format!("kinds: expected {n} kinds, got {}", kinds.len()))
    }
}

fn parse_index_sets(
    options: &BTreeMap<String, PluginValue>,
    key: &str,
    n: usize,
) -> Result<Vec<Vec<usize>>, String> {
    let Some(value) = options.get(key) else {
        return Ok(Vec::new());
    };
    if matches!(value, PluginValue::Nil) {
        return Ok(Vec::new());
    }
    let items = value
        .as_list()
        .ok_or_else(|| format!("{key}: expected a list of variable-index sets"))?;
    let mut sets = Vec::with_capacity(items.len());
    for (set_index, item) in items.iter().enumerate() {
        let raw = numeric_vec(item, &format!("{key}[{set_index}]"))?;
        if raw.len() < 2 {
            return Err(format!(
                "{key}: set {set_index} must contain at least two variables"
            ));
        }
        let mut indices = Vec::with_capacity(raw.len());
        for value in &raw {
            if !value.is_finite() || (value - value.round()).abs() > 1e-12 {
                return Err(format!(
                    "{key}: variable index in set {set_index} must be an integer"
                ));
            }
            let rounded = value.round();
            if rounded < 0.0 || rounded >= n as f64 {
                return Err(format!(
                    "{key}: variable index {rounded} out of range 0..{}",
                    n.saturating_sub(1)
                ));
            }
            let index = rounded as usize;
            if indices.contains(&index) {
                return Err(format!(
                    "{key}: duplicate variable index {index} in set {set_index}"
                ));
            }
            indices.push(index);
        }
        sets.push(indices);
    }
    Ok(sets)
}

fn handle_linear(
    func: &str,
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
    is_milp: bool,
) -> Result<PluginValue, String> {
    let c = numeric_vec(arg(args, 0, "c")?, "c")?;
    if c.is_empty() {
        return Err(format!("{func}: objective vector c cannot be empty"));
    }
    require_finite(&c, "c")?;
    let n = c.len();

    let a = numeric_matrix(arg(args, 1, "A")?, "A")?;
    let m = a.len();
    for (row_index, row) in a.iter().enumerate() {
        if row.len() != n {
            return Err(format!(
                "{func}: constraint row {row_index} has {} coefficients, expected {n}",
                row.len()
            ));
        }
    }
    require_finite_matrix(&a, "A")?;

    let b = numeric_vec(arg(args, 2, "b")?, "b")?;
    if b.len() != m {
        return Err(format!(
            "{func}: b has {} entries, expected {m} constraints",
            b.len()
        ));
    }
    require_finite(&b, "b")?;

    let maximize = parse_maximize(options, false)?;
    let direction = if maximize {
        OptimizationDirection::Maximize
    } else {
        OptimizationDirection::Minimize
    };
    let (lb, ub) = parse_bounds(options, n)?;
    let ops = parse_ops(options, m)?;
    let names = option_names(options, "names", n, "names")?;
    let kinds = if is_milp {
        parse_kinds(options, n)?
    } else {
        vec![VarKind::Continuous; n]
    };
    let sos1 = if is_milp {
        parse_index_sets(options, "sos1", n)?
    } else {
        Vec::new()
    };
    let sos2 = if is_milp {
        parse_index_sets(options, "sos2", n)?
    } else {
        Vec::new()
    };

    let mut problem = Problem::new(direction);
    let mut vars = Vec::with_capacity(n);
    for index in 0..n {
        let var = match kinds[index] {
            VarKind::Continuous => problem.add_var(c[index], (lb[index], ub[index])),
            VarKind::Integer => problem.add_integer_var(c[index], (lb[index], ub[index])),
            VarKind::Binary => problem.add_binary_var(c[index]),
        };
        vars.push(var);
    }
    for row_index in 0..m {
        let mut expr = LinearExpr::empty();
        for (var_index, coefficient) in a[row_index].iter().enumerate() {
            if *coefficient != 0.0 {
                expr.add(vars[var_index], *coefficient);
            }
        }
        problem.add_constraint(expr, ops[row_index].to_microlp(), b[row_index]);
    }
    for (kind, sets) in [("sos1", &sos1), ("sos2", &sos2)] {
        for (set_index, set) in sets.iter().enumerate() {
            let mut expr = LinearExpr::empty();
            for (position, &variable_index) in set.iter().enumerate() {
                if !lb[variable_index].is_finite() || !ub[variable_index].is_finite() {
                    return Err(format!(
                        "{func}: {kind} set {set_index} requires finite lb and ub on variable {variable_index}"
                    ));
                }
                expr.add(vars[variable_index], (position + 1) as f64);
            }
            if kind == "sos1" {
                problem.add_sos1_constraint(expr);
            } else {
                problem.add_sos2_constraint(expr);
            }
        }
    }

    let has_integer = kinds.iter().any(|kind| *kind != VarKind::Continuous)
        || !sos1.is_empty()
        || !sos2.is_empty();
    let outcome = run_microlp(func, &problem, options, n, has_integer)?;
    let slacks = if outcome.has_solution {
        compute_slacks(&a, &b, &outcome.x)
    } else {
        Vec::new()
    };
    let mut binding = Vec::new();
    let mut at_lower = Vec::new();
    let mut at_upper = Vec::new();
    if outcome.has_solution {
        for (index, slack) in slacks.iter().enumerate() {
            if slack.abs() <= 1e-7 {
                binding.push(index as i64);
            }
        }
        for index in 0..n {
            let value = outcome.x.get(index).copied().unwrap_or(f64::NAN);
            if lb[index].is_finite() && (value - lb[index]).abs() <= 1e-7 {
                at_lower.push(index as i64);
            }
            if ub[index].is_finite() && (value - ub[index]).abs() <= 1e-7 {
                at_upper.push(index as i64);
            }
        }
    }
    let fields = ResultFields {
        status: outcome.status,
        termination: outcome.termination,
        has_solution: outcome.has_solution,
        objective: outcome.objective,
        x: outcome.x,
        duals: outcome.duals,
        reduced_costs: outcome.reduced_costs,
        slacks,
        names,
        n_vars: n,
        n_constraints: m,
        iterations: outcome.iterations,
        nodes: outcome.nodes,
        gap: outcome.gap,
        backend: "microlp",
    };
    let mut out = result_pairs(&fields);
    out.push(("binding_constraints", PluginValue::int_array(binding)));
    out.push(("at_lower", PluginValue::int_array(at_lower)));
    out.push(("at_upper", PluginValue::int_array(at_upper)));
    Ok(PluginValue::dict(out))
}

pub(crate) fn handle_lp(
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
            "mip_gap",
            "node_limit",
            "presolve",
            "int_tol",
            "feasibility_tol",
            "prune_epsilon",
            "names",
        ],
    )?;
    handle_linear("lp", args, options, false)
}

pub(crate) fn handle_milp(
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
            "kinds",
            "sos1",
            "sos2",
            "time_limit",
            "mip_gap",
            "node_limit",
            "presolve",
            "int_tol",
            "feasibility_tol",
            "prune_epsilon",
            "names",
        ],
    )?;
    handle_linear("milp", args, options, true)
}

fn shipments_table(
    sources: &[String],
    destinations: &[String],
    costs: &[Vec<f64>],
    flow: &[Vec<f64>],
    has_solution: bool,
) -> Result<PluginTable, String> {
    let mut shipment_sources = Vec::new();
    let mut shipment_destinations = Vec::new();
    let mut quantities = Vec::new();
    let mut unit_costs = Vec::new();
    let mut total_costs = Vec::new();
    if has_solution {
        for (i, source) in sources.iter().enumerate() {
            for (j, destination) in destinations.iter().enumerate() {
                let quantity = flow[i][j];
                if quantity > 1e-9 {
                    shipment_sources.push(source.clone());
                    shipment_destinations.push(destination.clone());
                    quantities.push(quantity);
                    unit_costs.push(costs[i][j]);
                    total_costs.push(quantity * costs[i][j]);
                }
            }
        }
    }
    let columns: Vec<(String, ArrayRef)> = vec![
        (
            "source".into(),
            Arc::new(StringArray::from(shipment_sources)) as ArrayRef,
        ),
        (
            "destination".into(),
            Arc::new(StringArray::from(shipment_destinations)) as ArrayRef,
        ),
        (
            "quantity".into(),
            Arc::new(Float64Array::from(quantities)) as ArrayRef,
        ),
        (
            "unit_cost".into(),
            Arc::new(Float64Array::from(unit_costs)) as ArrayRef,
        ),
        (
            "total_cost".into(),
            Arc::new(Float64Array::from(total_costs)) as ArrayRef,
        ),
    ];
    PluginTable::try_new(columns).map_err(|error| format!("transport: {error}"))
}

pub(crate) fn handle_transport(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(
        options,
        &[
            "maximize",
            "sense",
            "sources",
            "destinations",
            "capacities",
            "time_limit",
            "node_limit",
            "mip_gap",
            "presolve",
            "int_tol",
            "feasibility_tol",
            "prune_epsilon",
        ],
    )?;
    let supply = numeric_vec(arg(args, 0, "supply")?, "supply")?;
    require_finite(&supply, "supply")?;
    if supply.is_empty() {
        return Err("transport: supply cannot be empty".into());
    }
    if let Some((index, value)) = supply.iter().enumerate().find(|(_, value)| **value < 0.0) {
        return Err(format!(
            "transport: supply[{index}] must be non-negative, got {value}"
        ));
    }
    let demand = numeric_vec(arg(args, 1, "demand")?, "demand")?;
    require_finite(&demand, "demand")?;
    if demand.is_empty() {
        return Err("transport: demand cannot be empty".into());
    }
    if let Some((index, value)) = demand.iter().enumerate().find(|(_, value)| **value < 0.0) {
        return Err(format!(
            "transport: demand[{index}] must be non-negative, got {value}"
        ));
    }
    let costs = numeric_matrix(arg(args, 2, "costs")?, "costs")?;
    if costs.len() != supply.len() {
        return Err(format!(
            "transport: costs has {} rows, expected {} sources",
            costs.len(),
            supply.len()
        ));
    }
    for (row_index, row) in costs.iter().enumerate() {
        if row.len() != demand.len() {
            return Err(format!(
                "transport: costs row {row_index} has {} columns, expected {} destinations",
                row.len(),
                demand.len()
            ));
        }
    }
    require_finite_matrix(&costs, "costs")?;
    let route_capacities = match options.get("capacities") {
        None | Some(PluginValue::Nil) => None,
        Some(value) => {
            let matrix = numeric_matrix(value, "capacities")?;
            if matrix.len() != supply.len() {
                return Err(format!(
                    "transport: capacities has {} rows, expected {} sources",
                    matrix.len(),
                    supply.len()
                ));
            }
            for (row_index, row) in matrix.iter().enumerate() {
                if row.len() != demand.len() {
                    return Err(format!(
                        "transport: capacities row {row_index} has {} columns, expected {} destinations",
                        row.len(),
                        demand.len()
                    ));
                }
            }
            require_finite_matrix(&matrix, "capacities")?;
            if let Some((row, col, value)) = matrix
                .iter()
                .enumerate()
                .flat_map(|(row_index, row)| {
                    row.iter()
                        .enumerate()
                        .map(move |(col_index, value)| (row_index, col_index, *value))
                })
                .find(|(_, _, value)| *value < 0.0)
            {
                return Err(format!(
                    "transport: capacities[{row},{col}] must be non-negative, got {value}"
                ));
            }
            Some(matrix)
        }
    };

    let maximize = parse_maximize(options, false)?;
    let direction = if maximize {
        OptimizationDirection::Maximize
    } else {
        OptimizationDirection::Minimize
    };
    let m = supply.len();
    let n = demand.len();
    let sources = option_names(options, "sources", m, "sources")?
        .unwrap_or_else(|| (0..m).map(|index| format!("S{}", index + 1)).collect());
    let destinations = option_names(options, "destinations", n, "destinations")?
        .unwrap_or_else(|| (0..n).map(|index| format!("D{}", index + 1)).collect());

    let mut problem = Problem::new(direction);
    let mut vars = Vec::with_capacity(m * n);
    for (row_index, row_costs) in costs.iter().enumerate() {
        for (col_index, unit_cost) in row_costs.iter().enumerate() {
            let upper = route_capacities
                .as_ref()
                .map(|matrix| matrix[row_index][col_index])
                .unwrap_or(f64::INFINITY);
            vars.push(problem.add_var(*unit_cost, (0.0, upper)));
        }
    }
    for row in 0..m {
        let mut expr = LinearExpr::empty();
        for col in 0..n {
            expr.add(vars[row * n + col], 1.0);
        }
        problem.add_constraint(expr, microlp::ComparisonOp::Le, supply[row]);
    }
    for col in 0..n {
        let mut expr = LinearExpr::empty();
        for row in 0..m {
            expr.add(vars[row * n + col], 1.0);
        }
        problem.add_constraint(expr, microlp::ComparisonOp::Eq, demand[col]);
    }

    let outcome = run_microlp("transport", &problem, options, m * n, false)?;
    let mut flow = vec![vec![0.0; n]; m];
    let mut objective = None;
    if outcome.has_solution {
        let mut total = 0.0;
        for row in 0..m {
            for col in 0..n {
                let mut quantity = outcome.x[row * n + col];
                if quantity.abs() < 1e-10 {
                    quantity = 0.0;
                }
                flow[row][col] = quantity;
                total += quantity * costs[row][col];
            }
        }
        objective = Some(total);
    }
    let shipments = shipments_table(&sources, &destinations, &costs, &flow, outcome.has_solution)?;
    let flow_values: Vec<PluginValue> = if outcome.has_solution {
        flow.iter()
            .map(|row| PluginValue::float_array(row.clone()))
            .collect()
    } else {
        Vec::new()
    };
    let fields = ResultFields {
        status: outcome.status,
        termination: outcome.termination,
        has_solution: outcome.has_solution,
        objective,
        x: outcome.x,
        duals: Vec::new(),
        reduced_costs: Vec::new(),
        slacks: Vec::new(),
        names: None,
        n_vars: m * n,
        n_constraints: m + n,
        iterations: outcome.iterations,
        nodes: outcome.nodes,
        gap: outcome.gap,
        backend: "microlp",
    };
    let mut out = result_pairs(&fields);
    out.push(("shipments", PluginValue::Table(shipments)));
    out.push(("flow", PluginValue::List(flow_values)));
    out.push(("sources", PluginValue::string_array(sources)));
    out.push(("destinations", PluginValue::string_array(destinations)));
    out.push(("n_sources", PluginValue::Int(m as i64)));
    out.push(("n_destinations", PluginValue::Int(n as i64)));
    Ok(PluginValue::dict(out))
}

pub(crate) fn handle_knapsack(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(
        options,
        &[
            "maximize",
            "sense",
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
    let values = numeric_vec(arg(args, 0, "values")?, "values")?;
    require_finite(&values, "values")?;
    if values.is_empty() {
        return Err("knapsack: values cannot be empty".into());
    }
    let weights = numeric_vec(arg(args, 1, "weights")?, "weights")?;
    require_finite(&weights, "weights")?;
    if weights.len() != values.len() {
        return Err(format!(
            "knapsack: weights has {} entries, expected {}",
            weights.len(),
            values.len()
        ));
    }
    if let Some((index, value)) = weights.iter().enumerate().find(|(_, value)| **value < 0.0) {
        return Err(format!(
            "knapsack: weights[{index}] must be non-negative, got {value}"
        ));
    }
    let capacity = arg(args, 2, "capacity")?
        .as_f64()
        .ok_or_else(|| "knapsack: capacity must be numeric".to_string())?;
    if !capacity.is_finite() || capacity < 0.0 {
        return Err("knapsack: capacity must be a finite non-negative number".into());
    }
    let names = option_names(options, "names", values.len(), "names")?;
    let maximize = parse_maximize(options, true)?;
    let direction = if maximize {
        OptimizationDirection::Maximize
    } else {
        OptimizationDirection::Minimize
    };
    let n = values.len();
    let mut problem = Problem::new(direction);
    let mut vars = Vec::with_capacity(n);
    for value in &values {
        vars.push(problem.add_binary_var(*value));
    }
    let mut expr = LinearExpr::empty();
    for index in 0..n {
        if weights[index] != 0.0 {
            expr.add(vars[index], weights[index]);
        }
    }
    problem.add_constraint(expr, microlp::ComparisonOp::Le, capacity);

    let outcome = run_microlp("knapsack", &problem, options, n, true)?;
    let mut selected: Vec<i64> = Vec::new();
    let mut selected_names: Vec<String> = Vec::new();
    let mut total_weight = 0.0;
    let mut objective = None;
    if outcome.has_solution {
        let mut total_value = 0.0;
        for index in 0..n {
            if outcome.x[index] > 0.5 {
                selected.push(index as i64);
                total_weight += weights[index];
                total_value += values[index];
                if let Some(names) = &names {
                    selected_names.push(names[index].clone());
                }
            }
        }
        objective = Some(total_value);
    }
    let fields = ResultFields {
        status: outcome.status,
        termination: outcome.termination,
        has_solution: outcome.has_solution,
        objective,
        x: outcome.x,
        duals: Vec::new(),
        reduced_costs: Vec::new(),
        slacks: Vec::new(),
        names: names.clone(),
        n_vars: n,
        n_constraints: 1,
        iterations: outcome.iterations,
        nodes: outcome.nodes,
        gap: outcome.gap,
        backend: "microlp",
    };
    let mut out = result_pairs(&fields);
    out.push(("selected", PluginValue::int_array(selected)));
    if let Some(_names) = &names {
        out.push(("selected_names", PluginValue::string_array(selected_names)));
    }
    out.push((
        "total_weight",
        if outcome.has_solution {
            PluginValue::Float(total_weight)
        } else {
            PluginValue::Nil
        },
    ));
    out.push(("capacity", PluginValue::Float(capacity)));
    out.push(("n_items", PluginValue::Int(n as i64)));
    Ok(PluginValue::dict(out))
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

    fn opts(pairs: Vec<(&str, PluginValue)>) -> BTreeMap<String, PluginValue> {
        pairs
            .into_iter()
            .map(|(key, value)| (key.to_string(), value))
            .collect()
    }

    #[test]
    fn lp_maximizes_and_reports_solution_duals_and_slacks() {
        let args = vec![
            vec_val(&[3.0, 2.0]),
            mat_val(&[&[1.0, 1.0], &[1.0, 3.0]]),
            vec_val(&[4.0, 6.0]),
        ];
        let result = handle_lp(&args, &opts(vec![("maximize", PluginValue::Bool(true))]))
            .expect("lp should solve");
        let dict = result.as_dict().expect("dict result");
        assert_eq!(dict["status"].as_str(), Some("optimal"));
        assert!((dict["objective"].as_f64().unwrap() - 12.0).abs() < 1e-8);
        let x = dict["x"].to_f64_vec().unwrap();
        assert!((x[0] - 4.0).abs() < 1e-8);
        assert!((x[1] - 0.0).abs() < 1e-8);
        let duals = dict["duals"].to_f64_vec().unwrap();
        assert_eq!(duals.len(), 2);
        let slacks = dict["slacks"].to_f64_vec().unwrap();
        assert!(slacks[0].abs() < 1e-7 && (slacks[1] - 2.0).abs() < 1e-7);
    }

    #[test]
    fn lp_reports_infeasible_and_unbounded_statuses() {
        let infeasible = handle_lp(
            &[
                vec_val(&[1.0, 0.0]),
                mat_val(&[&[1.0, 0.0], &[1.0, 0.0]]),
                vec_val(&[1.0, 2.0]),
            ],
            &opts(vec![("ops", PluginValue::Text("<=,>=".into()))]),
        )
        .expect("infeasible is a status");
        let dict = infeasible.as_dict().unwrap();
        assert_eq!(dict["status"].as_str(), Some("infeasible"));
        assert!(matches!(dict["has_solution"], PluginValue::Bool(false)));
        assert!(matches!(dict["objective"], PluginValue::Nil));

        let unbounded = handle_lp(
            &[
                vec_val(&[1.0]),
                PluginValue::List(Vec::new()),
                PluginValue::List(Vec::new()),
            ],
            &opts(vec![("maximize", PluginValue::Bool(true))]),
        )
        .expect("unbounded is a status");
        let dict = unbounded.as_dict().unwrap();
        assert_eq!(dict["status"].as_str(), Some("unbounded"));
    }

    #[test]
    fn milp_solves_mixed_integer_problem() {
        let result = handle_milp(
            &[
                vec_val(&[5.0, 4.0]),
                mat_val(&[&[2.0, 3.0]]),
                vec_val(&[12.0]),
            ],
            &opts(vec![
                ("maximize", PluginValue::Bool(true)),
                ("kinds", PluginValue::Text("binary,integer".into())),
            ]),
        )
        .expect("milp should solve");
        let dict = result.as_dict().unwrap();
        assert_eq!(dict["status"].as_str(), Some("optimal"));
        assert!((dict["objective"].as_f64().unwrap() - 17.0).abs() < 1e-7);
        let x = dict["x"].to_f64_vec().unwrap();
        assert!((x[0] - 1.0).abs() < 1e-7);
        assert!((x[1] - 3.0).abs() < 1e-7);
    }

    #[test]
    fn transport_finds_minimum_cost_plan() {
        let result = handle_transport(
            &[
                vec_val(&[10.0, 10.0]),
                vec_val(&[10.0, 10.0]),
                mat_val(&[&[1.0, 4.0], &[2.0, 3.0]]),
            ],
            &BTreeMap::new(),
        )
        .expect("transport should solve");
        let dict = result.as_dict().unwrap();
        assert_eq!(dict["status"].as_str(), Some("optimal"));
        assert!((dict["objective"].as_f64().unwrap() - 40.0).abs() < 1e-8);
        let shipments = dict["shipments"].as_table().unwrap();
        assert_eq!(shipments.num_rows(), 2);
        let flow = dict["flow"].as_list().unwrap();
        assert_eq!(flow.len(), 2);
        assert!((flow[0].to_f64_vec().unwrap()[0] - 10.0).abs() < 1e-8);
    }

    #[test]
    fn knapsack_selects_optimal_binary_items() {
        let result = handle_knapsack(
            &[
                vec_val(&[60.0, 100.0, 120.0]),
                vec_val(&[10.0, 20.0, 30.0]),
                PluginValue::Float(50.0),
            ],
            &opts(vec![("names", PluginValue::Text("A,B,C".into()))]),
        )
        .expect("knapsack should solve");
        let dict = result.as_dict().unwrap();
        assert!((dict["objective"].as_f64().unwrap() - 220.0).abs() < 1e-8);
        let selected: Vec<i64> = dict["selected"]
            .to_f64_vec()
            .unwrap()
            .into_iter()
            .map(|value| value as i64)
            .collect();
        assert_eq!(selected, vec![1, 2]);
        assert!((dict["total_weight"].as_f64().unwrap() - 50.0).abs() < 1e-8);
        let names = dict["selected_names"].to_f64_vec();
        assert!(names.is_err(), "string array is not numeric");
    }
}
