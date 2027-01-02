//! ODE and DAE solvers backed by diffsol and ode_solvers, with expression-based right-hand sides.

use crate::util::{
    arg, numeric_arg, numeric_matrix, numeric_vec, option_f64, option_string, option_usize,
    reject_unknown_options, string_vec, vector_value,
};
use arrow::array::{ArrayRef, Float64Array};
use diffsol::{
    DenseMatrix as DiffsolDenseMatrix, MatrixCommon as DiffsolMatrixCommon, NalgebraLU,
    NalgebraMat, NalgebraVec, OdeBuilder, OdeSolverMethod,
};
use hay_plugin_api::{PluginTable, PluginValue};
use meval::{ContextProvider, Expr, FuncEvalError};
use ode_solvers::{DVector, Dop853, Dopri5, Rk4, System};
use std::collections::BTreeMap;
use std::sync::Arc;

struct OdeVars<'a> {
    t: f64,
    y: &'a [f64],
}

impl ContextProvider for OdeVars<'_> {
    fn get_var(&self, name: &str) -> Option<f64> {
        if name == "t" || name == "time" {
            return Some(self.t);
        }
        if name == "y" {
            return (self.y.len() == 1).then(|| self.y[0]);
        }
        if let Some(index) = name
            .strip_prefix('y')
            .and_then(|rest| rest.parse::<usize>().ok())
        {
            if index >= 1 && index <= self.y.len() {
                return Some(self.y[index - 1]);
            }
        }
        meval::builtin().get_var(name)
    }

    fn eval_func(&self, name: &str, args: &[f64]) -> Result<f64, FuncEvalError> {
        meval::builtin().eval_func(name, args)
    }
}

#[derive(Clone)]
struct RhsSystem {
    exprs: Vec<Expr>,
    n: usize,
}

impl RhsSystem {
    fn eval(&self, t: f64, y: &[f64], out: &mut [f64]) {
        for (index, expr) in self.exprs.iter().enumerate() {
            out[index] = expr.eval_with_context(OdeVars { t, y }).unwrap_or(f64::NAN);
        }
    }
}

#[derive(Clone)]
enum Rhs {
    Expressions(RhsSystem),
    Linear {
        a: Vec<Vec<f64>>,
        b: Vec<f64>,
        n: usize,
    },
}

impl Rhs {
    fn n(&self) -> usize {
        match self {
            Self::Expressions(system) => system.n,
            Self::Linear { n, .. } => *n,
        }
    }

    fn eval(&self, t: f64, y: &[f64], out: &mut [f64]) {
        match self {
            Self::Expressions(system) => system.eval(t, y, out),
            Self::Linear { a, b, n } => {
                for row in 0..*n {
                    let mut value = b[row];
                    for col in 0..*n {
                        value += a[row][col] * y[col];
                    }
                    out[row] = value;
                }
            }
        }
    }

    fn jvp(&self, t: f64, x: &[f64], v: &[f64], out: &mut [f64]) {
        match self {
            Self::Expressions(system) => finite_difference_jvp(system, t, x, v, out),
            Self::Linear { a, n, .. } => {
                for row in 0..*n {
                    let mut value = 0.0;
                    for col in 0..*n {
                        value += a[row][col] * v[col];
                    }
                    out[row] = value;
                }
            }
        }
    }
}

fn parse_rhs_system(value: &PluginValue, n: usize, what: &str) -> Result<RhsSystem, String> {
    let expressions = string_vec(value, what)?;
    if expressions.len() != n {
        return Err(format!(
            "{what}: expected {n} equations (for y1..y{n}), got {}",
            expressions.len()
        ));
    }
    let zeros = vec![0.0; n];
    let mut exprs = Vec::with_capacity(n);
    for (index, expression) in expressions.iter().enumerate() {
        let expr: Expr = expression
            .trim()
            .parse()
            .map_err(|error| format!("{what}: equation {} is invalid: {error}", index + 1))?;
        expr.eval_with_context(OdeVars { t: 0.0, y: &zeros })
            .map_err(|error| {
                format!(
                    "{what}: equation {} has an unknown variable or function: {error}",
                    index + 1
                )
            })?;
        exprs.push(expr);
    }
    Ok(RhsSystem { exprs, n })
}

struct OdeOptions {
    method: String,
    rtol: f64,
    atol: f64,
    points: usize,
    dt: Option<f64>,
}

fn parse_options(
    options: &BTreeMap<String, PluginValue>,
    what: &str,
    default_method: &str,
) -> Result<OdeOptions, String> {
    let method = option_string(options, "method")?
        .unwrap_or_else(|| default_method.into())
        .trim()
        .to_ascii_lowercase();
    let rtol = option_f64(options, "rtol", 1e-6)?;
    let atol = option_f64(options, "atol", 1e-8)?;
    let points = option_usize(options, "points", 101)?;
    if !rtol.is_finite() || rtol < 0.0 {
        return Err(format!("{what}: rtol must be finite and non-negative"));
    }
    if !atol.is_finite() || atol < 0.0 {
        return Err(format!("{what}: atol must be finite and non-negative"));
    }
    if rtol == 0.0 && atol == 0.0 {
        return Err(format!("{what}: rtol and atol cannot both be zero"));
    }
    if points < 2 {
        return Err(format!("{what}: points must be at least 2"));
    }
    if points > 1_000_000 {
        return Err(format!("{what}: points exceeds the 1000000 safety limit"));
    }
    let dt = match options.get("dt") {
        None | Some(PluginValue::Nil) => None,
        Some(_) => {
            let value = option_f64(options, "dt", 0.0)?;
            if !value.is_finite() || value <= 0.0 {
                return Err(format!("{what}: dt must be finite and positive"));
            }
            Some(value)
        }
    };
    Ok(OdeOptions {
        method,
        rtol,
        atol,
        points,
        dt,
    })
}

fn uniform_times(t0: f64, t_end: f64, points: usize) -> Vec<f64> {
    let mut times: Vec<f64> = (0..points)
        .map(|index| t0 + (t_end - t0) * index as f64 / (points - 1) as f64)
        .collect();
    if let Some(first) = times.first_mut() {
        *first = t0;
    }
    if let Some(last) = times.last_mut() {
        *last = t_end;
    }
    times
}

fn validate_span(t0: f64, t_end: f64, what: &str) -> Result<(), String> {
    if !t0.is_finite() || !t_end.is_finite() {
        return Err(format!("{what}: t0 and t_end must be finite"));
    }
    if t_end <= t0 {
        return Err(format!("{what}: t_end must be greater than t0"));
    }
    Ok(())
}

struct ExplicitSystem(Rhs);

impl System<f64, DVector<f64>> for ExplicitSystem {
    fn system(&self, t: f64, y: &DVector<f64>, dy: &mut DVector<f64>) {
        self.0.eval(t, y.as_slice(), dy.as_mut_slice());
    }
}

fn extract_explicit(
    times: Vec<f64>,
    states: Vec<DVector<f64>>,
) -> Result<(Vec<f64>, Vec<Vec<f64>>), String> {
    let rows: Vec<Vec<f64>> = states
        .iter()
        .map(|state| state.iter().copied().collect())
        .collect();
    if rows
        .iter()
        .flat_map(|row| row.iter())
        .any(|value| !value.is_finite())
    {
        return Err("ode: solver produced non-finite states".into());
    }
    Ok((times, rows))
}

fn solve_explicit(
    rhs: Rhs,
    y0: &[f64],
    t0: f64,
    t_end: f64,
    opts: &OdeOptions,
    what: &str,
) -> Result<(Vec<f64>, Vec<Vec<f64>>), String> {
    let system = ExplicitSystem(rhs);
    let y0_vec = DVector::from_vec(y0.to_vec());
    let grid_step = (t_end - t0) / (opts.points - 1) as f64;
    let step = match opts.dt {
        Some(dt) => dt.min(t_end - t0),
        None => grid_step,
    };
    match opts.method.as_str() {
        "rk4" => {
            let spans = ((t_end - t0) / step).ceil().max(1.0);
            if spans > 10_000_000.0 {
                return Err(format!(
                    "{what}: dt is too small (requires more than 10000000 steps)"
                ));
            }
            let rk_step = (t_end - t0) / spans;
            let mut stepper = Rk4::new(system, t0, y0_vec, t_end, rk_step);
            stepper
                .integrate()
                .map_err(|error| format!("{what}: rk4 failed: {error}"))?;
            extract_explicit(stepper.x_out().clone(), stepper.y_out().clone())
        }
        "dopri5" => {
            let mut stepper = Dopri5::new(system, t0, t_end, step, y0_vec, opts.rtol, opts.atol);
            stepper
                .integrate()
                .map_err(|error| format!("{what}: dopri5 failed: {error}"))?;
            extract_explicit(stepper.x_out().clone(), stepper.y_out().clone())
        }
        "dop853" => {
            let mut stepper = Dop853::new(system, t0, t_end, step, y0_vec, opts.rtol, opts.atol);
            stepper
                .integrate()
                .map_err(|error| format!("{what}: dop853 failed: {error}"))?;
            extract_explicit(stepper.x_out().clone(), stepper.y_out().clone())
        }
        other => Err(format!(
            "{what}: internal unsupported explicit method '{other}'"
        )),
    }
}

type DiffsolMatrix = <NalgebraVec<f64> as diffsol::DefaultDenseMatrix>::M;

fn extract_diffsol(matrix: &DiffsolMatrix) -> Result<Vec<Vec<f64>>, String> {
    let nrows = matrix.nrows();
    let ncols = matrix.ncols();
    let mut states = Vec::with_capacity(ncols);
    for column in 0..ncols {
        let values: Vec<f64> = (0..nrows)
            .map(|row| matrix.get_index(row, column))
            .collect();
        if values.iter().any(|value| !value.is_finite()) {
            return Err("ode: solver produced non-finite states".into());
        }
        states.push(values);
    }
    Ok(states)
}

macro_rules! dispatch_diffsol {
    ($problem:expr, $method:expr, $times:expr, $what:expr) => {{
        let matrix = match $method {
            "bdf" => {
                let mut solver = $problem
                    .bdf::<NalgebraLU<f64>>()
                    .map_err(|error| format!("{}: bdf setup failed: {error}", $what))?;
                let (solution, _) = solver
                    .solve_dense($times)
                    .map_err(|error| format!("{}: bdf failed: {error}", $what))?;
                solution
            }
            "trbdf2" | "tr_bdf2" => {
                let mut solver = $problem
                    .tr_bdf2::<NalgebraLU<f64>>()
                    .map_err(|error| format!("{}: trbdf2 setup failed: {error}", $what))?;
                let (solution, _) = solver
                    .solve_dense($times)
                    .map_err(|error| format!("{}: trbdf2 failed: {error}", $what))?;
                solution
            }
            "esdirk34" => {
                let mut solver = $problem
                    .esdirk34::<NalgebraLU<f64>>()
                    .map_err(|error| format!("{}: esdirk34 setup failed: {error}", $what))?;
                let (solution, _) = solver
                    .solve_dense($times)
                    .map_err(|error| format!("{}: esdirk34 failed: {error}", $what))?;
                solution
            }
            "tsit45" => {
                let mut solver = $problem
                    .tsit45()
                    .map_err(|error| format!("{}: tsit45 setup failed: {error}", $what))?;
                let (solution, _) = solver
                    .solve_dense($times)
                    .map_err(|error| format!("{}: tsit45 failed: {error}", $what))?;
                solution
            }
            other => return Err(format!("{}: unknown diffsol method '{other}'", $what)),
        };
        matrix
    }};
}

fn finite_difference_jvp(rhs: &RhsSystem, t: f64, x: &[f64], v: &[f64], out: &mut [f64]) {
    let n = x.len();
    let norm_v = v.iter().map(|value| value * value).sum::<f64>().sqrt();
    if norm_v == 0.0 || !norm_v.is_finite() {
        out.fill(0.0);
        return;
    }
    let norm_x = x.iter().map(|value| value * value).sum::<f64>().sqrt();
    let h = 8.0 * f64::EPSILON.sqrt() * (1.0 + norm_x) / norm_v;
    let mut x_plus = vec![0.0; n];
    let mut x_minus = vec![0.0; n];
    for index in 0..n {
        x_plus[index] = x[index] + h * v[index];
        x_minus[index] = x[index] - h * v[index];
    }
    let mut f_plus = vec![0.0; n];
    let mut f_minus = vec![0.0; n];
    rhs.eval(t, &x_plus, &mut f_plus);
    rhs.eval(t, &x_minus, &mut f_minus);
    if f_plus.iter().all(|value| value.is_finite()) && f_minus.iter().all(|value| value.is_finite())
    {
        for index in 0..n {
            out[index] = (f_plus[index] - f_minus[index]) / (2.0 * h);
        }
        return;
    }
    let mut f_base = vec![0.0; n];
    rhs.eval(t, x, &mut f_base);
    rhs.eval(t, &x_plus, &mut f_plus);
    if f_base.iter().all(|value| value.is_finite()) && f_plus.iter().all(|value| value.is_finite())
    {
        for index in 0..n {
            out[index] = (f_plus[index] - f_base[index]) / h;
        }
    } else {
        out.fill(f64::NAN);
    }
}

fn solve_diffsol(
    rhs: Rhs,
    mass: Option<Vec<Vec<f64>>>,
    y0: &[f64],
    t0: f64,
    t_end: f64,
    opts: &OdeOptions,
    what: &str,
) -> Result<(Vec<f64>, Vec<Vec<f64>>), String> {
    let n = rhs.n();
    let times = uniform_times(t0, t_end, opts.points);
    let y0_for_init = y0.to_vec();
    let rhs_for_problem = rhs.clone();
    let jac_rhs = rhs.clone();
    let mut builder = OdeBuilder::<NalgebraMat<f64>>::new()
        .t0(t0)
        .rtol(opts.rtol)
        .atol([opts.atol]);
    if let Some(h0) = opts.dt {
        builder = builder.h0(h0);
    }
    let builder = builder
        .rhs_implicit(
            move |x, _p, t, y| rhs_for_problem.eval(t, x, y),
            move |x, _p, t, v, out| jac_rhs.jvp(t, x, v, out),
        )
        .init(
            move |_p, _t, y| {
                y.copy_from_slice(&y0_for_init);
            },
            n,
        );
    let matrix = if let Some(mass) = mass {
        let mass_for_problem = mass.clone();
        let problem = builder
            .mass(move |v, _p, _t, beta, y| {
                for row in 0..n {
                    let mut value = beta * y[row];
                    for col in 0..n {
                        value += mass_for_problem[row][col] * v[col];
                    }
                    y[row] = value;
                }
            })
            .build()
            .map_err(|error| format!("{what}: failed to build DAE problem: {error}"))?;
        dispatch_diffsol!(&problem, opts.method.as_str(), &times, what)
    } else {
        let problem = builder
            .build()
            .map_err(|error| format!("{what}: failed to build ODE problem: {error}"))?;
        dispatch_diffsol!(&problem, opts.method.as_str(), &times, what)
    };
    let states = extract_diffsol(&matrix)?;
    Ok((times, states))
}

fn build_result(
    times: Vec<f64>,
    states: Vec<Vec<f64>>,
    n: usize,
    opts: &OdeOptions,
    backend: &str,
    t0: f64,
    t_end: f64,
) -> Result<PluginValue, String> {
    if times.is_empty() || times.len() != states.len() {
        return Err("ode: solver returned inconsistent output".into());
    }
    for state in &states {
        if state.len() != n || state.iter().any(|value| !value.is_finite()) {
            return Err("ode: solver returned a non-finite or mis-sized state".into());
        }
    }
    let mut columns: Vec<(String, ArrayRef)> = vec![(
        "t".into(),
        Arc::new(Float64Array::from(times.clone())) as ArrayRef,
    )];
    for index in 0..n {
        let values: Vec<f64> = states.iter().map(|state| state[index]).collect();
        columns.push((
            format!("y{}", index + 1),
            Arc::new(Float64Array::from(values)) as ArrayRef,
        ));
    }
    let table = PluginTable::try_new(columns).map_err(|error| format!("ode: {error}"))?;
    let final_state = states
        .last()
        .cloned()
        .ok_or_else(|| "ode: empty solution".to_string())?;
    let final_time = *times
        .last()
        .ok_or_else(|| "ode: empty time grid".to_string())?;
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("optimal".into())),
        ("table", PluginValue::Table(table)),
        ("times", vector_value(&times)),
        (
            "states",
            PluginValue::List(states.iter().map(|state| vector_value(state)).collect()),
        ),
        ("final_state", vector_value(&final_state)),
        ("final_time", PluginValue::Float(final_time)),
        ("n_points", PluginValue::Int(times.len() as i64)),
        ("n_states", PluginValue::Int(n as i64)),
        ("method", PluginValue::Text(opts.method.clone())),
        ("backend", PluginValue::Text(backend.into())),
        ("rtol", PluginValue::Float(opts.rtol)),
        ("atol", PluginValue::Float(opts.atol)),
        ("t0", PluginValue::Float(t0)),
        ("t_end", PluginValue::Float(t_end)),
    ]))
}

type OdeSolution = (Vec<f64>, Vec<Vec<f64>>, String);

fn solve_chosen(
    rhs: Rhs,
    mass: Option<Vec<Vec<f64>>>,
    y0: &[f64],
    t0: f64,
    t_end: f64,
    opts: &OdeOptions,
    what: &str,
) -> Result<OdeSolution, String> {
    if mass.is_some() {
        if !matches!(
            opts.method.as_str(),
            "bdf" | "trbdf2" | "tr_bdf2" | "esdirk34"
        ) {
            return Err(format!(
                "{what}: DAEs require an implicit method (bdf, trbdf2 or esdirk34)"
            ));
        }
        let (times, states) = solve_diffsol(rhs, mass, y0, t0, t_end, opts, what)?;
        return Ok((times, states, "diffsol".into()));
    }
    match opts.method.as_str() {
        "rk4" | "dopri5" | "dop853" => {
            let (times, states) = solve_explicit(rhs, y0, t0, t_end, opts, what)?;
            Ok((times, states, "ode_solvers".into()))
        }
        "tsit45" | "trbdf2" | "tr_bdf2" | "esdirk34" | "bdf" => {
            let (times, states) = solve_diffsol(rhs, None, y0, t0, t_end, opts, what)?;
            Ok((times, states, "diffsol".into()))
        }
        other => Err(format!(
            "{what}: unknown method '{other}' (use rk4, dopri5, dop853, tsit45, trbdf2, esdirk34 or bdf)"
        )),
    }
}

pub(crate) fn handle_ode(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["method", "rtol", "atol", "points", "dt"])?;
    let opts = parse_options(options, "ode", "dopri5")?;
    let y0 = numeric_vec(arg(args, 1, "y0")?, "ode y0")?;
    let n = y0.len();
    let rhs = Rhs::Expressions(parse_rhs_system(arg(args, 0, "rhs")?, n, "ode")?);
    let t0 = numeric_arg(args, 2, "t0")?;
    let t_end = numeric_arg(args, 3, "t_end")?;
    validate_span(t0, t_end, "ode")?;
    let (times, states, backend) = solve_chosen(rhs, None, &y0, t0, t_end, &opts, "ode")?;
    build_result(times, states, n, &opts, &backend, t0, t_end)
}

pub(crate) fn handle_ode_linear(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(
        options,
        &["method", "rtol", "atol", "points", "dt", "forcing"],
    )?;
    let opts = parse_options(options, "ode_linear", "dopri5")?;
    let a = numeric_matrix(arg(args, 0, "a")?, "ode_linear")?;
    if a.len() != a[0].len() {
        return Err("ode_linear: coefficient matrix must be square".into());
    }
    let n = a.len();
    let y0 = numeric_vec(arg(args, 1, "y0")?, "ode_linear y0")?;
    if y0.len() != n {
        return Err(format!(
            "ode_linear: y0 has length {}, expected {n}",
            y0.len()
        ));
    }
    let b = match options.get("forcing") {
        None | Some(PluginValue::Nil) => vec![0.0; n],
        Some(value) => {
            let forcing = numeric_vec(value, "ode_linear forcing")?;
            if forcing.len() != n {
                return Err(format!(
                    "ode_linear: forcing has length {}, expected {n}",
                    forcing.len()
                ));
            }
            forcing
        }
    };
    let t0 = numeric_arg(args, 2, "t0")?;
    let t_end = numeric_arg(args, 3, "t_end")?;
    validate_span(t0, t_end, "ode_linear")?;
    let rhs = Rhs::Linear { a: a.clone(), b, n };
    let (times, states, backend) = solve_chosen(rhs, None, &y0, t0, t_end, &opts, "ode_linear")?;
    build_result(times, states, n, &opts, &backend, t0, t_end)
}

pub(crate) fn handle_ode_dae(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["method", "rtol", "atol", "points", "dt"])?;
    let opts = parse_options(options, "ode_dae", "bdf")?;
    let mass = numeric_matrix(arg(args, 1, "mass")?, "ode_dae mass")?;
    if mass.len() != mass[0].len() {
        return Err("ode_dae: mass matrix must be square".into());
    }
    let n = mass.len();
    let y0 = numeric_vec(arg(args, 2, "y0")?, "ode_dae y0")?;
    if y0.len() != n {
        return Err(format!("ode_dae: y0 has length {}, expected {n}", y0.len()));
    }
    let rhs = Rhs::Expressions(parse_rhs_system(arg(args, 0, "rhs")?, n, "ode_dae")?);
    let t0 = numeric_arg(args, 3, "t0")?;
    let t_end = numeric_arg(args, 4, "t_end")?;
    validate_span(t0, t_end, "ode_dae")?;
    let (times, states, backend) = solve_chosen(rhs, Some(mass), &y0, t0, t_end, &opts, "ode_dae")?;
    build_result(times, states, n, &opts, &backend, t0, t_end)
}
