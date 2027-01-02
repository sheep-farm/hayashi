//! Dense numerical linear algebra backed by nalgebra and faer.

use crate::util::{
    arg, matrix_value, numeric_matrix, numeric_vec, option_f64, option_string,
    reject_unknown_options, vector_value,
};
use faer::prelude::*;
use hay_plugin_api::PluginValue;
use nalgebra::{DMatrix, DVector};
use std::collections::BTreeMap;

fn to_nalgebra(rows: &[Vec<f64>]) -> DMatrix<f64> {
    let nrows = rows.len();
    let ncols = rows[0].len();
    DMatrix::from_fn(nrows, ncols, |row, col| rows[row][col])
}

fn from_nalgebra(matrix: &DMatrix<f64>) -> Vec<Vec<f64>> {
    (0..matrix.nrows())
        .map(|row| (0..matrix.ncols()).map(|col| matrix[(row, col)]).collect())
        .collect()
}

fn require_square(matrix: &[Vec<f64>], what: &str) -> Result<(), String> {
    if matrix.len() != matrix[0].len() {
        return Err(format!(
            "{what}: expected a square matrix, got {}x{}",
            matrix.len(),
            matrix[0].len()
        ));
    }
    Ok(())
}

fn residual_norm(a: &DMatrix<f64>, b: &DMatrix<f64>, x: &DMatrix<f64>) -> f64 {
    let residual = a * x - b;
    residual
        .iter()
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt()
}

fn parse_rhs(
    value: &PluginValue,
    what: &str,
    rows_a: usize,
) -> Result<(Vec<Vec<f64>>, bool), String> {
    let unwrapped = match value {
        PluginValue::Dict(map) => map.get("values").unwrap_or(value),
        _ => value,
    };
    let (rows, is_vector) = match unwrapped {
        PluginValue::Table(_) => (numeric_matrix(value, what)?, false),
        PluginValue::Array(_) => {
            let vector = numeric_vec(value, what)?;
            let rows = vector.into_iter().map(|value| vec![value]).collect();
            (rows, true)
        }
        PluginValue::List(items) if !items.is_empty() => {
            let first = &items[0];
            let scalar_like = matches!(
                first,
                PluginValue::Float(_) | PluginValue::Int(_) | PluginValue::Bool(_)
            );
            if scalar_like {
                let vector = numeric_vec(value, what)?;
                let rows = vector.into_iter().map(|value| vec![value]).collect();
                (rows, true)
            } else {
                (numeric_matrix(value, what)?, false)
            }
        }
        _ => return Err(format!("{what}: expected a numeric vector or 2-D matrix")),
    };
    if is_vector {
        if rows.len() != rows_a {
            return Err(format!(
                "{what}: right-hand side has length {}, expected {rows_a}",
                rows.len()
            ));
        }
    } else if rows.len() != rows_a {
        return Err(format!(
            "{what}: right-hand side has {} rows, expected {rows_a}",
            rows.len()
        ));
    }
    Ok((rows, is_vector))
}

pub(crate) fn handle_solve(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["backend"])?;
    let a = numeric_matrix(arg(args, 0, "a")?, "solve")?;
    require_square(&a, "solve")?;
    let n = a.len();
    let (rhs, is_vector) = parse_rhs(arg(args, 1, "b")?, "solve", n)?;
    let nrhs = rhs[0].len();
    let backend = option_string(options, "backend")?
        .unwrap_or_else(|| "nalgebra".into())
        .trim()
        .to_ascii_lowercase();
    let (solution, method) = match backend.as_str() {
        "nalgebra" | "na" => {
            let a_na = to_nalgebra(&a);
            let b_na = DMatrix::from_fn(n, nrhs, |row, col| rhs[row][col]);
            let lu = a_na.clone().lu();
            let x = lu
                .solve(&b_na)
                .ok_or_else(|| "solve: matrix is singular or ill-conditioned".to_string())?;
            (from_nalgebra(&x), "lu")
        }
        "faer" => {
            let a_faer = faer::Mat::<f64>::from_fn(n, n, |row, col| a[row][col]);
            let lu = a_faer.partial_piv_lu();
            let mut x_faer = faer::Mat::<f64>::from_fn(n, nrhs, |row, col| rhs[row][col]);
            lu.solve_in_place(x_faer.as_mut());
            let rows: Vec<Vec<f64>> = (0..n)
                .map(|row| (0..nrhs).map(|col| x_faer[(row, col)]).collect())
                .collect();
            if rows
                .iter()
                .flat_map(|row| row.iter())
                .any(|value| !value.is_finite())
            {
                return Err("solve: faer factorization is singular or ill-conditioned".into());
            }
            (rows, "lu")
        }
        other => {
            return Err(format!(
                "solve: unknown backend '{other}' (use nalgebra or faer)"
            ))
        }
    };
    let a_na = to_nalgebra(&a);
    let b_na = DMatrix::from_fn(n, nrhs, |row, col| rhs[row][col]);
    let x_na = to_nalgebra(&solution);
    let residual = residual_norm(&a_na, &b_na, &x_na);
    let mut fields = vec![
        ("status", PluginValue::Text("optimal".into())),
        ("solution", matrix_value(&solution)),
        ("residual_norm", PluginValue::Float(residual)),
        ("method", PluginValue::Text(method.into())),
        ("backend", PluginValue::Text(backend)),
        ("n_vars", PluginValue::Int(n as i64)),
        ("n_rhs", PluginValue::Int(nrhs as i64)),
    ];
    if is_vector {
        let x: Vec<f64> = solution.iter().map(|row| row[0]).collect();
        fields.push(("x", vector_value(&x)));
    }
    Ok(PluginValue::dict(fields))
}

pub(crate) fn handle_lstsq(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["tol"])?;
    let a = numeric_matrix(arg(args, 0, "a")?, "lstsq")?;
    let m = a.len();
    let n = a[0].len();
    let (rhs, is_vector) = parse_rhs(arg(args, 1, "b")?, "lstsq", m)?;
    let nrhs = rhs[0].len();
    let a_na = to_nalgebra(&a);
    let b_na = DMatrix::from_fn(m, nrhs, |row, col| rhs[row][col]);
    let svd = a_na.clone().svd(true, true);
    let largest = svd.singular_values.iter().copied().fold(0.0_f64, f64::max);
    let tol = match options.get("tol") {
        None | Some(PluginValue::Nil) => f64::EPSILON * (m.max(n) as f64) * largest.max(1.0),
        Some(_) => {
            let value = option_f64(options, "tol", 0.0)?;
            if !value.is_finite() || value < 0.0 {
                return Err("lstsq: tol must be finite and non-negative".into());
            }
            value
        }
    };
    let x = svd
        .solve(&b_na, tol)
        .map_err(|error| format!("lstsq: {error}"))?;
    let x_rows = from_nalgebra(&x);
    let residual = residual_norm(&a_na, &b_na, &x);
    let rank = svd
        .singular_values
        .iter()
        .filter(|value| **value > tol)
        .count();
    let mut fields = vec![
        ("status", PluginValue::Text("optimal".into())),
        ("solution", matrix_value(&x_rows)),
        ("residual_norm", PluginValue::Float(residual)),
        ("rank", PluginValue::Int(rank as i64)),
        (
            "singular_values",
            vector_value(&svd.singular_values.iter().copied().collect::<Vec<_>>()),
        ),
        ("tol", PluginValue::Float(tol)),
        ("backend", PluginValue::Text("nalgebra".into())),
    ];
    if is_vector {
        let values: Vec<f64> = x_rows.iter().map(|row| row[0]).collect();
        fields.push(("x", vector_value(&values)));
    }
    Ok(PluginValue::dict(fields))
}

pub(crate) fn handle_inverse(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &[])?;
    let a = numeric_matrix(arg(args, 0, "a")?, "inverse")?;
    require_square(&a, "inverse")?;
    let a_na = to_nalgebra(&a);
    let inverse = a_na
        .clone()
        .try_inverse()
        .ok_or_else(|| "inverse: matrix is singular".to_string())?;
    let rows = from_nalgebra(&inverse);
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("optimal".into())),
        ("inverse", matrix_value(&rows)),
        ("backend", PluginValue::Text("nalgebra".into())),
    ]))
}

pub(crate) fn handle_det(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &[])?;
    let a = numeric_matrix(arg(args, 0, "a")?, "det")?;
    require_square(&a, "det")?;
    let a_na = to_nalgebra(&a);
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("optimal".into())),
        ("det", PluginValue::Float(a_na.determinant())),
        ("backend", PluginValue::Text("nalgebra".into())),
    ]))
}

pub(crate) fn handle_lu(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &[])?;
    let a = numeric_matrix(arg(args, 0, "a")?, "lu")?;
    require_square(&a, "lu")?;
    let n = a.len();
    let a_na = to_nalgebra(&a);
    let lu = a_na.clone().lu();
    let l = from_nalgebra(&lu.l());
    let u = from_nalgebra(&lu.u());
    let mut p_na = DMatrix::identity(n, n);
    lu.p().permute_rows(&mut p_na);
    let p = from_nalgebra(&p_na);
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("optimal".into())),
        ("l", matrix_value(&l)),
        ("u", matrix_value(&u)),
        ("p", matrix_value(&p)),
        ("determinant", PluginValue::Float(lu.determinant())),
        ("singular", PluginValue::Bool(!lu.is_invertible())),
        ("backend", PluginValue::Text("nalgebra".into())),
    ]))
}

pub(crate) fn handle_qr(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &[])?;
    let a = numeric_matrix(arg(args, 0, "a")?, "qr")?;
    let a_na = to_nalgebra(&a);
    let qr = a_na.clone().qr();
    let q = from_nalgebra(&qr.q());
    let r = from_nalgebra(&qr.r());
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("optimal".into())),
        ("q", matrix_value(&q)),
        ("r", matrix_value(&r)),
        ("n_rows", PluginValue::Int(a.len() as i64)),
        ("n_cols", PluginValue::Int(a[0].len() as i64)),
        ("backend", PluginValue::Text("nalgebra".into())),
    ]))
}

pub(crate) fn handle_cholesky(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &[])?;
    let a = numeric_matrix(arg(args, 0, "a")?, "cholesky")?;
    require_square(&a, "cholesky")?;
    let scale = a
        .iter()
        .flat_map(|row| row.iter())
        .map(|value| value.abs())
        .fold(0.0_f64, f64::max)
        .max(1.0);
    for row in 0..a.len() {
        for col in 0..a.len() {
            if (a[row][col] - a[col][row]).abs() > 1e-10 * scale {
                return Err("cholesky: matrix must be symmetric".into());
            }
        }
    }
    let a_na = to_nalgebra(&a);
    let cholesky = a_na
        .clone()
        .cholesky()
        .ok_or_else(|| "cholesky: matrix is not symmetric positive definite".to_string())?;
    let l = from_nalgebra(&cholesky.l());
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("optimal".into())),
        ("l", matrix_value(&l)),
        ("determinant", PluginValue::Float(cholesky.determinant())),
        ("backend", PluginValue::Text("nalgebra".into())),
    ]))
}

pub(crate) fn handle_svd(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["tol"])?;
    let a = numeric_matrix(arg(args, 0, "a")?, "svd")?;
    let m = a.len();
    let n = a[0].len();
    let a_faer = faer::Mat::<f64>::from_fn(m, n, |row, col| a[row][col]);
    let svd = a_faer.svd().map_err(|error| format!("svd: {error:?}"))?;
    let u = svd.U();
    let v = svd.V();
    let u_rows: Vec<Vec<f64>> = (0..m)
        .map(|row| (0..m).map(|col| u[(row, col)]).collect())
        .collect();
    let vt_rows: Vec<Vec<f64>> = (0..n)
        .map(|row| (0..n).map(|col| v[(col, row)]).collect())
        .collect();
    let k = m.min(n);
    let singular: Vec<f64> = (0..k).map(|i| svd.S()[i]).collect();
    let largest = singular.first().copied().unwrap_or(0.0);
    let smallest = singular.last().copied().unwrap_or(0.0);
    let tol = match options.get("tol") {
        None | Some(PluginValue::Nil) => f64::EPSILON * (m.max(n) as f64) * largest.max(1.0),
        Some(_) => {
            let value = option_f64(options, "tol", 0.0)?;
            if !value.is_finite() || value < 0.0 {
                return Err("svd: tol must be finite and non-negative".into());
            }
            value
        }
    };
    let rank = singular.iter().filter(|value| **value > tol).count();
    let condition = if smallest > 0.0 {
        PluginValue::Float(largest / smallest)
    } else {
        PluginValue::Nil
    };
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("optimal".into())),
        ("u", matrix_value(&u_rows)),
        ("s", vector_value(&singular)),
        ("vt", matrix_value(&vt_rows)),
        ("rank", PluginValue::Int(rank as i64)),
        ("condition_number", condition),
        ("tol", PluginValue::Float(tol)),
        ("backend", PluginValue::Text("faer".into())),
    ]))
}

pub(crate) fn handle_eigen(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &[])?;
    let a = numeric_matrix(arg(args, 0, "a")?, "eigen")?;
    require_square(&a, "eigen")?;
    let n = a.len();
    let scale = a
        .iter()
        .flat_map(|row| row.iter())
        .map(|value| value.abs())
        .fold(0.0_f64, f64::max)
        .max(1.0);
    for row in 0..n {
        for col in 0..n {
            if (a[row][col] - a[col][row]).abs() > 1e-10 * scale {
                return Err(
                    "eigen: matrix must be real symmetric (only symmetric eigendecomposition is supported)"
                        .into(),
                );
            }
        }
    }
    let a_na = to_nalgebra(&a);
    let eigen = a_na.symmetric_eigen();
    let mut pairs: Vec<(f64, Vec<f64>)> = (0..n)
        .map(|col| {
            (
                eigen.eigenvalues[col],
                (0..n).map(|row| eigen.eigenvectors[(row, col)]).collect(),
            )
        })
        .collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let eigenvalues: Vec<f64> = pairs.iter().map(|(value, _)| *value).collect();
    let eigenvectors: Vec<Vec<f64>> = (0..n)
        .map(|row| pairs.iter().map(|(_, vector)| vector[row]).collect())
        .collect();
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("optimal".into())),
        ("eigenvalues", vector_value(&eigenvalues)),
        ("eigenvectors", matrix_value(&eigenvectors)),
        ("backend", PluginValue::Text("nalgebra".into())),
    ]))
}

pub(crate) fn handle_pinv(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["tol"])?;
    let a = numeric_matrix(arg(args, 0, "a")?, "pinv")?;
    let m = a.len();
    let n = a[0].len();
    let a_na = to_nalgebra(&a);
    let svd = a_na.clone().svd(true, true);
    let largest = svd.singular_values.iter().copied().fold(0.0_f64, f64::max);
    let tol = match options.get("tol") {
        None | Some(PluginValue::Nil) => f64::EPSILON * (m.max(n) as f64) * largest.max(1.0),
        Some(_) => {
            let value = option_f64(options, "tol", 0.0)?;
            if !value.is_finite() || value < 0.0 {
                return Err("pinv: tol must be finite and non-negative".into());
            }
            value
        }
    };
    let pinv = svd
        .pseudo_inverse(tol)
        .map_err(|error| format!("pinv: {error}"))?;
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("optimal".into())),
        ("pinv", matrix_value(&from_nalgebra(&pinv))),
        ("tol", PluginValue::Float(tol)),
        ("backend", PluginValue::Text("nalgebra".into())),
    ]))
}

pub(crate) fn handle_rank(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["tol"])?;
    let a = numeric_matrix(arg(args, 0, "a")?, "rank")?;
    let m = a.len();
    let n = a[0].len();
    let a_na = to_nalgebra(&a);
    let singular = a_na.singular_values();
    let largest = singular.iter().copied().fold(0.0_f64, f64::max);
    let tol = match options.get("tol") {
        None | Some(PluginValue::Nil) => f64::EPSILON * (m.max(n) as f64) * largest.max(1.0),
        Some(_) => {
            let value = option_f64(options, "tol", 0.0)?;
            if !value.is_finite() || value < 0.0 {
                return Err("rank: tol must be finite and non-negative".into());
            }
            value
        }
    };
    let rank = singular.iter().filter(|value| **value > tol).count();
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("optimal".into())),
        ("rank", PluginValue::Int(rank as i64)),
        ("tol", PluginValue::Float(tol)),
        ("backend", PluginValue::Text("nalgebra".into())),
    ]))
}

pub(crate) fn handle_cond(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &[])?;
    let a = numeric_matrix(arg(args, 0, "a")?, "cond")?;
    let a_na = to_nalgebra(&a);
    let singular = a_na.singular_values();
    let largest = singular.iter().copied().fold(0.0_f64, f64::max);
    let smallest = singular.iter().copied().fold(f64::INFINITY, f64::min);
    if largest == 0.0 {
        return Err("cond: zero matrix has undefined condition number".into());
    }
    if smallest <= 0.0 {
        return Err("cond: matrix is singular".into());
    }
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("optimal".into())),
        ("cond", PluginValue::Float(largest / smallest)),
        ("smax", PluginValue::Float(largest)),
        ("smin", PluginValue::Float(smallest)),
        ("backend", PluginValue::Text("nalgebra".into())),
    ]))
}

pub(crate) fn handle_matrix_exp(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &[])?;
    let a = numeric_matrix(arg(args, 0, "a")?, "matrix_exp")?;
    require_square(&a, "matrix_exp")?;
    let a_na = to_nalgebra(&a);
    let result = a_na.exp();
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("optimal".into())),
        ("matrix", matrix_value(&from_nalgebra(&result))),
        ("backend", PluginValue::Text("nalgebra".into())),
    ]))
}

pub(crate) fn handle_matmul(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &[])?;
    let a = numeric_matrix(arg(args, 0, "a")?, "matmul")?;
    let b = numeric_matrix(arg(args, 1, "b")?, "matmul")?;
    if a[0].len() != b.len() {
        return Err(format!(
            "matmul: inner dimensions do not match ({} vs {})",
            a[0].len(),
            b.len()
        ));
    }
    let a_na = to_nalgebra(&a);
    let b_na = to_nalgebra(&b);
    let result = a_na * b_na;
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("optimal".into())),
        ("matrix", matrix_value(&from_nalgebra(&result))),
        ("n_rows", PluginValue::Int(result.nrows() as i64)),
        ("n_cols", PluginValue::Int(result.ncols() as i64)),
        ("backend", PluginValue::Text("nalgebra".into())),
    ]))
}

pub(crate) fn handle_dot(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &[])?;
    let a = numeric_vec(arg(args, 0, "a")?, "dot a")?;
    let b = numeric_vec(arg(args, 1, "b")?, "dot b")?;
    if a.len() != b.len() {
        return Err(format!(
            "dot: vector lengths do not match ({} vs {})",
            a.len(),
            b.len()
        ));
    }
    let a_na = DVector::from_vec(a);
    let b_na = DVector::from_vec(b);
    let value = a_na.dot(&b_na);
    if !value.is_finite() {
        return Err("dot: result is not finite".into());
    }
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("optimal".into())),
        ("dot", PluginValue::Float(value)),
        ("n", PluginValue::Int(a_na.len() as i64)),
        ("backend", PluginValue::Text("nalgebra".into())),
    ]))
}

pub(crate) fn handle_norm(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["p"])?;
    let values = numeric_vec(arg(args, 0, "x")?, "norm")?;
    enum Order {
        Infinity,
        P(f64),
    }
    let order = match options.get("p") {
        None | Some(PluginValue::Nil) => Order::P(2.0),
        Some(PluginValue::Text(text)) => match text.trim().to_ascii_lowercase().as_str() {
            "inf" | "infinity" => Order::Infinity,
            "1" | "l1" => Order::P(1.0),
            "2" | "l2" => Order::P(2.0),
            _ => return Err("norm: p must be a finite number >= 1, 'inf' or 'infinity'".into()),
        },
        Some(value) => {
            let p = value
                .as_f64()
                .ok_or_else(|| "norm: p must be numeric".to_string())?;
            if !p.is_finite() || p < 1.0 {
                return Err("norm: p must be finite and >= 1".into());
            }
            Order::P(p)
        }
    };
    let norm = match order {
        Order::Infinity => values.iter().map(|value| value.abs()).fold(0.0, f64::max),
        Order::P(1.0) => values.iter().map(|value| value.abs()).sum(),
        Order::P(2.0) => {
            let scale = values.iter().map(|value| value.abs()).fold(0.0, f64::max);
            if scale == 0.0 {
                0.0
            } else {
                scale
                    * values
                        .iter()
                        .map(|value| (value / scale).powi(2))
                        .sum::<f64>()
                        .sqrt()
            }
        }
        Order::P(p) => {
            let scale = values.iter().map(|value| value.abs()).fold(0.0, f64::max);
            if scale == 0.0 {
                0.0
            } else {
                scale
                    * values
                        .iter()
                        .map(|value| (value / scale).abs().powf(p))
                        .sum::<f64>()
                        .powf(1.0 / p)
            }
        }
    };
    if !norm.is_finite() {
        return Err("norm: result is not finite".into());
    }
    let order_label = match order {
        Order::Infinity => "inf".to_string(),
        Order::P(p) => format!("{p}"),
    };
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("optimal".into())),
        ("norm", PluginValue::Float(norm)),
        ("p", PluginValue::Text(order_label)),
        ("n", PluginValue::Int(values.len() as i64)),
        ("backend", PluginValue::Text("nalgebra".into())),
    ]))
}

pub(crate) fn handle_transpose(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &[])?;
    let a = numeric_matrix(arg(args, 0, "a")?, "transpose")?;
    let a_na = to_nalgebra(&a);
    let result = a_na.transpose();
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("optimal".into())),
        ("matrix", matrix_value(&from_nalgebra(&result))),
        ("n_rows", PluginValue::Int(result.nrows() as i64)),
        ("n_cols", PluginValue::Int(result.ncols() as i64)),
        ("backend", PluginValue::Text("nalgebra".into())),
    ]))
}

pub(crate) fn handle_trace(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &[])?;
    let a = numeric_matrix(arg(args, 0, "a")?, "trace")?;
    require_square(&a, "trace")?;
    let a_na = to_nalgebra(&a);
    let trace: f64 = (0..a_na.nrows()).map(|index| a_na[(index, index)]).sum();
    if !trace.is_finite() {
        return Err("trace: result is not finite".into());
    }
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("optimal".into())),
        ("trace", PluginValue::Float(trace)),
        ("n", PluginValue::Int(a_na.nrows() as i64)),
        ("backend", PluginValue::Text("nalgebra".into())),
    ]))
}

pub(crate) fn handle_outer(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &[])?;
    let a = numeric_vec(arg(args, 0, "a")?, "outer a")?;
    let b = numeric_vec(arg(args, 1, "b")?, "outer b")?;
    let a_na = DVector::from_vec(a);
    let b_na = DVector::from_vec(b);
    let result = &a_na * b_na.transpose();
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("optimal".into())),
        ("matrix", matrix_value(&from_nalgebra(&result))),
        ("n_rows", PluginValue::Int(result.nrows() as i64)),
        ("n_cols", PluginValue::Int(result.ncols() as i64)),
        ("backend", PluginValue::Text("nalgebra".into())),
    ]))
}

pub(crate) fn handle_diag(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &[])?;
    let values = numeric_vec(arg(args, 0, "d")?, "diag")?;
    let vector = DVector::from_vec(values);
    let result = DMatrix::from_diagonal(&vector);
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("optimal".into())),
        ("matrix", matrix_value(&from_nalgebra(&result))),
        ("n", PluginValue::Int(result.nrows() as i64)),
        ("backend", PluginValue::Text("nalgebra".into())),
    ]))
}
