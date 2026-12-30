use ndarray::{Array2, Axis};

/// Small dense matrix inverse via Gauss-Jordan elimination with partial pivoting.
pub(in crate::lang::interpreter) fn invert_matrix(a: &Array2<f64>) -> Option<Array2<f64>> {
    let n = a.nrows();
    if n == 0 || n != a.ncols() {
        return None;
    }
    let mut aug = Array2::<f64>::zeros((n, n * 2));
    for i in 0..n {
        for j in 0..n {
            let value = a[[i, j]];
            if !value.is_finite() {
                return None;
            }
            aug[[i, j]] = value;
        }
        aug[[i, n + i]] = 1.0;
    }
    for col in 0..n {
        let pivot_row = (col..n).max_by(|&r1, &r2| {
            aug[[r1, col]]
                .abs()
                .partial_cmp(&aug[[r2, col]].abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        })?;
        if aug[[pivot_row, col]].abs() < 1e-15 {
            return None;
        }
        if pivot_row != col {
            let row1 = aug.row(col).to_owned();
            let row2 = aug.row(pivot_row).to_owned();
            aug.row_mut(col).assign(&row2);
            aug.row_mut(pivot_row).assign(&row1);
        }
        let pivot = aug[[col, col]];
        aug.row_mut(col).mapv_inplace(|v| v / pivot);
        for row in 0..n {
            if row == col {
                continue;
            }
            let factor = aug[[row, col]];
            if factor != 0.0 {
                let pivot_line = aug.row(col).to_owned();
                aug.row_mut(row).zip_mut_with(&pivot_line, |target, &p| {
                    *target -= factor * p;
                });
            }
        }
    }
    Some(aug.slice(ndarray::s![.., n..]).to_owned())
}

/// Extracts numeric columns from a DataFrame-like value in column order.
pub(in crate::lang::interpreter) fn numeric_columns_to_matrix(
    columns: &[Vec<f64>],
) -> Option<Array2<f64>> {
    let n = columns.first()?.len();
    if columns.iter().any(|c| c.len() != n) {
        return None;
    }
    let k = columns.len();
    let mut out = Array2::<f64>::zeros((n, k));
    for (j, col) in columns.iter().enumerate() {
        out.column_mut(j).assign(&ndarray::ArrayView1::from(col));
    }
    Some(out)
}

#[allow(dead_code)]
fn _axis_unused(axis: Axis) -> usize {
    axis.index()
}
