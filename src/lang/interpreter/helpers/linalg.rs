use ndarray::{Array2, Axis};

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
