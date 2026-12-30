// ── Manipulação de DataFrame ─────────────────────────────────────────────────
use super::super::*;

/// Extracts a column as Array1<f64>; accepts Float, Int, Bool, Categorical, etc.
pub(in crate::lang::interpreter) fn get_col_f64(
    df: &DataFrame,
    name: &str,
) -> Result<ndarray::Array1<f64>> {
    let col = df
        .get_column(name)
        .map_err(|_| HayashiError::Runtime(format!("column '{name}' not found")))?;
    Ok(col.to_float())
}
