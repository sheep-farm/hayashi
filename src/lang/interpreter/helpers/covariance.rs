// ── Resolução de covariância ──────────────────────────────────────────────────
use super::super::*;
use std::sync::Arc;

/// Filters DataFrame by numeric mask (values != 0 are kept).
pub(in crate::lang::interpreter) fn filter_df_by_mask(
    df: &DataFrame,
    mask: &[f64],
) -> Result<Arc<DataFrame>> {
    let keep: Vec<usize> = mask
        .iter()
        .enumerate()
        .filter(|(_, &m)| m != 0.0)
        .map(|(i, _)| i)
        .collect();
    df.iloc(Some(&keep), None)
        .map(Arc::new)
        .map_err(|e| HayashiError::Runtime(e.to_string()))
}

/// Sorts a DataFrame by a single column (ascending).
pub(in crate::lang::interpreter) fn sort_df_by(df: &DataFrame, col: &str) -> Result<DataFrame> {
    use hay_data::Column;
    let n = df.n_rows();

    let mut idx: Vec<usize> = (0..n).collect();
    match df.get_column(col) {
        Ok(Column::Float(arr)) => {
            let v = arr.to_vec();
            idx.sort_by(|&a, &b| nan_last_cmp(&v[a], &v[b]));
        }
        Ok(Column::Int(arr)) => {
            let v: Vec<f64> = arr.iter().map(|&x| x as f64).collect();
            idx.sort_by(|&a, &b| nan_last_cmp(&v[a], &v[b]));
        }
        _ => {
            if let Ok(arr) = df.get_string(col) {
                let v = arr.to_vec();
                idx.sort_by(|&a, &b| v[a].cmp(&v[b]));
            } else {
                return Err(HayashiError::Runtime(format!("column '{col}' not found")));
            }
        }
    }

    let mut builder = DataFrame::builder();
    for name in &df.column_names() {
        match df.get_column(name) {
            Ok(Column::Float(arr)) => {
                builder = builder.add_column(name, idx.iter().map(|&i| arr[i]).collect::<Vec<_>>());
            }
            Ok(Column::Int(arr)) => {
                builder = builder
                    .add_column(name, idx.iter().map(|&i| arr[i] as f64).collect::<Vec<_>>());
            }
            _ => {
                if let Ok(arr) = df.get_string(name) {
                    let v = arr.to_vec();
                    builder = builder.add_string(name, idx.iter().map(|&i| v[i].clone()).collect());
                }
            }
        }
    }
    builder
        .build()
        .map_err(|e| HayashiError::Runtime(e.to_string()))
}
