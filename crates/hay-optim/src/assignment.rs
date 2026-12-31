use crate::util::{
    arg, numeric_matrix, option_names, parse_maximize, reject_unknown_options,
    require_finite_matrix,
};
use arrow::array::{ArrayRef, Float64Array, Int64Array, StringArray};
use hay_plugin_api::{PluginTable, PluginValue};
use std::collections::BTreeMap;
use std::sync::Arc;

fn hungarian(costs: &[Vec<f64>], maximize: bool) -> Result<Vec<usize>, String> {
    let rows = costs.len();
    let cols = costs.first().map(Vec::len).unwrap_or(0);
    if rows == 0 || cols == 0 {
        return Err("assignment: cost matrix cannot be empty".into());
    }
    if rows > cols {
        return Err(format!(
            "assignment: number of rows ({rows}) must not exceed columns ({cols})"
        ));
    }

    let weight = |row: usize, col: usize| -> f64 {
        if maximize {
            -costs[row][col]
        } else {
            costs[row][col]
        }
    };

    let mut u = vec![0.0f64; rows + 1];
    let mut v = vec![0.0f64; cols + 1];
    let mut p = vec![0usize; cols + 1];
    let mut way = vec![0usize; cols + 1];

    for row in 1..=rows {
        p[0] = row;
        let mut j0 = 0usize;
        let mut minv = vec![f64::INFINITY; cols + 1];
        let mut used = vec![false; cols + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = f64::INFINITY;
            let mut j1 = 0usize;
            for j in 1..=cols {
                if !used[j] {
                    let current = weight(i0 - 1, j - 1) - u[i0] - v[j];
                    if !current.is_finite() {
                        return Err(
                            "assignment: cost arithmetic produced a non-finite value".into()
                        );
                    }
                    if current < minv[j] {
                        minv[j] = current;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            if !delta.is_finite() {
                return Err("assignment: could not find an augmenting path".into());
            }
            for j in 0..=cols {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }

    let mut assignment = vec![0usize; rows];
    for j in 1..=cols {
        if p[j] != 0 {
            assignment[p[j] - 1] = j - 1;
        }
    }
    Ok(assignment)
}

pub(crate) fn handle_assignment(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["maximize", "sense", "row_names", "col_names"])?;
    let costs = numeric_matrix(arg(args, 0, "costs")?, "costs")?;
    if costs.is_empty() || costs[0].is_empty() {
        return Err("assignment: cost matrix cannot be empty".into());
    }
    let rows = costs.len();
    let cols = costs[0].len();
    for (row_index, row) in costs.iter().enumerate() {
        if row.len() != cols {
            return Err(format!(
                "assignment: row {row_index} has {} columns, expected {cols}",
                row.len()
            ));
        }
    }
    require_finite_matrix(&costs, "costs")?;
    let maximize = parse_maximize(options, false)?;
    let row_names = option_names(options, "row_names", rows, "row_names")?;
    let col_names = option_names(options, "col_names", cols, "col_names")?;

    let assignment = hungarian(&costs, maximize)?;
    let mut objective = 0.0;
    for (row, &col) in assignment.iter().enumerate() {
        objective += costs[row][col];
    }
    let mut used = vec![false; cols];
    for &col in &assignment {
        used[col] = true;
    }
    let unassigned: Vec<i64> = (0..cols)
        .filter(|&col| !used[col])
        .map(|col| col as i64)
        .collect();

    let row_indices: Vec<i64> = (0..rows).map(|row| row as i64).collect();
    let assignment_indices: Vec<i64> = assignment.iter().map(|&col| col as i64).collect();
    let assigned_costs: Vec<f64> = (0..rows).map(|row| costs[row][assignment[row]]).collect();
    let mut columns: Vec<(String, ArrayRef)> = vec![
        (
            "row".into(),
            Arc::new(Int64Array::from(row_indices)) as ArrayRef,
        ),
        (
            "column".into(),
            Arc::new(Int64Array::from(assignment_indices.clone())) as ArrayRef,
        ),
        (
            "cost".into(),
            Arc::new(Float64Array::from(assigned_costs)) as ArrayRef,
        ),
    ];
    if let Some(row_names) = &row_names {
        columns.push((
            "row_name".into(),
            Arc::new(StringArray::from(row_names.clone())) as ArrayRef,
        ));
    }
    if let Some(col_names) = &col_names {
        let matched_names: Vec<String> = assignment
            .iter()
            .map(|&col| col_names[col].clone())
            .collect();
        columns.push((
            "col_name".into(),
            Arc::new(StringArray::from(matched_names)) as ArrayRef,
        ));
    }
    let pairs = PluginTable::try_new(columns).map_err(|error| format!("assignment: {error}"))?;

    let mut out: Vec<(&'static str, PluginValue)> = vec![
        ("status", PluginValue::Text("optimal".into())),
        ("termination", PluginValue::Text("optimal".into())),
        ("has_solution", PluginValue::Bool(true)),
        ("objective", PluginValue::Float(objective)),
        ("assignment", PluginValue::int_array(assignment_indices)),
        ("unassigned_columns", PluginValue::int_array(unassigned)),
        ("pairs", PluginValue::Table(pairs)),
        ("backend", PluginValue::Text("hungarian".into())),
        ("maximize", PluginValue::Bool(maximize)),
        ("n_rows", PluginValue::Int(rows as i64)),
        ("n_columns", PluginValue::Int(cols as i64)),
    ];
    if let Some(row_names) = row_names {
        out.push(("row_names", PluginValue::string_array(row_names)));
    }
    if let Some(col_names) = col_names {
        out.push(("col_names", PluginValue::string_array(col_names)));
    }
    Ok(PluginValue::dict(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mat_val(rows: &[&[f64]]) -> PluginValue {
        PluginValue::List(
            rows.iter()
                .map(|row| PluginValue::float_array(row.to_vec()))
                .collect(),
        )
    }

    #[test]
    fn hungarian_handles_rectangular_min_and_max() {
        let costs = vec![vec![4.0, 1.0, 3.0], vec![2.0, 0.0, 5.0]];
        assert_eq!(hungarian(&costs, false).unwrap(), vec![1, 0]);
        assert_eq!(hungarian(&costs, true).unwrap(), vec![0, 2]);
    }

    #[test]
    fn assignment_handler_reports_pairs_and_unassigned_columns() {
        let result = handle_assignment(
            &[mat_val(&[&[4.0, 1.0, 3.0], &[2.0, 0.0, 5.0]])],
            &BTreeMap::new(),
        )
        .expect("assignment should solve");
        let dict = result.as_dict().unwrap();
        assert!((dict["objective"].as_f64().unwrap() - 3.0).abs() < 1e-9);
        assert_eq!(dict["assignment"].to_f64_vec().unwrap(), vec![1.0, 0.0]);
        assert_eq!(dict["unassigned_columns"].to_f64_vec().unwrap(), vec![2.0]);
        assert_eq!(dict["pairs"].as_table().unwrap().num_rows(), 2);

        let mut options = BTreeMap::new();
        options.insert("maximize".into(), PluginValue::Bool(true));
        options.insert("row_names".into(), PluginValue::Text("A,B".into()));
        options.insert("col_names".into(), PluginValue::Text("X,Y,Z".into()));
        let result =
            handle_assignment(&[mat_val(&[&[4.0, 1.0, 3.0], &[2.0, 0.0, 5.0]])], &options).unwrap();
        let dict = result.as_dict().unwrap();
        assert!((dict["objective"].as_f64().unwrap() - 9.0).abs() < 1e-9);
        assert_eq!(dict["assignment"].to_f64_vec().unwrap(), vec![0.0, 2.0]);
    }

    #[test]
    fn assignment_rejects_more_rows_than_columns() {
        let error = handle_assignment(&[mat_val(&[&[1.0], &[2.0]])], &BTreeMap::new()).unwrap_err();
        assert!(error.contains("must not exceed columns"), "{error}");
    }
}
