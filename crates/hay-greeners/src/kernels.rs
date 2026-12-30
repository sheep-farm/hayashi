use super::*;

fn columns_arg(value: &PluginValue, name: &str) -> Result<Vec<Vec<f64>>, PluginError> {
    match value {
        PluginValue::Table(table) => Ok(table
            .to_f64_columns()?
            .into_iter()
            .map(|(_, values)| values)
            .collect()),
        PluginValue::List(items) => items
            .iter()
            .map(|item| plugin_value_f64_vec(item, name))
            .collect(),
        _ => Err(PluginError::new(format!(
            "{name}: expected a table or list of numeric columns"
        ))),
    }
}

fn nested_columns(matrix: &Array2<f64>) -> PluginValue {
    PluginValue::List(
        (0..matrix.ncols())
            .map(|column| PluginValue::float_array(matrix.column(column).to_vec()))
            .collect(),
    )
}

pub(super) fn handle_rolling_covariance(args: &[PluginValue]) -> Result<PluginValue, PluginError> {
    let data = columns_arg(arg(args, 0, "data")?, "data")?;
    if data.is_empty() {
        return Err(PluginError::new("rolling_covariance: empty data"));
    }
    let window_start = arg(args, 1, "window_start")?
        .as_i64()
        .ok_or_else(|| PluginError::new("rolling_covariance: window_start must be integer"))?
        .max(0) as usize;
    let window_len = arg(args, 2, "window_len")?
        .as_i64()
        .ok_or_else(|| PluginError::new("rolling_covariance: window_len must be integer"))?
        .max(0) as usize;
    let lambda = match args.get(3) {
        Some(value) if !matches!(value, PluginValue::Nil) => value
            .as_f64()
            .ok_or_else(|| PluginError::new("rolling_covariance: lambda must be numeric"))?,
        _ => 0.94,
    };
    let annualization = match args.get(4) {
        Some(value) if !matches!(value, PluginValue::Nil) => value
            .as_f64()
            .ok_or_else(|| PluginError::new("rolling_covariance: annualization must be numeric"))?,
        _ => 252.0,
    };
    if !(0.0..1.0).contains(&lambda) {
        return Err(PluginError::new(
            "rolling_covariance: lambda must be in [0, 1)",
        ));
    }
    let n_obs = data[0].len();
    if data.iter().any(|column| column.len() != n_obs) {
        return Err(PluginError::new(
            "rolling_covariance: all series must have the same length",
        ));
    }
    if window_len == 0 || window_start + window_len > n_obs {
        return Err(PluginError::new(format!(
            "rolling_covariance: invalid window start={window_start} len={window_len} for n_obs={n_obs}"
        )));
    }
    let n_assets = data.len();
    let panel = Array2::from_shape_fn((n_obs, n_assets), |(t, asset)| data[asset][t]);
    let sample = greeners::covariance::CovarianceEstimator::sample_window(
        &panel,
        window_start,
        window_len,
        annualization,
    )
    .map_err(|error| PluginError::new(format!("rolling_covariance sample: {error}")))?;
    let ewma = greeners::covariance::CovarianceEstimator::ewma_window(
        &panel,
        window_start,
        window_len,
        lambda,
        annualization,
    )
    .map_err(|error| PluginError::new(format!("rolling_covariance ewma: {error}")))?;
    Ok(PluginValue::dict(vec![
        ("sample", nested_columns(&sample)),
        ("ewma", nested_columns(&ewma)),
        ("n_assets", PluginValue::Int(n_assets as i64)),
        ("n_obs", PluginValue::Int(window_len as i64)),
    ]))
}
