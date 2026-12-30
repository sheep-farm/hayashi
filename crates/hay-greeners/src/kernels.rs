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
    // Normalized EWMA weights, oldest observation first (matches project scripts).
    let mut raw = vec![0.0; window_len];
    let mut current = 1.0;
    let mut sum = 0.0;
    for weight in raw.iter_mut() {
        *weight = current;
        sum += current;
        current *= lambda;
    }
    let mut ewma_w = vec![0.0; window_len];
    for k in 0..window_len {
        ewma_w[k] = raw[window_len - 1 - k] / sum;
    }
    let mut sample_means = vec![0.0; n_assets];
    let mut ewma_means = vec![0.0; n_assets];
    for i in 0..n_assets {
        let mut s = 0.0;
        let mut e = 0.0;
        for k in 0..window_len {
            let v = data[i][window_start + k];
            s += v;
            e += ewma_w[k] * v;
        }
        sample_means[i] = s / window_len as f64;
        ewma_means[i] = e;
    }
    let mut sample = Array2::<f64>::zeros((n_assets, n_assets));
    let mut ewma = Array2::<f64>::zeros((n_assets, n_assets));
    for i in 0..n_assets {
        for j in i..n_assets {
            let mut ss = 0.0;
            let mut es = 0.0;
            for k in 0..window_len {
                let vi = data[i][window_start + k];
                let vj = data[j][window_start + k];
                ss += (vi - sample_means[i]) * (vj - sample_means[j]);
                es += ewma_w[k] * (vi - ewma_means[i]) * (vj - ewma_means[j]);
            }
            let sample_cov = if window_len > 1 {
                ss / (window_len - 1) as f64 * annualization
            } else {
                f64::NAN
            };
            let ewma_cov = es * annualization;
            sample[[i, j]] = sample_cov;
            sample[[j, i]] = sample_cov;
            ewma[[i, j]] = ewma_cov;
            ewma[[j, i]] = ewma_cov;
        }
    }
    Ok(PluginValue::dict(vec![
        ("sample", nested_columns(&sample)),
        ("ewma", nested_columns(&ewma)),
        ("n_assets", PluginValue::Int(n_assets as i64)),
        ("n_obs", PluginValue::Int(window_len as i64)),
    ]))
}
