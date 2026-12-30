use super::*;
use arrow::array::{Int64Array, StringArray};

fn string_vec(value: &PluginValue, name: &str) -> Result<Vec<String>, PluginError> {
    if let PluginValue::Dict(map) = value {
        if let Some(inner) = map.get("values") {
            return string_vec(inner, name);
        }
    }
    match value {
        PluginValue::Array(array) => {
            if let Some(values) = array.as_any().downcast_ref::<StringArray>() {
                Ok(values
                    .iter()
                    .map(|value| value.unwrap_or("").to_string())
                    .collect())
            } else {
                Err(PluginError::new(format!("{name} must be strings")))
            }
        }
        PluginValue::List(items) => items
            .iter()
            .map(|item| {
                item.as_str()
                    .map(str::to_string)
                    .ok_or_else(|| PluginError::new(format!("{name} must be strings")))
            })
            .collect(),
        _ => Err(PluginError::new(format!("{name} must be a string array"))),
    }
}

fn columns_arg(value: &PluginValue, name: &str) -> Result<Vec<Vec<f64>>, PluginError> {
    match value {
        PluginValue::Table(table) => Ok(table
            .to_f64_columns()
            .map_err(|error| PluginError::new(format!("{name}: {error}")))?
            .into_iter()
            .map(|(_, values)| values)
            .collect()),
        PluginValue::List(items) => items.iter().map(|item| numeric_vec(item, name)).collect(),
        _ => Err(PluginError::new(format!(
            "{name}: expected a table or list of numeric columns"
        ))),
    }
}

fn round_to(value: f64, digits: i32) -> f64 {
    if !value.is_finite() {
        return value;
    }
    let scale = 10.0_f64.powi(digits);
    (value * scale).round() / scale
}

fn covariance_window(
    data: &[Vec<f64>],
    start: usize,
    window_len: usize,
    ewma_w: &[f64],
    annualization: f64,
) -> (Array2<f64>, Array2<f64>) {
    let n_assets = data.len();
    let mut sample_means = vec![0.0; n_assets];
    let mut ewma_means = vec![0.0; n_assets];
    for i in 0..n_assets {
        let mut s = 0.0;
        let mut e = 0.0;
        for k in 0..window_len {
            let v = data[i][start + k];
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
                let vi = data[i][start + k];
                let vj = data[j][start + k];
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
    (sample, ewma)
}

fn rolling_mu(
    data: &[Vec<f64>],
    benchmark: &[f64],
    risk_free: &[f64],
    start: usize,
    window_len: usize,
    rf_form: f64,
    erp: f64,
    mode: &str,
) -> Result<Vec<f64>, PluginError> {
    let mut expected = Vec::with_capacity(data.len());
    if mode == "capm" {
        let market_excess: Vec<f64> = (0..window_len)
            .map(|k| benchmark[start + k] - risk_free[start + k])
            .collect();
        let market_mean = market_excess.iter().sum::<f64>() / window_len as f64;
        let market_ss: f64 = market_excess
            .iter()
            .map(|value| (value - market_mean).powi(2))
            .sum();
        if market_ss <= 1e-30 {
            return Err(PluginError::new(
                "walk_forward_markowitz: market excess return window has zero variance",
            ));
        }
        for asset in data {
            let mut asset_mean = 0.0;
            for k in 0..window_len {
                asset_mean += asset[start + k] - risk_free[start + k];
            }
            asset_mean /= window_len as f64;
            let mut covariance = 0.0;
            for k in 0..window_len {
                let asset_ex = asset[start + k] - risk_free[start + k];
                covariance += (asset_ex - asset_mean) * (market_excess[k] - market_mean);
            }
            expected.push(rf_form + (covariance / market_ss) * erp);
        }
    } else if mode == "historical" {
        for asset in data {
            let sum: f64 = asset[start..start + window_len].iter().sum();
            expected.push((sum / window_len as f64) * 252.0);
        }
    } else {
        return Err(PluginError::new(format!(
            "walk_forward_markowitz: unknown mode '{mode}'"
        )));
    }
    Ok(expected)
}

fn step_weights(weights: &[f64], data: &[Vec<f64>], t: usize) -> (f64, Vec<f64>) {
    let n = weights.len();
    let mut growth = Vec::with_capacity(n);
    let mut gross = 0.0;
    for i in 0..n {
        let g = data[i][t].exp();
        growth.push(g);
        gross += weights[i] * g;
    }
    let next = (0..n)
        .map(|i| weights[i] * growth[i] / gross)
        .collect::<Vec<_>>();
    (gross.ln(), next)
}

fn turnover(new: &[f64], old: &[f64]) -> f64 {
    let sum: f64 = new.iter().zip(old.iter()).map(|(a, b)| (a - b).abs()).sum();
    0.5 * sum
}

fn count_pos(weights: &[f64]) -> i64 {
    weights.iter().filter(|&&w| w > 1e-10).count() as i64
}

fn string_col(name: &str, values: &[String]) -> Result<(String, ArrayRef), PluginError> {
    Ok((
        name.to_string(),
        Arc::new(StringArray::from(values.to_vec())) as ArrayRef,
    ))
}

fn float_col(name: &str, values: &[f64]) -> Result<(String, ArrayRef), PluginError> {
    Ok((
        name.to_string(),
        Arc::new(Float64Array::from(values.to_vec())) as ArrayRef,
    ))
}

fn int_col(name: &str, values: &[i64]) -> Result<(String, ArrayRef), PluginError> {
    Ok((
        name.to_string(),
        Arc::new(Int64Array::from(values.to_vec())) as ArrayRef,
    ))
}

fn make_table(columns: Vec<(String, ArrayRef)>) -> Result<PluginTable, PluginError> {
    PluginTable::try_new(columns).map_err(|error| PluginError::new(error.to_string()))
}

pub(super) fn handle_walk_forward_markowitz(
    args: &[PluginValue],
) -> Result<PluginValue, PluginError> {
    let data = columns_arg(arg(args, 0, "returns")?, "returns")?;
    if data.is_empty() {
        return Err(PluginError::new("walk_forward_markowitz: empty returns"));
    }
    let benchmark = numeric_vec(arg(args, 1, "benchmark")?, "benchmark")?;
    let rf_daily = numeric_vec(arg(args, 2, "risk_free_daily")?, "risk_free_daily")?;
    let rf_pct = numeric_vec(arg(args, 3, "risk_free_pct")?, "risk_free_pct")?;
    let dates = string_vec(arg(args, 4, "dates")?, "dates")?;
    let assets = string_vec(arg(args, 5, "assets")?, "assets")?;
    let win_len = arg(args, 6, "window_len")?
        .as_i64()
        .ok_or_else(|| PluginError::new("walk_forward_markowitz: window_len must be integer"))?
        .max(1) as usize;
    let rebal_months = arg(args, 7, "rebalance_months")?
        .as_i64()
        .ok_or_else(|| {
            PluginError::new("walk_forward_markowitz: rebalance_months must be integer")
        })?
        .max(1) as usize;
    let cost_bps = arg(args, 8, "transaction_cost_bps")?
        .as_f64()
        .ok_or_else(|| PluginError::new("walk_forward_markowitz: cost must be numeric"))?
        .max(0.0);
    let ewma_lambda = arg(args, 9, "ewma_lambda")?
        .as_f64()
        .ok_or_else(|| PluginError::new("walk_forward_markowitz: ewma_lambda must be numeric"))?;
    if !(0.0..1.0).contains(&ewma_lambda) {
        return Err(PluginError::new(
            "walk_forward_markowitz: ewma_lambda must be in [0, 1)",
        ));
    }
    let mode = arg(args, 10, "expected_return_mode")?
        .as_str()
        .ok_or_else(|| PluginError::new("walk_forward_markowitz: mode must be text"))?
        .to_lowercase();
    let erp_annual = arg(args, 11, "erp")?
        .as_f64()
        .ok_or_else(|| PluginError::new("walk_forward_markowitz: erp must be numeric"))?;
    let cardinality_rule = arg(args, 12, "cardinality_rule")?
        .as_str()
        .ok_or_else(|| PluginError::new("walk_forward_markowitz: cardinality_rule must be text"))?
        .to_lowercase();
    let te_target_pct = arg(args, 13, "te_target_pct")?
        .as_f64()
        .ok_or_else(|| PluginError::new("walk_forward_markowitz: te_target_pct must be numeric"))?;
    let max_positions = arg(args, 14, "max_positions")?
        .as_i64()
        .ok_or_else(|| PluginError::new("walk_forward_markowitz: max_positions must be integer"))?
        .max(1) as usize;
    let rf_annual = arg(args, 15, "rf_annual")?
        .as_f64()
        .ok_or_else(|| PluginError::new("walk_forward_markowitz: rf_annual must be numeric"))?;
    let market_ticker = match args.get(16) {
        Some(value) => value.as_str().unwrap_or("SPY").to_string(),
        None => "SPY".to_string(),
    };

    let n_obs = data[0].len();
    if data.iter().any(|column| column.len() != n_obs)
        || benchmark.len() != n_obs
        || rf_daily.len() != n_obs
        || rf_pct.len() != n_obs
        || dates.len() != n_obs
    {
        return Err(PluginError::new(
            "walk_forward_markowitz: all series and dates must have the same length",
        ));
    }
    let n_assets = data.len();
    if assets.len() != n_assets {
        return Err(PluginError::new(format!(
            "walk_forward_markowitz: assets has {} names for {n_assets} return columns",
            assets.len()
        )));
    }
    if n_obs <= win_len {
        return Err(PluginError::new(
            "walk_forward_markowitz: not enough observations for the estimation window",
        ));
    }

    let mut raw = vec![0.0; win_len];
    let mut current = 1.0;
    let mut decay_sum = 0.0;
    for weight in raw.iter_mut() {
        *weight = current;
        decay_sum += current;
        current *= ewma_lambda;
    }
    let mut ewma_w = vec![0.0; win_len];
    for k in 0..win_len {
        ewma_w[k] = raw[win_len - 1 - k] / decay_sum;
    }

    let mut rebal_idx = Vec::new();
    let mut month_count: i64 = -1;
    let mut month_mark = String::new();
    for (t, date) in dates.iter().enumerate() {
        let month = &date[..date.len().min(7)];
        if t == 0 || month != month_mark {
            month_count += 1;
            month_mark = month.to_string();
            if t >= win_len && month_count as usize % rebal_months == 0 {
                rebal_idx.push(t);
            }
        }
    }
    let eval_start = rebal_idx.first().copied().unwrap_or(n_obs - 1);

    let strategy_names = [
        "Dynamic EWMA Max Sharpe",
        "Dynamic Sample Max Sharpe",
        "Equal Weight",
        "Market Benchmark",
    ];
    let mut w_ewma = Vec::new();
    let mut w_sample = Vec::new();
    let mut w_equal = Vec::new();
    let mut last_w_ewma = Vec::new();
    let mut last_w_sample = Vec::new();
    let mut last_w_equal = Vec::new();
    let mut first_reb = true;
    let mut rb_ptr = 0usize;
    let mut total_turn = [0.0f64; 3];
    let mut total_cost = [0.0f64; 3];
    let mut n_turn = [0i64; 3];
    let mut ret_series = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];

    let mut perf_date = Vec::new();
    let mut perf_strategy = Vec::new();
    let mut perf_wealth = Vec::new();
    let mut wh_date = Vec::new();
    let mut wh_strategy = Vec::new();
    let mut wh_ticker = Vec::new();
    let mut wh_weight = Vec::new();
    let mut rl_date = Vec::new();
    let mut rl_strategy = Vec::new();
    let mut rl_npos = Vec::new();
    let mut rl_turn = Vec::new();
    let mut rl_cost = Vec::new();
    let mut rl_fret = Vec::new();
    let mut rl_fvol = Vec::new();

    let mut wealth = [1.0f64; 4];

    for t in eval_start..n_obs {
        let mut cost = [0.0f64; 3];
        let rebal_now = rb_ptr < rebal_idx.len() && rebal_idx[rb_ptr] == t;
        if rebal_now {
            let ws = t - win_len;
            let rf_form = rf_pct[t - 1] / 100.0;
            let mu = rolling_mu(
                &data, &benchmark, &rf_daily, ws, win_len, rf_form, erp_annual, &mode,
            )?;
            let (cov_sample, cov_ewma) = covariance_window(&data, ws, win_len, &ewma_w, 252.0);
            let mu_arr = Array1::from(mu);
            let res_ewma = Markowitz::max_sharpe(&mu_arr, &cov_ewma, rf_form)
                .map_err(|error| PluginError::new(format!("max Sharpe EWMA failed: {error}")))?;
            let res_sample = Markowitz::max_sharpe(&mu_arr, &cov_sample, rf_form)
                .map_err(|error| PluginError::new(format!("max Sharpe sample failed: {error}")))?;
            let mut new_ewma = res_ewma.weights.clone();
            let mut new_sample = res_sample.weights.clone();
            let f_ret_ewma = res_ewma.expected_return.unwrap_or(f64::NAN);
            let f_vol_ewma = res_ewma.volatility;
            let f_ret_sample = res_sample.expected_return.unwrap_or(f64::NAN);
            let f_vol_sample = res_sample.volatility;
            if cardinality_rule == "tracking_error" {
                let pr_ewma = Markowitz::prune_by_tracking_error(
                    &new_ewma,
                    &cov_ewma,
                    max_positions,
                    te_target_pct / 100.0,
                )
                .map_err(|error| PluginError::new(format!("cardinality prune failed: {error}")))?;
                new_ewma = pr_ewma.weights;
                let pr_sample = Markowitz::prune_by_tracking_error(
                    &new_sample,
                    &cov_sample,
                    max_positions,
                    te_target_pct / 100.0,
                )
                .map_err(|error| PluginError::new(format!("cardinality prune failed: {error}")))?;
                new_sample = pr_sample.weights;
            }
            let new_ewma = new_ewma.to_vec();
            let new_sample = new_sample.to_vec();
            let new_equal = vec![1.0 / n_assets as f64; n_assets];
            let mut turn = [0.0f64; 3];
            if first_reb {
                first_reb = false;
                w_ewma = new_ewma.clone();
                w_sample = new_sample.clone();
                w_equal = new_equal.clone();
            } else {
                turn[0] = turnover(&new_ewma, &w_ewma);
                turn[1] = turnover(&new_sample, &w_sample);
                turn[2] = turnover(&new_equal, &w_equal);
                for s in 0..3 {
                    cost[s] = turn[s] * cost_bps / 10000.0;
                    total_turn[s] += turn[s];
                    total_cost[s] += cost[s];
                    n_turn[s] += 1;
                }
                w_ewma = new_ewma.clone();
                w_sample = new_sample.clone();
                w_equal = new_equal.clone();
            }
            last_w_ewma = new_ewma.clone();
            last_w_sample = new_sample.clone();
            last_w_equal = new_equal.clone();
            for i in 0..n_assets {
                for (name, weights) in [
                    ("Dynamic EWMA", &w_ewma),
                    ("Dynamic Sample", &w_sample),
                    ("Equal Weight", &w_equal),
                ] {
                    wh_date.push(dates[t].clone());
                    wh_strategy.push(name.to_string());
                    wh_ticker.push(assets[i].clone());
                    wh_weight.push(round_to(weights[i] * 100.0, 4));
                }
            }
            for (s, name) in ["Dynamic EWMA", "Dynamic Sample", "Equal Weight"]
                .iter()
                .enumerate()
            {
                rl_date.push(dates[t].clone());
                rl_strategy.push((*name).to_string());
                rl_npos.push(count_pos(match s {
                    0 => &w_ewma,
                    1 => &w_sample,
                    _ => &w_equal,
                }));
                rl_turn.push(round_to(turn[s] * 100.0, 4));
                rl_cost.push(round_to(cost[s] * 100.0, 4));
                let (fret, fvol) = match s {
                    0 => (f_ret_ewma, f_vol_ewma),
                    1 => (f_ret_sample, f_vol_sample),
                    _ => (0.0, 0.0),
                };
                rl_fret.push(round_to(fret * 100.0, 4));
                rl_fvol.push(round_to(fvol * 100.0, 4));
            }
            rb_ptr += 1;
        }
        let (log_ret, next_w) = step_weights(&w_ewma, &data, t);
        let r_ewma = log_ret - cost[0];
        w_ewma = next_w;
        let (log_ret, next_w) = step_weights(&w_sample, &data, t);
        let r_sample = log_ret - cost[1];
        w_sample = next_w;
        let (log_ret, next_w) = step_weights(&w_equal, &data, t);
        let r_equal = log_ret - cost[2];
        w_equal = next_w;
        let r_bm = benchmark[t];
        ret_series[0].push(r_ewma);
        ret_series[1].push(r_sample);
        ret_series[2].push(r_equal);
        ret_series[3].push(r_bm);
        wealth[0] *= r_ewma.exp();
        wealth[1] *= r_sample.exp();
        wealth[2] *= r_equal.exp();
        wealth[3] *= r_bm.exp();
        if (t - eval_start) % 5 == 0 || t == n_obs - 1 {
            for (s, name) in strategy_names.iter().enumerate() {
                perf_date.push(dates[t].clone());
                perf_strategy.push((*name).to_string());
                perf_wealth.push(round_to(wealth[s], 6));
            }
        }
    }

    let performance = make_table(vec![
        string_col("date", &perf_date)?,
        string_col("strategy", &perf_strategy)?,
        float_col("wealth", &perf_wealth)?,
    ])?;

    let mut sum_strategy = Vec::new();
    let mut sum_ret = Vec::new();
    let mut sum_vol = Vec::new();
    let mut sum_sharpe = Vec::new();
    let mut sum_var = Vec::new();
    let mut sum_cvar = Vec::new();
    let mut sum_mdd = Vec::new();
    let mut sum_turn = Vec::new();
    let mut sum_cost = Vec::new();
    let mut sum_obs = Vec::new();
    let mut sum_start = Vec::new();
    let mut sum_end = Vec::new();
    let mut sum_rf = Vec::new();
    let total_turn_list = [total_turn[0], total_turn[1], total_turn[2], 0.0];
    let total_cost_list = [total_cost[0], total_cost[1], total_cost[2], 0.0];
    let turn_count_list = [n_turn[0], n_turn[1], n_turn[2], 0];
    for s in 0..4 {
        let rk = PortfolioRisk::from_returns(
            &Array1::from(ret_series[s].clone()),
            rf_annual,
            252.0,
            0.95,
        )
        .map_err(|error| PluginError::new(format!("portfolio risk failed: {error}")))?;
        let avg_turn = if turn_count_list[s] > 0 {
            total_turn_list[s] / turn_count_list[s] as f64 * 100.0
        } else {
            0.0
        };
        sum_strategy.push(strategy_names[s].to_string());
        sum_ret.push(round_to(rk.annualized_return * 100.0, 4));
        sum_vol.push(round_to(rk.volatility * 100.0, 4));
        sum_sharpe.push(round_to(rk.sharpe_ratio, 4));
        sum_var.push(round_to(rk.var * 100.0, 4));
        sum_cvar.push(round_to(rk.cvar * 100.0, 4));
        sum_mdd.push(round_to(rk.max_drawdown * 100.0, 4));
        sum_turn.push(round_to(avg_turn, 4));
        sum_cost.push(round_to(total_cost_list[s] * 100.0, 4));
        sum_obs.push(ret_series[s].len() as i64);
        sum_start.push(dates[eval_start].clone());
        sum_end.push(dates[n_obs - 1].clone());
        sum_rf.push(round_to(rf_annual * 100.0, 4));
    }
    let summary = make_table(vec![
        string_col("strategy", &sum_strategy)?,
        float_col("ann_return_pct", &sum_ret)?,
        float_col("ann_vol_pct", &sum_vol)?,
        float_col("sharpe", &sum_sharpe)?,
        float_col("var_95_daily_pct", &sum_var)?,
        float_col("cvar_95_daily_pct", &sum_cvar)?,
        float_col("max_drawdown_pct", &sum_mdd)?,
        float_col("avg_turnover_pct", &sum_turn)?,
        float_col("total_cost_pct", &sum_cost)?,
        int_col("observations", &sum_obs)?,
        string_col("start_date", &sum_start)?,
        string_col("end_date", &sum_end)?,
        float_col("rf_annual_pct", &sum_rf)?,
    ])?;

    let weights_history = make_table(vec![
        string_col("date", &wh_date)?,
        string_col("strategy", &wh_strategy)?,
        string_col("ticker", &wh_ticker)?,
        float_col("weight_pct", &wh_weight)?,
    ])?;
    let rebalance_log = make_table(vec![
        string_col("date", &rl_date)?,
        string_col("strategy", &rl_strategy)?,
        int_col("n_positions", &rl_npos)?,
        float_col("turnover_pct", &rl_turn)?,
        float_col("cost_pct", &rl_cost)?,
        float_col("forecast_return_pct", &rl_fret)?,
        float_col("forecast_vol_pct", &rl_fvol)?,
    ])?;

    let latest_ewma_pct: Vec<f64> = last_w_ewma
        .iter()
        .map(|value| round_to(value * 100.0, 4))
        .collect();
    let latest_sample_pct: Vec<f64> = last_w_sample
        .iter()
        .map(|value| round_to(value * 100.0, 4))
        .collect();
    let latest_equal_pct: Vec<f64> = last_w_equal
        .iter()
        .map(|value| round_to(value * 100.0, 4))
        .collect();
    let latest_weights = make_table(vec![
        string_col("ticker", &assets)?,
        float_col("dynamic_ewma_pct", &latest_ewma_pct)?,
        float_col("dynamic_sample_pct", &latest_sample_pct)?,
        float_col("equal_weight_pct", &latest_equal_pct)?,
    ])?;

    let mut report = String::from(
        "Dynamic walk-forward Markowitz (P-quant time-series integration, Frenchrs plugin)",
    );
    report.push_str(&format!("\nUniverse: {}", assets.join(", ")));
    report.push_str(&format!(
        "\nUniverse type: fixed ex-ante | market benchmark: {market_ticker}"
    ));
    report.push_str(&format!(
        "\nWindow: {} trading days | rebalance every {} month(s) | cost {:.1} bps | EWMA lambda {:.2}",
        win_len, rebal_months, cost_bps, ewma_lambda
    ));
    report.push_str(&format!(
        "\nExpected return mode: {} | ERP {:.2}%",
        mode,
        erp_annual * 100.0
    ));
    report.push_str(&format!(
        "\nData: {} daily observations ({} to {})",
        n_obs,
        dates[0],
        dates[n_obs - 1]
    ));
    report.push_str(&format!(
        "\nOut-of-sample evaluation: {} to {} ({} daily observations)",
        dates[eval_start],
        dates[n_obs - 1],
        ret_series[0].len()
    ));
    for s in 0..4 {
        report.push_str(&format!(
            "\n{} | return {:.2}% | vol {:.2}% | Sharpe {:.2} | MDD {:.2}% | avg turnover {:.2}% | cost {:.2}%",
            sum_strategy[s],
            sum_ret[s],
            sum_vol[s],
            sum_sharpe[s],
            sum_mdd[s],
            sum_turn[s],
            sum_cost[s]
        ));
    }

    Ok(PluginValue::dict(vec![
        ("performance", PluginValue::Table(performance)),
        ("summary", PluginValue::Table(summary)),
        ("weights_history", PluginValue::Table(weights_history)),
        ("rebalance_log", PluginValue::Table(rebalance_log)),
        ("latest_weights", PluginValue::Table(latest_weights)),
        ("report", PluginValue::Text(report)),
    ]))
}
