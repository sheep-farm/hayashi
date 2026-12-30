use hayashi_lang::lang::ast::{Expr, Opt};
use hayashi_lang::lang::dap::model_expansion;
use hayashi_lang::lang::error::{HayashiError, Result};
use hayashi_lang::lang::host_extension::HostContext;
use hayashi_lang::lang::interpreter::value::Value;
use std::collections::HashMap;
use std::sync::Arc;

pub(crate) fn vecm(
    host: &mut HostContext<'_>,
    args: &[Expr],
    opt_map: &HashMap<String, Value>,
) -> Result<Value> {
    if args.len() < 3 {
        return Err(HayashiError::Runtime(
            "vecm() requires arguments: dataframe, var1, var2, ..., lags=p, rank=r".into(),
        ));
    }

    let df = match host.eval_expr(&args[0])? {
        Value::DataFrame(d) => d,
        _ => {
            return Err(HayashiError::Type(
                "vecm(): first argument must be a DataFrame".into(),
            ))
        }
    };

    let var_names = host.resolve_var_list(&args[1..], &df)?;

    let mut plugin_options = HashMap::new();
    for key in ["lags", "rank"] {
        if let Some(value) = opt_map.get(key) {
            plugin_options.insert(key.to_string(), value.clone());
        }
    }
    let plugin_args = vec![
        Value::DataFrame(df),
        Value::List(Arc::new(var_names.into_iter().map(Value::Str).collect())),
    ];
    if let Some(value) = host.call_builtin_plugin("vecm", plugin_args, plugin_options)? {
        return Ok(value);
    }
    Err(HayashiError::Runtime(
        "vecm: no plugin registered for builtin 'vecm' (register GreenersPlugin as 'greeners')"
            .into(),
    ))
}

pub(crate) fn var(
    host: &mut HostContext<'_>,
    args: &[Expr],
    opt_map: &HashMap<String, Value>,
) -> Result<Value> {
    if args.len() < 3 {
        return Err(HayashiError::Runtime(
            "var() requires arguments: dataframe, var1, var2, ..., lags=p".into(),
        ));
    }

    let df = match host.eval_expr(&args[0])? {
        Value::DataFrame(d) => d,
        _ => {
            return Err(HayashiError::Type(
                "var(): first argument must be a DataFrame".into(),
            ))
        }
    };

    let var_names = host.resolve_var_list(&args[1..], &df)?;

    let mut plugin_options = HashMap::new();
    if let Some(value) = opt_map.get("lags") {
        plugin_options.insert("lags".into(), value.clone());
    }
    let plugin_args = vec![
        Value::DataFrame(df),
        Value::List(Arc::new(var_names.into_iter().map(Value::Str).collect())),
    ];
    if let Some(value) = host.call_builtin_plugin("var", plugin_args, plugin_options)? {
        return Ok(value);
    }
    Err(HayashiError::Runtime(
        "var: no plugin registered for builtin 'var' (register GreenersPlugin as 'greeners')"
            .into(),
    ))
}

pub(crate) fn irf(
    host: &mut HostContext<'_>,
    args: &[Expr],
    opt_map: &HashMap<String, Value>,
) -> Result<Value> {
    if args.is_empty() {
        return Err(HayashiError::Runtime("irf() requires a VAR model".into()));
    }
    let model_val = host.eval_expr(&args[0])?;
    if !matches!(&model_val, Value::Model(m) if m.type_name() == "VarResult") {
        return Err(HayashiError::Type("irf() requires a VAR model".into()));
    }
    let steps = match opt_map.get("steps") {
        Some(Value::Int(v)) => *v as usize,
        Some(Value::Float(v)) => *v as usize,
        _ => 10,
    };
    let (tensor, k, names, lags, _) =
        host.plugin_tensor_result("var", "var_irf", model_val, steps, "IRF")?;
    let sep = "─".repeat(14 + k * 12);

    println!("\nIRF — VAR({}) — {} steps", lags, steps);

    let mut h_vec = Vec::new();
    let mut impulse_vec = Vec::new();
    let mut response_vec = Vec::new();
    let mut irf_vec = Vec::new();

    for j in 0..k {
        println!("\n  Impulse: {}", names[j]);
        println!("  {sep}");
        let header: String = names
            .iter()
            .map(|n| format!("{:>12}", n))
            .collect::<Vec<_>>()
            .join("");
        println!("  {:>6}{header}", "h");
        println!("  {sep}");
        for h in 0..steps {
            let row: String = (0..k)
                .map(|i| {
                    h_vec.push((h + 1) as i64);
                    impulse_vec.push(Value::Str(names[j].clone()));
                    response_vec.push(Value::Str(names[i].clone()));
                    irf_vec.push(Value::Float(tensor[[h, i, j]]));
                    format!("{:>12.4}", tensor[[h, i, j]])
                })
                .collect::<Vec<_>>()
                .join("");
            println!("  {:>6}{row}", h + 1);
        }
        println!("  {sep}");
    }
    println!();

    let mut columns = HashMap::new();
    columns.insert(
        "h".into(),
        Value::List(Arc::new(h_vec.into_iter().map(Value::Int).collect())),
    );
    columns.insert("impulse".into(), Value::List(Arc::new(impulse_vec)));
    columns.insert("response".into(), Value::List(Arc::new(response_vec)));
    columns.insert("irf".into(), Value::List(Arc::new(irf_vec)));
    let df = host.dict_to_dataframe(&columns)?;
    Ok(Value::DataFrame(Arc::new(df)))
}

pub(crate) fn fevd(
    host: &mut HostContext<'_>,
    args: &[Expr],
    opt_map: &HashMap<String, Value>,
) -> Result<Value> {
    if args.is_empty() {
        return Err(HayashiError::Runtime("fevd() requires a VAR model".into()));
    }
    let model_val = host.eval_expr(&args[0])?;
    if !matches!(&model_val, Value::Model(m) if m.type_name() == "VarResult") {
        return Err(HayashiError::Type("fevd() requires a VAR model".into()));
    }
    let steps = match opt_map.get("steps") {
        Some(Value::Int(v)) => *v as usize,
        Some(Value::Float(v)) => *v as usize,
        _ => 10,
    };
    let (tensor, k, names, lags, _) =
        host.plugin_tensor_result("var", "var_fevd", model_val, steps, "FEVD")?;
    let col_w = names.iter().map(|n| n.len()).max().unwrap_or(8).max(8) + 2;
    let sep = "─".repeat(8 + k * col_w);

    println!(
        "\nFEVD — VAR({}) — {} steps  (% of forecast error variance)",
        lags, steps
    );

    let mut h_vec = Vec::new();
    let mut response_vec = Vec::new();
    let mut source_vec = Vec::new();
    let mut fevd_vec = Vec::new();

    for i in 0..k {
        println!("\n  Variable: {}", names[i]);
        println!("  {sep}");
        let header: String = names
            .iter()
            .map(|n| format!("{:>col_w$}", n))
            .collect::<Vec<_>>()
            .join("");
        println!("  {:>6}{header}", "h");
        println!("  {sep}");
        for h in 0..steps {
            let row: String = (0..k)
                .map(|j| {
                    h_vec.push((h + 1) as i64);
                    response_vec.push(Value::Str(names[i].clone()));
                    source_vec.push(Value::Str(names[j].clone()));
                    fevd_vec.push(Value::Float(tensor[[h, i, j]]));
                    format!("{:>col_w$.1}%", tensor[[h, i, j]] * 100.0)
                })
                .collect::<Vec<_>>()
                .join("");
            println!("  {:>6}{row}", h + 1);
        }
        println!("  {sep}");
    }
    println!();

    let mut columns = HashMap::new();
    columns.insert(
        "h".into(),
        Value::List(Arc::new(h_vec.into_iter().map(Value::Int).collect())),
    );
    columns.insert("response".into(), Value::List(Arc::new(response_vec)));
    columns.insert("source".into(), Value::List(Arc::new(source_vec)));
    columns.insert("fevd".into(), Value::List(Arc::new(fevd_vec)));
    let df = host.dict_to_dataframe(&columns)?;
    Ok(Value::DataFrame(Arc::new(df)))
}

pub(crate) fn arima(
    host: &mut HostContext<'_>,
    func: &str,
    args: &[Expr],
    opt_map: &HashMap<String, Value>,
) -> Result<Value> {
    if args.len() < 2 {
        return Err(HayashiError::Runtime(
            "arima() requires arguments: dataframe, variable, p=, d=, q=".into(),
        ));
    }

    let df = match host.eval_expr(&args[0])? {
        Value::DataFrame(d) => d,
        _ => {
            return Err(HayashiError::Type(format!(
                "{func}(): first argument must be a DataFrame"
            )))
        }
    };

    let col_name = match &args[1] {
        Expr::Var(n) | Expr::Str(n) => n.clone(),
        _ => {
            return Err(HayashiError::Type(format!(
                "{func}(): second argument must be a variable name"
            )))
        }
    };

    let mut plugin_options = HashMap::new();
    for key in ["p", "d", "q", "P", "D", "Q", "s", "method"] {
        if let Some(value) = opt_map.get(key) {
            plugin_options.insert(key.to_string(), value.clone());
        }
    }
    let plugin_args = vec![Value::DataFrame(df), Value::Str(col_name)];
    if let Some(value) = host.call_builtin_plugin(func, plugin_args, plugin_options)? {
        return Ok(value);
    }
    Err(HayashiError::Runtime(format!(
        "{func}: no plugin registered for builtin '{func}' (register GreenersPlugin as 'greeners')"
    )))
}

pub(crate) fn autoreg(
    host: &mut HostContext<'_>,
    args: &[Expr],
    opts: &[Opt],
    opt_map: &HashMap<String, Value>,
) -> Result<Value> {
    if args.len() < 2 {
        return Err(HayashiError::Runtime(
            "autoreg(df, var, lags=p, trend=\"c\"|\"ct\"|\"t\"|\"n\")".into(),
        ));
    }
    let df_name = match &args[0] {
        Expr::Var(n) => n.clone(),
        _ => {
            return Err(HayashiError::Type(
                "autoreg(): first argument must be a DataFrame".into(),
            ))
        }
    };
    let df = match host.get_value(&df_name) {
        Some(Value::DataFrame(d)) => d.clone(),
        _ => return Err(host.runtime_error(format!("'{df_name}' is not a DataFrame"))),
    };
    let df = host.maybe_filter_df(&df, opts)?;
    let col_name = match &args[1] {
        Expr::Var(n) | Expr::Str(n) => n.clone(),
        _ => {
            return Err(HayashiError::Type(
                "autoreg: second argument must be variable name".into(),
            ))
        }
    };
    let mut plugin_options = HashMap::new();
    for key in ["lags", "trend"] {
        if let Some(value) = opt_map.get(key) {
            plugin_options.insert(key.to_string(), value.clone());
        }
    }
    let plugin_args = vec![Value::DataFrame(df), Value::Str(col_name)];
    if let Some(value) = host.call_builtin_plugin("autoreg", plugin_args, plugin_options)? {
        return Ok(value);
    }
    Err(HayashiError::Runtime(
        "autoreg: no plugin registered for builtin 'autoreg' (register GreenersPlugin as 'greeners')"
            .into(),
    ))
}

pub(crate) fn ardl(
    host: &mut HostContext<'_>,
    args: &[Expr],
    opts: &[Opt],
    opt_map: &HashMap<String, Value>,
) -> Result<Value> {
    if args.len() < 2 {
        return Err(HayashiError::Runtime(
            "ardl(y ~ x1 + x2, df, lags=p, xlags=q)".into(),
        ));
    }
    let formula_ast = host.resolve_formula(&args[0])?;
    let df_name = match &args[1] {
        Expr::Var(n) => n.clone(),
        _ => {
            return Err(HayashiError::Type(
                "ardl(): second argument must be a DataFrame".into(),
            ))
        }
    };
    let df_raw = match host.get_value(&df_name) {
        Some(Value::DataFrame(d)) => d.clone(),
        _ => return Err(host.runtime_error(format!("'{df_name}' is not a DataFrame"))),
    };
    let df = host.maybe_filter_df(&df_raw, opts)?;
    let (df, g_formula, display_names) = host.prepare_formula(&formula_ast, &df)?;
    if g_formula.independents.is_empty() {
        return Err(HayashiError::Runtime(
            "ardl: formula must have at least one regressor besides intercept".into(),
        ));
    }
    let mut plugin_options = HashMap::new();
    for key in ["lags", "xlags"] {
        if let Some(value) = opt_map.get(key) {
            plugin_options.insert(key.to_string(), value.clone());
        }
    }
    plugin_options.insert(
        "terms".into(),
        Value::List(Arc::new(
            display_names.iter().cloned().map(Value::Str).collect(),
        )),
    );
    let plugin_args = vec![
        Value::DataFrame(df),
        Value::Str(g_formula.dependent.clone()),
        Value::List(Arc::new(
            g_formula
                .independents
                .iter()
                .cloned()
                .map(Value::Str)
                .collect(),
        )),
    ];
    if let Some(value) = host.call_builtin_plugin("ardl", plugin_args, plugin_options)? {
        return Ok(value);
    }
    Err(HayashiError::Runtime(
        "ardl: no plugin registered for builtin 'ardl' (register GreenersPlugin as 'greeners')"
            .into(),
    ))
}

pub(crate) fn kalman(
    host: &mut HostContext<'_>,
    args: &[Expr],
    opt_map: &HashMap<String, Value>,
) -> Result<Value> {
    if args.len() < 2 {
        return Err(HayashiError::Runtime(
            "kalman(df, var, model=\"ll\"|\"llt\", sigma_obs=s, sigma_state=s)".into(),
        ));
    }

    let df_name = match &args[0] {
        Expr::Var(n) => n.clone(),
        _ => {
            return Err(HayashiError::Type(
                "kalman(): first argument must be a DataFrame".into(),
            ))
        }
    };
    let mut df = match host.get_value(&df_name) {
        Some(Value::DataFrame(d)) => d.clone(),
        _ => return Err(host.runtime_error(format!("'{df_name}' is not a DataFrame"))),
    };

    let var_name = match &args[1] {
        Expr::Var(n) | Expr::Str(n) => n.clone(),
        _ => {
            return Err(HayashiError::Type(
                "kalman: second argument must be variable name".into(),
            ))
        }
    };

    let model_kind = match opt_map.get("model") {
        Some(Value::Str(s)) => s.clone(),
        _ => "ll".to_string(),
    };

    let y_vec: Vec<f64> = host.column_f64(&df, &var_name)?.to_vec();
    let n = y_vec.len();
    if n < 4 {
        return Err(HayashiError::Runtime(
            "kalman: series too short (minimum 4 observations)".into(),
        ));
    }

    // Estimate sigma_obs from diff(y) if not provided
    let diff_var: f64 = {
        let diffs: Vec<f64> = y_vec.windows(2).map(|w| w[1] - w[0]).collect();
        let mean = diffs.iter().sum::<f64>() / diffs.len() as f64;
        diffs.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / (diffs.len() - 1) as f64
    };
    let sigma_obs_default = (diff_var / 2.0).sqrt().max(1e-6);

    let sigma_obs = match opt_map.get("sigma_obs") {
        Some(Value::Float(v)) => *v,
        Some(Value::Int(v)) => *v as f64,
        _ => sigma_obs_default,
    };
    let sigma_state = match opt_map.get("sigma_state") {
        Some(Value::Float(v)) => *v,
        Some(Value::Int(v)) => *v as f64,
        _ => sigma_obs * 0.1,
    };
    let sigma_slope = match opt_map.get("sigma_slope") {
        Some(Value::Float(v)) => *v,
        Some(Value::Int(v)) => *v as f64,
        _ => sigma_state * 0.1,
    };

    let ss_result = match model_kind.as_str() {
        "ll" | "local_level" => {
            let plugin_args = vec![Value::DataFrame(df.clone()), Value::Str(var_name.clone())];
            if let Some(value) =
                host.call_builtin_plugin("locallevel", plugin_args, HashMap::new())?
            {
                return Ok(value);
            }
            return Err(HayashiError::Runtime(
                    "kalman (ll): no plugin registered for builtin 'locallevel' (register GreenersPlugin as 'greeners')"
                        .into(),
                ));
        }
        "llt" | "local_linear_trend" => host.call_helper(
            "state_space",
            vec![
                HostContext::f64_value_list(&y_vec),
                Value::Float(sigma_obs),
                Value::Float(sigma_state),
                Value::Float(sigma_slope),
            ],
            HashMap::from([("op".to_string(), Value::Str("llt".into()))]),
        )?,
        other => {
            return Err(HayashiError::Runtime(format!(
                "kalman(): unknown model '{other}' — use \"ll\" or \"llt\""
            )))
        }
    };
    let filtered =
        ndarray::Array1::from(HostContext::helper_vec_f64(&ss_result, "filtered_level")?);
    let smoothed =
        ndarray::Array1::from(HostContext::helper_vec_f64(&ss_result, "smoothed_level")?);
    let ss_log_likelihood = HostContext::helper_f64(&ss_result, "log_likelihood")?;

    let filt_name = format!("{var_name}_filtered");
    let smooth_name = format!("{var_name}_smoothed");

    let mut fields: Vec<(String, Value)> = vec![
        (
            "fit".into(),
            model_expansion::fit_dict(&[
                ("model_kind", Value::Str(model_kind.clone())),
                ("n", Value::Int(n as i64)),
                ("log_likelihood", Value::Float(ss_log_likelihood)),
                ("sigma_obs", Value::Float(sigma_obs)),
                ("sigma_state", Value::Float(sigma_state)),
            ]),
        ),
        (
            "filtered".into(),
            model_expansion::array1_to_series(&filt_name, &filtered),
        ),
        (
            "smoothed".into(),
            model_expansion::array1_to_series(&smooth_name, &smoothed),
        ),
    ];

    Arc::make_mut(&mut df)
        .insert(filt_name.clone(), filtered)
        .map_err(|e| HayashiError::Runtime(e.to_string()))?;
    Arc::make_mut(&mut df)
        .insert(smooth_name.clone(), smoothed)
        .map_err(|e| HayashiError::Runtime(e.to_string()))?;

    // For LLT, also add trend (slope = state 1)
    let display = if matches!(model_kind.as_str(), "llt" | "local_linear_trend") {
        let slope_filt =
            ndarray::Array1::from(HostContext::helper_vec_f64(&ss_result, "filtered_slope")?);
        let slope_smooth =
            ndarray::Array1::from(HostContext::helper_vec_f64(&ss_result, "smoothed_slope")?);
        let sf_name = format!("{var_name}_slope_filtered");
        let ss_name = format!("{var_name}_slope_smoothed");

        fields.push((
            "slope_filtered".into(),
            model_expansion::array1_to_series(&sf_name, &slope_filt),
        ));
        fields.push((
            "slope_smoothed".into(),
            model_expansion::array1_to_series(&ss_name, &slope_smooth),
        ));
        if let Some(Value::Dict(fit)) = fields.iter_mut().find(|(k, _)| k == "fit").map(|(_, v)| v)
        {
            Arc::make_mut(fit).insert("sigma_slope".into(), Value::Float(sigma_slope));
        }

        Arc::make_mut(&mut df)
            .insert(sf_name.clone(), slope_filt)
            .map_err(|e| HayashiError::Runtime(e.to_string()))?;
        Arc::make_mut(&mut df)
            .insert(ss_name.clone(), slope_smooth)
            .map_err(|e| HayashiError::Runtime(e.to_string()))?;
        format!(
                "\nKalman ({}):  T={}  loglik={:.4}  σ_obs={:.4}  σ_state={:.4}  σ_slope={:.4}\n  → {filt_name}, {smooth_name}, {sf_name}, {ss_name} added to {df_name}\n",
                model_kind, n, ss_log_likelihood, sigma_obs, sigma_state, sigma_slope
            )
    } else {
        format!(
                "\nKalman ({}):  T={}  loglik={:.4}  σ_obs={:.4}  σ_state={:.4}\n  → {filt_name}, {smooth_name} added to {df_name}\n",
                model_kind, n, ss_log_likelihood, sigma_obs, sigma_state
            )
    };

    host.set_value(&df_name, Value::DataFrame(df))?;
    let summary = format!(
        "Kalman {}: T={}, loglik={:.4}",
        model_kind, n, ss_log_likelihood
    );
    Ok(model_expansion::model_result(
        display,
        summary,
        "KalmanResult",
        fields,
    ))
}

pub(crate) fn forecast(
    host: &mut HostContext<'_>,
    args: &[Expr],
    opt_map: &HashMap<String, Value>,
) -> Result<Value> {
    if args.is_empty() {
        return Err(HayashiError::Runtime(
            "forecast() requires an ARIMA model".into(),
        ));
    }

    let model_val = host.eval_expr(&args[0])?;
    match &model_val {
        Value::Model(m) if m.type_name() == "ArimaResult" => {}
        _ => {
            return Err(HayashiError::Type(
                "forecast() requires an ARIMA model".into(),
            ))
        }
    }

    let steps = match opt_map.get("steps") {
        Some(Value::Int(v)) => *v as usize,
        Some(Value::Float(v)) => *v as usize,
        _ => 8,
    };
    let alpha = match opt_map.get("alpha") {
        Some(Value::Float(v)) => *v,
        Some(Value::Int(v)) => *v as f64,
        _ => 0.05,
    };
    let mut helper_options = HashMap::new();
    helper_options.insert("steps".into(), Value::Int(steps as i64));
    helper_options.insert("alpha".into(), Value::Float(alpha));
    let forecast_value = host
            .call_builtin_peer(
                "arima",
                "arima_forecast",
                vec![model_val],
                helper_options,
            )?
            .ok_or_else(|| {
                HayashiError::Runtime(
                    "forecast: no plugin registered for builtin 'arima' (register GreenersPlugin as 'greeners')"
                        .into(),
                )
            })?;
    let forecast_map = match forecast_value {
        Value::Dict(map) => map,
        _ => {
            return Err(HayashiError::Runtime(
                "forecast: plugin returned an unexpected value".into(),
            ))
        }
    };
    let extract_series = |key: &str| -> Result<Vec<f64>> {
        let series = forecast_map
            .get(key)
            .ok_or_else(|| HayashiError::Runtime(format!("forecast: plugin missing '{key}'")))?;
        let values: Vec<&Value> = match series {
            Value::Series(series) => series.values.iter().collect(),
            Value::List(items) => items.iter().collect(),
            _ => {
                return Err(HayashiError::Runtime(format!(
                    "forecast: plugin '{key}' has unexpected type"
                )))
            }
        };
        values
            .into_iter()
            .map(|value| match value {
                Value::Float(v) => Ok(*v),
                Value::Int(v) => Ok(*v as f64),
                _ => Err(HayashiError::Runtime(format!(
                    "forecast: plugin '{key}' contains non-numeric values"
                ))),
            })
            .collect()
    };
    let fc = extract_series("forecast")?;
    let lo = extract_series("lower")?;
    let hi = extract_series("upper")?;

    let sep = "─".repeat(52);
    println!(
        "\nForecast — {} steps ahead  (CI {}%)",
        steps,
        ((1.0 - alpha) * 100.0) as usize
    );
    println!("{sep}");
    println!(
        "{:<6} {:>12} {:>12} {:>12}",
        "h", "forecast", "lower", "upper"
    );
    println!("{sep}");
    let mut h_vec = Vec::new();
    let mut fc_vec = Vec::new();
    let mut lo_vec = Vec::new();
    let mut hi_vec = Vec::new();
    for h in 0..steps {
        println!(
            "{:<6} {:>12.4} {:>12.4} {:>12.4}",
            h + 1,
            fc[h],
            lo[h],
            hi[h]
        );
        h_vec.push((h + 1) as i64);
        fc_vec.push(Value::Float(fc[h]));
        lo_vec.push(Value::Float(lo[h]));
        hi_vec.push(Value::Float(hi[h]));
    }
    println!("{sep}");
    println!();

    let mut columns = HashMap::new();
    columns.insert(
        "h".into(),
        Value::List(Arc::new(h_vec.into_iter().map(Value::Int).collect())),
    );
    columns.insert("forecast".into(), Value::List(Arc::new(fc_vec)));
    columns.insert("lower".into(), Value::List(Arc::new(lo_vec)));
    columns.insert("upper".into(), Value::List(Arc::new(hi_vec)));
    let df = host.dict_to_dataframe(&columns)?;
    Ok(Value::DataFrame(Arc::new(df)))
}
