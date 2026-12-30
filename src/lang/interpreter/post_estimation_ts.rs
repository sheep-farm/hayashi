use super::helpers::*;
use super::*;
use crate::lang::dap::model_expansion;
use std::sync::Arc;

use crate::lang::interpreter::ols_view::OlsView;

#[cfg(feature = "timeseries")]
mod timeseries_models;

/// VECM/VAR/IRF/FEVD, ARIMA/SARIMA/AutoReg/ARDL/Kalman/forecast,
/// lincom/nlcom. Extracted from `eval_call` (see src/lang/interpreter.rs).
impl Interpreter {
    pub(super) fn eval_call_post_estimation_ts(
        &mut self,
        func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Option<Value>> {
        let result: Result<Value> = match func {
            // ── vecm ─────────────────────────────────────────────────────────
            #[cfg(feature = "timeseries")]
            "vecm" => self.eval_vecm(args, opt_map),

            // ── var ──────────────────────────────────────────────────────────
            #[cfg(feature = "timeseries")]
            "var" => self.eval_var(args, opt_map),

            // ── irf ──────────────────────────────────────────────────────────
            #[cfg(feature = "timeseries")]
            "irf" => self.eval_irf(args, opt_map),

            // ── fevd ─────────────────────────────────────────────────────────
            #[cfg(feature = "timeseries")]
            "fevd" => self.eval_fevd(args, opt_map),

            // ── arima / sarima ───────────────────────────────────────────────
            #[cfg(feature = "timeseries")]
            "arima" | "sarima" => self.eval_arima(func, args, opt_map),

            // ── autoreg ──────────────────────────────────────────────────────
            // autoreg(df, y, lags=p, trend="c")
            #[cfg(feature = "timeseries")]
            "autoreg" | "ar" => {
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
                let df = match self.env.get(&df_name) {
                    Some(Value::DataFrame(d)) => d.clone(),
                    _ => return Err(self.rt_err(format!("'{df_name}' is not a DataFrame"))),
                };
                let df = self.maybe_filter_df(&df, opts)?;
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
                if let Some(value) =
                    self.call_builtin_plugin("autoreg", plugin_args, plugin_options)?
                {
                    return Ok(Some(value));
                }
                return Err(HayashiError::Runtime(
                    "autoreg: no plugin registered for builtin 'autoreg' (register GreenersPlugin as 'greeners')"
                        .into(),
                ));
            }

            // ── ardl ─────────────────────────────────────────────────────────
            // ardl(y ~ x1 + x2, df, lags=p, xlags=q)
            #[cfg(feature = "timeseries")]
            "ardl" => {
                if args.len() < 2 {
                    return Err(HayashiError::Runtime(
                        "ardl(y ~ x1 + x2, df, lags=p, xlags=q)".into(),
                    ));
                }
                let formula_ast = self.resolve_formula(&args[0])?;
                let df_name = match &args[1] {
                    Expr::Var(n) => n.clone(),
                    _ => {
                        return Err(HayashiError::Type(
                            "ardl(): second argument must be a DataFrame".into(),
                        ))
                    }
                };
                let df_raw = match self.env.get(&df_name) {
                    Some(Value::DataFrame(d)) => d.clone(),
                    _ => return Err(self.rt_err(format!("'{df_name}' is not a DataFrame"))),
                };
                let df = self.maybe_filter_df(&df_raw, opts)?;
                let (df, g_formula, display_names) = self.prepare_formula(&formula_ast, &df)?;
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
                if let Some(value) =
                    self.call_builtin_plugin("ardl", plugin_args, plugin_options)?
                {
                    return Ok(Some(value));
                }
                return Err(HayashiError::Runtime(
                    "ardl: no plugin registered for builtin 'ardl' (register GreenersPlugin as 'greeners')"
                        .into(),
                ));
            }

            // ── kalman ───────────────────────────────────────────────────────
            // kalman(df, var, model="ll"|"llt", sigma_obs=s, sigma_state=s)
            //
            // Predefined models (State Space Form):
            //   "ll"  — Local Level:        y_t = mu_t + e_t
            //                               mu_t = mu_{t-1} + eta_t
            //   "llt" — Local Linear Trend: y_t = mu_t + e_t
            //                               mu_t = mu_{t-1} + nu_{t-1} + eta_t
            //                               nu_t = nu_{t-1} + zeta_t
            //
            // Adiciona colunas {var}_filtered e {var}_smoothed ao DataFrame.
            #[cfg(feature = "timeseries")]
            "kalman" | "kfilter" | "ssm" => {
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
                let mut df = match self.env.get(&df_name) {
                    Some(Value::DataFrame(d)) => d.clone(),
                    _ => return Err(self.rt_err(format!("'{df_name}' is not a DataFrame"))),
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

                let y_vec: Vec<f64> = get_col_f64(&df, &var_name)?.to_vec();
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
                        let plugin_args =
                            vec![Value::DataFrame(df.clone()), Value::Str(var_name.clone())];
                        if let Some(value) =
                            self.call_builtin_plugin("locallevel", plugin_args, HashMap::new())?
                        {
                            return Ok(Some(value));
                        }
                        return Err(HayashiError::Runtime(
                            "kalman (ll): no plugin registered for builtin 'locallevel' (register GreenersPlugin as 'greeners')"
                                .into(),
                        ));
                    }
                    "llt" | "local_linear_trend" => self.call_greeners_helper(
                        "state_space",
                        vec![
                            Self::f64_value_list(&y_vec),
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
                    ndarray::Array1::from(Self::helper_vec_f64(&ss_result, "filtered_level")?);
                let smoothed =
                    ndarray::Array1::from(Self::helper_vec_f64(&ss_result, "smoothed_level")?);
                let ss_log_likelihood = Self::helper_f64(&ss_result, "log_likelihood")?;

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
                        ndarray::Array1::from(Self::helper_vec_f64(&ss_result, "filtered_slope")?);
                    let slope_smooth =
                        ndarray::Array1::from(Self::helper_vec_f64(&ss_result, "smoothed_slope")?);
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
                    if let Some(Value::Dict(fit)) =
                        fields.iter_mut().find(|(k, _)| k == "fit").map(|(_, v)| v)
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

                self.env.set(&df_name, Value::DataFrame(df))?;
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

            // ── forecast ─────────────────────────────────────────────────────
            // forecast(model, steps=8)
            // forecast(model, steps=8, alpha=0.05)
            #[cfg(feature = "timeseries")]
            "forecast" | "fcast" | "predict_h" => {
                if args.is_empty() {
                    return Err(HayashiError::Runtime(
                        "forecast() requires an ARIMA model".into(),
                    ));
                }

                let model_val = self.eval_expr(&args[0])?;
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
                let forecast_value = self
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
                    let series = forecast_map.get(key).ok_or_else(|| {
                        HayashiError::Runtime(format!("forecast: plugin missing '{key}'"))
                    })?;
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
                let df = self.dict_to_dataframe(&columns)?;
                Ok(Value::DataFrame(Arc::new(df)))
            }

            // ── lincom ───────────────────────────────────────────────────────
            // lincom(model, var1=mult1, var2=mult2, ...)
            // Delegates algebra to Greeners via OlsResult::t_test(r, q, x)
            // ── nlcom: non-linear combination of coefs (delta method) ────────
            // nlcom(model, expr) — expr uses coefficient names as variables
            // Examples: nlcom(m, X1 / X2)   nlcom(m, exp(_cons))   nlcom(m, X1 * X2)
            "nlcom" => {
                if args.len() < 2 {
                    return Err(HayashiError::Runtime("nlcom(model, expression)".into()));
                }
                let model_val = self.eval_expr(&args[0])?;
                let ols = OlsView::require(&model_val, "nlcom")?;
                let names = ols.variable_names.clone();
                let params = ols.params.clone();
                let k = params.len();
                let expr = &args[1];

                // save existing variables and bind coefficients
                let mut saved: Vec<(String, Option<Value>)> = Vec::new();
                for (i, name) in names.iter().enumerate() {
                    saved.push((name.clone(), self.env.get(name).cloned()));
                    self.env.set(name, Value::Float(params[i]))?;
                }

                // avaliar g(β̂)
                let g = match self.eval_expr(expr)? {
                    Value::Float(f) => f,
                    Value::Int(i) => i as f64,
                    _ => {
                        for (name, old) in &saved {
                            match old {
                                Some(v) => {
                                    self.env.set(name, v.clone())?;
                                }
                                None => {
                                    self.env.remove(name);
                                }
                            }
                        }
                        return Err(HayashiError::Type(
                            "nlcom: expression must evaluate to a number".into(),
                        ));
                    }
                };

                // numerical gradient (central differences)
                let h = 1e-7;
                let mut grad = ndarray::Array1::<f64>::zeros(k);
                for j in 0..k {
                    let orig = params[j];
                    self.env.set(&names[j], Value::Float(orig + h))?;
                    let g_plus = match self.eval_expr(expr)? {
                        Value::Float(f) => f,
                        Value::Int(i) => i as f64,
                        _ => g,
                    };
                    self.env.set(&names[j], Value::Float(orig - h))?;
                    let g_minus = match self.eval_expr(expr)? {
                        Value::Float(f) => f,
                        Value::Int(i) => i as f64,
                        _ => g,
                    };
                    grad[j] = (g_plus - g_minus) / (2.0 * h);
                    self.env.set(&names[j], Value::Float(orig))?;
                }

                // restore variables
                for (name, old) in &saved {
                    match old {
                        Some(v) => {
                            self.env.set(name, v.clone())?;
                        }
                        None => {
                            self.env.remove(name);
                        }
                    }
                }

                // SE = sqrt(g' V g), V = σ²(X'X)⁻¹ (computed by Greeners plugin)
                let (se, t, p) = self.ols_delta_method(&ols, &grad, g)?;

                println!("\n{:=^60}", " nlcom ");
                println!("  g(β̂) = {g:.6}");
                println!("  SE    = {se:.6}   (delta method)");
                println!("  t     = {t:.4}   p = {p:.4}");
                let sig = if p < 0.01 {
                    "***"
                } else if p < 0.05 {
                    "**"
                } else if p < 0.10 {
                    "*"
                } else {
                    ""
                };
                if !sig.is_empty() {
                    println!("  {sig}");
                }
                println!("{:=^60}\n", "");
                Ok(Value::Float(g))
            }

            "lincom" => {
                if args.is_empty() {
                    return Err(HayashiError::Runtime(
                        "lincom() requires an OLS model".into(),
                    ));
                }

                let model_val = self.eval_expr(&args[0])?;
                let ols = OlsView::require(&model_val, "lincom")?;

                let var_names: Vec<String> = ols.variable_names.clone();

                let k = var_names.len();

                // monta vetor de contraste c alinhado com var_names
                // aceita "const" (Greeners) e "_cons" (Stata-compat) como aliases
                let mut c = Array1::<f64>::zeros(k);
                let mut found = false;
                for (idx, greeners_name) in var_names.iter().enumerate() {
                    let lookup = if greeners_name == "const" {
                        "_cons"
                    } else {
                        greeners_name.as_str()
                    };
                    let val = opt_map
                        .get(lookup)
                        .or_else(|| opt_map.get(greeners_name.as_str()));
                    if let Some(v) = val {
                        let mult = match v {
                            Value::Float(f) => *f,
                            Value::Int(i) => *i as f64,
                            _ => {
                                return Err(HayashiError::Type(format!(
                                    "{greeners_name}= must be numeric"
                                )))
                            }
                        };
                        c[idx] = mult;
                        found = true;
                    }
                }

                if !found {
                    let available: Vec<&str> = var_names
                        .iter()
                        .map(|n| if n == "const" { "_cons" } else { n.as_str() })
                        .collect();
                    return Err(HayashiError::Runtime(format!(
                        "no coefficients found — available: {}",
                        available.join(", ")
                    )));
                }

                // estimativa pontual c'β
                let estimate = c.dot(&ols.params);

                let (t, p) = self.ols_t_test(&ols, &c, 0.0)?;

                let se = if t.abs() > 1e-15 { estimate / t } else { 0.0 };
                let df_t = ols.df_resid as f64;
                let tc = t_critical_95(df_t);

                // readable label for the combination
                let display_name = |n: &str| {
                    if n == "const" {
                        "_cons".to_string()
                    } else {
                        n.to_string()
                    }
                };
                let expr_label: String = var_names
                    .iter()
                    .zip(c.iter())
                    .filter(|(_, &m)| m != 0.0)
                    .enumerate()
                    .map(|(i, (name, &mult))| {
                        let dname = display_name(name);
                        let term = if mult == 1.0 {
                            dname
                        } else if mult == -1.0 {
                            format!("-{dname}")
                        } else {
                            format!("{mult}*{dname}")
                        };
                        if i == 0 {
                            term
                        } else if mult < 0.0 {
                            format!(" - {}", &term[1..])
                        } else {
                            format!(" + {term}")
                        }
                    })
                    .collect();

                let sep = "─".repeat(64);
                println!("\nlincom: {expr_label}");
                println!("{sep}");
                println!(
                    "{:<12} {:>10} {:>10} {:>8} {:>10}",
                    "Estimate", "Std.Err.", "t", "df", "p"
                );
                println!("{sep}");
                println!(
                    "{:<12.6} {:>10.6} {:>10.4} {:>8.1} {:>10.4}",
                    estimate, se, t, df_t, p
                );
                println!("{sep}");
                let ci_lower = estimate - tc * se;
                let ci_upper = estimate + tc * se;
                println!("95% CI: [{:.6},  {:.6}]", ci_lower, ci_upper);
                println!();

                let mut map = HashMap::new();
                map.insert("estimate".into(), Value::Float(estimate));
                map.insert("std_err".into(), Value::Float(se));
                map.insert("t".into(), Value::Float(t));
                map.insert("df".into(), Value::Float(df_t));
                map.insert("p_value".into(), Value::Float(p));
                map.insert("ci_lower".into(), Value::Float(ci_lower));
                map.insert("ci_upper".into(), Value::Float(ci_upper));
                map.insert("expression".into(), Value::Str(expr_label));
                Ok(Value::Dict(Arc::new(map)))
            }

            _ => return Ok(None),
        };
        result.map(Some)
    }
}
