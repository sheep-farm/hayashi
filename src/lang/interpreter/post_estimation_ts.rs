use super::helpers::*;
use super::*;
use crate::lang::dap::model_expansion;
use std::sync::Arc;

use crate::lang::interpreter::ols_view::OlsView;

#[cfg(feature = "greeners-timeseries")]
mod timeseries_models;

/// margins, VECM/VAR/IRF/FEVD, ARIMA/SARIMA/AutoReg/ARDL/Kalman/forecast,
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
            // ── margins ──────────────────────────────────────────────────────
            "margins" => {
                if args.is_empty() {
                    return Err(HayashiError::Runtime(
                        "margins() requires an estimated model as an argument".into(),
                    ));
                }
                let model = self.eval_expr(&args[0])?;

                // dydx=[X1, X2] — which variables to show (lazy, column names)
                let dydx_filter: Option<Vec<String>> =
                    opts.iter()
                        .find(|o| o.name == "dydx")
                        .map(|o| match &o.value {
                            Expr::List(items) => items
                                .iter()
                                .filter_map(|e| match e {
                                    Expr::Var(n) | Expr::Str(n) => Some(n.clone()),
                                    _ => None,
                                })
                                .collect(),
                            Expr::Var(n) | Expr::Str(n) => vec![n.clone()],
                            _ => vec![],
                        });
                let show_var = |name: &str| -> bool {
                    match &dydx_filter {
                        None => name != "_cons" && name != "const",
                        Some(list) => list.iter().any(|s| s == name),
                    }
                };

                // at_X=value — fixes variable X at the given value for margins calculation
                let at_vals: HashMap<String, f64> = opt_map
                    .iter()
                    .filter_map(|(k, v)| {
                        let var = k.strip_prefix("at_")?.to_string();
                        match v {
                            Value::Float(f) => Some((var, *f)),
                            Value::Int(i) => Some((var, *i as f64)),
                            _ => None,
                        }
                    })
                    .collect();

                let sep = "─".repeat(60);
                let sep2 = "═".repeat(60);

                let mut var_vec: Vec<Value> = Vec::new();
                let mut dy_dx_vec: Vec<Value> = Vec::new();
                let mut se_vec: Vec<Value> = Vec::new();
                let mut z_vec: Vec<Value> = Vec::new();
                let mut p_vec: Vec<Value> = Vec::new();
                let mut cat_vec: Vec<Value> = Vec::new();

                match model {
                    // ── Logit / Probit ────────────────────────────────────────
                    #[cfg(feature = "greeners-glm")]
                    Value::Model(m) => {
                        let view = m.to_model_view();
                        if matches!(view.type_name.as_str(), "PoissonResult" | "NegBinResult") {
                            let x = view.x.as_ref().ok_or_else(|| {
                                HayashiError::Type(
                                    "margins: count model has no design matrix".into(),
                                )
                            })?;
                            let names: Vec<String> = if view.variable_names.is_empty() {
                                (0..view.params.len()).map(|i| format!("x{i}")).collect()
                            } else {
                                view.variable_names.clone()
                            };
                            let mut x_use = x.clone();
                            for (var, val) in &at_vals {
                                if let Some(idx) = names.iter().position(|n| n == var) {
                                    x_use = greeners::margins::Margins::with_at(&x_use, idx, *val);
                                }
                            }
                            let ame_result = greeners::margins::Margins::ame_exponential(
                                &view.params,
                                &x_use,
                                &names,
                            );
                            let at_label = if at_vals.is_empty() {
                                String::new()
                            } else {
                                format!(
                                    "  at({})",
                                    at_vals
                                        .iter()
                                        .map(|(k, v)| format!("{k}={v}"))
                                        .collect::<Vec<_>>()
                                        .join(", ")
                                )
                            };
                            let is_negbin = view.type_name == "NegBinResult";
                            println!("\n{sep2}");
                            if is_negbin {
                                println!(" Average Marginal Effects — NEG. BINOMIAL{at_label}  (dy/dx = β·μ̄)");
                            } else {
                                println!(
                                    " Average Marginal Effects — POISSON{at_label}  (dy/dx = β·μ̄)"
                                );
                            }
                            println!("{sep2}");
                            println!("{:<22} {:>14}", "Variable", "dy/dx");
                            println!("{sep}");
                            for (k_idx, name) in ame_result.variable_names.iter().enumerate() {
                                if !show_var(name) {
                                    continue;
                                }
                                let ame = ame_result.effects[k_idx];
                                println!("{:<22} {:>14.6}", name, ame);
                                var_vec.push(Value::Str(name.clone()));
                                dy_dx_vec.push(Value::Float(ame));
                                se_vec.push(Value::Float(f64::NAN));
                                z_vec.push(Value::Float(f64::NAN));
                                p_vec.push(Value::Float(f64::NAN));
                                cat_vec.push(Value::Str("".into()));
                            }
                            println!("{sep}");
                            if is_negbin {
                                let alpha = match view.fit.get("alpha") {
                                    Some(Value::Float(value)) => *value,
                                    Some(Value::Int(value)) => *value as f64,
                                    _ => f64::NAN,
                                };
                                println!("n = {}   α = {:.4}", ame_result.n_obs, alpha);
                            } else {
                                println!("n = {}", ame_result.n_obs);
                            }
                            println!("{sep2}\n");
                        } else {
                            let ordered_type = view.type_name == "OrderedResult";
                            let ordered_x = view.x.clone();
                            let ordered_slope_names: Vec<String> =
                                match view.extras.get("slope_names") {
                                    Some(Value::List(items)) => items
                                        .iter()
                                        .filter_map(|item| match item {
                                            Value::Str(name) => Some(name.clone()),
                                            _ => None,
                                        })
                                        .collect(),
                                    _ => view.variable_names.clone(),
                                };
                            let ordered_beta = view
                                .params
                                .slice(ndarray::s![..ordered_slope_names.len()])
                                .to_owned();
                            let ordered_cuts: Vec<f64> = match view.extras.get("thresholds") {
                                Some(Value::List(items)) => items
                                    .iter()
                                    .filter_map(|item| match item {
                                        Value::Float(v) => Some(*v),
                                        Value::Int(v) => Some(*v as f64),
                                        _ => None,
                                    })
                                    .collect(),
                                _ => Vec::new(),
                            };
                            let ordered_j = match view.extras.get("n_categories") {
                                Some(Value::Int(value)) => *value as usize,
                                Some(Value::Float(value)) => *value as usize,
                                _ => ordered_cuts.len() + 1,
                            };
                            let ordered_model_name = match view.extras.get("model_name") {
                                Some(Value::Str(name)) => name.clone(),
                                _ => "Ordered".to_string(),
                            };
                            if ordered_type {
                                let x = ordered_x.as_ref().ok_or_else(|| {
                                    HayashiError::Type(
                                        "margins: ordered model has no design matrix".into(),
                                    )
                                })?;
                                let n = x.nrows();
                                let beta = &ordered_beta;
                                let cuts = &ordered_cuts;
                                let j = ordered_j;
                                let model_name = ordered_model_name;
                                let is_logit = model_name.to_lowercase().contains("logit");
                                let link_pdf = |u: f64| -> f64 {
                                    if is_logit {
                                        let p = logistic(u);
                                        p * (1.0 - p)
                                    } else {
                                        norm_pdf(u)
                                    }
                                };
                                let fb: Vec<String> =
                                    (0..beta.len()).map(|i| format!("x{i}")).collect();
                                let names = if ordered_slope_names.is_empty() {
                                    &fb
                                } else {
                                    &ordered_slope_names
                                };
                                let xb: Vec<f64> = (0..n).map(|i| x.row(i).dot(beta)).collect();
                                let k = beta.len();
                                println!("\n{sep2}");
                                println!(
                                    " Average Marginal Effects — {}",
                                    model_name.to_uppercase()
                                );
                                println!(" dP(Y=j)/dx — one panel per category");
                                println!("{sep2}");
                                print!("{:<22}", "Variable");
                                for cat_j in 0..j {
                                    print!("  {:>10}", format!("P(Y={})", cat_j + 1));
                                }
                                println!();
                                println!("{sep}");
                                for k_idx in 0..k {
                                    let name = names.get(k_idx).map(String::as_str).unwrap_or("?");
                                    if name == "_cons" || name == "const" {
                                        continue;
                                    }
                                    print!("{:<22}", name);
                                    for cat_j in 0..j {
                                        let f_lo: f64 = if cat_j == 0 {
                                            0.0
                                        } else {
                                            (0..n)
                                                .map(|i| link_pdf(cuts[cat_j - 1] - xb[i]))
                                                .sum::<f64>()
                                                / n as f64
                                        };
                                        let f_hi: f64 = if cat_j == j - 1 {
                                            0.0
                                        } else {
                                            (0..n)
                                                .map(|i| link_pdf(cuts[cat_j] - xb[i]))
                                                .sum::<f64>()
                                                / n as f64
                                        };
                                        let ame = (f_lo - f_hi) * beta[k_idx];
                                        print!("  {:>10.5}", ame);
                                        var_vec.push(Value::Str(name.to_string()));
                                        dy_dx_vec.push(Value::Float(ame));
                                        se_vec.push(Value::Float(f64::NAN));
                                        z_vec.push(Value::Float(f64::NAN));
                                        p_vec.push(Value::Float(f64::NAN));
                                        cat_vec.push(Value::Str(format!("P(Y={})", cat_j + 1)));
                                    }
                                    println!();
                                }
                                println!("{sep}");
                                println!("n = {n}   Categories: {j}   Model: {model_name}");
                                println!("{sep2}\n");
                            } else {
                                let bm =
                                    crate::lang::interpreter::binary_view::BinaryView::from_model_view(
                                        m.to_model_view(),
                                    )
                                    .ok_or_else(|| {
                                        HayashiError::Type("margins: expected binary model".into())
                                    })?;

                                let mut x_use = bm.x.clone();
                                for (var, val) in &at_vals {
                                    if let Some(idx) =
                                        bm.variable_names.iter().position(|n| n == var)
                                    {
                                        x_use =
                                            greeners::margins::Margins::with_at(&x_use, idx, *val);
                                    }
                                }
                                let vcov =
                                    Self::binary_mle_vcov(&bm.kind, &bm.params, &bm.y, &bm.x);
                                let mut ame_result = if bm.kind == "logit" {
                                    match &vcov {
                                        Some(v) => greeners::margins::Margins::ame_logit_with_vcov(
                                            &bm.params,
                                            &x_use,
                                            &bm.variable_names,
                                            v,
                                        ),
                                        None => greeners::margins::Margins::ame_logit(
                                            &bm.params,
                                            &x_use,
                                            &bm.variable_names,
                                        ),
                                    }
                                } else {
                                    match &vcov {
                                        Some(v) => {
                                            greeners::margins::Margins::ame_probit_with_vcov(
                                                &bm.params,
                                                &x_use,
                                                &bm.variable_names,
                                                v,
                                            )
                                        }
                                        None => greeners::margins::Margins::ame_probit(
                                            &bm.params,
                                            &x_use,
                                            &bm.variable_names,
                                        ),
                                    }
                                };
                                if let Ok(normal_dist) = Normal::new(0.0, 1.0) {
                                    for i in 0..ame_result.effects.len() {
                                        let se = ame_result.std_errors[i];
                                        if se.is_finite() && se > 1e-15 {
                                            let z = ame_result.effects[i] / se;
                                            ame_result.z_values[i] = z;
                                            ame_result.p_values[i] =
                                                2.0 * (1.0 - normal_dist.cdf(z.abs()));
                                        }
                                    }
                                }
                                let at_label = if at_vals.is_empty() {
                                    String::new()
                                } else {
                                    format!(
                                        "  at({})",
                                        at_vals
                                            .iter()
                                            .map(|(k, v)| format!("{k}={v}"))
                                            .collect::<Vec<_>>()
                                            .join(", ")
                                    )
                                };
                                let has_se = ame_result.std_errors.iter().any(|s| s.is_finite());
                                println!("\n{sep2}");
                                println!(
                                    " Average Marginal Effects — {}{at_label}",
                                    bm.kind.to_uppercase()
                                );
                                println!("{sep2}");
                                if has_se {
                                    println!(
                                        "{:<18} {:>10} {:>10} {:>8} {:>8}",
                                        "Variable", "dy/dx", "Std.Err.", "z", "P>|z|"
                                    );
                                } else {
                                    println!("{:<22} {:>14}", "Variable", "dy/dx");
                                }
                                println!("{sep}");
                                for (i, name) in ame_result.variable_names.iter().enumerate() {
                                    if !show_var(name) {
                                        continue;
                                    }
                                    if has_se {
                                        let sig = if ame_result.p_values[i] < 0.01 {
                                            "***"
                                        } else if ame_result.p_values[i] < 0.05 {
                                            "**"
                                        } else if ame_result.p_values[i] < 0.10 {
                                            "*"
                                        } else {
                                            ""
                                        };
                                        println!(
                                            "{:<18} {:>10.6} {:>10.6} {:>8.3} {:>8.4} {sig}",
                                            name,
                                            ame_result.effects[i],
                                            ame_result.std_errors[i],
                                            ame_result.z_values[i],
                                            ame_result.p_values[i]
                                        );
                                    } else {
                                        println!("{:<22} {:>14.6}", name, ame_result.effects[i]);
                                    }
                                    var_vec.push(Value::Str(name.clone()));
                                    dy_dx_vec.push(Value::Float(ame_result.effects[i]));
                                    se_vec.push(Value::Float(if has_se {
                                        ame_result.std_errors[i]
                                    } else {
                                        f64::NAN
                                    }));
                                    z_vec.push(Value::Float(if has_se {
                                        ame_result.z_values[i]
                                    } else {
                                        f64::NAN
                                    }));
                                    p_vec.push(Value::Float(if has_se {
                                        ame_result.p_values[i]
                                    } else {
                                        f64::NAN
                                    }));
                                    cat_vec.push(Value::Str("".into()));
                                }
                                println!("{sep}");
                                println!("n = {}", ame_result.n_obs);
                                println!("{sep2}\n");
                            }
                        }
                    }

                    _ => {
                        return Err(HayashiError::Type(
                            "margins() suporta: logit, probit, poisson, negbin, ologit, oprobit"
                                .into(),
                        ))
                    }
                }
                let mut columns = HashMap::new();
                columns.insert("variable".into(), Value::List(Arc::new(var_vec)));
                columns.insert("dy_dx".into(), Value::List(Arc::new(dy_dx_vec)));
                columns.insert("std_err".into(), Value::List(Arc::new(se_vec)));
                columns.insert("z".into(), Value::List(Arc::new(z_vec)));
                columns.insert("p".into(), Value::List(Arc::new(p_vec)));
                columns.insert("category".into(), Value::List(Arc::new(cat_vec)));
                let df = self.dict_to_dataframe(&columns)?;
                Ok(Value::DataFrame(Arc::new(df)))
            }

            // ── marginsplot ─────────────────────────────────────────────────
            // marginsplot(model [, width=50])
            "marginsplot" | "margins_plot" => {
                if args.is_empty() {
                    return Err(HayashiError::Runtime(
                        "marginsplot(model) requires an estimated model".into(),
                    ));
                }
                let model = self.eval_expr(&args[0])?;
                let width = match opt_map.get("width") {
                    Some(Value::Int(v)) => *v as usize,
                    Some(Value::Float(v)) => *v as usize,
                    _ => 50,
                };

                match model {
                    #[cfg(feature = "greeners-glm")]
                    Value::Model(m) => {
                        let bm =
                            crate::lang::interpreter::binary_view::BinaryView::from_model_view(
                                m.to_model_view(),
                            )
                            .ok_or_else(|| {
                                HayashiError::Type("margins: expected binary model".into())
                            })?;
                        let vcov = Self::binary_mle_vcov(&bm.kind, &bm.params, &bm.y, &bm.x);
                        let ame = if bm.kind == "logit" {
                            match &vcov {
                                Some(v) => greeners::margins::Margins::ame_logit_with_vcov(
                                    &bm.params,
                                    &bm.x,
                                    &bm.variable_names,
                                    v,
                                ),
                                None => greeners::margins::Margins::ame_logit(
                                    &bm.params,
                                    &bm.x,
                                    &bm.variable_names,
                                ),
                            }
                        } else {
                            match &vcov {
                                Some(v) => greeners::margins::Margins::ame_probit_with_vcov(
                                    &bm.params,
                                    &bm.x,
                                    &bm.variable_names,
                                    v,
                                ),
                                None => greeners::margins::Margins::ame_probit(
                                    &bm.params,
                                    &bm.x,
                                    &bm.variable_names,
                                ),
                            }
                        };

                        // Collect rows (name, effect, ci_lo, ci_hi) excluding constant
                        let z = 1.96_f64;
                        let mut rows: Vec<(String, f64, f64, f64)> = Vec::new();
                        for (i, name) in ame.variable_names.iter().enumerate() {
                            if name == "_cons" || name == "const" {
                                continue;
                            }
                            let eff = ame.effects[i];
                            let se = ame.std_errors[i];
                            rows.push((name.clone(), eff, eff - z * se, eff + z * se));
                        }

                        if rows.is_empty() {
                            return Ok(Some(model_expansion::model_result(
                                "(no marginal effects to plot)",
                                "marginsplot: no marginal effects",
                                "MarginsPlotResult",
                                vec![],
                            )));
                        }

                        let label_w = rows
                            .iter()
                            .map(|(n, _, _, _)| n.len())
                            .max()
                            .unwrap_or(4)
                            .max(8);
                        let all_lo = rows
                            .iter()
                            .map(|(_, _, lo, _)| *lo)
                            .fold(f64::INFINITY, f64::min);
                        let all_hi = rows
                            .iter()
                            .map(|(_, _, _, hi)| *hi)
                            .fold(f64::NEG_INFINITY, f64::max);
                        let range = (all_hi - all_lo).max(1e-15);
                        let plot_lo = all_lo.min(0.0) - range * 0.05;
                        let plot_hi = all_hi.max(0.0) + range * 0.05;
                        let plot_range = (plot_hi - plot_lo).max(1e-15);

                        let to_col = |v: f64| -> usize {
                            ((v - plot_lo) / plot_range * (width - 1) as f64)
                                .round()
                                .clamp(0.0, (width - 1) as f64) as usize
                        };
                        let zero_col = to_col(0.0);

                        let mut display = String::new();
                        display.push_str(&format!("\n  Marginal Effects Plot ({})\n", bm.kind));
                        display.push_str(&format!("  {}\n", "─".repeat(width + 4)));
                        let mut var_vec = Vec::new();
                        let mut effect_vec = Vec::new();
                        let mut ci_lo_vec = Vec::new();
                        let mut ci_hi_vec = Vec::new();
                        for (name, eff, ci_lo, ci_hi) in &rows {
                            let c_lo = to_col(*ci_lo);
                            let c_hi = to_col(*ci_hi).min(width - 1);
                            let c_pt = to_col(*eff);
                            let mut line = vec![' '; width];
                            if zero_col < width {
                                line[zero_col] = '│';
                            }
                            if c_lo <= c_hi {
                                line[c_lo..=c_hi].fill('─');
                            }
                            if c_pt < width {
                                line[c_pt] = '●';
                            }
                            let bar: String = line.into_iter().collect();
                            display.push_str(&format!(
                                "{:>lw$} │{bar}  {eff:>8.4}\n",
                                name,
                                lw = label_w,
                                bar = bar,
                                eff = eff
                            ));
                            var_vec.push(Value::Str(name.clone()));
                            effect_vec.push(Value::Float(*eff));
                            ci_lo_vec.push(Value::Float(*ci_lo));
                            ci_hi_vec.push(Value::Float(*ci_hi));
                        }
                        display.push_str(&format!("  {}\n", "─".repeat(width + 4)));
                        display.push_str(&format!("  {zero_col} (zero reference)\n"));

                        let mut columns = HashMap::new();
                        columns.insert("variable".into(), Value::List(Arc::new(var_vec)));
                        columns.insert("effect".into(), Value::List(Arc::new(effect_vec)));
                        columns.insert("ci_lo".into(), Value::List(Arc::new(ci_lo_vec)));
                        columns.insert("ci_hi".into(), Value::List(Arc::new(ci_hi_vec)));
                        let effects_df = self.dict_to_dataframe(&columns)?;

                        let fields: Vec<(String, Value)> = vec![
                            ("effects".into(), Value::DataFrame(Arc::new(effects_df))),
                            (
                                "fit".into(),
                                model_expansion::fit_dict(&[
                                    ("model_kind", Value::Str(bm.kind.clone())),
                                    ("n", Value::Int(bm.y.len() as i64)),
                                    ("width", Value::Int(width as i64)),
                                ]),
                            ),
                        ];
                        let summary = format!(
                            "Marginal effects plot ({}): {} variables",
                            bm.kind,
                            rows.len()
                        );
                        return Ok(Some(model_expansion::model_result(
                            display,
                            summary,
                            "MarginsPlotResult",
                            fields,
                        )));
                    }
                    _ => {
                        return Err(HayashiError::Runtime(
                            "marginsplot: supports logit/probit models".into(),
                        ))
                    }
                }
            }

            // ── vecm ─────────────────────────────────────────────────────────
            #[cfg(feature = "greeners-timeseries")]
            "vecm" => self.eval_vecm(args, opt_map),

            // ── var ──────────────────────────────────────────────────────────
            #[cfg(feature = "greeners-timeseries")]
            "var" => self.eval_var(args, opt_map),

            // ── irf ──────────────────────────────────────────────────────────
            #[cfg(feature = "greeners-timeseries")]
            "irf" => self.eval_irf(args, opt_map),

            // ── fevd ─────────────────────────────────────────────────────────
            #[cfg(feature = "greeners-timeseries")]
            "fevd" => self.eval_fevd(args, opt_map),

            // ── arima / sarima ───────────────────────────────────────────────
            #[cfg(feature = "greeners-timeseries")]
            "arima" | "sarima" => self.eval_arima(func, args, opt_map),

            // ── autoreg ──────────────────────────────────────────────────────
            // autoreg(df, y, lags=p, trend="c")
            #[cfg(feature = "greeners-timeseries")]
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
            #[cfg(feature = "greeners-timeseries")]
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
            #[cfg(feature = "greeners-timeseries")]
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

                // Observations as Vec<Array1<f64>> (scalar-wrapped)
                let obs: Vec<ndarray::Array1<f64>> = y_vec
                    .iter()
                    .map(|&v| ndarray::Array1::from_vec(vec![v]))
                    .collect();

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
                    "llt" | "local_linear_trend" => {
                        // States: [level, slope]
                        // H = [[1, 0]]
                        // F = [[1, 1], [0, 1]]
                        // R = I_2, Q = diag(sigma_state^2, sigma_slope^2)
                        let h = ndarray::array![[1.0_f64, 0.0]];
                        let f = ndarray::array![[1.0_f64, 1.0], [0.0, 1.0]];
                        let r = ndarray::Array2::<f64>::eye(2);
                        let mut q = ndarray::Array2::<f64>::zeros((2, 2));
                        q[[0, 0]] = sigma_state.powi(2);
                        q[[1, 1]] = sigma_slope.powi(2);
                        let r_obs = ndarray::Array2::from_elem((1, 1), sigma_obs.powi(2));
                        let init_slope = if n > 1 { y_vec[1] - y_vec[0] } else { 0.0 };
                        let model = greeners::StateSpaceModel {
                            h,
                            f,
                            r,
                            q,
                            r_obs,
                            s0: ndarray::Array1::from_vec(vec![y_vec[0], init_slope]),
                            p0: {
                                let mut p = ndarray::Array2::<f64>::zeros((2, 2));
                                p[[0, 0]] = sigma_obs.powi(2) * 10.0;
                                p[[1, 1]] = sigma_slope.powi(2) * 10.0;
                                p
                            },
                        };
                        greeners::state_space_estimate(&model, &obs)
                            .map_err(|e| self.rt_err(format!("kalman (llt): {e}")))?
                    }
                    other => {
                        return Err(HayashiError::Runtime(format!(
                            "kalman(): unknown model '{other}' — use \"ll\" or \"llt\""
                        )))
                    }
                };

                // Extract filtered and smoothed level (state 0 in both models)
                let filtered: ndarray::Array1<f64> = ndarray::Array1::from_vec(
                    ss_result.filtered_states.iter().map(|s| s[0]).collect(),
                );
                let smoothed: ndarray::Array1<f64> = ndarray::Array1::from_vec(
                    ss_result.smoothed_states.iter().map(|s| s[0]).collect(),
                );

                let filt_name = format!("{var_name}_filtered");
                let smooth_name = format!("{var_name}_smoothed");

                let mut fields: Vec<(String, Value)> = vec![
                    (
                        "fit".into(),
                        model_expansion::fit_dict(&[
                            ("model_kind", Value::Str(model_kind.clone())),
                            ("n", Value::Int(n as i64)),
                            ("log_likelihood", Value::Float(ss_result.log_likelihood)),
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
                    let slope_filt: ndarray::Array1<f64> = ndarray::Array1::from_vec(
                        ss_result.filtered_states.iter().map(|s| s[1]).collect(),
                    );
                    let slope_smooth: ndarray::Array1<f64> = ndarray::Array1::from_vec(
                        ss_result.smoothed_states.iter().map(|s| s[1]).collect(),
                    );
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
                        model_kind, n, ss_result.log_likelihood, sigma_obs, sigma_state, sigma_slope
                    )
                } else {
                    format!(
                        "\nKalman ({}):  T={}  loglik={:.4}  σ_obs={:.4}  σ_state={:.4}\n  → {filt_name}, {smooth_name} added to {df_name}\n",
                        model_kind, n, ss_result.log_likelihood, sigma_obs, sigma_state
                    )
                };

                self.env.set(&df_name, Value::DataFrame(df))?;
                let summary = format!(
                    "Kalman {}: T={}, loglik={:.4}",
                    model_kind, n, ss_result.log_likelihood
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
            #[cfg(feature = "greeners-timeseries")]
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

                // SE = sqrt(g' V g), V = σ²(X'X)⁻¹
                let vcov = ols.vcov_homoskedastic()?;
                let se = (grad.dot(&vcov.dot(&grad))).max(0.0).sqrt();
                let t = if se > 1e-15 { g / se } else { f64::NAN };
                let p = t_pvalue_two(t, ols.df_resid as f64);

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

                let (t, p) = ols.t_test(&c, 0.0)?;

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
