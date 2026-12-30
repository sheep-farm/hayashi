use hayashi_lang::lang::ast::{Expr, Opt};
use hayashi_lang::lang::dap::model_expansion;
use hayashi_lang::lang::error::{HayashiError, Result};
use hayashi_lang::lang::host_extension::HostContext;
use hayashi_lang::lang::interpreter::binary_view::BinaryView;
use hayashi_lang::lang::interpreter::value::Value;
use std::collections::HashMap;
use std::sync::Arc;

pub(crate) fn margins(
    host: &mut HostContext<'_>,
    args: &[Expr],
    opts: &[Opt],
    opt_map: &HashMap<String, Value>,
) -> Result<Value> {
    if args.is_empty() {
        return Err(HayashiError::Runtime(
            "margins() requires an estimated model as an argument".into(),
        ));
    }
    let model = host.eval_expr(&args[0])?;

    // dydx=[X1, X2] — which variables to show (lazy, column names)
    let dydx_filter: Option<Vec<String>> = opts.iter().find(|o| o.name == "dydx").map(|o| match &o
        .value
    {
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
        Value::Model(m) => {
            let view = m.to_model_view();
            if matches!(view.type_name.as_str(), "PoissonResult" | "NegBinResult") {
                let x = view.x.as_ref().ok_or_else(|| {
                    HayashiError::Type("margins: count model has no design matrix".into())
                })?;
                let names: Vec<String> = if view.variable_names.is_empty() {
                    (0..view.params.len()).map(|i| format!("x{i}")).collect()
                } else {
                    view.variable_names.clone()
                };
                let mut x_use = x.clone();
                for (var, val) in &at_vals {
                    if let Some(idx) = names.iter().position(|n| n == var) {
                        x_use.column_mut(idx).fill(*val);
                    }
                }
                let ame_helper = host.call_helper(
                    "margins_peer",
                    vec![
                        Value::Str("ame_exponential".into()),
                        HostContext::f64_value_list(&view.params.to_vec()),
                        host.matrix_value_table("x", &x_use)?,
                        HostContext::string_value_list(&names),
                    ],
                    HashMap::new(),
                )?;
                let ame_names = HostContext::helper_string_vec(&ame_helper, "variable_names")?;
                let ame_effects = HostContext::helper_vec_f64(&ame_helper, "effects")?;
                let ame_n_obs = HostContext::helper_i64(&ame_helper, "n_obs")?;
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
                    println!(" Average Marginal Effects — POISSON{at_label}  (dy/dx = β·μ̄)");
                }
                println!("{sep2}");
                println!("{:<22} {:>14}", "Variable", "dy/dx");
                println!("{sep}");
                for (k_idx, name) in ame_names.iter().enumerate() {
                    if !show_var(name) {
                        continue;
                    }
                    let ame = ame_effects[k_idx];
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
                    println!("n = {}   α = {:.4}", ame_n_obs, alpha);
                } else {
                    println!("n = {}", ame_n_obs);
                }
                println!("{sep2}\n");
            } else {
                let ordered_type = view.type_name == "OrderedResult";
                let ordered_x = view.x.clone();
                let ordered_slope_names: Vec<String> = match view.extras.get("slope_names") {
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
                        HayashiError::Type("margins: ordered model has no design matrix".into())
                    })?;
                    let model_name = ordered_model_name;
                    let names: Vec<String> = if ordered_slope_names.is_empty() {
                        (0..ordered_beta.len()).map(|i| format!("x{i}")).collect()
                    } else {
                        ordered_slope_names.clone()
                    };
                    let helper = host.call_helper(
                        "margins_peer",
                        vec![
                            Value::Str("ame_ordered".into()),
                            HostContext::f64_value_list(&ordered_beta.to_vec()),
                            host.matrix_value_table("x", x)?,
                            HostContext::string_value_list(&names),
                            HostContext::f64_value_list(&ordered_cuts),
                            Value::Int(ordered_j as i64),
                            Value::Str(model_name.clone()),
                        ],
                        HashMap::new(),
                    )?;
                    let ame_names = HostContext::helper_string_vec(&helper, "variable_names")?;
                    let ame_effects = HostContext::helper_vec_f64(&helper, "effects")?;
                    let category_names = HostContext::helper_string_vec(&helper, "category_names")?;
                    let order_n_obs = HostContext::helper_i64(&helper, "n_obs")?;
                    let j = category_names.len();
                    println!("\n{sep2}");
                    println!(" Average Marginal Effects — {}", model_name.to_uppercase());
                    println!(" dP(Y=j)/dx — one panel per category");
                    println!("{sep2}");
                    print!("{:<22}", "Variable");
                    for category in &category_names {
                        print!("  {:>10}", category);
                    }
                    println!();
                    println!("{sep}");
                    for (k_idx, name) in ame_names.iter().enumerate() {
                        if name == "_cons" || name == "const" {
                            continue;
                        }
                        print!("{:<22}", name);
                        for (cat_j, category) in category_names.iter().enumerate() {
                            let ame = ame_effects[k_idx * j + cat_j];
                            print!("  {:>10.5}", ame);
                            var_vec.push(Value::Str(name.clone()));
                            dy_dx_vec.push(Value::Float(ame));
                            se_vec.push(Value::Float(f64::NAN));
                            z_vec.push(Value::Float(f64::NAN));
                            p_vec.push(Value::Float(f64::NAN));
                            cat_vec.push(Value::Str(category.clone()));
                        }
                        println!();
                    }
                    println!("{sep}");
                    println!("n = {order_n_obs}   Categories: {j}   Model: {model_name}");
                    println!("{sep2}\n");
                } else {
                    let bm = BinaryView::from_model_view(m.to_model_view()).ok_or_else(|| {
                        HayashiError::Type("margins: expected binary model".into())
                    })?;

                    let mut x_use = bm.x.clone();
                    for (var, val) in &at_vals {
                        if let Some(idx) = bm.variable_names.iter().position(|n| n == var) {
                            x_use.column_mut(idx).fill(*val);
                        }
                    }
                    let ame_op = if bm.kind == "logit" {
                        "ame_logit_mle"
                    } else {
                        "ame_probit_mle"
                    };
                    let ame_args = vec![
                        Value::Str(ame_op.into()),
                        HostContext::f64_value_list(&bm.params.to_vec()),
                        host.matrix_value_table("x", &x_use)?,
                        HostContext::string_value_list(&bm.variable_names),
                        HostContext::f64_value_list(&bm.y.to_vec()),
                        host.matrix_value_table("xm", &bm.x)?,
                    ];
                    let ame_helper = host.call_helper("margins_peer", ame_args, HashMap::new())?;
                    let ame_names = HostContext::helper_string_vec(&ame_helper, "variable_names")?;
                    let ame_effects = HostContext::helper_vec_f64(&ame_helper, "effects")?;
                    let ame_std_errors = HostContext::helper_vec_f64(&ame_helper, "std_errors")?;
                    let ame_z_values = HostContext::helper_vec_f64(&ame_helper, "z_values")?;
                    let ame_p_values = HostContext::helper_vec_f64(&ame_helper, "p_values")?;
                    let ame_n_obs = HostContext::helper_i64(&ame_helper, "n_obs")?;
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
                    let has_se = ame_std_errors.iter().any(|s| s.is_finite());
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
                    for (i, name) in ame_names.iter().enumerate() {
                        if !show_var(name) {
                            continue;
                        }
                        if has_se {
                            let sig = if ame_p_values[i] < 0.01 {
                                "***"
                            } else if ame_p_values[i] < 0.05 {
                                "**"
                            } else if ame_p_values[i] < 0.10 {
                                "*"
                            } else {
                                ""
                            };
                            println!(
                                "{:<18} {:>10.6} {:>10.6} {:>8.3} {:>8.4} {sig}",
                                name,
                                ame_effects[i],
                                ame_std_errors[i],
                                ame_z_values[i],
                                ame_p_values[i]
                            );
                        } else {
                            println!("{:<22} {:>14.6}", name, ame_effects[i]);
                        }
                        var_vec.push(Value::Str(name.clone()));
                        dy_dx_vec.push(Value::Float(ame_effects[i]));
                        se_vec.push(Value::Float(if has_se {
                            ame_std_errors[i]
                        } else {
                            f64::NAN
                        }));
                        z_vec.push(Value::Float(if has_se {
                            ame_z_values[i]
                        } else {
                            f64::NAN
                        }));
                        p_vec.push(Value::Float(if has_se {
                            ame_p_values[i]
                        } else {
                            f64::NAN
                        }));
                        cat_vec.push(Value::Str("".into()));
                    }
                    println!("{sep}");
                    println!("n = {}", ame_n_obs);
                    println!("{sep2}\n");
                }
            }
        }

        _ => {
            return Err(HayashiError::Type(
                "margins() suporta: logit, probit, poisson, negbin, ologit, oprobit".into(),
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
    let df = host.dict_to_dataframe(&columns)?;
    Ok(Value::DataFrame(Arc::new(df)))
}

pub(crate) fn marginsplot(
    host: &mut HostContext<'_>,
    args: &[Expr],
    opt_map: &HashMap<String, Value>,
) -> Result<Value> {
    if args.is_empty() {
        return Err(HayashiError::Runtime(
            "marginsplot(model) requires an estimated model".into(),
        ));
    }
    let model = host.eval_expr(&args[0])?;
    let width = match opt_map.get("width") {
        Some(Value::Int(v)) => *v as usize,
        Some(Value::Float(v)) => *v as usize,
        _ => 50,
    };

    match model {
        Value::Model(m) => {
            let bm = BinaryView::from_model_view(m.to_model_view())
                .ok_or_else(|| HayashiError::Type("margins: expected binary model".into()))?;
            let ame_op = if bm.kind == "logit" {
                "ame_logit_mle"
            } else {
                "ame_probit_mle"
            };
            let ame_args = vec![
                Value::Str(ame_op.into()),
                HostContext::f64_value_list(&bm.params.to_vec()),
                host.matrix_value_table("x", &bm.x)?,
                HostContext::string_value_list(&bm.variable_names),
                HostContext::f64_value_list(&bm.y.to_vec()),
                host.matrix_value_table("xm", &bm.x)?,
            ];
            let ame_helper = host.call_helper("margins_peer", ame_args, HashMap::new())?;
            let ame_names = HostContext::helper_string_vec(&ame_helper, "variable_names")?;
            let ame_effects = HostContext::helper_vec_f64(&ame_helper, "effects")?;
            let ame_std_errors = HostContext::helper_vec_f64(&ame_helper, "std_errors")?;

            // Collect rows (name, effect, ci_lo, ci_hi) excluding constant
            let z = 1.96_f64;
            let mut rows: Vec<(String, f64, f64, f64)> = Vec::new();
            for (i, name) in ame_names.iter().enumerate() {
                if name == "_cons" || name == "const" {
                    continue;
                }
                let eff = ame_effects[i];
                let se = ame_std_errors[i];
                rows.push((name.clone(), eff, eff - z * se, eff + z * se));
            }

            if rows.is_empty() {
                return Ok(model_expansion::model_result(
                    "(no marginal effects to plot)",
                    "marginsplot: no marginal effects",
                    "MarginsPlotResult",
                    vec![],
                ));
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
            let effects_df = host.dict_to_dataframe(&columns)?;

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
            Ok(model_expansion::model_result(
                display,
                summary,
                "MarginsPlotResult",
                fields,
            ))
        }
        _ => Err(HayashiError::Runtime(
            "marginsplot: supports logit/probit models".into(),
        )),
    }
}
