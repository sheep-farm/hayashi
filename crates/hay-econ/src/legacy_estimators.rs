use hayashi_lang::lang::ast::{Expr, Opt};
use hayashi_lang::lang::dap::model_expansion;
use hayashi_lang::lang::error::{HayashiError, Result};
use hayashi_lang::lang::host_extension::HostContext;
use hayashi_lang::lang::interpreter::ols_view::OlsView;
use hayashi_lang::lang::interpreter::value::Value;
use indexmap::IndexMap;
use ndarray::Array1;
use std::collections::HashMap;
use std::sync::Arc;

pub(crate) struct EstimatorHost<'a, 'b> {
    pub host: &'a mut HostContext<'b>,
}

fn panel_model_view(
    value: &Value,
    expected_type: &str,
    context: &str,
) -> Result<hayashi_lang::lang::interpreter::model_view::ModelView> {
    let Value::Model(model) = value else {
        return Err(HayashiError::Type(context.into()));
    };
    let view = model.to_model_view();
    if view.type_name != expected_type {
        return Err(HayashiError::Type(context.into()));
    }
    Ok(view)
}

fn panel_model_names(view: &hayashi_lang::lang::interpreter::model_view::ModelView) -> Vec<String> {
    if view.variable_names.is_empty() {
        (0..view.params.len())
            .map(|index| format!("x{index}"))
            .collect()
    } else {
        view.variable_names.clone()
    }
}

fn extra_f64_matrix(value: Option<&Value>, label: &str) -> Result<Vec<Vec<f64>>> {
    match value {
        Some(Value::DataFrame(df)) => {
            let names = df.column_names();
            if names.is_empty() {
                return Ok(Vec::new());
            }
            let mut columns = Vec::with_capacity(names.len());
            for name in names {
                columns.push(
                    df.get(&name)
                        .map_err(|e| HayashiError::Runtime(e.to_string()))?
                        .to_vec(),
                );
            }
            let rows = columns[0].len();
            let mut matrix = Vec::with_capacity(rows);
            for row in 0..rows {
                matrix.push(columns.iter().map(|column| column[row]).collect());
            }
            Ok(matrix)
        }
        _ => Err(HayashiError::Runtime(format!(
            "model is missing '{label}' matrix metadata"
        ))),
    }
}

fn diag(rendered: String) -> Value {
    HostContext::diag_with(rendered, HashMap::new())
}

fn extract_params(v: &Value) -> Option<Vec<f64>> {
    match v {
        Value::Model(m) => Some(m.to_model_view().params.to_vec()),
        _ => None,
    }
}

fn extract_se(v: &Value) -> Option<Vec<f64>> {
    match v {
        Value::Model(m) => Some(m.to_model_view().std_errors.to_vec()),
        _ => None,
    }
}

fn extract_var_names(v: &Value) -> Vec<String> {
    match v {
        Value::Model(m) => m.to_model_view().variable_names,
        _ => vec![],
    }
}

impl<'a, 'b> EstimatorHost<'a, 'b> {
    pub(super) fn eval_call_estimators_panel(
        &mut self,
        func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Option<Value>> {
        let result: Result<Value> = match func {
            "bootstrap" | "boot" => self.bootstrap(func, args, opts, opt_map),
            "bootse" => {
                return self.host.eval_call("bootstrap", args, opts).map(Some);
            }
            "markov" | "msar" | "markovswitching" => self.markov(func, args, opts, opt_map),
            "clogit" | "xtlogit_fe" => self.clogit(func, args, opts, opt_map),
            "cpoisson" | "xtpoisson_fe" | "ppml" => self.cpoisson(func, args, opts, opt_map),
            "cmnlogit" | "cmlogit" | "conditional_mlogit" => {
                self.cmnlogit(func, args, opts, opt_map)
            }
            "gqtest" => self.gqtest(func, args, opts, opt_map),
            "bphet" | "hettest" => self.bphet(func, args, opts, opt_map),
            "bptest" | "xttest0" | "xtbp" => self.bptest(func, args, opts, opt_map),
            "wooldridge" | "xtserial" | "wooldridge_serial" | "xtwooldridge" => {
                self.wooldridge(func, args, opts, opt_map)
            }
            "pesaran" | "xtcd" => self.eval_pesaran(args, opt_map),
            "mundlak" => self.eval_mundlak(args, opt_map),
            "abtest" | "abar" | "abond" | "xtabond_test" | "arellano_bond" => {
                self.abtest(func, args, opts, opt_map)
            }
            "sur" | "sureg" => self.sur(func, args, opts, opt_map),
            "rolling" | "rols" => self.eval_rolling(args, opts, opt_map),
            "recursive" | "recols" => self.eval_recursive(args, opts, opt_map),
            "ic" | "fitstat" | "estat" => self.ic(func, args, opts, opt_map),
            "akaike_weights" | "aic_weights" => self.akaike_weights(func, args, opts, opt_map),
            "lrtest" | "lr_test" => self.lrtest(func, args, opts, opt_map),
            "fe" => self.fe(func, args, opts, opt_map),
            "be" => self.be(func, args, opts, opt_map),
            "re" => self.re(func, args, opts, opt_map),
            "ftest_fe" => self.ftest_fe(func, args, opts, opt_map),
            "pesaran_cd" | "cd_test" => self.pesaran_cd(func, args, opts, opt_map),
            "bplm" => self.bplm(func, args, opts, opt_map),
            "chamberlain" => self.chamberlain(func, args, opts, opt_map),
            "mundlak_OLD_REMOVED" => self.mundlak_OLD_REMOVED(func, args, opts, opt_map),
            "ab" => self.ab(func, args, opts, opt_map),
            "gmm" => self.gmm(func, args, opts, opt_map),
            "sysgmm" => self.sysgmm(func, args, opts, opt_map),
            "feiv" => self.feiv(func, args, opts, opt_map),
            "pcse" => self.pcse(func, args, opts, opt_map),
            "xtgls" => self.xtgls(func, args, opts, opt_map),
            "ab_test" => self.ab_test(func, args, opts, opt_map),
            "wooldridge_OLD_REMOVED" => self.wooldridge_OLD_REMOVED(func, args, opts, opt_map),
            "hausman" => self.hausman(func, args, opts, opt_map),
            "hausman_robust" | "hausman_r" => self.hausman_robust(func, args, opts, opt_map),
            "ftest_robust" | "f_robust" => self.ftest_robust(func, args, opts, opt_map),
            "test" => self.test(func, args, opts, opt_map),
            _ => return Ok(None),
        };
        result.map(Some)
    }

    // ── Bootstrap helpers ─────────────────────────────────────────────────────

    fn bootstrap_reps(opt_map: &HashMap<String, Value>) -> usize {
        match opt_map.get("n") {
            Some(Value::Int(v)) => *v as usize,
            Some(Value::Float(v)) => *v as usize,
            _ => match opt_map.get("reps") {
                Some(Value::Int(v)) => *v as usize,
                Some(Value::Float(v)) => *v as usize,
                _ => 1000,
            },
        }
    }

    fn bootstrap_alpha(opt_map: &HashMap<String, Value>) -> f64 {
        match opt_map.get("alpha") {
            Some(Value::Float(v)) => *v,
            _ => 0.05,
        }
    }

    fn panel_sig_stars(p: f64) -> &'static str {
        if p < 0.01 {
            "***"
        } else if p < 0.05 {
            "**"
        } else if p < 0.10 {
            "*"
        } else {
            ""
        }
    }

    fn bootstrap_generic(
        &mut self,
        args: &[Expr],
        opts: &[Opt],
        n_boot: usize,
        alpha: f64,
    ) -> Result<Value> {
        let estimator_name = match &args[0] {
            Expr::Var(n) | Expr::Str(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "bootstrap: first argument must be estimator name (ols, logit, ...)".into(),
                ))
            }
        };
        let formula_expr = args[1].clone();
        let df_name = match &args[2] {
            Expr::Var(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "bootstrap: third argument must be DataFrame name".into(),
                ))
            }
        };
        let df = match self.host.get_value(&df_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => {
                return Err(HayashiError::Runtime(format!(
                    "'{df_name}' is not a DataFrame"
                )))
            }
        };

        let extra_opts: Vec<Opt> = opts
            .iter()
            .filter(|o| !matches!(o.name.as_str(), "n" | "reps" | "alpha"))
            .cloned()
            .collect();
        let full_result = self.host.eval_call(
            &estimator_name,
            &[formula_expr.clone(), Expr::Var(df_name.clone())],
            &extra_opts,
        )?;
        let full_params = extract_params(&full_result).ok_or_else(|| {
            HayashiError::Runtime("bootstrap: model not supported (no extractable params)".into())
        })?;
        let full_se = extract_se(&full_result).unwrap_or_default();
        let var_names = extract_var_names(&full_result);
        let k = full_params.len();

        use rand::seq::SliceRandom;
        let mut rng = self.host.get_rng();
        let n = df.n_rows();
        let indices: Vec<usize> = (0..n).collect();
        let mut boot_coefs = ndarray::Array2::<f64>::zeros((n_boot, k));
        let mut n_ok = 0usize;

        for b in 0..n_boot {
            let boot_idx: Vec<usize> = (0..n).map(|_| *indices.choose(&mut rng).unwrap()).collect();
            let boot_df = match df.iloc(Some(&boot_idx), None) {
                Ok(d) => d,
                Err(_) => continue,
            };
            self.host
                .set_value("__boot_df__", Value::DataFrame(Arc::new(boot_df)))?;
            if let Ok(ref result) = self.host.eval_call(
                &estimator_name,
                &[formula_expr.clone(), Expr::Var("__boot_df__".into())],
                &extra_opts,
            ) {
                if let Some(params) = extract_params(result) {
                    for j in 0..k.min(params.len()) {
                        boot_coefs[[b, j]] = params[j];
                    }
                    n_ok += 1;
                }
            }
        }
        self.host.remove_value("__boot_df__");

        if n_ok < 10 {
            return Err(HayashiError::Runtime(format!(
                "bootstrap: only {n_ok}/{n_boot} replications converged"
            )));
        }

        let boot_table = self.host.matrix_value_table("c", &boot_coefs)?;
        let helper = self.host.call_panel_helper(
            "bootstrap_stats",
            vec![boot_table],
            HashMap::from([("alpha".into(), Value::Float(alpha))]),
        )?;
        let boot_se = HostContext::helper_vec_f64(&helper, "se")?;
        let ci_lo = HostContext::helper_vec_f64(&helper, "ci_low")?;
        let ci_hi = HostContext::helper_vec_f64(&helper, "ci_high")?;

        let thick = "═".repeat(76);
        let thin = "─".repeat(76);
        let mut display = String::new();
        display.push_str(&format!("\n{thick}\n"));
        display.push_str(&format!(
            "{:^76}\n",
            format!(" Bootstrap SE — {} (n={n_ok}/{n_boot}) ", estimator_name)
        ));
        display.push_str(&format!("{thin}\n"));
        display.push_str(&format!(
            "{:<18} {:>10} {:>10} {:>10} {:>12} {:>12}\n",
            "Variable", "β̂", "Orig. SE", "Boot SE", "CI lower", "CI upper"
        ));
        display.push_str(&format!("{thin}\n"));

        let mut variable_col = Vec::with_capacity(k);
        let mut beta_col = Vec::with_capacity(k);
        let mut orig_se_col = Vec::with_capacity(k);
        let mut boot_se_col = Vec::with_capacity(k);
        let mut ci_low_col = Vec::with_capacity(k);
        let mut ci_high_col = Vec::with_capacity(k);

        for i in 0..k {
            let vname = var_names.get(i).cloned().unwrap_or_else(|| format!("x{i}"));
            let orig_se = if i < full_se.len() {
                full_se[i]
            } else {
                f64::NAN
            };
            display.push_str(&format!(
                "{:<18} {:>10.4} {:>10.4} {:>10.4} {:>12.4} {:>12.4}\n",
                vname, full_params[i], orig_se, boot_se[i], ci_lo[i], ci_hi[i]
            ));
            variable_col.push(vname);
            beta_col.push(full_params[i]);
            orig_se_col.push(orig_se);
            boot_se_col.push(boot_se[i]);
            ci_low_col.push(ci_lo[i]);
            ci_high_col.push(ci_hi[i]);
        }
        display.push_str(&format!("{thick}\n"));

        let mut coef_columns = IndexMap::new();
        coef_columns.insert(
            "variable".into(),
            hay_data::Column::String(ndarray::Array1::from(variable_col)),
        );
        coef_columns.insert(
            "beta".into(),
            hay_data::Column::Float(ndarray::Array1::from(beta_col)),
        );
        coef_columns.insert(
            "orig_se".into(),
            hay_data::Column::Float(ndarray::Array1::from(orig_se_col)),
        );
        coef_columns.insert(
            "boot_se".into(),
            hay_data::Column::Float(ndarray::Array1::from(boot_se_col)),
        );
        coef_columns.insert(
            "ci_low".into(),
            hay_data::Column::Float(ndarray::Array1::from(ci_low_col)),
        );
        coef_columns.insert(
            "ci_high".into(),
            hay_data::Column::Float(ndarray::Array1::from(ci_high_col)),
        );
        let coef_table = Value::DataFrame(Arc::new(
            hay_data::DataFrame::from_columns(coef_columns)
                .unwrap_or_else(|_| hay_data::DataFrame::from_columns(IndexMap::new()).unwrap()),
        ));

        let mut rep_columns: IndexMap<String, hay_data::Column> = IndexMap::new();
        for j in 0..k {
            let col_name = var_names.get(j).cloned().unwrap_or_else(|| format!("x{j}"));
            let col: Vec<f64> = (0..n_boot).map(|i| boot_coefs[[i, j]]).collect();
            rep_columns.insert(
                col_name,
                hay_data::Column::Float(ndarray::Array1::from(col)),
            );
        }
        let replicates = Value::DataFrame(Arc::new(
            hay_data::DataFrame::from_columns(rep_columns)
                .unwrap_or_else(|_| hay_data::DataFrame::from_columns(IndexMap::new()).unwrap()),
        ));

        let summary = format!("Bootstrap SE for {estimator_name} (n_ok={n_ok}/{n_boot})");
        let fit = model_expansion::fit_dict(&[
            ("estimator", Value::Str(estimator_name)),
            ("n_boot", Value::Int(n_boot as i64)),
            ("n_ok", Value::Int(n_ok as i64)),
            ("alpha", Value::Float(alpha)),
            ("coef_table", coef_table),
            ("replicates", replicates),
        ]);
        let fields = vec![("fit".into(), fit)];
        Ok(model_expansion::model_result(
            display,
            summary,
            "BootstrapResult",
            fields,
        ))
    }

    fn bootstrap_pairs(&mut self, args: &[Expr], n_boot: usize, alpha: f64) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime(
                "bootstrap(estimator, formula, df, n=1000) or bootse(model, n=1000)".into(),
            ));
        }
        let model_val = self.host.eval_expr(&args[0])?;
        let ols = OlsView::require(&model_val, "bootse")?;
        {
            let y_vec = ols.y_obs();
            let y_value = HostContext::f64_list_value(y_vec.as_slice().unwrap_or(&[]));
            let x_table = self.host.matrix_value_table("x", &ols.x)?;
            let helper = self.host.call_panel_helper(
                "bootstrap_pairs",
                vec![y_value, x_table],
                HashMap::from([
                    ("n_boot".into(), Value::Int(n_boot as i64)),
                    ("alpha".into(), Value::Float(alpha)),
                ]),
            )?;
            let boot_se = HostContext::helper_vec_f64(&helper, "se")?;
            let ci_lo = HostContext::helper_vec_f64(&helper, "ci_low")?;
            let ci_hi = HostContext::helper_vec_f64(&helper, "ci_high")?;
            let replicate_columns: Vec<Vec<f64>> = match &helper {
                Value::Dict(dict) => match dict.get("replicates") {
                    Some(Value::List(columns)) => columns
                        .iter()
                        .map(|column| match column {
                            Value::Series(series) => series
                                .values
                                .iter()
                                .map(|value| match value {
                                    Value::Float(v) => *v,
                                    Value::Int(v) => *v as f64,
                                    _ => f64::NAN,
                                })
                                .collect(),
                            Value::List(items) => items
                                .iter()
                                .map(|value| match value {
                                    Value::Float(v) => *v,
                                    Value::Int(v) => *v as f64,
                                    _ => f64::NAN,
                                })
                                .collect(),
                            _ => Vec::new(),
                        })
                        .collect(),
                    _ => Vec::new(),
                },
                _ => Vec::new(),
            };
            let thick = "═".repeat(76);
            let thin = "─".repeat(76);
            let mut display = String::new();
            display.push_str(&format!("\n{thick}\n"));
            display.push_str(&format!(
                "{:^76}\n",
                format!(" Bootstrap SE (n={n_boot}, pairs) ")
            ));
            display.push_str(&format!("{thin}\n"));
            display.push_str(&format!(
                "{:<18} {:>10} {:>10} {:>10} {:>12} {:>12}\n",
                "Variable", "β̂", "Orig. SE", "Boot SE", "CI lower 95%", "CI upper 95%"
            ));
            display.push_str(&format!("{thin}\n"));

            let vnames_owned = ols.variable_names.clone();
            let k = ols.params.len();
            let mut variable_col = Vec::with_capacity(k);
            let mut beta_col = Vec::with_capacity(k);
            let mut orig_se_col = Vec::with_capacity(k);
            let mut boot_se_col = Vec::with_capacity(k);
            let mut ci_low_col = Vec::with_capacity(k);
            let mut ci_high_col = Vec::with_capacity(k);

            for i in 0..k {
                let vname = vnames_owned
                    .get(i)
                    .cloned()
                    .unwrap_or_else(|| format!("x{i}"));
                display.push_str(&format!(
                    "{:<18} {:>10.4} {:>10.4} {:>10.4} {:>12.4} {:>12.4}\n",
                    vname, ols.params[i], ols.std_errors[i], boot_se[i], ci_lo[i], ci_hi[i]
                ));
                variable_col.push(vname);
                beta_col.push(ols.params[i]);
                orig_se_col.push(ols.std_errors[i]);
                boot_se_col.push(boot_se[i]);
                ci_low_col.push(ci_lo[i]);
                ci_high_col.push(ci_hi[i]);
            }
            display.push_str(&format!("{thick}\n"));

            let mut coef_columns = IndexMap::new();
            coef_columns.insert(
                "variable".into(),
                hay_data::Column::String(ndarray::Array1::from(variable_col)),
            );
            coef_columns.insert(
                "beta".into(),
                hay_data::Column::Float(ndarray::Array1::from(beta_col)),
            );
            coef_columns.insert(
                "orig_se".into(),
                hay_data::Column::Float(ndarray::Array1::from(orig_se_col)),
            );
            coef_columns.insert(
                "boot_se".into(),
                hay_data::Column::Float(ndarray::Array1::from(boot_se_col)),
            );
            coef_columns.insert(
                "ci_low".into(),
                hay_data::Column::Float(ndarray::Array1::from(ci_low_col)),
            );
            coef_columns.insert(
                "ci_high".into(),
                hay_data::Column::Float(ndarray::Array1::from(ci_high_col)),
            );
            let coef_table = Value::DataFrame(Arc::new(
                hay_data::DataFrame::from_columns(coef_columns).unwrap_or_else(|_| {
                    hay_data::DataFrame::from_columns(IndexMap::new()).unwrap()
                }),
            ));

            let mut rep_columns: IndexMap<String, hay_data::Column> = IndexMap::new();
            for j in 0..k {
                let col_name = vnames_owned
                    .get(j)
                    .cloned()
                    .unwrap_or_else(|| format!("x{j}"));
                let col: Vec<f64> = replicate_columns
                    .get(j)
                    .cloned()
                    .unwrap_or_else(|| vec![f64::NAN; n_boot]);
                rep_columns.insert(
                    col_name,
                    hay_data::Column::Float(ndarray::Array1::from(col)),
                );
            }
            let replicates = Value::DataFrame(Arc::new(
                hay_data::DataFrame::from_columns(rep_columns).unwrap_or_else(|_| {
                    hay_data::DataFrame::from_columns(IndexMap::new()).unwrap()
                }),
            ));

            let summary = format!("Bootstrap SE (pairs, n={n_boot})");
            let fit = model_expansion::fit_dict(&[
                ("estimator", Value::Str("pairs".into())),
                ("n_boot", Value::Int(n_boot as i64)),
                ("n_ok", Value::Int(n_boot as i64)),
                ("alpha", Value::Float(alpha)),
                ("coef_table", coef_table),
                ("replicates", replicates),
            ]);
            let fields = vec![("fit".into(), fit)];
            Ok(model_expansion::model_result(
                display,
                summary,
                "BootstrapResult",
                fields,
            ))
        }
    }

    pub(super) fn bootstrap(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let n_boot = Self::bootstrap_reps(opt_map);
        let alpha = Self::bootstrap_alpha(opt_map);
        if args.len() >= 3 {
            self.bootstrap_generic(args, opts, n_boot, alpha)
        } else {
            self.bootstrap_pairs(args, n_boot, alpha)
        }
    }
    pub(super) fn markov(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 2 {
            return Err(HayashiError::Runtime("markov(df, y_var, k=2, p=1)".into()));
        }
        let df = match self.host.eval_expr(&args[0])? {
            Value::DataFrame(d) => d,
            _ => {
                return Err(HayashiError::Type(
                    "markov: first argument must be a DataFrame".into(),
                ))
            }
        };
        let y_name = match &args[1] {
            Expr::Var(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "markov: second argument must be variable name".into(),
                ))
            }
        };
        let mut plugin_options = HashMap::new();
        for key in ["k", "p"] {
            if let Some(value) = opt_map.get(key) {
                plugin_options.insert(key.to_string(), value.clone());
            }
        }
        let plugin_args = vec![Value::DataFrame(df), Value::Str(y_name)];
        if let Some(value) = self
            .host
            .call_builtin_plugin("markov", plugin_args, plugin_options)?
        {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "markov: no plugin registered for builtin 'markov' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }
    fn conditional_plugin(
        &mut self,
        kind: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.host.extract_formula_args(args, opts, false)?;
        let group_col = match opt_map.get("group") {
            Some(Value::Str(s)) => s.clone(),
            None => {
                return Err(HayashiError::Runtime(format!(
                    "{kind} requires group=\"id_col\""
                )))
            }
            _ => return Err(HayashiError::Type(format!("{kind}: group= must be string"))),
        };
        let mut plugin_options = HashMap::new();
        plugin_options.insert("group".into(), Value::Str(group_col));
        if kind == "cmnlogit" {
            match opt_map.get("alts") {
                Some(Value::Int(n)) => {
                    plugin_options.insert("alts".into(), Value::Int(*n));
                }
                Some(Value::Float(f)) => {
                    plugin_options.insert("alts".into(), Value::Int(*f as i64));
                }
                None => {
                    return Err(HayashiError::Runtime(
                        "cmnlogit requires alts=N (number of alternatives)".into(),
                    ))
                }
                _ => return Err(HayashiError::Type("cmnlogit: alts= must be integer".into())),
            }
        }
        let (df, g_formula, display_names) = self.host.prepare_formula(&formula_ast, &df)?;
        let intercept = if kind == "cmnlogit" {
            g_formula.intercept
        } else {
            false
        };
        plugin_options.insert("intercept".into(), Value::Bool(intercept));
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
        if let Some(value) = self
            .host
            .call_builtin_plugin(kind, plugin_args, plugin_options)?
        {
            return Ok(value);
        }
        Err(HayashiError::Runtime(format!(
            "{kind}: no plugin registered for builtin '{kind}' (register GreenersPlugin as 'greeners')"
        )))
    }
    pub(super) fn clogit(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        self.conditional_plugin("clogit", args, opts, opt_map)
    }
    pub(super) fn cpoisson(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        self.conditional_plugin("cpoisson", args, opts, opt_map)
    }
    pub(super) fn cmnlogit(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        self.conditional_plugin("cmnlogit", args, opts, opt_map)
    }
    pub(super) fn gqtest(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime("gqtest(model, split=0.2)".into()));
        }
        let model_val = self.host.eval_expr(&args[0])?;
        let ols = OlsView::require(&model_val, "gqtest")?;
        let split = match opt_map.get("split") {
            Some(Value::Float(v)) => *v,
            Some(Value::Int(v)) => *v as f64,
            _ => 0.2,
        };
        let helper = self.host.call_panel_helper(
            "goldfeld_quandt",
            vec![HostContext::f64_list_value(
                ols.residuals.as_slice().unwrap_or(&[]),
            )],
            HashMap::from([("split".into(), Value::Float(split))]),
        )?;
        let f = HostContext::helper_f64(&helper, "f_stat")?;
        let p = HostContext::helper_f64(&helper, "p_value")?;
        let df1 = HostContext::helper_i64(&helper, "df1")? as usize;
        let df2 = HostContext::helper_i64(&helper, "df2")? as usize;
        let sig = Self::panel_sig_stars(p);
        let sep = "─".repeat(56);
        let conclusion = if p < 0.05 {
            "Reject H0 — evidence of heteroskedasticity"
        } else {
            "Do not reject H0 — no evidence of heteroskedasticity"
        };
        let mut display = String::new();
        display.push_str(&format!("\nGoldfeld-Quandt Test  —  split = {split:.2}\n"));
        display.push_str(&format!("{sep}\n"));
        display.push_str("H₀: homoskedasticity (σ²₁ = σ²₂)\n");
        display.push_str(&format!("{sep}\n"));
        display.push_str(&format!(
            "{:<26} {:>10} {:>10} {:>4}\n",
            "Test", "Statistic", "p-value", ""
        ));
        display.push_str(&format!("{sep}\n"));
        display.push_str(&format!(
            "{:<26} {:>10.4} {:>10.4} {:>4}\n",
            format!("F ~ F({df1},{df2})"),
            f,
            p,
            sig
        ));
        display.push_str(&format!("{sep}\n"));
        display.push_str("(*** p<0.01  ** p<0.05  * p<0.10)\n\n");

        let summary = format!("Goldfeld-Quandt F({df1},{df2})={:.4}, p={:.4}", f, p);
        let fit = model_expansion::fit_dict(&[
            ("test", Value::Str("Goldfeld-Quandt".into())),
            ("f_stat", Value::Float(f)),
            ("p_value", Value::Float(p)),
            ("df1", Value::Int(df1 as i64)),
            ("df2", Value::Int(df2 as i64)),
            ("split", Value::Float(split)),
            ("conclusion", Value::Str(conclusion.into())),
        ]);
        let fields = vec![("fit".into(), fit)];
        Ok(model_expansion::model_result(
            display,
            summary,
            "GoldfeldQuandtResult",
            fields,
        ))
    }
    pub(super) fn bphet(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime("bphet(model)".into()));
        }
        let model_val = self.host.eval_expr(&args[0])?;
        let ols = OlsView::require(&model_val, "bphet")?;
        let x_table = self.host.matrix_value_table("x", &ols.x)?;
        let helper = self.host.call_panel_helper(
            "breusch_pagan",
            vec![
                HostContext::f64_list_value(ols.residuals.as_slice().unwrap_or(&[])),
                x_table,
            ],
            HashMap::new(),
        )?;
        let lm = HostContext::helper_f64(&helper, "lm_stat")?;
        let p = HostContext::helper_f64(&helper, "p_value")?;
        let k = ols.x.ncols().saturating_sub(1);
        let sig = Self::panel_sig_stars(p);
        let sep = "─".repeat(56);
        let conclusion = if p < 0.05 {
            "Reject H0 — evidence of heteroskedasticity"
        } else {
            "Do not reject H0 — no evidence of heteroskedasticity"
        };
        let mut display = String::new();
        display.push_str("\nBreusch-Pagan Heteroskedasticity Test\n");
        display.push_str(&format!("{sep}\n"));
        display.push_str("H₀: homoskedasticity (constant variance)\n");
        display.push_str(&format!("{sep}\n"));
        display.push_str(&format!(
            "{:<26} {:>10} {:>10} {:>4}\n",
            "Test", "Statistic", "p-value", ""
        ));
        display.push_str(&format!("{sep}\n"));
        display.push_str(&format!(
            "{:<26} {:>10.4} {:>10.4} {:>4}\n",
            format!("LM ~ χ²({k})"),
            lm,
            p,
            sig
        ));
        display.push_str(&format!("{sep}\n"));
        display.push_str("(*** p<0.01  ** p<0.05  * p<0.10)\n\n");

        let summary = format!("Breusch-Pagan LM={:.4}, p={:.4}, df={}", lm, p, k);
        let fit = model_expansion::fit_dict(&[
            ("test", Value::Str("Breusch-Pagan".into())),
            ("lm_stat", Value::Float(lm)),
            ("p_value", Value::Float(p)),
            ("df", Value::Int(k as i64)),
            ("conclusion", Value::Str(conclusion.into())),
        ]);
        let fields = vec![("fit".into(), fit)];
        Ok(model_expansion::model_result(
            display,
            summary,
            "BreuschPaganResult",
            fields,
        ))
    }
    pub(super) fn bptest(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 2 {
            return Err(HayashiError::Runtime(
                "bptest(df, y ~ x1+x2, id=\"entity_col\")".into(),
            ));
        }
        let df_name = match &args[0] {
            Expr::Var(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "first argument must be a DataFrame".into(),
                ))
            }
        };
        let df = match self.host.get_value(&df_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => {
                return Err(self
                    .host
                    .runtime_error(format!("'{df_name}' is not a DataFrame")))
            }
        };
        let formula_ast = self.host.resolve_formula(&args[1])?;
        let id_col = match opt_map.get("id") {
            Some(Value::Str(s)) => s.clone(),
            _ => self.host.panel_id(&df_name).ok_or_else(|| {
                self.host
                    .runtime_error(format!("bptest requires id= or xtset({df_name}, id, time)"))
            })?,
        };
        let (df, g_formula, _display) = self.host.prepare_formula(&formula_ast, &df)?;
        let (y_vec, x_mat) = df
            .to_design_matrix(&g_formula)
            .map_err(|e| HayashiError::Runtime(e.to_string()))?;
        // OLS pooled to obtain residuals via plugin helper
        let x_table = self.host.matrix_value_table("x", &x_mat)?;
        let pooled = self.host.call_panel_helper(
            "pooled_ols",
            vec![
                HostContext::f64_list_value(y_vec.as_slice().unwrap_or(&[])),
                x_table,
            ],
            HashMap::new(),
        )?;
        let resids = ndarray::Array1::from(HostContext::helper_vec_f64(&pooled, "residuals")?);
        // Convert id to usize
        let id_vals = self.host.column_f64(&df, &id_col)?;
        let mut id_map: std::collections::HashMap<i64, usize> = std::collections::HashMap::new();
        let mut next_id = 0usize;
        let entity_ids: Vec<usize> = id_vals
            .iter()
            .map(|&v| {
                let key = v as i64;
                *id_map.entry(key).or_insert_with(|| {
                    let id = next_id;
                    next_id += 1;
                    id
                })
            })
            .collect();
        let ids_i64: Vec<i64> = id_vals.iter().map(|&v| v as i64).collect();
        let helper = self.host.call_panel_helper(
            "bplm",
            vec![
                HostContext::f64_list_value(resids.as_slice().unwrap_or(&[])),
                HostContext::i64_list_value(&ids_i64),
            ],
            HashMap::new(),
        )?;
        let lm = HostContext::helper_f64(&helper, "lm_stat")?;
        let p = HostContext::helper_f64(&helper, "p_value")?;
        let _ = entity_ids;
        let n = resids.len();
        let n_entities = id_map.len();
        let t_bar = n as f64 / n_entities as f64;
        let sig = Self::panel_sig_stars(p);
        let conclusion = if p < 0.05 {
            "Reject H0 → individual effects present (use RE or FE)"
        } else {
            "Do not reject H0 → pooled OLS adequate (no individual effects)"
        };

        let mut display = String::new();
        display.push_str(&format!("\n{:=^62}\n", " Breusch-Pagan LM Test (RE) "));
        display.push_str(" H0: σ²_u = 0 — pooled OLS adequate\n");
        display.push_str(&format!("{:-^62}\n", ""));
        display.push_str(&format!(" LM = {lm:.4}    p-value = {p:.4}  {sig}\n"));
        display.push_str(&format!(
            "   n = {}   N = {}   T̄ ≈ {:.1}\n",
            n, n_entities, t_bar
        ));
        display.push_str(&format!(" Conclusion: {conclusion}\n"));
        display.push_str(&format!("{:=^62}\n", ""));

        let summary = format!("Breusch-Pagan LM test: LM={:.4}, p={:.4}", lm, p);
        let fit = model_expansion::fit_dict(&[
            ("test", Value::Str("Breusch-Pagan LM (RE)".into())),
            ("lm_stat", Value::Float(lm)),
            ("p_value", Value::Float(p)),
            ("n", Value::Int(n as i64)),
            ("n_entities", Value::Int(n_entities as i64)),
            ("t_bar", Value::Float(t_bar)),
            ("conclusion", Value::Str(conclusion.into())),
        ]);
        let fields = vec![("fit".into(), fit)];
        Ok(model_expansion::model_result(
            display,
            summary,
            "BreuschPaganResult",
            fields,
        ))
    }
    pub(super) fn wooldridge(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        self.eval_wooldridge(args, opt_map)
    }
    pub(super) fn abtest(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        self.eval_abtest(args, opt_map)
    }
    pub(super) fn sur(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 3 {
            return Err(HayashiError::Runtime(
                "sur(df, y1~x1+x2, y2~x3+x4, ...) requires df + at least 2 formulas".into(),
            ));
        }
        let df_name = match &args[0] {
            Expr::Var(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "first argument must be a DataFrame".into(),
                ))
            }
        };
        let df = match self.host.get_value(&df_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => {
                return Err(self
                    .host
                    .runtime_error(format!("'{df_name}' is not a DataFrame")))
            }
        };
        let mut equation_tables: Vec<Value> = Vec::new();
        let mut names: Vec<String> = Vec::new();
        let mut eq_var_names: Vec<Vec<String>> = Vec::new();

        for arg in &args[1..] {
            let formula_ast = self.host.resolve_formula(arg)?;
            let (df, g_formula, _display) = self.host.prepare_formula(&formula_ast, &df)?;
            let (y, x) = df
                .to_design_matrix(&g_formula)
                .map_err(|e| HayashiError::Runtime(e.to_string()))?;
            let var_names = df
                .formula_var_names(&g_formula)
                .map_err(|e| HayashiError::Runtime(e.to_string()))?;
            equation_tables.push(self.host.equation_value_table(&y, &x)?);
            names.push(formula_ast.lhs.clone());
            eq_var_names.push(var_names);
        }
        let nested_var_names: Vec<Value> = eq_var_names
            .iter()
            .map(|names| Value::List(Arc::new(names.iter().cloned().map(Value::Str).collect())))
            .collect();
        let plugin_args = vec![
            Value::List(Arc::new(equation_tables)),
            Value::List(Arc::new(names.into_iter().map(Value::Str).collect())),
            Value::List(Arc::new(nested_var_names)),
        ];
        if let Some(value) = self
            .host
            .call_builtin_plugin("sur", plugin_args, HashMap::new())?
        {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "sur: no plugin registered for builtin 'sur' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }
    pub(super) fn ic(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime(
                "ic() requires at least one model".into(),
            ));
        }
        struct IcRow {
            label: String,
            ll: f64,
            k: usize,
            n: usize,
            aic: f64,
            bic: f64,
        }
        let mut rows: Vec<IcRow> = Vec::new();
        for arg in args {
            let label = match arg {
                Expr::Var(name) => name.clone(),
                _ => "model".to_string(),
            };
            let val = self.host.eval_expr(arg)?;
            let (ll, k, n) = match &val {
                Value::Model(m) => {
                    let mv = m.to_model_view();
                    let ll = match mv
                        .fit
                        .get("log_lik")
                        .or_else(|| mv.fit.get("log_likelihood"))
                    {
                        Some(Value::Float(v)) => *v,
                        Some(Value::Int(v)) => *v as f64,
                        _ => {
                            return Err(HayashiError::Runtime(format!(
                                "ic(): '{label}' has no log-likelihood"
                            )))
                        }
                    };
                    let k = mv.params.len();
                    let n = mv
                        .n_obs()
                        .or_else(|| mv.x.as_ref().map(|x| x.nrows()))
                        .or_else(|| mv.residuals.as_ref().map(|r| r.len()))
                        .unwrap_or(0);
                    (ll, k, n)
                }

                _ => {
                    return Err(HayashiError::Runtime(format!(
                    "ic(): model '{label}' has no log-likelihood available for ic() — use print()"
                )))
                }
            };
            let aic = -2.0 * ll + 2.0 * k as f64;
            let bic = -2.0 * ll + (k as f64) * (n as f64).ln();
            rows.push(IcRow {
                label,
                ll,
                k,
                n,
                aic,
                bic,
            });
        }
        // Sort by AIC
        rows.sort_by(|a, b| {
            a.aic
                .partial_cmp(&b.aic)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let min_aic = rows.first().map(|r| r.aic).unwrap_or(0.0);
        let delta_aics: Vec<f64> = rows.iter().map(|r| r.aic - min_aic).collect();
        let rel: Vec<f64> = delta_aics.iter().map(|d| (-d / 2.0).exp()).collect();
        let sum_rel: f64 = rel.iter().sum();
        let weights: Vec<f64> = rel
            .iter()
            .map(|w| if sum_rel > 0.0 { w / sum_rel } else { 0.0 })
            .collect();

        let best_aic = rows.first().map(|r| r.label.clone()).unwrap_or_default();
        let best_bic = rows
            .iter()
            .min_by(|a, b| a.bic.total_cmp(&b.bic))
            .map(|r| r.label.clone())
            .unwrap_or_default();

        let mut display = String::new();
        display.push_str(&format!("\n{:=^80}\n", " Information Criteria "));
        display.push_str(&format!(
            "{:<20} {:>6} {:>6} {:>12} {:>12} {:>8} {:>8}\n",
            "Model", "N", "k", "Log-Lik", "AIC", "ΔAIC", "BIC"
        ));
        display.push_str(&format!("{:-^80}\n", ""));
        for row in &rows {
            display.push_str(&format!(
                "{:<20} {:>6} {:>6} {:>12.4} {:>12.4} {:>8.4} {:>12.4}\n",
                row.label,
                row.n,
                row.k,
                row.ll,
                row.aic,
                row.aic - min_aic,
                row.bic
            ));
        }
        if rows.len() > 1 {
            display.push_str(&format!("{:-^80}\n", ""));
            display.push_str(&format!(
                " Best AIC: {}   Best BIC: {}\n",
                best_aic, best_bic
            ));
            display.push_str(&format!(
                " Akaike weights: {}\n",
                rows.iter()
                    .zip(weights.iter())
                    .map(|(r, w)| format!("{}={:.3}", r.label, w))
                    .collect::<Vec<_>>()
                    .join("  ")
            ));
        }
        display.push_str(&format!("{:=^80}\n", ""));

        let model_col: Vec<String> = rows.iter().map(|r| r.label.clone()).collect();
        let n_col: Vec<i64> = rows.iter().map(|r| r.n as i64).collect();
        let k_col: Vec<i64> = rows.iter().map(|r| r.k as i64).collect();
        let ll_col: Vec<f64> = rows.iter().map(|r| r.ll).collect();
        let aic_col: Vec<f64> = rows.iter().map(|r| r.aic).collect();
        let delta_col: Vec<f64> = rows.iter().map(|r| r.aic - min_aic).collect();
        let bic_col: Vec<f64> = rows.iter().map(|r| r.bic).collect();

        let mut columns = IndexMap::new();
        columns.insert(
            "model".into(),
            hay_data::Column::String(ndarray::Array1::from(model_col)),
        );
        columns.insert(
            "n".into(),
            hay_data::Column::Int(ndarray::Array1::from(n_col)),
        );
        columns.insert(
            "k".into(),
            hay_data::Column::Int(ndarray::Array1::from(k_col)),
        );
        columns.insert(
            "log_likelihood".into(),
            hay_data::Column::Float(ndarray::Array1::from(ll_col)),
        );
        columns.insert(
            "aic".into(),
            hay_data::Column::Float(ndarray::Array1::from(aic_col)),
        );
        columns.insert(
            "delta_aic".into(),
            hay_data::Column::Float(ndarray::Array1::from(delta_col)),
        );
        columns.insert(
            "bic".into(),
            hay_data::Column::Float(ndarray::Array1::from(bic_col)),
        );
        columns.insert(
            "akaike_weight".into(),
            hay_data::Column::Float(ndarray::Array1::from(weights)),
        );
        let comparison = Value::DataFrame(Arc::new(
            hay_data::DataFrame::from_columns(columns)
                .unwrap_or_else(|_| hay_data::DataFrame::from_columns(IndexMap::new()).unwrap()),
        ));

        let summary = format!(
            "IC comparison ({} models); best AIC={}, best BIC={}",
            rows.len(),
            best_aic,
            best_bic
        );
        let fit = model_expansion::fit_dict(&[
            ("n_models", Value::Int(rows.len() as i64)),
            ("best_aic", Value::Str(best_aic)),
            ("best_bic", Value::Str(best_bic)),
            ("comparison", comparison),
        ]);
        let fields = vec![("fit".into(), fit)];
        Ok(model_expansion::model_result(
            display,
            summary,
            "ICComparisonResult",
            fields,
        ))
    }
    pub(super) fn akaike_weights(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(self
                .host
                .runtime_error("akaike_weights(m1, m2, ...) requires at least one model"));
        }
        let mut labels: Vec<String> = Vec::new();
        let mut aics: Vec<f64> = Vec::new();
        for arg in args {
            let label = match arg {
                Expr::Var(name) => name.clone(),
                _ => "model".to_string(),
            };
            let val = self.host.eval_expr(arg)?;
            let ll = match &val {
                Value::Model(m) => {
                    let mv = m.to_model_view();
                    match mv
                        .fit
                        .get("log_lik")
                        .or_else(|| mv.fit.get("log_likelihood"))
                    {
                        Some(Value::Float(v)) => *v,
                        Some(Value::Int(v)) => *v as f64,
                        _ => {
                            return Err(self.host.runtime_error(format!(
                                "akaike_weights: '{label}' has no log-likelihood"
                            )))
                        }
                    }
                }

                _ => {
                    return Err(self
                        .host
                        .runtime_error(format!("akaike_weights: '{label}' has no log-likelihood")))
                }
            };
            let k = match &val {
                Value::Model(m) => m.to_model_view().params.len(),

                _ => 0,
            };
            labels.push(label);
            aics.push(-2.0 * ll + 2.0 * k as f64);
        }
        let helper = self.host.call_panel_helper(
            "akaike_weights",
            vec![HostContext::f64_list_value(&aics)],
            HashMap::new(),
        )?;
        let deltas = HostContext::helper_vec_f64(&helper, "deltas")?;
        let weights = HostContext::helper_vec_f64(&helper, "weights")?;
        let mut out = std::collections::HashMap::new();
        for (i, label) in labels.iter().enumerate() {
            out.insert(label.clone(), Value::Float(weights[i]));
        }
        // Print summary
        let sep = "─".repeat(50);
        println!("\nAkaike Weights");
        println!("{sep}");
        println!(
            "{:<20} {:>10} {:>10} {:>10}",
            "Model", "AIC", "ΔAIC", "Weight"
        );
        println!("{sep}");
        for (i, label) in labels.iter().enumerate() {
            println!(
                "{:<20} {:>10.2} {:>10.2} {:>10.4}",
                label, aics[i], deltas[i], weights[i]
            );
        }
        println!("{sep}");
        println!();
        Ok(Value::Dict(Arc::new(out)))
    }
    pub(super) fn lrtest(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 2 {
            return Err(self
                .host
                .runtime_error("lrtest(m_restricted, m_unrestricted) requires two nested models"));
        }
        let v_r = self.host.eval_expr(&args[0])?;
        let v_u = self.host.eval_expr(&args[1])?;
        // Extract (log_likelihood, n_params) from a model Value
        let extract = |v: &Value| -> Result<(f64, usize)> {
            Ok(match v {
            Value::Model(m) => {
                let mv = m.to_model_view();
                let ll = match mv.fit.get("log_lik").or_else(|| mv.fit.get("log_likelihood")) {
                    Some(Value::Float(v)) => *v,
                    Some(Value::Int(v)) => *v as f64,
                    _ => {
                        return Err(HayashiError::Runtime(
                            "lrtest: model has no log-likelihood".into(),
                        ))
                    }
                };
                (ll, mv.params.len())
            }

            _ => {
                return Err(HayashiError::Runtime(
                    "lrtest: model has no log-likelihood — supports OLS, logit/probit, Poisson, NegBin, Tobit, Ordered, Mixed, ZI, GLM, GARCH, ARIMA".into(),
                ))
            }
        })
        };
        let (ll_r, k_r) = extract(&v_r)?;
        let (ll_u, k_u) = extract(&v_u)?;
        let helper = self.host.call_panel_helper(
            "lr_test",
            vec![
                Value::Float(ll_r),
                Value::Float(ll_u),
                Value::Int(k_r as i64),
                Value::Int(k_u as i64),
            ],
            HashMap::new(),
        )?;
        print!("{}", HostContext::helper_str(&helper, "display")?);
        let mut map = HashMap::new();
        map.insert("test".into(), Value::Str("Likelihood-Ratio Test".into()));
        map.insert(
            "lr_stat".into(),
            Value::Float(HostContext::helper_f64(&helper, "lr_stat")?),
        );
        map.insert(
            "df".into(),
            Value::Int(HostContext::helper_i64(&helper, "df")?),
        );
        map.insert(
            "p_value".into(),
            Value::Float(HostContext::helper_f64(&helper, "p_value")?),
        );
        map.insert(
            "ll_restricted".into(),
            Value::Float(HostContext::helper_f64(&helper, "ll_restricted")?),
        );
        map.insert(
            "ll_unrestricted".into(),
            Value::Float(HostContext::helper_f64(&helper, "ll_unrestricted")?),
        );
        Ok(Value::Dict(Arc::new(map)))
    }
    pub(super) fn fe(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df, _df_name, id_col) = self
            .host
            .extract_panel_args_allow_no_intercept(args, opt_map)?;
        let (df, g_formula, display_names) = self
            .host
            .prepare_formula_allow_no_intercept(&formula_ast, &df)?;
        let mut plugin_options = HashMap::new();
        for key in ["cov", "cluster", "cluster2", "nw"] {
            if let Some(value) = opt_map.get(key) {
                plugin_options.insert(key.to_string(), value.clone());
            }
        }
        plugin_options.insert("id".into(), Value::Str(id_col));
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
        if let Some(value) = self
            .host
            .call_builtin_plugin("fe", plugin_args, plugin_options)?
        {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "fe: no plugin registered for builtin 'fe' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }
    pub(super) fn re(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df, _df_name, id_col) = self.host.extract_panel_args(args, opt_map)?;
        let (df, g_formula, display_names) = self.host.prepare_formula(&formula_ast, &df)?;
        let mut plugin_options = HashMap::new();
        plugin_options.insert("id".into(), Value::Str(id_col));
        plugin_options.insert("intercept".into(), Value::Bool(g_formula.intercept));
        if g_formula.independents.is_empty() {
            plugin_options.insert("intercept_only".into(), Value::Bool(true));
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
        if let Some(value) = self
            .host
            .call_builtin_plugin("re", plugin_args, plugin_options)?
        {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "re: no plugin registered for builtin 're' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }
    fn panel_formula_plugin(
        &mut self,
        kind: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
        keys: &[&str],
        require_time: bool,
    ) -> Result<Value> {
        let (formula_ast, df, df_name, id_col) = self.host.extract_panel_args(args, opt_map)?;
        let time_col = if require_time {
            Some(self.host.get_time_col(&df_name, opt_map)?)
        } else {
            None
        };
        let (df, g_formula, display_names) = self.host.prepare_formula(&formula_ast, &df)?;
        let mut plugin_options = HashMap::new();
        for key in keys {
            if let Some(value) = opt_map.get(*key) {
                plugin_options.insert((*key).to_string(), value.clone());
            }
        }
        plugin_options.insert("id".into(), Value::Str(id_col));
        if let Some(time_col) = time_col {
            plugin_options.insert("time".into(), Value::Str(time_col));
        }
        plugin_options.insert("intercept".into(), Value::Bool(g_formula.intercept));
        if g_formula.independents.is_empty() {
            plugin_options.insert("intercept_only".into(), Value::Bool(true));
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
        if let Some(value) = self
            .host
            .call_builtin_plugin(kind, plugin_args, plugin_options)?
        {
            return Ok(value);
        }
        Err(HayashiError::Runtime(format!(
            "{kind}: no plugin registered for builtin '{kind}' (register GreenersPlugin as 'greeners')"
        )))
    }
    pub(super) fn be(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        self.panel_formula_plugin("be", args, opts, opt_map, &[], false)
    }
    pub(super) fn ftest_fe(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        // ftest_fe(formula, df, id=col)
        // H₀: all individual effects are zero (pooled OLS adequate)
        // H₁: individual effects exist (use FE)
        let (formula_ast, df, _df_name, id_col) = self.host.extract_panel_args(args, opt_map)?;
        let (df, g_formula_base, display_names) = self.host.prepare_formula(&formula_ast, &df)?;

        // FE (within) — sem intercept, via the in-process plugin
        let mut fe_options = HashMap::new();
        fe_options.insert("id".into(), Value::Str(id_col.clone()));
        fe_options.insert(
            "terms".into(),
            Value::List(Arc::new(
                display_names.iter().cloned().map(Value::Str).collect(),
            )),
        );
        let fe_args = vec![
            Value::DataFrame(df.clone()),
            Value::Str(g_formula_base.dependent.clone()),
            Value::List(Arc::new(
                g_formula_base
                    .independents
                    .iter()
                    .cloned()
                    .map(Value::Str)
                    .collect(),
            )),
        ];
        let fe_value = self.host.call_builtin_plugin("fe", fe_args, fe_options)?
            .ok_or_else(|| {
                HayashiError::Runtime(
                    "ftest_fe: no plugin registered for builtin 'fe' (register GreenersPlugin as 'greeners')"
                        .into(),
                )
            })?;
        let fe_view = fe_value.to_model_view().ok_or_else(|| {
            HayashiError::Runtime("ftest_fe: plugin FE result is not a model".into())
        })?;
        let fit_number = |key: &str| -> Result<f64> {
            match fe_view.fit.get(key) {
                Some(Value::Float(v)) => Ok(*v),
                Some(Value::Int(v)) => Ok(*v as f64),
                _ => Err(HayashiError::Runtime(format!(
                    "ftest_fe: plugin FE result is missing '{key}'"
                ))),
            }
        };
        let sigma_fe = fit_number("sigma")?;
        let df_resid_fe = fit_number("df_resid")?;
        let n = fit_number("n_obs")? as usize;
        let n_entities = fit_number("n_entities")? as usize;
        let k = fe_view.params.len();

        // Pooled OLS (com intercept) + FE F-test via plugin helper
        let (y_pool, x_pool) = df
            .to_design_matrix(&g_formula_base)
            .map_err(|e| HayashiError::Runtime(e.to_string()))?;
        let ssr_fe = sigma_fe.powi(2) * df_resid_fe;
        let x_pool_table = self.host.matrix_value_table("x", &x_pool)?;
        let helper = self.host.call_panel_helper(
            "f_test_fe",
            vec![
                HostContext::f64_list_value(y_pool.as_slice().unwrap_or(&[])),
                x_pool_table,
                Value::Float(ssr_fe),
                Value::Int(n as i64),
                Value::Int(n_entities as i64),
                Value::Int(k as i64),
            ],
            HashMap::new(),
        )?;
        let f_stat = HostContext::helper_f64(&helper, "f_stat")?;
        let p = HostContext::helper_f64(&helper, "p_value")?;
        let ssr_pooled = HostContext::helper_f64(&helper, "ssr_pooled")?;

        let df_num = n_entities - 1;
        let df_denom = n - n_entities - k;
        let sig = if p < 0.01 {
            "***"
        } else if p < 0.05 {
            "**"
        } else if p < 0.10 {
            "*"
        } else {
            ""
        };
        let verdict = if p < 0.05 {
            "Reject H₀ → individual fixed effects are significant (use FE)"
        } else {
            "Do not reject H₀ → pooled OLS adequate (individual effects not significant)"
        };

        let thick = "═".repeat(62);
        let thin = "─".repeat(62);
        let mut out = String::new();
        out.push_str(&format!("\n{thick}\n"));
        out.push_str(" F-test: Fixed Effects vs Pooled OLS\n");
        out.push_str(" H₀: all individual effects are zero\n");
        out.push_str(&format!("{thick}\n"));
        out.push_str("\n── Sum of Squared Residuals\n");
        out.push_str(&format!("   SSR pooled = {:.6}\n", ssr_pooled));
        out.push_str(&format!("   SSR FE     = {:.6}\n", ssr_fe));
        out.push_str("\n── Statistic\n");
        out.push_str(&format!(
            "   F({}, {}) = {:.4}   p = {:.4}  {}\n",
            df_num, df_denom, f_stat, p, sig
        ));
        out.push_str("\n── Conclusion\n");
        out.push_str(&format!("   {}\n", verdict));
        out.push_str(&format!("\n{thin}\n"));
        out.push_str("   *** p<0.01  ** p<0.05  * p<0.10\n");
        out.push_str(&format!("{thick}\n"));
        let mut fields = HashMap::new();
        fields.insert(
            "test".into(),
            Value::Str("F-test: Fixed Effects vs Pooled OLS".into()),
        );
        fields.insert("f_stat".into(), Value::Float(f_stat));
        fields.insert("df_num".into(), Value::Int(df_num as i64));
        fields.insert("df_denom".into(), Value::Int(df_denom as i64));
        fields.insert("p_value".into(), Value::Float(p));
        fields.insert("conclusion".into(), Value::Str(verdict.into()));
        fields.insert("ssr_pooled".into(), Value::Float(ssr_pooled));
        fields.insert("ssr_fe".into(), Value::Float(ssr_fe));
        Ok(HostContext::diag_with(out, fields))
    }
    pub(super) fn pesaran_cd(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        // pesaran_cd(formula, df, id=col)
        // H₀: residuals independent across entities (no cross-sectional dependence)
        // H₁: cross-sectional dependence present
        let (formula_ast, df, _df_name, id_col) = self.host.extract_panel_args(args, opt_map)?;
        let (df, g_formula, _display) = self.host.prepare_formula(&formula_ast, &df)?;

        // OLS pooled for residuals
        let (y_vec, x_mat) = df
            .to_design_matrix(&g_formula)
            .map_err(|e| HayashiError::Runtime(e.to_string()))?;
        let x_table = self.host.matrix_value_table("x", &x_mat)?;
        let pooled = self.host.call_panel_helper(
            "pooled_ols",
            vec![
                HostContext::f64_list_value(y_vec.as_slice().unwrap_or(&[])),
                x_table,
            ],
            HashMap::new(),
        )?;
        let residuals = ndarray::Array1::from(HostContext::helper_vec_f64(&pooled, "residuals")?);

        // Entity IDs
        let entity_ids: Vec<usize> = if let Ok(ids) = df.get_int(&id_col) {
            ids.iter().map(|&v| v as usize).collect()
        } else if let Ok(floats) = df.get(&id_col) {
            floats.iter().map(|&v| v as usize).collect()
        } else {
            return Err(HayashiError::Runtime(format!(
                "pesaran_cd: column '{id_col}' not found"
            )));
        };

        let n_entities = {
            let mut s = std::collections::HashSet::new();
            for &id in &entity_ids {
                s.insert(id);
            }
            s.len()
        };
        let t_bar = residuals.len() as f64 / n_entities as f64;

        let ids_i64: Vec<i64> = entity_ids.iter().map(|&v| v as i64).collect();
        let helper = self.host.call_panel_helper(
            "pesaran_cd",
            vec![
                HostContext::f64_list_value(residuals.as_slice().unwrap_or(&[])),
                HostContext::i64_list_value(&ids_i64),
            ],
            HashMap::new(),
        )?;
        let cd = HostContext::helper_f64(&helper, "cd_stat")?;
        let p = HostContext::helper_f64(&helper, "p_value")?;

        let sig = if p < 0.01 {
            "***"
        } else if p < 0.05 {
            "**"
        } else if p < 0.10 {
            "*"
        } else {
            ""
        };
        let verdict = if p < 0.05 {
            "Reject H₀ → cross-sectional dependence present"
        } else {
            "Do not reject H₀ → no evidence of cross-sectional dependence"
        };

        let thick = "═".repeat(62);
        let thin = "─".repeat(62);
        let mut out = String::new();
        out.push_str(&format!("\n{thick}\n"));
        out.push_str(" Pesaran CD Test (cross-sectional dependence)\n");
        out.push_str(" H₀: ρ_ij = 0 for all i≠j  (residuals independent)\n");
        out.push_str(&format!("{thick}\n"));
        out.push_str(&format!(
            "\n── Panel: N={} entities   T̄≈{:.1}\n",
            n_entities, t_bar
        ));
        out.push_str("\n── Statistic\n");
        out.push_str(&format!(
            "   CD ~ N(0,1) = {:.4}   p = {:.4}  {}\n",
            cd, p, sig
        ));
        out.push_str("\n── Conclusion\n");
        out.push_str(&format!("   {}\n", verdict));
        out.push_str(&format!("\n{thin}\n"));
        out.push_str("   *** p<0.01  ** p<0.05  * p<0.10\n");
        out.push_str(&format!("{thick}\n"));
        let mut fields = HashMap::new();
        fields.insert("test".into(), Value::Str("Pesaran CD Test".into()));
        fields.insert("cd_stat".into(), Value::Float(cd));
        fields.insert("p_value".into(), Value::Float(p));
        fields.insert("n_entities".into(), Value::Int(n_entities as i64));
        fields.insert("t_bar".into(), Value::Float(t_bar));
        fields.insert("conclusion".into(), Value::Str(verdict.into()));
        Ok(HostContext::diag_with(out, fields))
    }
    pub(super) fn bplm(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        // bplm(formula, df, id=col)
        // H₀: no individual effects (σ²_u = 0) — pooled OLS adequate
        // H₁: individual effects exist — use FE or RE
        let (formula_ast, df, _df_name, id_col) = self.host.extract_panel_args(args, opt_map)?;
        let (df, g_formula, _display) = self.host.prepare_formula(&formula_ast, &df)?;

        // OLS pooled to obtain residuals via plugin helper
        let (y_vec, x_mat) = df
            .to_design_matrix(&g_formula)
            .map_err(|e| HayashiError::Runtime(e.to_string()))?;
        let x_table = self.host.matrix_value_table("x", &x_mat)?;
        let pooled = self.host.call_panel_helper(
            "pooled_ols",
            vec![
                HostContext::f64_list_value(y_vec.as_slice().unwrap_or(&[])),
                x_table,
            ],
            HashMap::new(),
        )?;
        let residuals = ndarray::Array1::from(HostContext::helper_vec_f64(&pooled, "residuals")?);

        // Entity IDs → usize
        let entity_ids: Vec<usize> = if let Ok(ids) = df.get_int(&id_col) {
            ids.iter().map(|&v| v as usize).collect()
        } else if let Ok(floats) = df.get(&id_col) {
            floats.iter().map(|&v| v as usize).collect()
        } else {
            return Err(HayashiError::Runtime(format!(
                "bplm: column '{id_col}' not found or not usable as ID"
            )));
        };

        let n = residuals.len();
        let n_entities = {
            let mut ids_set = std::collections::HashSet::new();
            for &id in &entity_ids {
                ids_set.insert(id);
            }
            ids_set.len()
        };
        let t_bar = n as f64 / n_entities as f64;

        let ids_i64: Vec<i64> = entity_ids.iter().map(|&v| v as i64).collect();
        let helper = self.host.call_panel_helper(
            "bplm",
            vec![
                HostContext::f64_list_value(residuals.as_slice().unwrap_or(&[])),
                HostContext::i64_list_value(&ids_i64),
            ],
            HashMap::new(),
        )?;
        let lm = HostContext::helper_f64(&helper, "lm_stat")?;
        let p = HostContext::helper_f64(&helper, "p_value")?;

        let sig = Self::panel_sig_stars(p);
        let verdict = if p < 0.05 {
            "Reject H₀ → individual effects present (use FE or RE)"
        } else {
            "Do not reject H₀ → pooled OLS adequate (no individual effects)"
        };

        let thick = "═".repeat(62);
        let thin = "─".repeat(62);
        let mut display = String::new();
        display.push_str(&format!("\n{thick}\n"));
        display.push_str(" Breusch-Pagan LM Test (individual effects)\n");
        display.push_str(" H₀: σ²_u = 0  (no individual effects)\n");
        display.push_str(&format!("{thick}\n"));
        display.push_str("\n── Panel Data\n");
        display.push_str(&format!(
            "   n = {}   N = {}   T̄ ≈ {:.1}\n",
            n, n_entities, t_bar
        ));
        display.push_str("\n── Statistic\n");
        display.push_str(&format!(
            "   LM ~ χ²(1) = {:.4}   p = {:.4}  {}\n",
            lm, p, sig
        ));
        display.push_str("\n── Conclusion\n");
        display.push_str(&format!("   {}\n", verdict));
        display.push_str(&format!("\n{thin}\n"));
        display.push_str("   *** p<0.01  ** p<0.05  * p<0.10\n");
        display.push_str(&format!("{thick}\n"));

        let summary = format!("Breusch-Pagan LM test: LM={:.4}, p={:.4}", lm, p);
        let fit = model_expansion::fit_dict(&[
            ("test", Value::Str("Breusch-Pagan LM Test".into())),
            ("lm_stat", Value::Float(lm)),
            ("p_value", Value::Float(p)),
            ("n", Value::Int(n as i64)),
            ("n_entities", Value::Int(n_entities as i64)),
            ("t_bar", Value::Float(t_bar)),
            ("conclusion", Value::Str(verdict.into())),
        ]);
        let fields = vec![("fit".into(), fit)];
        Ok(model_expansion::model_result(
            display,
            summary,
            "BreuschPaganResult",
            fields,
        ))
    }
    pub(super) fn chamberlain(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        // chamberlain(formula, df, id=col, time=col)
        // H₀: Π_s = 0 for all s (RE consistent)
        // H₁: at least one Π_s ≠ 0 (effects correlated with X — use FE)
        // Generalization of Mundlak: uses values in ALL periods, not just the mean
        let (formula_ast, df, df_name, id_col) = self.host.extract_panel_args(args, opt_map)?;
        let time_col = self.host.get_time_col(&df_name, opt_map)?;

        let (df, g_formula, _display) = self.host.prepare_formula(&formula_ast, &df)?;

        let (y_vec, x_mat) = df
            .to_design_matrix(&g_formula)
            .map_err(|e| HayashiError::Runtime(e.to_string()))?;

        let entity_ids: Vec<i64> = if let Ok(ids) = df.get_int(&id_col) {
            ids.to_vec()
        } else if let Ok(floats) = df.get(&id_col) {
            floats.iter().map(|&v| v as i64).collect()
        } else {
            return Err(HayashiError::Runtime(format!(
                "chamberlain: id column '{id_col}' not found"
            )));
        };

        let time_vals: Vec<f64> = if let Ok(arr) = df.get(&time_col) {
            arr.to_vec()
        } else if let Ok(arr) = df.get_int(&time_col) {
            arr.iter().map(|&v| v as f64).collect()
        } else {
            return Err(HayashiError::Runtime(format!(
                "chamberlain: time column '{time_col}' not found"
            )));
        };

        let x_table = self.host.matrix_value_table("x", &x_mat)?;
        let helper = self.host.call_panel_helper(
            "chamberlain",
            vec![
                HostContext::f64_list_value(y_vec.as_slice().unwrap_or(&[])),
                x_table,
                HostContext::i64_list_value(&entity_ids),
                HostContext::f64_list_value(&time_vals),
            ],
            HashMap::new(),
        )?;
        let f_stat = HostContext::helper_f64(&helper, "f_stat")?;
        let p = HostContext::helper_f64(&helper, "p_value")?;
        let k_active = HostContext::helper_i64(&helper, "k_active")? as usize;
        let df_denom = HostContext::helper_i64(&helper, "df_denom")? as usize;
        let n_entities = HostContext::helper_i64(&helper, "n_entities")? as usize;
        let t_count = HostContext::helper_i64(&helper, "t_count")? as usize;

        let n_obs = y_vec.len();
        let df1 = k_active;

        let sig = if p < 0.01 {
            "***"
        } else if p < 0.05 {
            "**"
        } else if p < 0.10 {
            "*"
        } else {
            ""
        };
        let verdict = if p < 0.05 {
            "Reject H₀ → individual effects correlated with X (prefer FE)"
        } else {
            "Do not reject H₀ → RE consistent (no period-specific correlation)"
        };

        let thick = "═".repeat(70);
        let thin = "─".repeat(70);
        let mut out = String::new();
        out.push_str(&format!("\n{thick}\n"));
        out.push_str(" Chamberlain Test (period-specific correlation with individual effects)\n");
        out.push_str(" H₀: Π_s = 0 ∀s  (RE consistent)\n");
        out.push_str(&format!("{thick}\n"));
        out.push_str(&format!(
            "\n── Panel: n={} obs   N={} entities   T={} periods\n",
            n_obs, n_entities, t_count
        ));
        out.push_str(&format!(
            "   Chamberlain augmentation columns: {} (k×T, after removing zero-variance)\n",
            k_active
        ));
        if t_count > 6 {
            out.push_str(&format!(
                "   ⚠ T={} — with large T the test has low power in finite samples\n",
                t_count
            ));
        }
        out.push_str("\n── Joint test H₀: all Π_s = 0\n");
        out.push_str(&format!(
            "   F({}, {}) = {:.4}   p = {:.4}  {}\n",
            df1, df_denom, f_stat, p, sig
        ));
        out.push_str("\n── Conclusion\n");
        out.push_str(&format!("   {}\n", verdict));
        out.push_str(&format!("\n{thin}\n"));
        out.push_str("   *** p<0.01  ** p<0.05  * p<0.10\n");
        out.push_str("   More general test than Mundlak — includes values in all T periods\n");
        out.push_str(&format!("{thick}\n"));
        let mut fields = HashMap::new();
        fields.insert("test".into(), Value::Str("Chamberlain Test".into()));
        fields.insert("f_stat".into(), Value::Float(f_stat));
        fields.insert("df_num".into(), Value::Int(df1 as i64));
        fields.insert("df_denom".into(), Value::Int(df_denom as i64));
        fields.insert("p_value".into(), Value::Float(p));
        fields.insert("n_obs".into(), Value::Int(n_obs as i64));
        fields.insert("n_entities".into(), Value::Int(n_entities as i64));
        fields.insert("n_periods".into(), Value::Int(t_count as i64));
        fields.insert("k_active".into(), Value::Int(k_active as i64));
        fields.insert("conclusion".into(), Value::Str(verdict.into()));
        Ok(HostContext::diag_with(out, fields))
    }

    #[allow(non_snake_case)]
    pub(super) fn mundlak_OLD_REMOVED(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df, _df_name, id_col) = self.host.extract_panel_args(args, opt_map)?;
        let (df, g_formula, _display) = self.host.prepare_formula(&formula_ast, &df)?;

        let (y_vec, x_mat) = df
            .to_design_matrix(&g_formula)
            .map_err(|e| HayashiError::Runtime(e.to_string()))?;

        let entity_ids: Vec<i64> = if let Ok(ids) = df.get_int(&id_col) {
            ids.to_vec()
        } else if let Ok(floats) = df.get(&id_col) {
            floats.iter().map(|&v| v as i64).collect()
        } else {
            return Err(HayashiError::Runtime(format!(
                "mundlak: column '{id_col}' not found"
            )));
        };

        // Names of time-varying regressors (excluding "const")
        let var_names = df
            .formula_var_names(&g_formula)
            .map_err(|e| HayashiError::Runtime(e.to_string()))?;
        let non_const_names: Vec<&str> = var_names
            .iter()
            .filter(|n| n.as_str() != "const")
            .map(|s| s.as_str())
            .collect();

        let n = y_vec.len();
        let n_entities = {
            let mut s = std::collections::HashSet::new();
            for &id in &entity_ids {
                s.insert(id);
            }
            s.len()
        };

        let x_table = self.host.matrix_value_table("x", &x_mat)?;
        let helper = self.host.call_panel_helper(
            "mundlak",
            vec![
                HostContext::f64_list_value(y_vec.as_slice().unwrap_or(&[])),
                x_table,
                HostContext::i64_list_value(&entity_ids),
            ],
            HashMap::new(),
        )?;
        let f_stat = HostContext::helper_f64(&helper, "f_stat")?;
        let p = HostContext::helper_f64(&helper, "p_value")?;
        let k = HostContext::helper_i64(&helper, "k")? as usize;
        let gamma_hat = HostContext::helper_vec_f64(&helper, "gamma")?;
        let gamma_se = HostContext::helper_vec_f64(&helper, "gamma_se")?;

        let df1 = k;
        let df2_exact = if n > 2 * k + 1 { n - 2 * k - 1 } else { 1 };

        let sig = if p < 0.01 {
            "***"
        } else if p < 0.05 {
            "**"
        } else if p < 0.10 {
            "*"
        } else {
            ""
        };
        let verdict = if p < 0.05 {
            "Reject H₀ → individual effects correlated with X (prefer FE)"
        } else {
            "Do not reject H₀ → RE consistent (no evidence of correlation with effects)"
        };

        let thick = "═".repeat(70);
        let thin = "─".repeat(70);
        let mut out = String::new();
        out.push_str(&format!("\n{thick}\n"));
        out.push_str(" Mundlak Test (correlation between regressors and individual effects)\n");
        out.push_str(" H₀: γ = 0  (RE consistent)\n");
        out.push_str(&format!("{thick}\n"));
        out.push_str(&format!(
            "\n── Panel: n={} obs   N={} entities   k={} time-varying regressors\n",
            n, n_entities, k
        ));
        out.push_str("\n── Coefficients on individual means (X̄_i)\n");
        out.push_str(&format!(
            "   {:<18} {:>10}  {:>10}  {:>8}\n",
            "Variable (X̄)", "γ̂", "SE", "t"
        ));
        out.push_str(&format!("   {}\n", "─".repeat(52)));
        for i in 0..k {
            let t_i = if gamma_se[i] > 1e-15 {
                gamma_hat[i] / gamma_se[i]
            } else {
                f64::NAN
            };
            let name = non_const_names.get(i).copied().unwrap_or("?");
            out.push_str(&format!(
                "   {:<18} {:>10.4}  {:>10.4}  {:>8.3}\n",
                format!("{}̄", name),
                gamma_hat[i],
                gamma_se[i],
                t_i
            ));
        }
        out.push_str("\n── Joint test H₀: γ = 0\n");
        out.push_str(&format!(
            "   F({}, {}) = {:.4}   p = {:.4}  {}\n",
            df1, df2_exact, f_stat, p, sig
        ));
        out.push_str("\n── Conclusion\n");
        out.push_str(&format!("   {}\n", verdict));
        out.push_str(&format!("\n{thin}\n"));
        out.push_str("   *** p<0.01  ** p<0.05  * p<0.10\n");
        out.push_str(&format!("{thick}\n"));
        let mut fields = HashMap::new();
        fields.insert("test".into(), Value::Str("Mundlak Test".into()));
        fields.insert("f_stat".into(), Value::Float(f_stat));
        fields.insert("df_num".into(), Value::Int(df1 as i64));
        fields.insert("df_denom".into(), Value::Int(df2_exact as i64));
        fields.insert("p_value".into(), Value::Float(p));
        fields.insert("n_obs".into(), Value::Int(n as i64));
        fields.insert("n_entities".into(), Value::Int(n_entities as i64));
        fields.insert("k".into(), Value::Int(k as i64));
        fields.insert("conclusion".into(), Value::Str(verdict.into()));
        fields.insert(
            "variable".into(),
            Value::List(Arc::new(
                non_const_names
                    .iter()
                    .map(|s| Value::Str(s.to_string()))
                    .collect(),
            )),
        );
        fields.insert(
            "gamma".into(),
            Value::List(Arc::new(
                gamma_hat.iter().map(|&v| Value::Float(v)).collect(),
            )),
        );
        fields.insert(
            "gamma_se".into(),
            Value::List(Arc::new(
                gamma_se.iter().map(|&v| Value::Float(v)).collect(),
            )),
        );
        Ok(HostContext::diag_with(out, fields))
    }
    pub(super) fn ab(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        self.panel_formula_plugin("ab", args, opts, opt_map, &["lags", "step"], true)
    }
    pub(super) fn gmm(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 3 {
            return Err(HayashiError::Runtime(
                "gmm(endog_formula, instrument_formula, dataframe)".into(),
            ));
        }
        let endog_ast = self.host.resolve_formula_allow_no_intercept(&args[0])?;
        let instr_ast = self.host.resolve_formula_allow_no_intercept(&args[1])?;
        let df_name = match &args[2] {
            Expr::Var(name) => name.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "third argument must be a DataFrame variable".into(),
                ))
            }
        };
        let df = match self.host.get_value(&df_name) {
            Some(Value::DataFrame(df)) => df.clone(),
            _ => {
                return Err(self
                    .host
                    .runtime_error(format!("'{df_name}' is not a DataFrame")))
            }
        };
        let (df_endog, g_endog, endog_display) = self
            .host
            .prepare_formula_allow_no_intercept(&endog_ast, &df)?;
        let (df_instr, g_instr, _instr_display) = self
            .host
            .prepare_formula_allow_no_intercept(&instr_ast, &df)?;

        let mut plugin_options = HashMap::new();
        plugin_options.insert("intercept_out".into(), Value::Bool(g_endog.intercept));
        plugin_options.insert("intercept_z".into(), Value::Bool(g_instr.intercept));
        if g_endog.independents.is_empty() {
            plugin_options.insert("intercept_only_out".into(), Value::Bool(true));
        }
        plugin_options.insert(
            "terms_out".into(),
            Value::List(Arc::new(
                endog_display.iter().cloned().map(Value::Str).collect(),
            )),
        );
        let plugin_args = vec![
            Value::DataFrame(df_endog),
            Value::Str(g_endog.dependent.clone()),
            Value::List(Arc::new(
                g_endog
                    .independents
                    .iter()
                    .cloned()
                    .map(Value::Str)
                    .collect(),
            )),
            Value::DataFrame(df_instr),
            Value::List(Arc::new(
                g_instr
                    .independents
                    .iter()
                    .cloned()
                    .map(Value::Str)
                    .collect(),
            )),
        ];
        if let Some(value) = self
            .host
            .call_builtin_plugin("gmm", plugin_args, plugin_options)?
        {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "gmm: no plugin registered for builtin 'gmm' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }
    pub(super) fn sysgmm(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        self.panel_formula_plugin("sysgmm", args, opts, opt_map, &["lags", "step"], true)
    }
    pub(super) fn feiv(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 3 {
            return Err(HayashiError::Runtime(
                "feiv() requires (structural_formula, instrument_formula, df, id=col)".into(),
            ));
        }

        let endog_ast = self.host.resolve_formula(&args[0])?;
        let instr_ast = self.host.resolve_formula(&args[1])?;
        let df_name = match &args[2] {
            Expr::Var(name) => name.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "feiv(): third argument must be the DataFrame name".into(),
                ))
            }
        };
        let df = match self.host.get_value(&df_name) {
            Some(Value::DataFrame(df)) => df.clone(),
            _ => {
                return Err(HayashiError::Runtime(format!(
                    "feiv: '{df_name}' is not a DataFrame"
                )))
            }
        };
        let id_col = match opt_map.get("id") {
            Some(Value::Str(s)) => s.clone(),
            _ => {
                return Err(HayashiError::Runtime(
                    "feiv(): id=col option is required".into(),
                ))
            }
        };

        let (df_endog, g_endog, endog_display) = self.host.prepare_formula(&endog_ast, &df)?;
        let (df_instr, g_instr, _instr_display) = self.host.prepare_formula(&instr_ast, &df)?;
        let mut plugin_options = HashMap::new();
        plugin_options.insert("id".into(), Value::Str(id_col));
        plugin_options.insert(
            "terms".into(),
            Value::List(Arc::new(
                endog_display.iter().cloned().map(Value::Str).collect(),
            )),
        );
        let plugin_args = vec![
            Value::DataFrame(df_endog),
            Value::Str(g_endog.dependent.clone()),
            Value::List(Arc::new(
                g_endog
                    .independents
                    .iter()
                    .cloned()
                    .map(Value::Str)
                    .collect(),
            )),
            Value::DataFrame(df_instr),
            Value::List(Arc::new(
                g_instr
                    .independents
                    .iter()
                    .cloned()
                    .map(Value::Str)
                    .collect(),
            )),
        ];
        if let Some(value) = self
            .host
            .call_builtin_plugin("feiv", plugin_args, plugin_options)?
        {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "feiv: no plugin registered for builtin 'feiv' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }
    pub(super) fn pcse(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        self.panel_formula_plugin("pcse", args, opts, opt_map, &[], true)
    }
    pub(super) fn xtgls(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        self.panel_formula_plugin("xtgls", args, opts, opt_map, &["panels"], true)
    }
    pub(super) fn ab_test(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        // ab_test(formula, df, id=col, time=col)
        // Tests serial autocorrelation in residuals of the first-differenced equation.
        // m1: MUST reject H₀ (FD induces AR(1) by construction)
        // m2: MUST NOT reject H₀ (validates GMM instruments y_{i,t-2})
        let (formula_ast, df, df_name, id_col) = self.host.extract_panel_args(args, opt_map)?;
        let time_col = self.host.get_time_col(&df_name, opt_map)?;

        let (df, g_formula, _display) = self.host.prepare_formula(&formula_ast, &df)?;

        let (y_vec, x_mat) = df
            .to_design_matrix(&g_formula)
            .map_err(|e| HayashiError::Runtime(e.to_string()))?;

        let entity_ids: Vec<i64> = if let Ok(ids) = df.get_int(&id_col) {
            ids.to_vec()
        } else if let Ok(floats) = df.get(&id_col) {
            floats.iter().map(|&v| v as i64).collect()
        } else {
            return Err(HayashiError::Runtime(format!(
                "ab_test: id column '{id_col}' not found"
            )));
        };

        let time_vals: Vec<f64> = if let Ok(arr) = df.get(&time_col) {
            arr.to_vec()
        } else if let Ok(arr) = df.get_int(&time_col) {
            arr.iter().map(|&v| v as f64).collect()
        } else {
            return Err(HayashiError::Runtime(format!(
                "ab_test: time column '{time_col}' not found"
            )));
        };

        let n_entities = {
            let mut s = std::collections::HashSet::new();
            for &id in &entity_ids {
                s.insert(id);
            }
            s.len()
        };

        let x_table = self.host.matrix_value_table("x", &x_mat)?;
        let helper = self.host.call_panel_helper(
            "ab_test",
            vec![
                HostContext::f64_list_value(y_vec.as_slice().unwrap_or(&[])),
                x_table,
                HostContext::i64_list_value(&entity_ids),
                HostContext::f64_list_value(&time_vals),
            ],
            HashMap::new(),
        )?;
        let m1 = HostContext::helper_f64(&helper, "m1")?;
        let p1 = HostContext::helper_f64(&helper, "p1")?;
        let m2 = HostContext::helper_f64(&helper, "m2")?;
        let p2 = HostContext::helper_f64(&helper, "p2")?;

        let sig = |p: f64| {
            if p < 0.01 {
                "***"
            } else if p < 0.05 {
                "**"
            } else if p < 0.10 {
                "*"
            } else {
                ""
            }
        };
        let n_obs = y_vec.len();

        let thick = "═".repeat(66);
        let thin = "─".repeat(66);
        let mut out = String::new();
        out.push_str(&format!("\n{thick}\n"));
        out.push_str(
            " Arellano-Bond Test (serial autocorrelation — first-differenced residuals)\n",
        );
        out.push_str(&format!("{thick}\n"));
        out.push_str(&format!(
            "\n── Panel: n={} obs   N={} entities\n",
            n_obs, n_entities
        ));
        out.push_str("\n── Statistics  z ~ N(0,1)   H₀: no autocorrelation of order p\n");
        out.push_str(&format!("   {:-^52}\n", ""));
        out.push_str(&format!(
            "   {:>4}  {:>10}  {:>10}  {:>6}  {}\n",
            "p", "z", "p-value", "sig", "Interpretation"
        ));
        out.push_str(&format!("   {:-^52}\n", ""));
        let interp1 = if p1 < 0.05 {
            "OK — FD induces AR(1) (expected)"
        } else {
            "Unexpected — check model"
        };
        let interp2 = if p2 >= 0.05 {
            "OK — instruments valid"
        } else {
            "Warning — AR(2) detected"
        };
        out.push_str(&format!(
            "   {:>4}  {:>10.4}  {:>10.4}  {:>6}  {}\n",
            1,
            m1,
            p1,
            sig(p1),
            interp1
        ));
        out.push_str(&format!(
            "   {:>4}  {:>10.4}  {:>10.4}  {:>6}  {}\n",
            2,
            m2,
            p2,
            sig(p2),
            interp2
        ));
        out.push_str(&format!("   {:-^52}\n", ""));
        out.push_str("\n── Conclusion\n");
        if p1 < 0.05 && p2 >= 0.05 {
            out.push_str(
                "   m1 rejects and m2 does not reject → structure consistent with valid GMM\n",
            );
        } else if p1 >= 0.05 {
            out.push_str("   m1 does not reject H₀ → check specification (AR(1) expected in FD)\n");
        } else {
            out.push_str(
                "   m2 rejects H₀ → AR(2) in residuals; y_{t-2} instruments may be invalid\n",
            );
            out.push_str("   Consider using more distant lags (y_{t-3}, ...) as instruments\n");
        }
        out.push_str(&format!("\n{thin}\n"));
        out.push_str("   *** p<0.01  ** p<0.05  * p<0.10\n");
        out.push_str("   Variance estimated via sandwich (Σ_i of cross-products by entity)\n");
        out.push_str(&format!("{thick}\n"));
        let mut fields = HashMap::new();
        fields.insert("test".into(), Value::Str("Arellano-Bond Test".into()));
        fields.insert("m1_z".into(), Value::Float(m1));
        fields.insert("m1_p".into(), Value::Float(p1));
        fields.insert("m2_z".into(), Value::Float(m2));
        fields.insert("m2_p".into(), Value::Float(p2));
        fields.insert("n_obs".into(), Value::Int(n_obs as i64));
        fields.insert("n_entities".into(), Value::Int(n_entities as i64));
        let verdict = if p1 < 0.05 && p2 >= 0.05 {
            "m1 rejects and m2 does not reject -> valid GMM"
        } else if p1 >= 0.05 {
            "m1 does not reject -> check specification"
        } else {
            "m2 rejects -> AR(2) detected; consider more distant lags"
        };
        fields.insert("conclusion".into(), Value::Str(verdict.into()));
        Ok(HostContext::diag_with(out, fields))
    }

    #[allow(non_snake_case)]
    pub(super) fn wooldridge_OLD_REMOVED(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df, df_name, id_col) = self.host.extract_panel_args(args, opt_map)?;
        let time_col = self.host.get_time_col(&df_name, opt_map)?;

        let (df, g_formula, _display) = self.host.prepare_formula(&formula_ast, &df)?;

        let (y_vec, x_mat) = df
            .to_design_matrix(&g_formula)
            .map_err(|e| HayashiError::Runtime(e.to_string()))?;

        let entity_ids: Vec<i64> = if let Ok(ids) = df.get_int(&id_col) {
            ids.to_vec()
        } else if let Ok(floats) = df.get(&id_col) {
            floats.iter().map(|&v| v as i64).collect()
        } else {
            return Err(HayashiError::Runtime(format!(
                "wooldridge: id column '{id_col}' not found"
            )));
        };

        let time_vals: Vec<f64> = if let Ok(arr) = df.get(&time_col) {
            arr.to_vec()
        } else if let Ok(arr) = df.get_int(&time_col) {
            arr.iter().map(|&v| v as f64).collect()
        } else {
            return Err(HayashiError::Runtime(format!(
                "wooldridge: time column '{time_col}' not found"
            )));
        };

        let n_entities = {
            let mut s = std::collections::HashSet::new();
            for &id in &entity_ids {
                s.insert(id);
            }
            s.len()
        };

        let x_table = self.host.matrix_value_table("x", &x_mat)?;
        let helper = self.host.call_panel_helper(
            "wooldridge",
            vec![
                HostContext::f64_list_value(y_vec.as_slice().unwrap_or(&[])),
                x_table,
                HostContext::i64_list_value(&entity_ids),
                HostContext::f64_list_value(&time_vals),
            ],
            HashMap::new(),
        )?;
        let rho = HostContext::helper_f64(&helper, "rho")?;
        let t_stat = HostContext::helper_f64(&helper, "t_stat")?;
        let p = HostContext::helper_f64(&helper, "p_value")?;
        let n_pairs = HostContext::helper_i64(&helper, "n_pairs")? as usize;

        let df_t = n_entities - 1;
        let sig = if p < 0.01 {
            "***"
        } else if p < 0.05 {
            "**"
        } else if p < 0.10 {
            "*"
        } else {
            ""
        };
        let verdict = if p < 0.05 {
            "Reject H₀ → first-order serial autocorrelation present"
        } else {
            "Do not reject H₀ → no evidence of serial autocorrelation"
        };

        let thick = "═".repeat(62);
        let thin = "─".repeat(62);
        let mut out = String::new();
        out.push_str(&format!("\n{thick}\n"));
        out.push_str(" Wooldridge Test (panel serial autocorrelation)\n");
        out.push_str(" H₀: ρ = -0.5  (no autocorrelation in idiosyncratic errors)\n");
        out.push_str(&format!("{thick}\n"));
        out.push_str(&format!(
            "\n── Panel: N={} entities   used pairs={}   df={}\n",
            n_entities, n_pairs, df_t
        ));
        out.push_str("\n── Estimate\n");
        out.push_str(&format!("   ρ̂ = {:.4}   (H₀: ρ = -0.500)\n", rho));
        out.push_str("\n── Statistic\n");
        out.push_str(&format!(
            "   t({}) = {:.4}   p = {:.4}  {}\n",
            df_t, t_stat, p, sig
        ));
        out.push_str("\n── Conclusion\n");
        out.push_str(&format!("   {}\n", verdict));
        out.push_str(&format!("\n{thin}\n"));
        out.push_str("   *** p<0.01  ** p<0.05  * p<0.10\n");
        out.push_str("   (OLS standard SE — use cluster-robust SE for formal inference)\n");
        out.push_str(&format!("{thick}\n"));
        let mut fields = HashMap::new();
        fields.insert(
            "test".into(),
            Value::Str("Wooldridge Test (panel serial autocorrelation)".into()),
        );
        fields.insert("rho".into(), Value::Float(rho));
        fields.insert("t_stat".into(), Value::Float(t_stat));
        fields.insert("df".into(), Value::Int(df_t as i64));
        fields.insert("p_value".into(), Value::Float(p));
        fields.insert("n_entities".into(), Value::Int(n_entities as i64));
        fields.insert("n_pairs".into(), Value::Int(n_pairs as i64));
        fields.insert("conclusion".into(), Value::Str(verdict.into()));
        Ok(HostContext::diag_with(out, fields))
    }
    pub(super) fn hausman(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 2 {
            return Err(HayashiError::Runtime("hausman(fe_model, re_model)".into()));
        }

        let fe_value = self.host.eval_expr(&args[0])?;
        let fe = panel_model_view(
            &fe_value,
            "PanelResult",
            "hausman(): first argument must be an FE model",
        )?;
        let re_value = self.host.eval_expr(&args[1])?;
        let re = panel_model_view(
            &re_value,
            "ReResult",
            "hausman(): second argument must be an RE model",
        )?;

        // Common variables: FE has no intercept; RE has.
        // Align by name when available; otherwise assume same order.
        let fe_names = panel_model_names(&fe);
        let re_names = panel_model_names(&re);

        // Pairs (β_FE, σ²_FE, β_RE, σ²_RE) for common variables (exclude intercept)
        let mut pairs: Vec<(String, f64, f64, f64, f64)> = Vec::new();
        for (i, fe_name) in fe_names.iter().enumerate() {
            if fe_name == "const" {
                continue;
            }
            if let Some(j) = re_names.iter().position(|n| n == fe_name) {
                pairs.push((
                    fe_name.clone(),
                    fe.params[i],
                    fe.std_errors[i].powi(2),
                    re.params[j],
                    re.std_errors[j].powi(2),
                ));
            }
        }

        if pairs.is_empty() {
            return Err(HayashiError::Runtime(
                "hausman: no common variable between FE and RE (check variable_names)".into(),
            ));
        }

        // H = Σ (β_FE - β_RE)² / (σ²_FE - σ²_RE)  for pairs where σ²_FE > σ²_RE
        let mut chi2 = 0.0;
        let mut df = 0usize;
        let mut skipped = 0usize;

        let thick = "═".repeat(62);
        let thin = "─".repeat(62);
        let mut out = String::new();

        out.push_str(&format!("\n{thick}\n"));
        out.push_str(" Hausman Test: FE vs RE\n");
        out.push_str(" H₀: individual effects uncorrelated with regressors (RE consistent)\n");
        out.push_str(&format!("{thick}\n"));
        out.push_str("\n── Common Coefficients\n");
        out.push_str(&format!(
            "   {:<20} {:>10} {:>10} {:>10}\n",
            "Variable", "β_FE", "β_RE", "Δβ"
        ));
        out.push_str(&format!("   {thin}\n"));

        for (name, bfe, vfe, bre, vre) in &pairs {
            let diff = bfe - bre;
            let dvar = vfe - vre;
            out.push_str(&format!(
                "   {:<20} {:>10.4} {:>10.4} {:>10.4}\n",
                name, bfe, bre, diff
            ));
            if dvar > 1e-15 {
                chi2 += diff.powi(2) / dvar;
                df += 1;
            } else {
                skipped += 1;
            }
        }

        if df == 0 {
            out.push_str("\n   [!] Var(β_FE) ≤ Var(β_RE) for all coefficients.\n");
            out.push_str("       Statistic undefined — check model specification.\n");
            out.push_str(&format!("\n{thick}\n"));
            return Ok(diag(out));
        }

        let p = HostContext::chi2_pvalue(chi2, df as f64);

        let sig = if p < 0.01 {
            "***"
        } else if p < 0.05 {
            "**"
        } else if p < 0.10 {
            "*"
        } else {
            ""
        };
        let verdict = if p < 0.05 {
            "Reject H₀ → use FIXED EFFECTS (RE may be inconsistent)"
        } else {
            "Do not reject H₀ → RANDOM EFFECTS is consistent and efficient"
        };

        out.push_str("\n── Statistic\n");
        out.push_str(&format!(
            "   χ²({}) = {:.4}   p = {:.4}  {}\n",
            df, chi2, p, sig
        ));
        if skipped > 0 {
            out.push_str(&format!(
                "   ({} coefficient(s) excluded: Var(β_FE) ≤ Var(β_RE))\n",
                skipped
            ));
        }
        out.push_str("\n── Conclusion\n");
        out.push_str(&format!("   {}\n", verdict));
        out.push_str(&format!("\n{thin}\n"));
        out.push_str("   *** p<0.01  ** p<0.05  * p<0.10\n");
        out.push_str(&format!("{thick}\n"));
        let mut fields = HashMap::new();
        fields.insert("test".into(), Value::Str("Hausman FE vs RE".into()));
        fields.insert("chi2".into(), Value::Float(chi2));
        fields.insert("df".into(), Value::Int(df as i64));
        fields.insert("p_value".into(), Value::Float(p));
        fields.insert("conclusion".into(), Value::Str(verdict.into()));
        fields.insert("n_compared".into(), Value::Int(pairs.len() as i64));
        fields.insert("n_skipped".into(), Value::Int(skipped as i64));
        Ok(HostContext::diag_with(out, fields))
    }
    pub(super) fn hausman_robust(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 2 {
            return Err(HayashiError::Runtime(
                "hausman_robust(fe_model, re_model)".into(),
            ));
        }

        let fe_value = self.host.eval_expr(&args[0])?;
        let fe = panel_model_view(
            &fe_value,
            "PanelResult",
            "hausman_robust(): first argument must be an FE model",
        )?;
        let re_value = self.host.eval_expr(&args[1])?;
        let re = panel_model_view(
            &re_value,
            "ReResult",
            "hausman_robust(): second argument must be an RE model",
        )?;

        // Align parameters by variable names (exclude intercept from RE)
        let fe_names = panel_model_names(&fe);
        let re_names = panel_model_names(&re);

        // Find common variables (exclude const/intercept)
        let mut common_indices: Vec<(usize, usize)> = Vec::new();
        for (i, fe_name) in fe_names.iter().enumerate() {
            if fe_name == "const" || fe_name == "_cons" {
                continue;
            }
            if let Some(j) = re_names.iter().position(|n| n == fe_name) {
                common_indices.push((i, j));
            }
        }

        if common_indices.is_empty() {
            return Err(HayashiError::Runtime(
                "hausman_robust: no common variables between FE and RE".into(),
            ));
        }

        let k = common_indices.len();
        let mut fe_beta = ndarray::Array1::<f64>::zeros(k);
        let mut re_beta = ndarray::Array1::<f64>::zeros(k);
        let mut fe_vcov = ndarray::Array2::<f64>::zeros((k, k));
        let mut re_vcov = ndarray::Array2::<f64>::zeros((k, k));
        for (idx, (i, j)) in common_indices.iter().enumerate() {
            fe_beta[idx] = fe.params[*i];
            re_beta[idx] = re.params[*j];
            fe_vcov[(idx, idx)] = fe.std_errors[*i].powi(2);
            re_vcov[(idx, idx)] = re.std_errors[*j].powi(2);
        }

        let fe_vcov_table = self.host.matrix_value_table("v", &fe_vcov)?;
        let re_vcov_table = self.host.matrix_value_table("v", &re_vcov)?;
        let helper = self.host.call_panel_helper(
            "robust_hausman",
            vec![
                HostContext::f64_list_value(fe_beta.as_slice().unwrap_or(&[])),
                HostContext::f64_list_value(re_beta.as_slice().unwrap_or(&[])),
                fe_vcov_table,
                re_vcov_table,
            ],
            HashMap::new(),
        )?;
        Ok(diag(HostContext::helper_str(&helper, "display")?))
    }
    pub(super) fn ftest_robust(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime(
                "ftest_robust(model [, vars=\"x1,x2\"])".into(),
            ));
        }

        let model = self.host.eval_expr(&args[0])?;

        // Extract beta and vcov from model
        let (beta, vcov, n, names) = match &model {
            Value::Model(m) => {
                let mv = m.to_model_view();
                let p = mv.params.len();
                let mut vcov = ndarray::Array2::<f64>::zeros((p, p));
                for i in 0..p {
                    vcov[(i, i)] = mv.std_errors[i].powi(2);
                }
                let n = mv
                    .n_obs()
                    .or_else(|| mv.x.as_ref().map(|x| x.nrows()))
                    .unwrap_or_else(|| if mv.type_name == "ReResult" { 100 } else { 0 });
                (mv.params.clone(), vcov, n, mv.variable_names.clone())
            }
            _ => {
                return Err(HayashiError::Type(
                    "ftest_robust(): supports OLS, FE, RE models".into(),
                ))
            }
        };

        // Determine which coefficients to test
        let indices: Vec<usize> = if let Some(Value::Str(vars)) = opt_map.get("vars") {
            let var_list: Vec<String> = vars.split(',').map(|s| s.trim().to_string()).collect();
            var_list
                .iter()
                .filter_map(|v: &String| {
                    if v == "all" {
                        None // handled below
                    } else if let Ok(idx) = v.parse::<usize>() {
                        Some(idx)
                    } else {
                        names.iter().position(|n: &String| n == v)
                    }
                })
                .collect()
        } else {
            // Default: all slopes (exclude intercept)
            (1..beta.len()).collect::<Vec<usize>>()
        };

        let indices: Vec<usize> = if indices.is_empty() {
            (1..beta.len()).collect::<Vec<_>>()
        } else {
            indices
        };

        let names_ref: Vec<String> = if names.is_empty() {
            (0..beta.len()).map(|i| format!("x{}", i + 1)).collect()
        } else {
            names
        };

        let vcov_table = self.host.matrix_value_table("v", &vcov)?;
        let indices_i64: Vec<i64> = indices.iter().map(|&i| i as i64).collect();
        let helper = self.host.call_panel_helper(
            "robust_ftest",
            vec![
                HostContext::f64_list_value(beta.as_slice().unwrap_or(&[])),
                vcov_table,
                HostContext::i64_list_value(&indices_i64),
                Value::List(Arc::new(names_ref.into_iter().map(Value::Str).collect())),
                Value::Int(n as i64),
            ],
            HashMap::new(),
        )?;
        Ok(diag(HostContext::helper_str(&helper, "display")?))
    }
    pub(super) fn test(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 2 {
            return Err(HayashiError::Runtime(
                "test(model, name) requires 2 arguments".into(),
            ));
        }
        let model = self.host.eval_expr(&args[0])?;

        let ols = OlsView::require(&model, "test")?;

        let test_name = match self.host.eval_expr(&args[1])? {
            Value::Str(s) => s,
            other => {
                return Err(HayashiError::Type(format!(
                    "test name must be a string (e.g. \"white\"), got {other}"
                )))
            }
        };

        match test_name.as_str() {
            // ── Specification tests ──────────────────────────────
            "white" => {
                let helper = self.host.call_helper(
                    "ts_diag",
                    vec![
                        HostContext::f64_value_list(&ols.residuals.to_vec()),
                        self.host.matrix_value_table("x", &ols.x)?,
                    ],
                    HashMap::from([("op".to_string(), Value::Str("white_test".into()))]),
                )?;
                let stat = HostContext::helper_f64(&helper, "lm_stat")?;
                let p = HostContext::helper_f64(&helper, "p_value")?;
                let df = HostContext::helper_i64(&helper, "df")? as usize;
                let verdict = if p < 0.05 {
                    "Reject H0 — evidence of heteroskedasticity"
                } else {
                    "Fail to reject H0 — no evidence of heteroskedasticity"
                };
                let display = format!(
                    "White Test for Heteroskedasticity\n  LM statistic : {:.4}\n  p-value      : {:.4}\n  df           : {}\n  Conclusion   : {}\n",
                    stat, p, df, verdict
                );
                let summary = format!("White test LM={:.4}, p={:.4}, df={}", stat, p, df);
                let fit = model_expansion::fit_dict(&[
                    ("test", Value::Str("White".into())),
                    ("statistic", Value::Float(stat)),
                    ("p_value", Value::Float(p)),
                    ("df", Value::Int(df as i64)),
                    ("conclusion", Value::Str(verdict.into())),
                ]);
                let fields = vec![("fit".into(), fit)];
                Ok(model_expansion::model_result(
                    display,
                    summary,
                    "WhiteTestResult",
                    fields,
                ))
            }
            "bp" => {
                let helper = self.host.call_panel_helper(
                    "breusch_pagan",
                    vec![
                        HostContext::f64_value_list(&ols.residuals.to_vec()),
                        self.host.matrix_value_table("x", &ols.x)?,
                    ],
                    HashMap::new(),
                )?;
                let stat = HostContext::helper_f64(&helper, "lm_stat")?;
                let p = HostContext::helper_f64(&helper, "p_value")?;
                let df = ols.x.ncols().saturating_sub(1) as i64;
                let verdict = if p < 0.05 {
                    "Reject H0 — evidence of heteroskedasticity"
                } else {
                    "Fail to reject H0 — no evidence of heteroskedasticity"
                };
                let display = format!(
                    "Breusch-Pagan Test for Heteroskedasticity\n  LM statistic : {:.4}\n  p-value      : {:.4}\n  Conclusion   : {}\n",
                    stat, p, verdict
                );
                let summary = format!("Breusch-Pagan test LM={:.4}, p={:.4}", stat, p);
                let fit = model_expansion::fit_dict(&[
                    ("test", Value::Str("Breusch-Pagan".into())),
                    ("statistic", Value::Float(stat)),
                    ("p_value", Value::Float(p)),
                    ("df", Value::Int(df)),
                    ("conclusion", Value::Str(verdict.into())),
                ]);
                let fields = vec![("fit".into(), fit)];
                Ok(model_expansion::model_result(
                    display,
                    summary,
                    "BreuschPaganResult",
                    fields,
                ))
            }
            "dw" => {
                let helper = self.host.call_helper(
                    "ts_diag",
                    vec![HostContext::f64_value_list(&ols.residuals.to_vec())],
                    HashMap::from([("op".to_string(), Value::Str("durbin_watson".into()))]),
                )?;
                let stat = HostContext::helper_f64(&helper, "value")?;
                let verdict = if stat < 1.5 {
                    "Positive autocorrelation suspected"
                } else if stat > 2.5 {
                    "Negative autocorrelation suspected"
                } else {
                    "No strong evidence of autocorrelation"
                };
                let display = format!(
                    "Durbin-Watson Test for Autocorrelation\n  DW statistic : {:.4}\n  Conclusion   : {}\n",
                    stat, verdict
                );
                let summary = format!("Durbin-Watson DW={:.4}", stat);
                let fit = model_expansion::fit_dict(&[
                    ("test", Value::Str("Durbin-Watson".into())),
                    ("statistic", Value::Float(stat)),
                    ("conclusion", Value::Str(verdict.into())),
                ]);
                let fields = vec![("fit".into(), fit)];
                Ok(model_expansion::model_result(
                    display,
                    summary,
                    "DurbinWatsonResult",
                    fields,
                ))
            }

            // ── Wald / F-test on coefficients ────────────────────
            other => {
                let names = &ols.variable_names;
                let k = ols.params.len();
                let find_idx = |name: &str| -> Result<usize> {
                    let n = name.trim();
                    names
                        .iter()
                        .position(|v| v == n)
                        .or_else(|| {
                            if n == "_cons" || n == "const" {
                                Some(k - 1)
                            } else {
                                None
                            }
                        })
                        .ok_or_else(|| {
                            HayashiError::Runtime(format!("variable '{n}' not found in model"))
                        })
                };

                // "X1 = X2" or "X1 = 0.5"
                if let Some((lhs_s, rhs_s)) = other.split_once('=') {
                    let lhs_name = lhs_s.trim();
                    let rhs_trimmed = rhs_s.trim();
                    if let Ok(val) = rhs_trimmed.parse::<f64>() {
                        let idx = find_idx(lhs_name)?;
                        let mut r = ndarray::Array1::<f64>::zeros(k);
                        r[idx] = 1.0;
                        let (t, p) = self.host.ols_t_test(&ols, &r, val)?;
                        let sig = Self::panel_sig_stars(p);
                        let display = format!(
                            "\n{:=^60}\n  H₀: {lhs_name} = {val}\n  t = {t:.4}   p = {p:.4}\n  {sig}\n",
                            " test "
                        );
                        let summary = format!("Wald t-test: t={:.4}, p={:.4}", t, p);
                        let fit = model_expansion::fit_dict(&[
                            ("test", Value::Str("t-test".into())),
                            ("hypothesis", Value::Str(format!("{lhs_name} = {val}"))),
                            ("coefficient", Value::Str(lhs_name.to_string())),
                            ("restriction_value", Value::Float(val)),
                            ("t_stat", Value::Float(t)),
                            ("p_value", Value::Float(p)),
                            ("sig", Value::Str(sig.into())),
                        ]);
                        let fields = vec![("fit".into(), fit)];
                        Ok(model_expansion::model_result(
                            display,
                            summary,
                            "WaldTestResult",
                            fields,
                        ))
                    } else {
                        let idx1 = find_idx(lhs_name)?;
                        let idx2 = find_idx(rhs_trimmed)?;
                        let mut r = ndarray::Array1::<f64>::zeros(k);
                        r[idx1] = 1.0;
                        r[idx2] = -1.0;
                        let (t, p) = self.host.ols_t_test(&ols, &r, 0.0)?;
                        let sig = Self::panel_sig_stars(p);
                        let display = format!(
                            "\n{:=^60}\n  H₀: {lhs_name} = {rhs_trimmed}\n  t = {t:.4}   p = {p:.4}\n  {sig}\n",
                            " test "
                        );
                        let summary = format!("Wald t-test: t={:.4}, p={:.4}", t, p);
                        let fit = model_expansion::fit_dict(&[
                            ("test", Value::Str("t-test".into())),
                            (
                                "hypothesis",
                                Value::Str(format!("{lhs_name} = {rhs_trimmed}")),
                            ),
                            ("coefficient1", Value::Str(lhs_name.to_string())),
                            ("coefficient2", Value::Str(rhs_trimmed.to_string())),
                            ("t_stat", Value::Float(t)),
                            ("p_value", Value::Float(p)),
                            ("sig", Value::Str(sig.into())),
                        ]);
                        let fields = vec![("fit".into(), fit)];
                        Ok(model_expansion::model_result(
                            display,
                            summary,
                            "WaldTestResult",
                            fields,
                        ))
                    }
                } else {
                    let mut extra_names: Vec<String> = Vec::new();
                    for arg in &args[2..] {
                        let name = match self.host.eval_expr(arg)? {
                            Value::Str(s) => s,
                            other => {
                                return Err(HayashiError::Type(format!(
                                    "test() variable names must be strings, got {other}"
                                )))
                            }
                        };
                        extra_names.push(name);
                    }
                    let mut indices = vec![find_idx(other)?];
                    for name in &extra_names {
                        indices.push(find_idx(name)?);
                    }
                    let (f, p) = self.host.ols_f_test(&ols, &indices)?;
                    let var_list: Vec<&str> = indices.iter().map(|&i| names[i].as_str()).collect();
                    let q = indices.len();
                    let hypothesis = if q == 1 {
                        format!("{} = 0", var_list[0])
                    } else {
                        format!("{} = 0", var_list.join(" = "))
                    };
                    let sig = Self::panel_sig_stars(p);
                    let display = format!(
                        "\n{:=^60}\n  H₀: {hypothesis}\n  F({q}, {}) = {f:.4}   p = {p:.4}\n  {sig}\n",
                        " test ",
                        ols.df_resid
                    );
                    let summary = format!("Wald F({q}, {})={:.4}, p={:.4}", ols.df_resid, f, p);
                    let variables: Vec<Value> = var_list
                        .iter()
                        .map(|&s| Value::Str(s.to_string()))
                        .collect();
                    let fit = model_expansion::fit_dict(&[
                        ("test", Value::Str("F-test".into())),
                        ("hypothesis", Value::Str(hypothesis)),
                        ("f_stat", Value::Float(f)),
                        ("p_value", Value::Float(p)),
                        ("df_num", Value::Int(q as i64)),
                        ("df_denom", Value::Int(ols.df_resid as i64)),
                        ("variables", Value::List(Arc::new(variables))),
                        ("sig", Value::Str(sig.into())),
                    ]);
                    let fields = vec![("fit".into(), fit)];
                    Ok(model_expansion::model_result(
                        display,
                        summary,
                        "WaldTestResult",
                        fields,
                    ))
                }
            }
        }
    }

    /// `wooldridge` / `xtserial` — Wooldridge serial correlation test.
    pub(super) fn eval_wooldridge(
        &mut self,
        args: &[Expr],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 2 {
            return Err(self
                .host
                .runtime_error("wooldridge(df, y~x, id=\"entity\", time=\"time\")"));
        }
        let df_name = match &args[0] {
            Expr::Var(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "first argument must be a DataFrame".into(),
                ))
            }
        };
        let df = match self.host.get_value(&df_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => {
                return Err(self
                    .host
                    .runtime_error(format!("'{df_name}' is not a DataFrame")))
            }
        };
        let formula_ast = self.host.resolve_formula(&args[1])?;
        let id_col = match opt_map.get("id") {
            Some(Value::Str(s)) => s.clone(),
            _ => self.host.panel_id(&df_name).ok_or_else(|| {
                self.host.runtime_error(format!(
                    "wooldridge requires id= or xtset({df_name}, id, time)"
                ))
            })?,
        };
        let time_col = match opt_map.get("time") {
            Some(Value::Str(s)) => s.clone(),
            _ => self.host.panel_time(&df_name).ok_or_else(|| {
                self.host.runtime_error(format!(
                    "wooldridge requires time= or xtset({df_name}, id, time)"
                ))
            })?,
        };
        let (df, g_formula, _display) = self.host.prepare_formula(&formula_ast, &df)?;
        let (y_vec, x_mat) = df
            .to_design_matrix(&g_formula)
            .map_err(|e| HayashiError::Runtime(e.to_string()))?;
        let id_vals: Vec<i64> = self
            .host
            .column_f64(&df, &id_col)?
            .iter()
            .map(|&v| v as i64)
            .collect();
        let time_vals: Vec<f64> = self.host.column_f64(&df, &time_col)?.to_vec();
        let x_table = self.host.matrix_value_table("x", &x_mat)?;
        let helper = self.host.call_panel_helper(
            "wooldridge",
            vec![
                HostContext::f64_list_value(y_vec.as_slice().unwrap_or(&[])),
                x_table,
                HostContext::i64_list_value(&id_vals),
                HostContext::f64_list_value(&time_vals),
            ],
            HashMap::new(),
        )?;
        let rho = HostContext::helper_f64(&helper, "rho")?;
        let t_stat = HostContext::helper_f64(&helper, "t_stat")?;
        let p = HostContext::helper_f64(&helper, "p_value")?;
        let n_pairs = HostContext::helper_i64(&helper, "n_pairs")? as usize;
        let sig = Self::panel_sig_stars(p);
        let conclusion = if p < 0.05 {
            "Reject H0 → serial correlation present → use robust SE"
        } else {
            "Do not reject H0 → no evidence of serial correlation"
        };
        let mut display = String::new();
        display.push_str(&format!(
            "\n{:=^62}\n",
            " Wooldridge Test — Panel Serial Correlation "
        ));
        display.push_str(" H0: ρ = -0.5 (no serial correlation)\n");
        display.push_str(&format!("{:-^62}\n", ""));
        display.push_str(&format!(
            " ρ̂ = {rho:.4}    t = {t_stat:.4}    p = {p:.4}  {sig}\n"
        ));
        display.push_str(&format!(" Residual pairs: {n_pairs}\n"));
        display.push_str(&format!(" Conclusion: {conclusion}\n"));
        display.push_str(&format!("{:=^62}\n", ""));

        let summary = format!("Wooldridge ρ={:.4}, t={:.4}, p={:.4}", rho, t_stat, p);
        let fit = model_expansion::fit_dict(&[
            ("test", Value::Str("Wooldridge".into())),
            ("rho", Value::Float(rho)),
            ("t_stat", Value::Float(t_stat)),
            ("p_value", Value::Float(p)),
            ("n_pairs", Value::Int(n_pairs as i64)),
            ("conclusion", Value::Str(conclusion.into())),
        ]);
        let fields = vec![("fit".into(), fit)];
        Ok(model_expansion::model_result(
            display,
            summary,
            "WooldridgeTestResult",
            fields,
        ))
    }

    /// `pesaran` / `xtcd` — Pesaran cross-sectional dependence test.
    pub(super) fn eval_pesaran(
        &mut self,
        args: &[Expr],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 2 {
            return Err(self
                .host
                .runtime_error("pesaran(df, y~x, id=\"entity\", time=\"time\")"));
        }
        let df_name = match &args[0] {
            Expr::Var(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "first argument must be a DataFrame".into(),
                ))
            }
        };
        let df = match self.host.get_value(&df_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => {
                return Err(self
                    .host
                    .runtime_error(format!("'{df_name}' is not a DataFrame")))
            }
        };
        let formula_ast = self.host.resolve_formula(&args[1])?;
        let id_col = match opt_map.get("id") {
            Some(Value::Str(s)) => s.clone(),
            _ => self.host.panel_id(&df_name).ok_or_else(|| {
                self.host.runtime_error(format!(
                    "pesaran requires id= or xtset({df_name}, id, time)"
                ))
            })?,
        };
        let (df, g_formula, _display) = self.host.prepare_formula(&formula_ast, &df)?;
        let (y_vec, x_mat) = df
            .to_design_matrix(&g_formula)
            .map_err(|e| HayashiError::Runtime(e.to_string()))?;
        let x_table = self.host.matrix_value_table("x", &x_mat)?;
        let pooled = self.host.call_panel_helper(
            "pooled_ols",
            vec![
                HostContext::f64_list_value(y_vec.as_slice().unwrap_or(&[])),
                x_table,
            ],
            HashMap::new(),
        )?;
        let resids = ndarray::Array1::from(HostContext::helper_vec_f64(&pooled, "residuals")?);
        let id_vals = self.host.column_f64(&df, &id_col)?;
        let mut id_map: std::collections::HashMap<i64, usize> = std::collections::HashMap::new();
        let mut next_id = 0usize;
        let entity_ids: Vec<usize> = id_vals
            .iter()
            .map(|&v| {
                let key = v as i64;
                *id_map.entry(key).or_insert_with(|| {
                    let id = next_id;
                    next_id += 1;
                    id
                })
            })
            .collect();
        let ids_i64: Vec<i64> = id_vals.iter().map(|&v| v as i64).collect();
        let helper = self.host.call_panel_helper(
            "pesaran_cd",
            vec![
                HostContext::f64_list_value(resids.as_slice().unwrap_or(&[])),
                HostContext::i64_list_value(&ids_i64),
            ],
            HashMap::new(),
        )?;
        let cd = HostContext::helper_f64(&helper, "cd_stat")?;
        let p = HostContext::helper_f64(&helper, "p_value")?;
        let _ = entity_ids;
        let sig = Self::panel_sig_stars(p);
        let conclusion = if p < 0.05 {
            "Reject H0 → CS dependence present → use cluster-robust SE"
        } else {
            "Do not reject H0 → no CS dependence detected"
        };
        let mut display = String::new();
        display.push_str(&format!(
            "\n{:=^62}\n",
            " Pesaran CD Test — Cross-Sectional Dependence "
        ));
        display.push_str(" H0: no cross-sectional dependence\n");
        display.push_str(&format!("{:-^62}\n", ""));
        display.push_str(&format!(" CD = {cd:.4}    p-value = {p:.4}  {sig}\n"));
        display.push_str(&format!(" Conclusion: {conclusion}\n"));
        display.push_str(&format!("{:=^62}\n", ""));

        let summary = format!("Pesaran CD={:.4}, p={:.4}", cd, p);
        let fit = model_expansion::fit_dict(&[
            ("test", Value::Str("Pesaran CD".into())),
            ("cd_stat", Value::Float(cd)),
            ("p_value", Value::Float(p)),
            ("conclusion", Value::Str(conclusion.into())),
        ]);
        let fields = vec![("fit".into(), fit)];
        Ok(model_expansion::model_result(
            display,
            summary,
            "PesaranCDResult",
            fields,
        ))
    }

    /// `mundlak` — RE vs FE adequacy test.
    pub(super) fn eval_mundlak(
        &mut self,
        args: &[Expr],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 2 {
            return Err(self.host.runtime_error("mundlak(df, y~x, id=\"entity\")"));
        }
        let df_name = match &args[0] {
            Expr::Var(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "first argument must be a DataFrame".into(),
                ))
            }
        };
        let df = match self.host.get_value(&df_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => {
                return Err(self
                    .host
                    .runtime_error(format!("'{df_name}' is not a DataFrame")))
            }
        };
        let formula_ast = self.host.resolve_formula(&args[1])?;
        let id_col = match opt_map.get("id") {
            Some(Value::Str(s)) => s.clone(),
            _ => self.host.panel_id(&df_name).ok_or_else(|| {
                self.host.runtime_error(format!(
                    "mundlak requires id= or xtset({df_name}, id, time)"
                ))
            })?,
        };
        let (df, g_formula, _display) = self.host.prepare_formula(&formula_ast, &df)?;
        let (y_vec, x_mat) = df
            .to_design_matrix(&g_formula)
            .map_err(|e| HayashiError::Runtime(e.to_string()))?;
        let var_names = df
            .formula_var_names(&g_formula)
            .map_err(|e| HayashiError::Runtime(e.to_string()))?;
        let id_vals: Vec<i64> = self
            .host
            .column_f64(&df, &id_col)?
            .iter()
            .map(|&v| v as i64)
            .collect();
        let x_table = self.host.matrix_value_table("x", &x_mat)?;
        let helper = self.host.call_panel_helper(
            "mundlak",
            vec![
                HostContext::f64_list_value(y_vec.as_slice().unwrap_or(&[])),
                x_table,
                HostContext::i64_list_value(&id_vals),
            ],
            HashMap::new(),
        )?;
        let f_stat = HostContext::helper_f64(&helper, "f_stat")?;
        let p = HostContext::helper_f64(&helper, "p_value")?;
        let k = HostContext::helper_i64(&helper, "k")? as usize;
        let gamma = HostContext::helper_vec_f64(&helper, "gamma")?;
        let gamma_se = HostContext::helper_vec_f64(&helper, "gamma_se")?;
        let sig = Self::panel_sig_stars(p);
        let conclusion = if p < 0.05 {
            "Reject H0 → RE is inconsistent → use FE or Hausman"
        } else {
            "Do not reject H0 → RE adequate"
        };

        // Names of time-varying variables (non-constants)
        let slope_names: Vec<&str> = var_names
            .iter()
            .filter(|n| n.as_str() != "_cons" && n.as_str() != "const")
            .map(|s| s.as_str())
            .collect();
        let n_gamma = gamma.len();

        let mut display = String::new();
        display.push_str(&format!(
            "\n{:=^62}\n",
            " Mundlak Test — RE vs FE (correlation of means) "
        ));
        display.push_str(" H0: γ = 0 (group means uncorrelated with X → RE ok)\n");
        display.push_str(&format!("{:-^62}\n", ""));
        display.push_str(&format!(" F({k}, .) = {f_stat:.4}    p = {p:.4}  {sig}\n"));
        display.push_str(&format!("{:-^62}\n", ""));
        display.push_str(&format!(
            " {:<20} {:>10}  {:>10}\n",
            "Variable (γ̂)", "Coef", "Std Err"
        ));

        let mut variable_col = Vec::with_capacity(n_gamma);
        let mut gamma_col = Vec::with_capacity(n_gamma);
        let mut gamma_se_col = Vec::with_capacity(n_gamma);
        for (i, g) in gamma.iter().enumerate().take(n_gamma) {
            let nm = slope_names.get(i).copied().unwrap_or("?").to_string();
            let se = gamma_se.get(i).copied().unwrap_or(f64::NAN);
            display.push_str(&format!(" {:<20} {:>10.4}  {:>10.4}\n", nm, *g, se));
            variable_col.push(nm);
            gamma_col.push(*g);
            gamma_se_col.push(se);
        }
        display.push_str(&format!("\n Conclusion: {conclusion}\n"));
        display.push_str(&format!("{:=^62}\n", ""));

        let mut gamma_columns = IndexMap::new();
        gamma_columns.insert(
            "variable".into(),
            hay_data::Column::String(ndarray::Array1::from(variable_col)),
        );
        gamma_columns.insert(
            "gamma".into(),
            hay_data::Column::Float(ndarray::Array1::from(gamma_col)),
        );
        gamma_columns.insert(
            "gamma_se".into(),
            hay_data::Column::Float(ndarray::Array1::from(gamma_se_col)),
        );
        let gamma_df = Value::DataFrame(Arc::new(
            hay_data::DataFrame::from_columns(gamma_columns)
                .unwrap_or_else(|_| hay_data::DataFrame::from_columns(IndexMap::new()).unwrap()),
        ));

        let summary = format!("Mundlak F={:.4}, p={:.4}, k={}", f_stat, p, k);
        let fit = model_expansion::fit_dict(&[
            ("test", Value::Str("Mundlak".into())),
            ("f_stat", Value::Float(f_stat)),
            ("p_value", Value::Float(p)),
            ("k", Value::Int(k as i64)),
            ("gamma", gamma_df),
            ("conclusion", Value::Str(conclusion.into())),
        ]);
        let fields = vec![("fit".into(), fit)];
        Ok(model_expansion::model_result(
            display,
            summary,
            "MundlakTestResult",
            fields,
        ))
    }

    /// `abtest` / `arellano_bond` — Arellano-Bond m1/m2 tests.
    pub(super) fn eval_abtest(
        &mut self,
        args: &[Expr],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 2 {
            return Err(self
                .host
                .runtime_error("abtest(df, y~x, id=\"entity\", time=\"time\")"));
        }
        let df_name = match &args[0] {
            Expr::Var(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "first argument must be a DataFrame".into(),
                ))
            }
        };
        let df = match self.host.get_value(&df_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => {
                return Err(self
                    .host
                    .runtime_error(format!("'{df_name}' is not a DataFrame")))
            }
        };
        let formula_ast = self.host.resolve_formula(&args[1])?;
        let id_col = match opt_map.get("id") {
            Some(Value::Str(s)) => s.clone(),
            _ => self.host.panel_id(&df_name).ok_or_else(|| {
                self.host
                    .runtime_error(format!("abtest requires id= or xtset({df_name}, id, time)"))
            })?,
        };
        let time_col = match opt_map.get("time") {
            Some(Value::Str(s)) => s.clone(),
            _ => self.host.panel_time(&df_name).ok_or_else(|| {
                self.host.runtime_error(format!(
                    "abtest requires time= or xtset({df_name}, id, time)"
                ))
            })?,
        };
        let (df, g_formula, _display) = self.host.prepare_formula(&formula_ast, &df)?;
        let (y_vec, x_mat) = df
            .to_design_matrix(&g_formula)
            .map_err(|e| HayashiError::Runtime(e.to_string()))?;
        let id_vals: Vec<i64> = self
            .host
            .column_f64(&df, &id_col)?
            .iter()
            .map(|&v| v as i64)
            .collect();
        let time_vals: Vec<f64> = self.host.column_f64(&df, &time_col)?.to_vec();
        let x_table = self.host.matrix_value_table("x", &x_mat)?;
        let helper = self.host.call_panel_helper(
            "ab_test",
            vec![
                HostContext::f64_list_value(y_vec.as_slice().unwrap_or(&[])),
                x_table,
                HostContext::i64_list_value(&id_vals),
                HostContext::f64_list_value(&time_vals),
            ],
            HashMap::new(),
        )?;
        let m1 = HostContext::helper_f64(&helper, "m1")?;
        let p1 = HostContext::helper_f64(&helper, "p1")?;
        let m2 = HostContext::helper_f64(&helper, "m2")?;
        let p2 = HostContext::helper_f64(&helper, "p2")?;
        let sig1 = Self::panel_sig_stars(p1);
        let sig2 = Self::panel_sig_stars(p2);
        let mut display = String::new();
        display.push_str(&format!(
            "\n{:=^62}\n",
            " Arellano-Bond Test — First-Difference Autocorrelation "
        ));
        display.push_str(" m1 SHOULD reject H0 (AR(1) induced by FD)\n");
        display.push_str(" m2 SHOULD NOT reject H0 (validates y_{t-2} instruments)\n");
        display.push_str(&format!("{:-^62}\n", ""));
        display.push_str(&format!(" m1 = {m1:.4}    p(m1) = {p1:.4}  {sig1}\n"));
        display.push_str(&format!(" m2 = {m2:.4}    p(m2) = {p2:.4}  {sig2}\n"));
        display.push_str(&format!("{:-^62}\n", ""));
        let m1_warning = p1 >= 0.05;
        let m2_warning = p2 < 0.05;
        if m1_warning {
            display.push_str(" [!] m1 does not reject H0 — model may be misspecified\n");
        }
        if m2_warning {
            display.push_str(" [!] m2 rejects H0 — y_{t-2} instruments may be invalid\n");
        }
        display.push_str(&format!("{:=^62}\n", ""));

        let summary = format!(
            "Arellano-Bond m1={:.4} (p={:.4}), m2={:.4} (p={:.4})",
            m1, p1, m2, p2
        );
        let fit = model_expansion::fit_dict(&[
            ("test", Value::Str("Arellano-Bond".into())),
            ("m1", Value::Float(m1)),
            ("p1", Value::Float(p1)),
            ("m2", Value::Float(m2)),
            ("p2", Value::Float(p2)),
            ("m1_warning", Value::Bool(m1_warning)),
            ("m2_warning", Value::Bool(m2_warning)),
        ]);
        let fields = vec![("fit".into(), fit)];
        Ok(model_expansion::model_result(
            display,
            summary,
            "ArellanoBondTestResult",
            fields,
        ))
    }

    /// `rolling` / `rols` — OLS with rolling window.
    pub(super) fn eval_rolling(
        &mut self,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.host.extract_formula_args(args, opts, false)?;
        let (df, g_formula, display_names) = self.host.prepare_formula(&formula_ast, &df)?;
        let mut plugin_options = HashMap::new();
        for key in ["window", "date"] {
            if let Some(value) = opt_map.get(key) {
                plugin_options.insert(key.to_string(), value.clone());
            }
        }
        plugin_options.insert("intercept".into(), Value::Bool(g_formula.intercept));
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
            self.host
                .call_builtin_plugin("rolling", plugin_args, plugin_options)?
        {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "rolling: no plugin registered for builtin 'rolling' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    /// `recursive` / `recols` — recursive OLS (Kalman).
    pub(super) fn eval_recursive(
        &mut self,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.host.extract_formula_args(args, opts, false)?;
        let (df, g_formula, display_names) = self.host.prepare_formula(&formula_ast, &df)?;
        let mut plugin_options = HashMap::new();
        plugin_options.insert("intercept".into(), Value::Bool(g_formula.intercept));
        plugin_options.insert(
            "terms".into(),
            Value::List(Arc::new(
                display_names.iter().cloned().map(Value::Str).collect(),
            )),
        );
        let _ = opt_map;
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
            self.host
                .call_builtin_plugin("recursive", plugin_args, plugin_options)?
        {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "recursive: no plugin registered for builtin 'recursive' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    fn series_plugin_model(
        &mut self,
        kind: &str,
        args: &[Expr],
        opt_map: &HashMap<String, Value>,
        keys: &[&str],
        context: &str,
    ) -> Result<Value> {
        if args.len() < 2 {
            return Err(HayashiError::Runtime(format!("{context}(df, var, ...)")));
        }
        let df_name = match &args[0] {
            Expr::Var(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "first argument must be a DataFrame".into(),
                ))
            }
        };
        let df = match self.host.get_value(&df_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => {
                return Err(self
                    .host
                    .runtime_error(format!("'{df_name}' is not a DataFrame")))
            }
        };
        let var_name = match &args[1] {
            Expr::Var(n) | Expr::Str(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "second argument must be a variable name".into(),
                ))
            }
        };
        let mut plugin_options = HashMap::new();
        for key in keys {
            if let Some(value) = opt_map.get(*key) {
                plugin_options.insert((*key).to_string(), value.clone());
            }
        }
        let plugin_args = vec![Value::DataFrame(df), Value::Str(var_name)];
        if let Some(value) = self
            .host
            .call_builtin_plugin(kind, plugin_args, plugin_options)?
        {
            return Ok(value);
        }
        Err(HayashiError::Runtime(format!(
            "{kind}: no plugin registered for builtin '{kind}' (register GreenersPlugin as 'greeners')"
        )))
    }

    pub(super) fn eval_call_estimators_timeseries(
        &mut self,
        func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Option<Value>> {
        let result: Result<Value> = match func {
            "garch" | "egarch" | "gjrgarch" => self.garch(func, args, opts, opt_map),
            "ljungbox" | "ljung_box" | "portmanteau" => self.ljungbox(func, args, opts, opt_map),
            "leverage" => self.leverage(func, args, opts, opt_map),
            "cooks" => self.cooks(func, args, opts, opt_map),
            "vif" => self.vif(func, args, opts, opt_map),
            "condnum" => self.condnum(func, args, opts, opt_map),
            "durbinwatson" | "dw" => self.durbinwatson(func, args, opts, opt_map),
            "white" => self.white(func, args, opts, opt_map),
            "reset" => self.reset(func, args, opts, opt_map),
            "jb" => self.jb(func, args, opts, opt_map),
            "bgodfrey" => self.bgodfrey(func, args, opts, opt_map),
            "bgtest" | "bg" | "breusch_godfrey" => {
                return self.host.eval_call("bgodfrey", args, opts).map(Some);
            }
            "archtest" | "arch_test" | "engle_arch" => self.archtest(func, args, opts, opt_map),
            "acf" => self.acf(func, args, opts, opt_map),
            "pacf" => self.pacf(func, args, opts, opt_map),
            "cusumtest" | "cusum_test" => self.cusumtest(func, args, opts, opt_map),
            "forecast_vol" => self.forecast_vol(func, args, opts, opt_map),
            "diagnostics" => self.diagnostics(func, args, opts, opt_map),
            "varma" | "varmax" => self.varma(func, args, opts, opt_map),
            "decompose" | "seasonal_decompose" => self.decompose(func, args, opts, opt_map),
            "stl" => self.stl(func, args, opts, opt_map),
            "mstl" => self.mstl(func, args, opts, opt_map),
            "proptest" | "prtest" => self.proptest(func, args, opts, opt_map),
            "proptest2" | "prtest2" => self.proptest2(func, args, opts, opt_map),
            "propci" => self.propci(func, args, opts, opt_map),
            "chisq2x2" | "chi2_2x2" => self.chisq2x2(func, args, opts, opt_map),
            "multipletests" | "multtest" => self.multipletests(func, args, opts, opt_map),
            "ucm" | "uc" | "structural_ts" => self.ucm(func, args, opts, opt_map),
            "gam" | "gamfit" => self.gam(func, args, opts, opt_map),
            "mice" | "mi" | "multiple_imputation" => self.mice(func, args, opts, opt_map),
            "msauto" | "markov_ar" | "ms_ar" | "hamilton" => self.msauto(func, args, opts, opt_map),
            "svar" | "svec" => self.svar(func, args, opts, opt_map),
            "sirf" | "svar_irf" => self.sirf(func, args, opts, opt_map),
            "sfevd" | "svar_fevd" => self.sfevd(func, args, opts, opt_map),
            "threesl" | "three_sls" | "3sls" | "reg3" => self.threesl(func, args, opts, opt_map),
            "dfm" | "dynamic_factor" => self.dfm(func, args, opts, opt_map),
            "adtest" | "anderson_darling" => self.adtest(func, args, opts, opt_map),
            "lilliefors" | "lillie" => self.lilliefors(func, args, opts, opt_map),
            "omnibus" | "dagostino" => self.omnibus(func, args, opts, opt_map),
            "swilk" | "shapiro_wilk" | "shapiro" => self.swilk(func, args, opts, opt_map),
            "sfrancia" | "shapiro_francia" => self.sfrancia(func, args, opts, opt_map),
            "sktest" => self.sktest(func, args, opts, opt_map),
            "harveycollier" | "harvey_collier" | "hctest" => {
                self.harveycollier(func, args, opts, opt_map)
            }
            _ => return Ok(None),
        };
        result.map(Some)
    }
    pub(super) fn garch(
        &mut self,
        func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 2 {
            return Err(HayashiError::Runtime(format!(
                "{func}() requires df and variable name"
            )));
        }

        let df = match self.host.eval_expr(&args[0])? {
            Value::DataFrame(d) => d,
            _ => {
                return Err(HayashiError::Type(format!(
                    "{func}(): first argument must be a DataFrame"
                )))
            }
        };

        let col_name = match &args[1] {
            Expr::Var(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(format!(
                    "{func}(): second argument must be a column name"
                )))
            }
        };

        let mut plugin_options = HashMap::new();
        for key in ["p", "q", "dist"] {
            if let Some(value) = opt_map.get(key) {
                plugin_options.insert(key.to_string(), value.clone());
            }
        }
        let plugin_args = vec![Value::DataFrame(df), Value::Str(col_name)];
        if let Some(value) = self
            .host
            .call_builtin_plugin(func, plugin_args, plugin_options)?
        {
            return Ok(value);
        }
        Err(HayashiError::Runtime(format!(
            "{func}: no plugin registered for builtin '{func}' (register GreenersPlugin as 'greeners')"
        )))
    }
    pub(super) fn ljungbox(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime(
                "ljungbox() requires a series or model".into(),
            ));
        }

        let series = match self.host.eval_expr(&args[0])? {
            Value::DataFrame(df) => {
                let col_name = match args.get(1) {
                    Some(Expr::Var(n)) => n.clone(),
                    _ => {
                        return Err(HayashiError::Runtime(
                            "ljungbox(df, varname): second argument must be a column name".into(),
                        ))
                    }
                };
                Array1::from(self.host.eval_col_expr(&Expr::Var(col_name), &df)?)
            }
            // GARCH standardized residuals
            Value::Model(m) if m.type_name() == "GarchResult" => {
                let view = m.to_model_view();
                Array1::from(view.extra_vec("standardized_residuals").ok_or_else(|| {
                    HayashiError::Runtime("GARCH model has no standardized residuals".into())
                })?)
            }
            // OLS residuals
            Value::Model(m) => {
                if m.type_name() == "GarchResult" {
                    let view = m.to_model_view();
                    Array1::from(view.extra_vec("standardized_residuals").ok_or_else(|| {
                        HayashiError::Runtime("GARCH model has no standardized residuals".into())
                    })?)
                } else {
                    m.residuals()
                        .ok_or_else(|| HayashiError::Runtime("model has no residuals".into()))?
                        .clone()
                }
            }
            _ => {
                return Err(HayashiError::Type(
                    "ljungbox(): argument must be a DataFrame, GARCH, ARIMA, or OLS".into(),
                ))
            }
        };

        let lags = match opt_map.get("lags") {
            Some(Value::Int(v)) => *v as usize,
            Some(Value::Float(v)) => *v as usize,
            _ => 10,
        };

        let helper = self.host.call_helper(
            "ts_diag",
            vec![HostContext::f64_value_list(&series.to_vec())],
            HashMap::from([
                ("op".to_string(), Value::Str("ljung_box".into())),
                ("lags".to_string(), Value::Int(lags as i64)),
            ]),
        )?;
        let res_lags = HostContext::helper_i64(&helper, "lags")? as usize;
        let res_n_obs = HostContext::helper_i64(&helper, "n_obs")? as usize;
        let res_q_stat = HostContext::helper_f64(&helper, "q_stat")?;
        let res_p_value = HostContext::helper_f64(&helper, "p_value")?;
        let res_acf = HostContext::helper_vec_f64(&helper, "acf")?;

        let sep = "─".repeat(62);
        let mut display = String::new();
        display.push_str(&format!(
            "\nLjung-Box Test  —  lags = {}  n = {}\n",
            res_lags, res_n_obs
        ));
        display.push_str(&format!("{sep}\n"));
        display.push_str(&format!("H₀: no autocorrelation up to lag {}\n", res_lags));
        display.push_str(&format!("{sep}\n"));
        display.push_str(&format!(
            "{:<6} {:>10} {:>10} {:>8}\n",
            "lag", "ACF", "Q", "p-value"
        ));
        display.push_str(&format!("{sep}\n"));
        let mut q_accum = 0.0_f64;
        let nf = res_n_obs as f64;
        for (i, &rho) in res_acf.iter().enumerate() {
            let k = i + 1;
            q_accum += nf * (nf + 2.0) * rho * rho / (nf - k as f64);
            let p_k = HostContext::chi2_pvalue(q_accum, k as f64);
            display.push_str(&format!(
                "{:<6} {:>10.4} {:>10.4} {:>8.4} {:>3}\n",
                k,
                rho,
                q_accum,
                p_k,
                Self::sig_stars(p_k)
            ));
        }
        display.push_str(&format!("{sep}\n"));
        display.push_str(&format!(
            "Q({lags}) = {:.4}   p = {:.4}  {}   (*** p<0.01  ** p<0.05  * p<0.10)\n",
            res_q_stat,
            res_p_value,
            Self::sig_stars(res_p_value)
        ));
        display.push('\n');

        let summary = format!(
            "Ljung-Box(lags={}, n={}), Q={:.4}, p={:.4}",
            res_lags, res_n_obs, res_q_stat, res_p_value
        );
        let fields: Vec<(String, Value)> = vec![
            (
                "acf".into(),
                model_expansion::series_from_vec("acf", &res_acf),
            ),
            (
                "fit".into(),
                model_expansion::fit_dict(&[
                    ("q_stat", Value::Float(res_q_stat)),
                    ("p_value", Value::Float(res_p_value)),
                    ("lags", Value::Int(res_lags as i64)),
                    ("n_obs", Value::Int(res_n_obs as i64)),
                ]),
            ),
        ];
        Ok(model_expansion::model_result(
            display,
            summary,
            "LjungBoxResult",
            fields,
        ))
    }
    pub(super) fn leverage(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime(
                "leverage() requires an OLS model".into(),
            ));
        }
        let model_val = self.host.eval_expr(&args[0])?;
        let ols = OlsView::require(&model_val, "leverage")?;

        let threshold = match opt_map.get("threshold") {
            Some(Value::Float(v)) => *v,
            Some(Value::Int(v)) => *v as f64,
            _ => 2.0,
        };

        let helper = self.host.call_helper(
            "ts_diag",
            vec![self.host.matrix_value_table("x", &ols.x)?],
            HashMap::from([("op".to_string(), Value::Str("leverage".into()))]),
        )?;
        let h = HostContext::helper_vec_f64(&helper, "values")?;

        let n = h.len();
        let k = ols.x.ncols();
        let cutoff = threshold * k as f64 / n as f64;
        let h_mean = k as f64 / n as f64;

        let flagged: Vec<(usize, f64)> = h
            .iter()
            .enumerate()
            .filter(|(_, &hi)| hi > cutoff)
            .map(|(i, &hi)| (i + 1, hi))
            .collect();

        let sep = "─".repeat(46);
        let mut display = String::new();
        display.push_str(&format!(
            "\nLeverage  —  h̄ = {:.4}  cutoff = {:.4} ({}×k/n)\n",
            h_mean, cutoff, threshold
        ));
        display.push_str(&format!("{sep}\n"));
        if flagged.is_empty() {
            display.push_str("No observations above cutoff.\n");
        } else {
            display.push_str(&format!("{:<8} {:>10}  \n", "obs", "h_i"));
            display.push_str(&format!("{sep}\n"));
            for (i, hi) in &flagged {
                display.push_str(&format!("{:<8} {:>10.4}  high leverage\n", i, hi));
            }
            display.push_str(&format!("{sep}\n"));
            display.push_str(&format!(
                "{} observation(s) with h_i > {:.4}\n",
                flagged.len(),
                cutoff
            ));
        }
        display.push('\n');

        let obs: Vec<Value> = flagged.iter().map(|(i, _)| Value::Int(*i as i64)).collect();
        let h_values: Vec<Value> = flagged.iter().map(|(_, hi)| Value::Float(*hi)).collect();
        let flagged_dict = model_expansion::fit_dict(&[
            ("obs", Value::List(Arc::new(obs))),
            ("h_i", Value::List(Arc::new(h_values))),
        ]);
        let summary = format!(
            "Leverage(n={}, k={}), cutoff={:.4}, h_mean={:.4}",
            n, k, cutoff, h_mean
        );
        let fields: Vec<(String, Value)> = vec![
            (
                "leverage".into(),
                model_expansion::series_from_vec("leverage", &h),
            ),
            ("flagged".into(), flagged_dict),
            (
                "fit".into(),
                model_expansion::fit_dict(&[
                    ("cutoff", Value::Float(cutoff)),
                    ("threshold", Value::Float(threshold)),
                    ("h_mean", Value::Float(h_mean)),
                    ("n", Value::Int(n as i64)),
                    ("k", Value::Int(k as i64)),
                ]),
            ),
        ];
        Ok(model_expansion::model_result(
            display,
            summary,
            "LeverageResult",
            fields,
        ))
    }
    pub(super) fn cooks(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime(
                "cooks() requires an OLS model".into(),
            ));
        }
        let model_val = self.host.eval_expr(&args[0])?;
        let ols = OlsView::require(&model_val, "cooks")?;

        let mse = ols.sigma * ols.sigma;

        let helper = self.host.call_helper(
            "ts_diag",
            vec![
                HostContext::f64_value_list(&ols.residuals.to_vec()),
                self.host.matrix_value_table("x", &ols.x)?,
                Value::Float(mse),
            ],
            HashMap::from([("op".to_string(), Value::Str("cooks_distance".into()))]),
        )?;
        let d = HostContext::helper_vec_f64(&helper, "values")?;

        let n = d.len();
        let k = ols.x.ncols();
        let cutoff = match opt_map.get("threshold") {
            Some(Value::Float(v)) => *v,
            Some(Value::Int(v)) => *v as f64,
            _ => 4.0 / n as f64,
        };

        let flagged: Vec<(usize, f64)> = d
            .iter()
            .enumerate()
            .filter(|(_, &di)| di > cutoff)
            .map(|(i, &di)| (i + 1, di))
            .collect();

        let sep = "─".repeat(46);
        let mut display = String::new();
        display.push_str(&format!(
            "\nCook's Distance  —  n={n}  k={k}  cutoff={cutoff:.4} (4/n)\n"
        ));
        display.push_str(&format!("{sep}\n"));
        if flagged.is_empty() {
            display.push_str("No influential observations above cutoff.\n");
        } else {
            display.push_str(&format!("{:<8} {:>10}  \n", "obs", "D_i"));
            display.push_str(&format!("{sep}\n"));
            for (i, di) in &flagged {
                let label = if *di > 1.0 {
                    "very influential"
                } else {
                    "influential"
                };
                display.push_str(&format!("{:<8} {:>10.4}  {}\n", i, di, label));
            }
            display.push_str(&format!("{sep}\n"));
            display.push_str(&format!(
                "{} observation(s) with D_i > {:.4}\n",
                flagged.len(),
                cutoff
            ));
        }
        display.push('\n');

        let obs: Vec<Value> = flagged.iter().map(|(i, _)| Value::Int(*i as i64)).collect();
        let d_values: Vec<Value> = flagged.iter().map(|(_, di)| Value::Float(*di)).collect();
        let flagged_dict = model_expansion::fit_dict(&[
            ("obs", Value::List(Arc::new(obs))),
            ("D_i", Value::List(Arc::new(d_values))),
        ]);
        let summary = format!("Cook's Distance(n={}, k={}), cutoff={:.4}", n, k, cutoff);
        let fields: Vec<(String, Value)> = vec![
            (
                "cooks_distance".into(),
                model_expansion::series_from_vec("cooks_distance", &d),
            ),
            ("flagged".into(), flagged_dict),
            (
                "fit".into(),
                model_expansion::fit_dict(&[
                    ("cutoff", Value::Float(cutoff)),
                    ("n", Value::Int(n as i64)),
                    ("k", Value::Int(k as i64)),
                ]),
            ),
        ];
        Ok(model_expansion::model_result(
            display,
            summary,
            "CooksDistanceResult",
            fields,
        ))
    }
    pub(super) fn vif(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime("vif() requires an OLS model".into()));
        }
        let model_val = self.host.eval_expr(&args[0])?;
        let ols = OlsView::require(&model_val, "vif")?;

        let helper = self.host.call_helper(
            "ts_diag",
            vec![self.host.matrix_value_table("x", &ols.x)?],
            HashMap::from([("op".to_string(), Value::Str("vif".into()))]),
        )?;
        let vifs = HostContext::helper_vec_f64(&helper, "values")?;

        let names = ols.variable_names.as_slice();

        let sep = "─".repeat(40);
        println!("\nVariance Inflation Factor (VIF)");
        println!("{sep}");
        println!("{:<20} {:>8}  Diagnostic", "Variable", "VIF");
        println!("{sep}");
        let mut var_vec = Vec::new();
        let mut vif_vec = Vec::new();
        let mut diag_vec = Vec::new();
        for (i, &v) in vifs.iter().enumerate() {
            let name = names.get(i).map(|s| s.as_str()).unwrap_or("?");
            let diag = if v.is_nan() {
                "constant"
            } else if v.is_infinite() || v > 10.0 {
                "severe multicollinearity"
            } else if v > 5.0 {
                "moderate"
            } else {
                "ok"
            };
            if v.is_nan() {
                println!("{:<20} {:>8}  {}", name, "—", diag);
            } else if v.is_infinite() {
                println!("{:<20} {:>8}  {}", name, "∞", diag);
            } else {
                println!("{:<20} {:>8.3}  {}", name, v, diag);
            }
            var_vec.push(Value::Str(name.to_string()));
            vif_vec.push(Value::Float(if v.is_nan() || v.is_infinite() {
                f64::NAN
            } else {
                v
            }));
            diag_vec.push(Value::Str(diag.to_string()));
        }
        println!("{sep}");
        println!("Reference: VIF<5 ok  |  5-10 moderate  |  >10 severe");
        println!();

        let mut columns = HashMap::new();
        columns.insert("variable".into(), Value::List(Arc::new(var_vec)));
        columns.insert("vif".into(), Value::List(Arc::new(vif_vec)));
        columns.insert("diagnostic".into(), Value::List(Arc::new(diag_vec)));
        let df = self.host.dict_to_dataframe(&columns)?;
        Ok(Value::DataFrame(Arc::new(df)))
    }
    pub(super) fn condnum(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime(
                "condnum() requires an OLS model".into(),
            ));
        }
        let model_val = self.host.eval_expr(&args[0])?;
        let ols = OlsView::require(&model_val, "condnum")?;

        let helper = self.host.call_helper(
            "ts_diag",
            vec![self.host.matrix_value_table("x", &ols.x)?],
            HashMap::from([("op".to_string(), Value::Str("condition_number".into()))]),
        )?;
        let kappa = HostContext::helper_f64(&helper, "value")?;

        let diag = if kappa.is_infinite() || kappa > 100.0 {
            "severe multicollinearity"
        } else if kappa > 30.0 {
            "moderate multicollinearity"
        } else if kappa > 10.0 {
            "attention"
        } else {
            "ok"
        };

        let sep = "─".repeat(44);
        println!("\nCondition Number (global multicollinearity)");
        println!("{sep}");
        if kappa.is_infinite() {
            println!("{:<20} {:>12}  {}", "κ(X)", "∞", diag);
        } else {
            println!("{:<20} {:>12.2}  {}", "κ(X)", kappa, diag);
        }
        println!("{sep}");
        println!("Reference: κ<10 ok  |  10-30 attention  |  30-100 moderate  |  >100 severe");
        println!();

        let mut map = HashMap::new();
        map.insert(
            "condition_number".into(),
            Value::Float(if kappa.is_infinite() {
                f64::INFINITY
            } else {
                kappa
            }),
        );
        map.insert("diagnostic".into(), Value::Str(diag.into()));
        Ok(Value::Dict(Arc::new(map)))
    }
    pub(super) fn durbinwatson(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime(
                "durbinwatson() requires an OLS model".into(),
            ));
        }
        let model_val = self.host.eval_expr(&args[0])?;
        let ols = OlsView::require(&model_val, "durbinwatson")?;

        let helper = self.host.call_helper(
            "ts_diag",
            vec![HostContext::f64_value_list(&ols.residuals.to_vec())],
            HashMap::from([("op".to_string(), Value::Str("durbin_watson".into()))]),
        )?;
        let dw = HostContext::helper_f64(&helper, "value")?;

        let interpretation = if dw < 1.5 {
            "likely positive autocorrelation"
        } else if dw > 2.5 {
            "likely negative autocorrelation"
        } else {
            "no evident autocorrelation"
        };

        let sep = "─".repeat(50);
        println!("\nDurbin-Watson Test");
        println!("{sep}");
        println!("H₀: no first-order autocorrelation");
        println!("{sep}");
        println!("{:<18} {:>10}", "DW statistic", format!("{dw:.4}"));
        println!("{:<18} {:>10}", "Interpretation", interpretation);
        println!("{sep}");
        println!("Reference: DW ≈ 2 (no autocorr.) | <1.5 (positive) | >2.5 (negative)");
        println!();

        let mut map = HashMap::new();
        map.insert("dw".into(), Value::Float(dw));
        map.insert("interpretation".into(), Value::Str(interpretation.into()));
        Ok(Value::Dict(Arc::new(map)))
    }
    pub(super) fn white(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime(
                "white() requires an OLS model".into(),
            ));
        }
        let model_val = self.host.eval_expr(&args[0])?;
        let ols = OlsView::require(&model_val, "white")?;

        let helper = self.host.call_helper(
            "ts_diag",
            vec![
                HostContext::f64_value_list(&ols.residuals.to_vec()),
                self.host.matrix_value_table("x", &ols.x)?,
            ],
            HashMap::from([("op".to_string(), Value::Str("white_test".into()))]),
        )?;
        let lm = HostContext::helper_f64(&helper, "lm_stat")?;
        let p = HostContext::helper_f64(&helper, "p_value")?;
        let df = HostContext::helper_i64(&helper, "df")? as usize;

        let sep = "─".repeat(54);
        println!("\nWhite Test (heteroskedasticity)");
        println!("{sep}");
        println!("H₀: homoskedasticity");
        println!("{sep}");
        println!(
            "{:<24} {:>10} {:>10} {:>4}",
            "Test", "Statistic", "p-value", ""
        );
        println!("{sep}");
        println!(
            "{:<24} {:>10.4} {:>10.4} {:>4}",
            format!("LM ~ χ²({df})"),
            lm,
            p,
            Self::sig_stars(p)
        );
        println!("{sep}");
        println!("(*** p<0.01  ** p<0.05  * p<0.10)");
        println!();

        let mut map = HashMap::new();
        map.insert("test".into(), Value::Str("White Test".into()));
        map.insert("lm_stat".into(), Value::Float(lm));
        map.insert("df".into(), Value::Int(df as i64));
        map.insert("p_value".into(), Value::Float(p));
        let conclusion = if p < 0.05 {
            "reject H0 -> heteroscedasticity present"
        } else {
            "do not reject H0 -> homoscedastic"
        };
        map.insert("conclusion".into(), Value::Str(conclusion.into()));
        Ok(Value::Dict(Arc::new(map)))
    }
    pub(super) fn reset(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime(
                "reset() requires an OLS model".into(),
            ));
        }
        let model_val = self.host.eval_expr(&args[0])?;
        let ols = OlsView::require(&model_val, "reset")?;

        let power = match opt_map.get("power") {
            Some(Value::Int(v)) => (*v as usize).max(2),
            Some(Value::Float(v)) => (*v as usize).max(2),
            _ => 3,
        };

        let fitted = ols.fitted();
        let y = ols.y_obs();

        let helper = self.host.call_helper(
            "ts_diag",
            vec![
                HostContext::f64_value_list(&y.to_vec()),
                self.host.matrix_value_table("x", &ols.x)?,
                HostContext::f64_value_list(&fitted.to_vec()),
            ],
            HashMap::from([
                ("op".to_string(), Value::Str("reset_test".into())),
                ("power".to_string(), Value::Int(power as i64)),
            ]),
        )?;
        let f = HostContext::helper_f64(&helper, "f_stat")?;
        let p = HostContext::helper_f64(&helper, "p_value")?;
        let df1 = HostContext::helper_i64(&helper, "df1")? as usize;
        let df2 = HostContext::helper_i64(&helper, "df2")? as usize;

        let sep = "─".repeat(54);
        println!("\nRamsey RESET Test  —  power = {power}");
        println!("{sep}");
        println!("H₀: correct linear specification");
        println!("{sep}");
        println!(
            "{:<24} {:>10} {:>10} {:>4}",
            "Test", "Statistic", "p-value", ""
        );
        println!("{sep}");
        println!(
            "{:<24} {:>10.4} {:>10.4} {:>4}",
            format!("F ~ F({df1},{df2})"),
            f,
            p,
            Self::sig_stars(p)
        );
        println!("{sep}");
        println!("(*** p<0.01  ** p<0.05  * p<0.10)");
        println!();

        let mut map = HashMap::new();
        map.insert("test".into(), Value::Str("Ramsey RESET Test".into()));
        map.insert("f_stat".into(), Value::Float(f));
        map.insert("df1".into(), Value::Int(df1 as i64));
        map.insert("df2".into(), Value::Int(df2 as i64));
        map.insert("p_value".into(), Value::Float(p));
        map.insert("power".into(), Value::Int(power as i64));
        let conclusion = if p < 0.05 {
            "reject H0 -> misspecification"
        } else {
            "do not reject H0 -> linear specification adequate"
        };
        map.insert("conclusion".into(), Value::Str(conclusion.into()));
        Ok(Value::Dict(Arc::new(map)))
    }
    pub(super) fn jb(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime(
                "jb() requires a series or model".into(),
            ));
        }

        let series = match self.host.eval_expr(&args[0])? {
            Value::DataFrame(df) => {
                let col_name = match args.get(1) {
                    Some(Expr::Var(n)) => n.clone(),
                    _ => {
                        return Err(HayashiError::Runtime(
                            "jb(df, varname): second argument must be a column name".into(),
                        ))
                    }
                };
                Array1::from(self.host.eval_col_expr(&Expr::Var(col_name), &df)?)
            }
            Value::Model(m) => {
                if m.type_name() == "GarchResult" {
                    let view = m.to_model_view();
                    Array1::from(view.extra_vec("standardized_residuals").ok_or_else(|| {
                        HayashiError::Runtime("GARCH model has no standardized residuals".into())
                    })?)
                } else {
                    m.residuals()
                        .ok_or_else(|| HayashiError::Runtime("model has no residuals".into()))?
                        .clone()
                }
            }
            _ => {
                return Err(HayashiError::Type(
                    "jb(): argument must be a DataFrame, OLS, ARIMA, or GARCH".into(),
                ))
            }
        };

        let helper = self.host.call_helper(
            "ts_diag",
            vec![HostContext::f64_value_list(&series.to_vec())],
            HashMap::from([("op".to_string(), Value::Str("jarque_bera".into()))]),
        )?;
        let jb = HostContext::helper_f64(&helper, "stat")?;
        let p = HostContext::helper_f64(&helper, "p_value")?;

        let sep = "─".repeat(50);
        println!("\nJarque-Bera Test  —  n = {}", series.len());
        println!("{sep}");
        println!("H₀: residuals normally distributed");
        println!("{sep}");
        println!("{:<18} {:>10} {:>10} {:>4}", "Test", "JB", "p-value", "");
        println!("{sep}");
        println!(
            "{:<18} {:>10.4} {:>10.4} {:>4}",
            "Jarque-Bera ~ χ²(2)",
            jb,
            p,
            Self::sig_stars(p)
        );
        println!("{sep}");
        println!("(*** p<0.01  ** p<0.05  * p<0.10)");
        println!();

        let mut map = HashMap::new();
        map.insert("test".into(), Value::Str("Jarque-Bera Test".into()));
        map.insert("jb_stat".into(), Value::Float(jb));
        map.insert("df".into(), Value::Int(2));
        map.insert("p_value".into(), Value::Float(p));
        map.insert("n".into(), Value::Int(series.len() as i64));
        let conclusion = if p < 0.05 {
            "reject H0 -> non-normal"
        } else {
            "do not reject H0 -> normal"
        };
        map.insert("conclusion".into(), Value::Str(conclusion.into()));
        Ok(Value::Dict(Arc::new(map)))
    }
    pub(super) fn bgodfrey(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime(
                "bgodfrey() requires an OLS model".into(),
            ));
        }

        let model_val = self.host.eval_expr(&args[0])?;
        let ols = OlsView::require(&model_val, "bgodfrey")?;

        let lags = match opt_map.get("lags") {
            Some(Value::Int(v)) => *v as usize,
            Some(Value::Float(v)) => *v as usize,
            _ => 4,
        };

        let helper = self.host.call_helper(
            "ts_diag",
            vec![
                HostContext::f64_value_list(&ols.residuals.to_vec()),
                self.host.matrix_value_table("x", &ols.x)?,
            ],
            HashMap::from([
                ("op".to_string(), Value::Str("breusch_godfrey".into())),
                ("lags".to_string(), Value::Int(lags as i64)),
            ]),
        )?;
        let lm = HostContext::helper_f64(&helper, "lm_stat")?;
        let p = HostContext::helper_f64(&helper, "p_value")?;
        let df = HostContext::helper_i64(&helper, "df")? as usize;

        let sep = "─".repeat(54);
        println!("\nBreusch-Godfrey LM Test  —  lags = {lags}");
        println!("{sep}");
        println!("H₀: no serial autocorrelation of order {lags}");
        println!("{sep}");
        println!(
            "{:<24} {:>10} {:>10} {:>4}",
            "Test", "Statistic", "p-value", ""
        );
        println!("{sep}");
        println!(
            "{:<24} {:>10.4} {:>10.4} {:>4}",
            format!("LM ~ χ²({df})"),
            lm,
            p,
            Self::sig_stars(p)
        );
        println!("{sep}");
        println!("(*** p<0.01  ** p<0.05  * p<0.10)");
        println!();

        let mut map = HashMap::new();
        map.insert("test".into(), Value::Str("Breusch-Godfrey LM Test".into()));
        map.insert("lm_stat".into(), Value::Float(lm));
        map.insert("df".into(), Value::Int(df as i64));
        map.insert("p_value".into(), Value::Float(p));
        map.insert("lags".into(), Value::Int(lags as i64));
        let conclusion = if p < 0.05 {
            "reject H0 -> serial autocorrelation present"
        } else {
            "do not reject H0 -> no serial autocorrelation"
        };
        map.insert("conclusion".into(), Value::Str(conclusion.into()));
        Ok(Value::Dict(Arc::new(map)))
    }
    pub(super) fn archtest(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime(
                "archtest() requires a series or GARCH model".into(),
            ));
        }

        let series = match self.host.eval_expr(&args[0])? {
            // raw series: archtest(df, varname, lags=5)
            Value::DataFrame(df) => {
                let col_name = match args.get(1) {
                    Some(Expr::Var(n)) => n.clone(),
                    _ => {
                        return Err(HayashiError::Runtime(
                            "archtest(df, varname): second argument must be a column name".into(),
                        ))
                    }
                };
                Array1::from(self.host.eval_col_expr(&Expr::Var(col_name), &df)?)
            }
            // GARCH residuals: archtest(model, lags=5)
            // uses standardized residuals z_t = ε_t/√h_t — under H₀ of
            // correct specification, z_t² should have no autocorrelation
            Value::Model(m) if m.type_name() == "GarchResult" => {
                let view = m.to_model_view();
                Array1::from(view.extra_vec("standardized_residuals").ok_or_else(|| {
                    HayashiError::Runtime("GARCH model has no standardized residuals".into())
                })?)
            }
            _ => {
                return Err(HayashiError::Type(
                    "archtest(): first argument must be a DataFrame or GARCH model".into(),
                ))
            }
        };

        let lags = match opt_map.get("lags") {
            Some(Value::Int(v)) => *v as usize,
            Some(Value::Float(v)) => *v as usize,
            _ => 5,
        };

        let helper = self.host.call_helper(
            "ts_diag",
            vec![HostContext::f64_value_list(&series.to_vec())],
            HashMap::from([
                ("op".to_string(), Value::Str("arch_test".into())),
                ("lags".to_string(), Value::Int(lags as i64)),
            ]),
        )?;
        let res_lags = HostContext::helper_i64(&helper, "lags")? as usize;
        let res_n_obs = HostContext::helper_i64(&helper, "n_obs")? as usize;
        let res_lm_stat = HostContext::helper_f64(&helper, "lm_stat")?;
        let res_lm_pvalue = HostContext::helper_f64(&helper, "lm_pvalue")?;
        let res_f_stat = HostContext::helper_f64(&helper, "f_stat")?;
        let res_f_pvalue = HostContext::helper_f64(&helper, "f_pvalue")?;
        let res_r_squared = HostContext::helper_f64(&helper, "r_squared")?;

        let sep = "─".repeat(54);
        let mut display = String::new();
        display.push_str(&format!(
            "\nARCH LM Test (Engle 1982)  —  lags = {}  n = {}\n",
            res_lags, res_n_obs
        ));
        display.push_str(&format!("{sep}\n"));
        display.push_str(&format!("H₀: no ARCH effects of order {}\n", res_lags));
        display.push_str(&format!("{sep}\n"));
        display.push_str(&format!(
            "{:<22} {:>10} {:>10} {:>8}\n",
            "Test", "Statistic", "p-value", ""
        ));
        display.push_str(&format!("{sep}\n"));
        display.push_str(&format!(
            "{:<22} {:>10.4} {:>10.4} {:>8}\n",
            format!("LM  ~ χ²({})", res_lags),
            res_lm_stat,
            res_lm_pvalue,
            Self::sig_stars(res_lm_pvalue)
        ));
        display.push_str(&format!(
            "{:<22} {:>10.4} {:>10.4} {:>8}\n",
            format!(
                "F   ~ F({},{})",
                res_lags,
                res_n_obs.saturating_sub(res_lags + 1)
            ),
            res_f_stat,
            res_f_pvalue,
            Self::sig_stars(res_f_pvalue)
        ));
        display.push_str(&format!("{sep}\n"));
        display.push_str(&format!(
            "R² aux = {:.4}   (*** p<0.01  ** p<0.05  * p<0.10)\n",
            res_r_squared
        ));
        display.push('\n');

        let summary = format!(
            "ARCH LM(lags={}, n={}), LM={:.4}, p={:.4}",
            res_lags, res_n_obs, res_lm_stat, res_lm_pvalue
        );
        let fields: Vec<(String, Value)> = vec![(
            "fit".into(),
            model_expansion::fit_dict(&[
                ("lm_stat", Value::Float(res_lm_stat)),
                ("lm_pvalue", Value::Float(res_lm_pvalue)),
                ("f_stat", Value::Float(res_f_stat)),
                ("f_pvalue", Value::Float(res_f_pvalue)),
                ("lags", Value::Int(res_lags as i64)),
                ("n_obs", Value::Int(res_n_obs as i64)),
                ("r_squared", Value::Float(res_r_squared)),
            ]),
        )];
        Ok(model_expansion::model_result(
            display,
            summary,
            "ArchTestResult",
            fields,
        ))
    }
    pub(super) fn acf(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(self
                .host
                .runtime_error("acf(df, var, lags=20) or acf(model, lags=20)"));
        }
        let series = match self.host.eval_expr(&args[0])? {
            Value::DataFrame(df) => {
                let col_name = match args.get(1) {
                    Some(Expr::Var(n)) => n.clone(),
                    _ => {
                        return Err(self
                            .host
                            .runtime_error("acf(df, var): second argument must be a column name"))
                    }
                };
                Array1::from(self.host.eval_col_expr(&Expr::Var(col_name), &df)?)
            }
            Value::Model(m) => {
                if m.type_name() == "GarchResult" {
                    let view = m.to_model_view();
                    Array1::from(view.extra_vec("standardized_residuals").ok_or_else(|| {
                        HayashiError::Runtime("GARCH model has no standardized residuals".into())
                    })?)
                } else {
                    m.residuals()
                        .ok_or_else(|| HayashiError::Runtime("model has no residuals".into()))?
                        .clone()
                }
            }
            _ => {
                return Err(HayashiError::Type(
                    "acf(): argument must be a DataFrame or model".into(),
                ))
            }
        };
        let lags = match opt_map.get("lags") {
            Some(Value::Int(v)) => *v as usize,
            Some(Value::Float(v)) => *v as usize,
            _ => 20,
        };
        let helper = self.host.call_helper(
            "ts_diag",
            vec![HostContext::f64_value_list(&series.to_vec())],
            HashMap::from([
                ("op".to_string(), Value::Str("acf".into())),
                ("lags".to_string(), Value::Int(lags as i64)),
            ]),
        )?;
        let vals = HostContext::transform_f64_vec(&helper)?;
        let list: Vec<Value> = vals.iter().map(|&v| Value::Float(v)).collect();
        Ok(Value::List(Arc::new(list)))
    }
    pub(super) fn pacf(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(self
                .host
                .runtime_error("pacf(df, var, lags=20) or pacf(model, lags=20)"));
        }
        let series = match self.host.eval_expr(&args[0])? {
            Value::DataFrame(df) => {
                let col_name = match args.get(1) {
                    Some(Expr::Var(n)) => n.clone(),
                    _ => {
                        return Err(self
                            .host
                            .runtime_error("pacf(df, var): second argument must be a column name"))
                    }
                };
                Array1::from(self.host.eval_col_expr(&Expr::Var(col_name), &df)?)
            }
            Value::Model(m) => {
                if m.type_name() == "GarchResult" {
                    let view = m.to_model_view();
                    Array1::from(view.extra_vec("standardized_residuals").ok_or_else(|| {
                        HayashiError::Runtime("GARCH model has no standardized residuals".into())
                    })?)
                } else {
                    m.residuals()
                        .ok_or_else(|| HayashiError::Runtime("model has no residuals".into()))?
                        .clone()
                }
            }
            _ => {
                return Err(HayashiError::Type(
                    "pacf(): argument must be a DataFrame or model".into(),
                ))
            }
        };
        let lags = match opt_map.get("lags") {
            Some(Value::Int(v)) => *v as usize,
            Some(Value::Float(v)) => *v as usize,
            _ => 20,
        };
        let helper = self.host.call_helper(
            "ts_diag",
            vec![HostContext::f64_value_list(&series.to_vec())],
            HashMap::from([
                ("op".to_string(), Value::Str("pacf".into())),
                ("lags".to_string(), Value::Int(lags as i64)),
            ]),
        )?;
        let vals = HostContext::transform_f64_vec(&helper)?;
        let list: Vec<Value> = vals.iter().map(|&v| Value::Float(v)).collect();
        Ok(Value::List(Arc::new(list)))
    }
    pub(super) fn cusumtest(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(self
                .host
                .runtime_error("cusumtest(model) requires an OLS model"));
        }
        let model_val = self.host.eval_expr(&args[0])?;
        let ols = OlsView::require(&model_val, "cusumtest")?;
        // Reconstruct y from residuals + fitted (x · params)
        let y = ols.y_obs();

        let helper = self.host.call_helper(
            "ts_diag",
            vec![
                HostContext::f64_value_list(&y.to_vec()),
                self.host.matrix_value_table("x", &ols.x)?,
            ],
            HashMap::from([("op".to_string(), Value::Str("cusum_test".into()))]),
        )?;
        let display = HostContext::helper_str(&helper, "display")?;
        let is_stable = HostContext::helper_bool(&helper, "is_stable")?;
        let n_obs = HostContext::helper_i64(&helper, "n_obs")?;
        let cusum = HostContext::helper_vec_f64(&helper, "cusum")?;
        let upper_bound = HostContext::helper_vec_f64(&helper, "upper_bound")?;
        let lower_bound = HostContext::helper_vec_f64(&helper, "lower_bound")?;
        let summary = format!("CUSUM(n={n_obs}), stable={is_stable}");
        let fields: Vec<(String, Value)> = vec![
            (
                "cusum".into(),
                model_expansion::series_from_vec("cusum", &cusum),
            ),
            (
                "upper_bound".into(),
                model_expansion::series_from_vec("upper_bound", &upper_bound),
            ),
            (
                "lower_bound".into(),
                model_expansion::series_from_vec("lower_bound", &lower_bound),
            ),
            ("is_stable".into(), Value::Bool(is_stable)),
            ("n_obs".into(), Value::Int(n_obs)),
            (
                "fit".into(),
                model_expansion::fit_dict(&[
                    ("is_stable", Value::Bool(is_stable)),
                    ("n_obs", Value::Int(n_obs)),
                ]),
            ),
        ];
        Ok(model_expansion::model_result(
            display,
            summary,
            "CUSUMResult",
            fields,
        ))
    }
    pub(super) fn forecast_vol(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime(
                "forecast_vol() requires a GARCH model".into(),
            ));
        }

        let model_val = self.host.eval_expr(&args[0])?;
        let model = match &model_val {
            Value::Model(m) if m.type_name() == "GarchResult" => m,
            _ => {
                return Err(HayashiError::Type(
                    "forecast_vol() requires a GARCH/EGARCH/GJRGARCH model".into(),
                ))
            }
        };
        let view = model.to_model_view();
        let steps = match opt_map.get("steps") {
            Some(Value::Int(v)) => *v as usize,
            Some(Value::Float(v)) => *v as usize,
            _ => 10,
        };
        let mut helper_options = HashMap::new();
        helper_options.insert("steps".into(), Value::Int(steps as i64));
        let forecast_value = self.host.call_builtin_peer(
                "garch",
                "garch_forecast",
                vec![model_val.clone()],
                helper_options,
            )?
            .ok_or_else(|| {
                HayashiError::Runtime(
                    "forecast_vol: no plugin registered for builtin 'garch' (register GreenersPlugin as 'greeners')"
                        .into(),
                )
            })?;
        let vol_values: Vec<f64> = match &forecast_value {
            Value::Series(series) => series
                .values
                .iter()
                .map(|value| match value {
                    Value::Float(v) => Some(*v),
                    Value::Int(v) => Some(*v as f64),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| {
                    HayashiError::Runtime("forecast_vol: non-numeric forecast".into())
                })?,
            Value::List(items) => items
                .iter()
                .map(|value| match value {
                    Value::Float(v) => Some(*v),
                    Value::Int(v) => Some(*v as f64),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| {
                    HayashiError::Runtime("forecast_vol: non-numeric forecast".into())
                })?,
            _ => {
                return Err(HayashiError::Runtime(
                    "forecast_vol: plugin returned an unexpected forecast value".into(),
                ))
            }
        };
        let vol = Array1::from(vol_values);
        let model_label = match view.extras.get("model_type") {
            Some(Value::Str(kind)) => match kind.as_str() {
                "GARCH" => "GARCH",
                "EGARCH" => "EGARCH",
                "GJRGARCH" => "GJR-GARCH",
                _ => "GARCH",
            },
            _ => {
                return Err(HayashiError::Runtime(
                    "forecast_vol: model is missing model_type metadata".into(),
                ))
            }
        };
        let dist_label = match view.extras.get("dist") {
            Some(Value::Str(kind)) => match kind.as_str() {
                "Normal" => "Normal",
                "StudentT" => "Student-t",
                _ => "Normal",
            },
            _ => {
                return Err(HayashiError::Runtime(
                    "forecast_vol: model is missing distribution metadata".into(),
                ))
            }
        };
        let fit_usize = |key: &str| -> Result<usize> {
            match view.fit.get(key) {
                Some(Value::Float(value)) => Ok(*value as usize),
                Some(Value::Int(value)) => Ok(*value as usize),
                _ => Err(HayashiError::Runtime(format!(
                    "forecast_vol: model is missing '{key}'"
                ))),
            }
        };
        let p = fit_usize("p")?;
        let q = fit_usize("q")?;

        let sep = "─".repeat(40);
        let mut display = String::new();
        display.push_str(&format!(
            "\nVolatility Forecast — {model_label}({}, {}) [{dist_label}]  {steps} steps\n",
            p, q
        ));
        display.push_str(&format!("{sep}\n"));
        display.push_str(&format!(
            "{:<6} {:>14} {:>14}\n",
            "h", "variance", "volatility"
        ));
        display.push_str(&format!("{sep}\n"));
        for h in 0..steps {
            display.push_str(&format!(
                "{:<6} {:>14.6} {:>14.6}\n",
                h + 1,
                vol[h],
                vol[h].sqrt()
            ));
        }
        display.push_str(&format!("{sep}\n"));
        display.push('\n');

        let variance = vol.clone();
        let volatility = vol.mapv(|v| v.sqrt());
        let summary = format!(
            "Volatility Forecast({}({},{}), {}, steps={}), distribution={}",
            model_label, p, q, dist_label, steps, dist_label
        );
        let fields: Vec<(String, Value)> = vec![
            (
                "variance".into(),
                model_expansion::array1_to_series("variance", &variance),
            ),
            (
                "volatility".into(),
                model_expansion::array1_to_series("volatility", &volatility),
            ),
            (
                "fit".into(),
                model_expansion::fit_dict(&[
                    ("p", Value::Int(p as i64)),
                    ("q", Value::Int(q as i64)),
                    ("steps", Value::Int(steps as i64)),
                    ("distribution", Value::Str(dist_label.to_string())),
                ]),
            ),
        ];
        Ok(model_expansion::model_result(
            display,
            summary,
            "VolatilityForecast",
            fields,
        ))
    }

    fn sig_stars(p: f64) -> &'static str {
        if p < 0.01 {
            "***"
        } else if p < 0.05 {
            "**"
        } else if p < 0.10 {
            "*"
        } else {
            ""
        }
    }
    pub(super) fn diagnostics(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime(
                "diagnostics() requires a model (OLS, GARCH, or ARIMA)".into(),
            ));
        }

        let thick = "═".repeat(62);
        let thin = "─".repeat(62);

        let diagnostics = match self.host.eval_expr(&args[0])? {
            Value::Model(m) => {
                let view = m.to_model_view();
                match view.type_name.as_str() {
                    "IvResult" => self.diagnostics_iv(&view, &thick, &thin)?,
                    "PanelResult" => self.diagnostics_panel(&view, &thick, &thin)?,
                    "ReResult" => self.diagnostics_re(&view, &thick, &thin)?,
                    "GarchResult" => self.diagnostics_garch(&view, &thick, &thin)?,
                    "ArimaResult" => self.diagnostics_arima(&view, &thick, &thin)?,
                    "VarResult" => self.diagnostics_var(&view, &thick, &thin)?,
                    "VecmResult" => self.diagnostics_vecm(&view, &thick, &thin)?,
                    _ => {
                        let ols = OlsView::from_model_view(view).ok_or_else(|| {
                            HayashiError::Type(
                                "diagnostics(): model must be a regression model with design matrix"
                                    .into(),
                            )
                        })?;
                        self.diagnostics_ols(&ols, &thick, &thin)?
                    }
                }
            }
            _ => {
                return Err(HayashiError::Type(
                    "diagnostics() suporta OLS, GARCH, ARIMA, VAR, VECM, IV, FE e RE".into(),
                ))
            }
        };

        Ok(Value::Dict(Arc::new(diagnostics)))
    }
    pub(super) fn diagnostics_ols(
        &mut self,
        ols: &OlsView,
        thick: &str,
        thin: &str,
    ) -> Result<HashMap<String, Value>> {
        let mut diagnostics: HashMap<String, Value> = HashMap::new();
        println!("\n{thick}");
        println!(
            " DIAGNOSTICS — OLS  (n={}  k={})",
            ols.residuals.len(),
            ols.x.ncols()
        );
        println!("{thick}");

        diagnostics.insert("model".into(), Value::Str("OLS".into()));
        diagnostics.insert("n".into(), Value::Int(ols.residuals.len() as i64));
        diagnostics.insert("k".into(), Value::Int(ols.x.ncols() as i64));
        diagnostics.insert("jarque_bera".into(), self.ols_jarque_bera(ols)?);
        diagnostics.insert("durbin_watson".into(), self.ols_durbin_watson(ols));
        diagnostics.insert("breusch_godfrey".into(), self.ols_breusch_godfrey(ols)?);
        diagnostics.insert("white".into(), self.ols_white(ols)?);
        diagnostics.insert("reset".into(), self.ols_reset(ols)?);
        if let Some(vif) = self.ols_vif(ols)? {
            diagnostics.insert("vif".into(), vif);
        }
        if let Some(cooks) = self.ols_cooks(ols)? {
            diagnostics.insert("cooks_d".into(), cooks);
        }

        println!("\n{thin}");
        println!("  *** p<0.01  ** p<0.05  * p<0.10");
        println!("{thick}\n");
        Ok(diagnostics)
    }
    fn ols_jarque_bera(&mut self, ols: &OlsView) -> Result<Value> {
        println!("\n── Residual Normality (Jarque-Bera)");
        match self.host.call_helper(
            "ts_diag",
            vec![HostContext::f64_value_list(&ols.residuals.to_vec())],
            HashMap::from([("op".to_string(), Value::Str("jarque_bera".into()))]),
        ) {
            Ok(helper) => {
                let jb = HostContext::helper_f64(&helper, "stat")?;
                let p = HostContext::helper_f64(&helper, "p_value")?;
                println!(
                    "   JB ~ χ²(2)  = {:>9.4}   p = {:.4}  {}",
                    jb,
                    p,
                    Self::sig_stars(p)
                );
                let mut jb_map = HashMap::new();
                jb_map.insert("jb_stat".into(), Value::Float(jb));
                jb_map.insert("p_value".into(), Value::Float(p));
                jb_map.insert("df".into(), Value::Int(2));
                Ok(Value::Dict(Arc::new(jb_map)))
            }
            Err(e) => {
                println!("   error: {e}");
                Ok(Value::Str(format!("error: {e}")))
            }
        }
    }
    fn ols_durbin_watson(&mut self, ols: &OlsView) -> Value {
        let dw = self
            .host
            .call_helper(
                "ts_diag",
                vec![HostContext::f64_value_list(&ols.residuals.to_vec())],
                HashMap::from([("op".to_string(), Value::Str("durbin_watson".into()))]),
            )
            .ok()
            .and_then(|helper| HostContext::helper_f64(&helper, "value").ok())
            .unwrap_or(f64::NAN);
        let dw_label = if dw < 1.5 {
            "positive autocorr."
        } else if dw > 2.5 {
            "negative autocorr."
        } else {
            "no evident autocorr."
        };
        println!("\n── First-Order Autocorrelation (Durbin-Watson)");
        println!("   DW = {:.4}  [{}]", dw, dw_label);
        let mut dw_map = HashMap::new();
        dw_map.insert("dw".into(), Value::Float(dw));
        dw_map.insert("interpretation".into(), Value::Str(dw_label.into()));
        Value::Dict(Arc::new(dw_map))
    }
    fn ols_breusch_godfrey(&mut self, ols: &OlsView) -> Result<Value> {
        println!("\n── Serial Autocorrelation (Breusch-Godfrey, lags=4)");
        match self.host.call_helper(
            "ts_diag",
            vec![
                HostContext::f64_value_list(&ols.residuals.to_vec()),
                self.host.matrix_value_table("x", &ols.x)?,
            ],
            HashMap::from([
                ("op".to_string(), Value::Str("breusch_godfrey".into())),
                ("lags".to_string(), Value::Int(4)),
            ]),
        ) {
            Ok(helper) => {
                let lm = HostContext::helper_f64(&helper, "lm_stat")?;
                let p = HostContext::helper_f64(&helper, "p_value")?;
                let df = HostContext::helper_i64(&helper, "df")? as usize;
                println!(
                    "   LM ~ χ²({})   = {:>9.4}   p = {:.4}  {}",
                    df,
                    lm,
                    p,
                    Self::sig_stars(p)
                );
                let mut bg_map = HashMap::new();
                bg_map.insert("lm_stat".into(), Value::Float(lm));
                bg_map.insert("df".into(), Value::Int(df as i64));
                bg_map.insert("p_value".into(), Value::Float(p));
                Ok(Value::Dict(Arc::new(bg_map)))
            }
            Err(e) => {
                println!("   error: {e}");
                Ok(Value::Str(format!("error: {e}")))
            }
        }
    }
    fn ols_white(&mut self, ols: &OlsView) -> Result<Value> {
        println!("\n── Heteroskedasticity (White)");
        match self.host.call_helper(
            "ts_diag",
            vec![
                HostContext::f64_value_list(&ols.residuals.to_vec()),
                self.host.matrix_value_table("x", &ols.x)?,
            ],
            HashMap::from([("op".to_string(), Value::Str("white_test".into()))]),
        ) {
            Ok(helper) => {
                let lm = HostContext::helper_f64(&helper, "lm_stat")?;
                let p = HostContext::helper_f64(&helper, "p_value")?;
                let df = HostContext::helper_i64(&helper, "df")? as usize;
                println!(
                    "   LM ~ χ²({})   = {:>9.4}   p = {:.4}  {}",
                    df,
                    lm,
                    p,
                    Self::sig_stars(p)
                );
                let mut white_map = HashMap::new();
                white_map.insert("lm_stat".into(), Value::Float(lm));
                white_map.insert("df".into(), Value::Int(df as i64));
                white_map.insert("p_value".into(), Value::Float(p));
                Ok(Value::Dict(Arc::new(white_map)))
            }
            Err(e) => {
                println!("   error: {e}");
                Ok(Value::Str(format!("error: {e}")))
            }
        }
    }
    fn ols_reset(&mut self, ols: &OlsView) -> Result<Value> {
        println!("\n── Functional Specification (RESET, power=3)");
        let fitted = ols.fitted();
        let y = ols.y_obs();
        match self.host.call_helper(
            "ts_diag",
            vec![
                HostContext::f64_value_list(&y.to_vec()),
                self.host.matrix_value_table("x", &ols.x)?,
                HostContext::f64_value_list(&fitted.to_vec()),
            ],
            HashMap::from([
                ("op".to_string(), Value::Str("reset_test".into())),
                ("power".to_string(), Value::Int(3)),
            ]),
        ) {
            Ok(helper) => {
                let f = HostContext::helper_f64(&helper, "f_stat")?;
                let p = HostContext::helper_f64(&helper, "p_value")?;
                let df1 = HostContext::helper_i64(&helper, "df1")? as usize;
                let df2 = HostContext::helper_i64(&helper, "df2")? as usize;
                println!(
                    "   F ~ F({},{}) = {:>9.4}   p = {:.4}  {}",
                    df1,
                    df2,
                    f,
                    p,
                    Self::sig_stars(p)
                );
                let mut reset_map = HashMap::new();
                reset_map.insert("f_stat".into(), Value::Float(f));
                reset_map.insert("df1".into(), Value::Int(df1 as i64));
                reset_map.insert("df2".into(), Value::Int(df2 as i64));
                reset_map.insert("p_value".into(), Value::Float(p));
                Ok(Value::Dict(Arc::new(reset_map)))
            }
            Err(e) => {
                println!("   error: {e}");
                Ok(Value::Str(format!("error: {e}")))
            }
        }
    }
    fn ols_vif(&mut self, ols: &OlsView) -> Result<Option<Value>> {
        println!("\n── Multicollinearity (VIF)");
        let names = ols.variable_names.as_slice();
        let mut vif_var = Vec::new();
        let mut vif_val = Vec::new();
        let mut vif_diag = Vec::new();
        match self.host.call_helper(
            "ts_diag",
            vec![self.host.matrix_value_table("x", &ols.x)?],
            HashMap::from([("op".to_string(), Value::Str("vif".into()))]),
        ) {
            Ok(helper) => {
                let vifs = HostContext::helper_vec_f64(&helper, "values")?;
                for (i, &v) in vifs.iter().enumerate() {
                    if v.is_nan() {
                        continue;
                    }
                    let name = names.get(i).map(|s| s.as_str()).unwrap_or("?");
                    let diag = if v.is_infinite() || v > 10.0 {
                        "grave"
                    } else if v > 5.0 {
                        "moderado"
                    } else {
                        "ok"
                    };
                    println!("   {:<20} VIF = {:>7.3}  [{}]", name, v, diag);
                    vif_var.push(Value::Str(name.to_string()));
                    vif_val.push(Value::Float(if v.is_infinite() {
                        f64::INFINITY
                    } else {
                        v
                    }));
                    vif_diag.push(Value::Str(diag.to_string()));
                }
            }
            Err(e) => println!("   error: {e}"),
        }
        if vif_var.is_empty() {
            return Ok(None);
        }
        let mut vif_columns = HashMap::new();
        vif_columns.insert("variable".into(), Value::List(Arc::new(vif_var)));
        vif_columns.insert("vif".into(), Value::List(Arc::new(vif_val)));
        vif_columns.insert("diagnostic".into(), Value::List(Arc::new(vif_diag)));
        let vif_df = self.host.dict_to_dataframe(&vif_columns)?;
        Ok(Some(Value::DataFrame(Arc::new(vif_df))))
    }
    fn ols_cooks(&mut self, ols: &OlsView) -> Result<Option<Value>> {
        let n = ols.residuals.len();
        let mse = ols.sigma * ols.sigma;
        let cutoff = 4.0 / n as f64;
        println!("\n── Influential Observations (Cook's D > {:.4})", cutoff);
        let mut cook_obs = Vec::new();
        let mut cook_d = Vec::new();
        let mut cook_label = Vec::new();
        match self.host.call_helper(
            "ts_diag",
            vec![
                HostContext::f64_value_list(&ols.residuals.to_vec()),
                self.host.matrix_value_table("x", &ols.x)?,
                Value::Float(mse),
            ],
            HashMap::from([("op".to_string(), Value::Str("cooks_distance".into()))]),
        ) {
            Ok(helper) => {
                let d = HostContext::helper_vec_f64(&helper, "values")?;
                let flagged: Vec<(usize, f64)> = d
                    .iter()
                    .enumerate()
                    .filter(|(_, &di)| di > cutoff)
                    .map(|(i, &di)| (i + 1, di))
                    .collect();
                if flagged.is_empty() {
                    println!("   No influential observations.");
                } else {
                    for (i, di) in &flagged {
                        let label = if *di > 1.0 {
                            "very influential"
                        } else {
                            "influential"
                        };
                        println!("   obs {:>4}  D = {:.4}  [{}]", i, di, label);
                        cook_obs.push(Value::Int(*i as i64));
                        cook_d.push(Value::Float(*di));
                        cook_label.push(Value::Str(label.to_string()));
                    }
                }
            }
            Err(e) => println!("   error: {e}"),
        }
        if cook_obs.is_empty() {
            return Ok(None);
        }
        let mut cook_columns = HashMap::new();
        cook_columns.insert("observation".into(), Value::List(Arc::new(cook_obs)));
        cook_columns.insert("cooks_d".into(), Value::List(Arc::new(cook_d)));
        cook_columns.insert("label".into(), Value::List(Arc::new(cook_label)));
        let cook_df = self.host.dict_to_dataframe(&cook_columns)?;
        Ok(Some(Value::DataFrame(Arc::new(cook_df))))
    }
    pub(super) fn diagnostics_garch(
        &mut self,
        m: &hayashi_lang::lang::interpreter::model_view::ModelView,
        thick: &str,
        thin: &str,
    ) -> Result<HashMap<String, Value>> {
        let mut diagnostics: HashMap<String, Value> = HashMap::new();
        let model_label = match m.extras.get("model_type") {
            Some(Value::Str(kind)) => match kind.as_str() {
                "GARCH" => "GARCH",
                "EGARCH" => "EGARCH",
                "GJRGARCH" => "GJR-GARCH",
                _ => "GARCH",
            },
            _ => {
                return Err(HayashiError::Runtime(
                    "diagnostics: GARCH model is missing model_type metadata".into(),
                ))
            }
        };
        let fit_usize = |key: &str| -> Result<usize> {
            match m.fit.get(key) {
                Some(Value::Float(value)) => Ok(*value as usize),
                Some(Value::Int(value)) => Ok(*value as usize),
                _ => Err(HayashiError::Runtime(format!(
                    "diagnostics: GARCH model is missing '{key}'"
                ))),
            }
        };
        let p = fit_usize("p")?;
        let q = fit_usize("q")?;
        let n_obs = fit_usize("n_obs")?;
        println!("\n{thick}");
        println!(" DIAGNOSTICS — {model_label}({}, {})  (n={})", p, q, n_obs);
        println!("{thick}");

        diagnostics.insert("model".into(), Value::Str(model_label.into()));
        diagnostics.insert("p".into(), Value::Int(p as i64));
        diagnostics.insert("q".into(), Value::Int(q as i64));
        diagnostics.insert("n".into(), Value::Int(n_obs as i64));

        let std_res = Array1::from(m.extra_vec("standardized_residuals").ok_or_else(|| {
            HayashiError::Runtime("diagnostics: GARCH model has no standardized residuals".into())
        })?);
        diagnostics.insert("ljung_box".into(), self.garch_ljung_box(&std_res)?);
        diagnostics.insert("arch_test".into(), self.garch_arch_test(&std_res)?);
        diagnostics.insert("jarque_bera".into(), self.garch_jarque_bera(&std_res)?);

        println!("\n{thin}");
        println!("  *** p<0.01  ** p<0.05  * p<0.10");
        println!("{thick}\n");
        Ok(diagnostics)
    }
    fn garch_ljung_box(&mut self, std_res: &ndarray::Array1<f64>) -> Result<Value> {
        println!("\n── Autocorrelation in Standardized Residuals (Ljung-Box, lags=10)");
        match self.host.call_helper(
            "ts_diag",
            vec![HostContext::f64_value_list(&std_res.to_vec())],
            HashMap::from([
                ("op".to_string(), Value::Str("ljung_box".into())),
                ("lags".to_string(), Value::Int(10)),
            ]),
        ) {
            Ok(helper) => {
                let r_q_stat = HostContext::helper_f64(&helper, "q_stat")?;
                let r_p_value = HostContext::helper_f64(&helper, "p_value")?;
                println!(
                    "   Q(10) = {:>9.4}   p = {:.4}  {}",
                    r_q_stat,
                    r_p_value,
                    Self::sig_stars(r_p_value)
                );
                let mut lb_map = HashMap::new();
                lb_map.insert("q_stat".into(), Value::Float(r_q_stat));
                lb_map.insert("p_value".into(), Value::Float(r_p_value));
                lb_map.insert("lags".into(), Value::Int(10));
                Ok(Value::Dict(Arc::new(lb_map)))
            }
            Err(e) => {
                println!("   error: {e}");
                Ok(Value::Str(format!("error: {e}")))
            }
        }
    }
    fn garch_arch_test(&mut self, std_res: &ndarray::Array1<f64>) -> Result<Value> {
        println!("\n── ARCH Residual Effects (Engle LM, lags=5)");
        match self.host.call_helper(
            "ts_diag",
            vec![HostContext::f64_value_list(&std_res.to_vec())],
            HashMap::from([
                ("op".to_string(), Value::Str("arch_test".into())),
                ("lags".to_string(), Value::Int(5)),
            ]),
        ) {
            Ok(helper) => {
                let r_lags = HostContext::helper_i64(&helper, "lags")?;
                let r_lm_stat = HostContext::helper_f64(&helper, "lm_stat")?;
                let r_lm_pvalue = HostContext::helper_f64(&helper, "lm_pvalue")?;
                println!(
                    "   LM ~ χ²({}) = {:>9.4}   p = {:.4}  {}",
                    r_lags,
                    r_lm_stat,
                    r_lm_pvalue,
                    Self::sig_stars(r_lm_pvalue)
                );
                let mut arch_map = HashMap::new();
                arch_map.insert("lm_stat".into(), Value::Float(r_lm_stat));
                arch_map.insert("p_value".into(), Value::Float(r_lm_pvalue));
                arch_map.insert("lags".into(), Value::Int(r_lags));
                Ok(Value::Dict(Arc::new(arch_map)))
            }
            Err(e) => {
                println!("   error: {e}");
                Ok(Value::Str(format!("error: {e}")))
            }
        }
    }
    fn garch_jarque_bera(&mut self, std_res: &ndarray::Array1<f64>) -> Result<Value> {
        println!("\n── Standardized Residual Normality (Jarque-Bera)");
        match self.host.call_helper(
            "ts_diag",
            vec![HostContext::f64_value_list(&std_res.to_vec())],
            HashMap::from([("op".to_string(), Value::Str("jarque_bera".into()))]),
        ) {
            Ok(helper) => {
                let jb = HostContext::helper_f64(&helper, "stat")?;
                let p = HostContext::helper_f64(&helper, "p_value")?;
                println!(
                    "   JB ~ χ²(2)  = {:>9.4}   p = {:.4}  {}",
                    jb,
                    p,
                    Self::sig_stars(p)
                );
                let mut jb_map = HashMap::new();
                jb_map.insert("jb_stat".into(), Value::Float(jb));
                jb_map.insert("p_value".into(), Value::Float(p));
                jb_map.insert("df".into(), Value::Int(2));
                Ok(Value::Dict(Arc::new(jb_map)))
            }
            Err(e) => {
                println!("   error: {e}");
                Ok(Value::Str(format!("error: {e}")))
            }
        }
    }
    pub(super) fn diagnostics_arima(
        &mut self,
        m: &hayashi_lang::lang::interpreter::model_view::ModelView,
        thick: &str,
        thin: &str,
    ) -> Result<HashMap<String, Value>> {
        let mut diagnostics: HashMap<String, Value> = HashMap::new();
        println!("\n{thick}");
        println!(" DIAGNOSTICS — ARIMA");
        println!("{thick}");

        diagnostics.insert("model".into(), Value::Str("ARIMA".into()));

        let resid = m.residuals.clone().ok_or_else(|| {
            HayashiError::Runtime("diagnostics: ARIMA model has no residuals".into())
        })?;
        diagnostics.insert("ljung_box".into(), self.arima_ljung_box(&resid)?);
        diagnostics.insert("jarque_bera".into(), self.arima_jarque_bera(&resid)?);

        println!("\n{thin}");
        println!("  *** p<0.01  ** p<0.05  * p<0.10");
        println!("{thick}\n");
        Ok(diagnostics)
    }
    fn arima_ljung_box(&mut self, resid: &ndarray::Array1<f64>) -> Result<Value> {
        println!("\n── Autocorrelation in Residuals (Ljung-Box, lags=10)");
        match self.host.call_helper(
            "ts_diag",
            vec![HostContext::f64_value_list(&resid.to_vec())],
            HashMap::from([
                ("op".to_string(), Value::Str("ljung_box".into())),
                ("lags".to_string(), Value::Int(10)),
            ]),
        ) {
            Ok(helper) => {
                let r_q_stat = HostContext::helper_f64(&helper, "q_stat")?;
                let r_p_value = HostContext::helper_f64(&helper, "p_value")?;
                println!(
                    "   Q(10) = {:>9.4}   p = {:.4}  {}",
                    r_q_stat,
                    r_p_value,
                    Self::sig_stars(r_p_value)
                );
                let mut lb_map = HashMap::new();
                lb_map.insert("q_stat".into(), Value::Float(r_q_stat));
                lb_map.insert("p_value".into(), Value::Float(r_p_value));
                lb_map.insert("lags".into(), Value::Int(10));
                Ok(Value::Dict(Arc::new(lb_map)))
            }
            Err(e) => {
                println!("   error: {e}");
                Ok(Value::Str(format!("error: {e}")))
            }
        }
    }
    fn arima_jarque_bera(&mut self, resid: &ndarray::Array1<f64>) -> Result<Value> {
        println!("\n── Residual Normality (Jarque-Bera)");
        match self.host.call_helper(
            "ts_diag",
            vec![HostContext::f64_value_list(&resid.to_vec())],
            HashMap::from([("op".to_string(), Value::Str("jarque_bera".into()))]),
        ) {
            Ok(helper) => {
                let jb = HostContext::helper_f64(&helper, "stat")?;
                let p = HostContext::helper_f64(&helper, "p_value")?;
                println!(
                    "   JB ~ χ²(2)  = {:>9.4}   p = {:.4}  {}",
                    jb,
                    p,
                    Self::sig_stars(p)
                );
                let mut jb_map = HashMap::new();
                jb_map.insert("jb_stat".into(), Value::Float(jb));
                jb_map.insert("p_value".into(), Value::Float(p));
                jb_map.insert("df".into(), Value::Int(2));
                Ok(Value::Dict(Arc::new(jb_map)))
            }
            Err(e) => {
                println!("   error: {e}");
                Ok(Value::Str(format!("error: {e}")))
            }
        }
    }
    pub(super) fn diagnostics_var(
        &mut self,
        m: &hayashi_lang::lang::interpreter::model_view::ModelView,
        thick: &str,
        thin: &str,
    ) -> Result<HashMap<String, Value>> {
        let mut diagnostics: HashMap<String, Value> = HashMap::new();
        let fit_usize = |key: &str| -> Result<usize> {
            match m.fit.get(key) {
                Some(Value::Float(value)) => Ok(*value as usize),
                Some(Value::Int(value)) => Ok(*value as usize),
                _ => Err(HayashiError::Runtime(format!(
                    "diagnostics: VAR model missing '{key}'"
                ))),
            }
        };
        let fit_f64 = |key: &str| -> Result<f64> {
            match m.fit.get(key) {
                Some(Value::Float(value)) => Ok(*value),
                Some(Value::Int(value)) => Ok(*value as f64),
                _ => Err(HayashiError::Runtime(format!(
                    "diagnostics: VAR model missing '{key}'"
                ))),
            }
        };
        let k = fit_usize("n_vars")?;
        let lags = fit_usize("lags")?;
        let n_obs = fit_usize("n_obs")?;
        let aic = fit_f64("aic")?;
        let bic = fit_f64("bic")?;
        let var_names: Vec<String> = match m.extras.get("var_names") {
            Some(Value::List(items)) => items
                .iter()
                .filter_map(|item| match item {
                    Value::Str(name) => Some(name.clone()),
                    _ => None,
                })
                .collect(),
            _ => Vec::new(),
        };
        let sigma_u = extra_f64_matrix(m.extras.get("sigma_u"), "sigma_u")?;
        println!("\n{thick}");
        println!(" DIAGNOSTICS — VAR({})  (n={}  k={})", lags, n_obs, k);
        println!("{thick}");

        diagnostics.insert("model".into(), Value::Str("VAR".into()));
        diagnostics.insert("lags".into(), Value::Int(lags as i64));
        diagnostics.insert("n".into(), Value::Int(n_obs as i64));
        diagnostics.insert("k".into(), Value::Int(k as i64));
        diagnostics.insert("aic".into(), Value::Float(aic));
        diagnostics.insert("bic".into(), Value::Float(bic));

        // ── Residual standard deviation by equation (diagonal of Σ_u)
        println!("\n── Residual Standard Deviation by Equation");
        let mut sd_var = Vec::new();
        let mut sd_val = Vec::new();
        for (i, name) in var_names.iter().enumerate().take(k) {
            let sd = sigma_u[i][i].sqrt();
            println!("   {:<22} σ = {:.6}", name, sd);
            sd_var.push(Value::Str(name.clone()));
            sd_val.push(Value::Float(sd));
        }
        if !sd_var.is_empty() {
            let mut sd_columns = HashMap::new();
            sd_columns.insert("variable".into(), Value::List(Arc::new(sd_var)));
            sd_columns.insert("residual_sd".into(), Value::List(Arc::new(sd_val)));
            let sd_df = self.host.dict_to_dataframe(&sd_columns)?;
            diagnostics.insert("residual_sd".into(), Value::DataFrame(Arc::new(sd_df)));
        }

        // ── Residual correlation matrix (normalized Σ_u)
        if k > 1 {
            println!("\n── Contemporaneous Residual Correlation");
            let mut corr_var1 = Vec::new();
            let mut corr_var2 = Vec::new();
            let mut corr_val = Vec::new();
            for i in 0..k {
                for j in 0..k {
                    let r = if i == j {
                        1.0
                    } else {
                        sigma_u[i][j] / (sigma_u[i][i] * sigma_u[j][j]).sqrt()
                    };
                    corr_var1.push(Value::Str(var_names[i].clone()));
                    corr_var2.push(Value::Str(var_names[j].clone()));
                    corr_val.push(Value::Float(r));
                }
            }
            let mut corr_columns = HashMap::new();
            corr_columns.insert("variable_1".into(), Value::List(Arc::new(corr_var1)));
            corr_columns.insert("variable_2".into(), Value::List(Arc::new(corr_var2)));
            corr_columns.insert("correlation".into(), Value::List(Arc::new(corr_val)));
            let corr_df = self.host.dict_to_dataframe(&corr_columns)?;
            diagnostics.insert(
                "residual_correlation".into(),
                Value::DataFrame(Arc::new(corr_df)),
            );
        }

        println!("\n── Note");
        println!("   Residuals are not stored in VarResult — for LB/JB by equation,");
        println!("   extract the series and run ljungbox/jb directly.");
        println!("\n{thin}");
        println!("{thick}\n");
        Ok(diagnostics)
    }
    pub(super) fn diagnostics_vecm(
        &mut self,
        m: &hayashi_lang::lang::interpreter::model_view::ModelView,
        thick: &str,
        thin: &str,
    ) -> Result<HashMap<String, Value>> {
        let mut diagnostics: HashMap<String, Value> = HashMap::new();
        let fit_usize = |key: &str| -> Result<usize> {
            match m.fit.get(key) {
                Some(Value::Float(value)) => Ok(*value as usize),
                Some(Value::Int(value)) => Ok(*value as usize),
                _ => Err(HayashiError::Runtime(format!(
                    "diagnostics: VECM model missing '{key}'"
                ))),
            }
        };
        let k = fit_usize("n_vars")?;
        let r = fit_usize("rank")?;
        let n = fit_usize("n_obs")?;
        let eigenvalues = Array1::from(m.extra_vec("eigenvalues").ok_or_else(|| {
            HayashiError::Runtime("diagnostics: VECM model missing eigenvalues".into())
        })?);
        let alpha = extra_f64_matrix(m.extras.get("alpha"), "alpha")?;
        let beta = extra_f64_matrix(m.extras.get("beta"), "beta")?;

        println!("\n{thick}");
        println!(" DIAGNOSTICS — VECM  (n={}  k={}  rank={})", n, k, r);
        println!("{thick}");

        diagnostics.insert("model".into(), Value::Str("VECM".into()));
        diagnostics.insert("n".into(), Value::Int(n as i64));
        diagnostics.insert("k".into(), Value::Int(k as i64));
        diagnostics.insert("rank".into(), Value::Int(r as i64));
        diagnostics.insert(
            "johansen".into(),
            self.vecm_johansen(&eigenvalues, n as f64, k)?,
        );
        diagnostics.insert("alpha".into(), self.vecm_alpha(&alpha, k, r)?);
        diagnostics.insert("beta".into(), self.vecm_beta(&beta, k, r)?);

        println!("\n── Note");
        println!("   VecmResult does not store variable names or residuals.");
        println!("   For names, see the order passed to vecm().");
        println!("\n{thin}");
        println!("{thick}\n");
        Ok(diagnostics)
    }
    fn vecm_johansen(&self, eig: &Array1<f64>, n: f64, k: usize) -> Result<Value> {
        // eig ordenados decrescente

        // λ_trace(r₀) = -n Σ_{i=r₀}^{k-1} ln(1 - λ_i)  H₀: rank ≤ r₀
        // CVs 5%: Osterwald-Lenum (1992) Tabela 1 — constant restrita
        let cv_5pct: &[f64] = &[9.24, 19.96, 34.91, 53.12, 76.07, 102.56, 131.70];
        println!("\n── Johansen Test (Trace)");
        println!("   H₀: rank ≤ r   CVs 5%: Osterwald-Lenum (1992) Table 1");
        println!(
            "   {:<6} {:>10} {:>12} {:>10} {:>6}",
            "H₀:r≤", "λ_max", "λ_trace", "CV 5%", ""
        );
        println!("   {}", "─".repeat(46));
        let mut joh_h0 = Vec::new();
        let mut joh_lam_max = Vec::new();
        let mut joh_trace = Vec::new();
        let mut joh_cv = Vec::new();
        let mut joh_reject = Vec::new();
        for r0 in 0..k {
            let lam_max = if r0 < eig.len() {
                -n * (1.0 - eig[r0]).max(1e-15).ln()
            } else {
                0.0
            };
            let trace_stat: f64 = (r0..eig.len())
                .map(|i| -n * (1.0 - eig[i]).max(1e-15).ln())
                .sum();
            let cv = cv_5pct.get(k - r0 - 1).copied().unwrap_or(f64::NAN);
            let reject = if trace_stat > cv { "*" } else { " " };
            println!(
                "   {:<6} {:>10.4} {:>12.4} {:>10.2} {:>6}",
                r0, lam_max, trace_stat, cv, reject
            );
            joh_h0.push(Value::Int(r0 as i64));
            joh_lam_max.push(Value::Float(lam_max));
            joh_trace.push(Value::Float(trace_stat));
            joh_cv.push(Value::Float(cv));
            joh_reject.push(Value::Str(reject.to_string()));
        }
        println!("   (* rejects H₀ at 5%)");
        let mut joh_columns = HashMap::new();
        joh_columns.insert("h0_rank".into(), Value::List(Arc::new(joh_h0)));
        joh_columns.insert("lambda_max".into(), Value::List(Arc::new(joh_lam_max)));
        joh_columns.insert("trace_stat".into(), Value::List(Arc::new(joh_trace)));
        joh_columns.insert("cv_5pct".into(), Value::List(Arc::new(joh_cv)));
        joh_columns.insert("reject".into(), Value::List(Arc::new(joh_reject)));
        let joh_df = self.host.dict_to_dataframe(&joh_columns)?;
        Ok(Value::DataFrame(Arc::new(joh_df)))
    }
    fn vecm_alpha(&self, alpha: &[Vec<f64>], k: usize, r: usize) -> Result<Value> {
        println!("\n── Adjustment Speeds (Alpha)  [negative sign = correction to equilibrium]");
        let mut alpha_vec = Vec::new();
        let mut alpha_eq = Vec::new();
        let mut alpha_ec = Vec::new();
        for ec in 0..r {
            println!("   EC Vector {}", ec + 1);
            for (eq, row) in alpha.iter().enumerate().take(k) {
                let value = row[ec];
                println!("     equation {:>2}   α = {:>9.4}", eq + 1, value);
                alpha_vec.push(Value::Float(value));
                alpha_eq.push(Value::Int((eq + 1) as i64));
                alpha_ec.push(Value::Int((ec + 1) as i64));
            }
        }
        if alpha_vec.is_empty() {
            return Ok(Value::Nil);
        }
        let mut alpha_columns = HashMap::new();
        alpha_columns.insert("ec_vector".into(), Value::List(Arc::new(alpha_ec)));
        alpha_columns.insert("equation".into(), Value::List(Arc::new(alpha_eq)));
        alpha_columns.insert("alpha".into(), Value::List(Arc::new(alpha_vec)));
        let alpha_df = self.host.dict_to_dataframe(&alpha_columns)?;
        Ok(Value::DataFrame(Arc::new(alpha_df)))
    }
    fn vecm_beta(&self, beta: &[Vec<f64>], k: usize, r: usize) -> Result<Value> {
        println!("\n── Cointegration Vectors (Beta)");
        let mut beta_vec = Vec::new();
        let mut beta_var = Vec::new();
        let mut beta_ec = Vec::new();
        for ec in 0..r {
            println!("   EC{}:", ec + 1);
            for (var, row) in beta.iter().enumerate().take(k) {
                let value = row[ec];
                println!("     var {:>2}   β = {:>9.4}", var + 1, value);
                beta_vec.push(Value::Float(value));
                beta_var.push(Value::Int((var + 1) as i64));
                beta_ec.push(Value::Int((ec + 1) as i64));
            }
        }
        if beta_vec.is_empty() {
            return Ok(Value::Nil);
        }
        let mut beta_columns = HashMap::new();
        beta_columns.insert("ec_vector".into(), Value::List(Arc::new(beta_ec)));
        beta_columns.insert("variable".into(), Value::List(Arc::new(beta_var)));
        beta_columns.insert("beta".into(), Value::List(Arc::new(beta_vec)));
        let beta_df = self.host.dict_to_dataframe(&beta_columns)?;
        Ok(Value::DataFrame(Arc::new(beta_df)))
    }
    pub(super) fn diagnostics_iv(
        &mut self,
        iv: &hayashi_lang::lang::interpreter::model_view::ModelView,
        thick: &str,
        thin: &str,
    ) -> Result<HashMap<String, Value>> {
        let mut diagnostics: HashMap<String, Value> = HashMap::new();
        let k = iv.params.len();
        let n = iv.n_obs().unwrap_or(0);
        let fit_f64 = |key: &str| match iv.fit.get(key) {
            Some(Value::Float(value)) => Some(*value),
            Some(Value::Int(value)) => Some(*value as f64),
            _ => None,
        };
        let df = fit_f64("df_resid")
            .map(|value| value as usize)
            .unwrap_or_else(|| n.saturating_sub(k));
        let sigma = fit_f64("sigma").unwrap_or(f64::NAN);
        let r2 = fit_f64("r2")
            .or_else(|| fit_f64("r_squared"))
            .unwrap_or(f64::NAN);
        let mse = sigma * sigma;

        println!("\n{thick}");
        println!(" DIAGNOSTICS — IV/2SLS  (n={}  k={}  df={})", n, k, df);
        println!("{thick}");

        diagnostics.insert("model".into(), Value::Str("IV/2SLS".into()));
        diagnostics.insert("n".into(), Value::Int(n as i64));
        diagnostics.insert("k".into(), Value::Int(k as i64));
        diagnostics.insert("df".into(), Value::Int(df as i64));
        diagnostics.insert("r2".into(), Value::Float(r2));
        diagnostics.insert("sigma".into(), Value::Float(sigma));
        diagnostics.insert("mse".into(), Value::Float(mse));

        println!("\n── Fit");
        println!("   R²  = {:.4}   σ = {:.6}   MSE = {:.6}", r2, sigma, mse);

        if let Some(coeffs) = self.iv_coefficients(iv)? {
            diagnostics.insert("coefficients".into(), coeffs);
        }

        println!("\n── Tests Not Available");
        println!("   Residuals and Z matrix not stored in IV model result.");
        println!("   • Sargan (overidentification): needs Z matrix");
        println!("   • Endogeneity (Wu-Hausman): compare IV vs OLS manually");
        println!("   • Weak instrument: check first-stage F (rule: F > 10)");
        println!("\n{thin}");
        println!("   *** p<0.01  ** p<0.05  * p<0.10");
        println!("{thick}\n");
        Ok(diagnostics)
    }
    fn iv_coefficients(
        &self,
        iv: &hayashi_lang::lang::interpreter::model_view::ModelView,
    ) -> Result<Option<Value>> {
        let k = iv.params.len();
        let names = &iv.variable_names;
        println!("\n── Coefficient Significance");
        println!("   {:<22} {:>8} {:>8}", "Variable", "p-value", "");
        println!("   {}", "─".repeat(40));
        let mut iv_var = Vec::new();
        let mut iv_p = Vec::new();
        let mut iv_sig = Vec::new();
        for i in 0..k {
            let name = names.get(i).map(|s| s.as_str()).unwrap_or("?");
            let p_value = iv.p_values.get(i).copied().unwrap_or(f64::NAN);
            let s = Self::sig_stars(p_value);
            println!("   {:<22} {:>8.4} {:>4}", name, p_value, s);
            iv_var.push(Value::Str(name.to_string()));
            iv_p.push(Value::Float(p_value));
            iv_sig.push(Value::Str(s.to_string()));
        }
        if iv_var.is_empty() {
            return Ok(None);
        }
        let mut iv_columns = HashMap::new();
        iv_columns.insert("variable".into(), Value::List(Arc::new(iv_var)));
        iv_columns.insert("p_value".into(), Value::List(Arc::new(iv_p)));
        iv_columns.insert("significance".into(), Value::List(Arc::new(iv_sig)));
        let iv_df = self.host.dict_to_dataframe(&iv_columns)?;
        Ok(Some(Value::DataFrame(Arc::new(iv_df))))
    }
    pub(super) fn diagnostics_panel(
        &mut self,
        fe: &hayashi_lang::lang::interpreter::model_view::ModelView,
        thick: &str,
        thin: &str,
    ) -> Result<HashMap<String, Value>> {
        let mut diagnostics: HashMap<String, Value> = HashMap::new();
        let k = fe.params.len();
        let fit_f64 = |key: &str| match fe.fit.get(key) {
            Some(Value::Float(value)) => Some(*value),
            Some(Value::Int(value)) => Some(*value as f64),
            _ => None,
        };
        let n = fe.n_obs().unwrap_or(0) as f64;
        let n_entities = fit_f64("n_entities").unwrap_or(0.0) as usize;
        let r_squared = fit_f64("r_squared")
            .or_else(|| fit_f64("r2"))
            .unwrap_or(f64::NAN);
        let sigma = fit_f64("sigma").unwrap_or(f64::NAN);
        let df_resid = fit_f64("df_resid").unwrap_or(0.0) as usize;

        println!("\n{thick}");
        println!(
            " DIAGNOSTICS — Fixed Effects  (n={}  N={}  T≈{:.1}  k={})",
            n as usize,
            n_entities,
            n / n_entities.max(1) as f64,
            k
        );
        println!("{thick}");

        diagnostics.insert("model".into(), Value::Str("Fixed Effects".into()));
        diagnostics.insert("n".into(), Value::Int(n as i64));
        diagnostics.insert("n_entities".into(), Value::Int(n_entities as i64));
        diagnostics.insert("k".into(), Value::Int(k as i64));
        diagnostics.insert("r2_within".into(), Value::Float(r_squared));
        diagnostics.insert("sigma".into(), Value::Float(sigma));
        diagnostics.insert("df_resid".into(), Value::Int(df_resid as i64));

        println!("\n── Fit (Within)");
        println!(
            "   R² within = {:.4}   σ = {:.6}   df = {}",
            r_squared, sigma, df_resid
        );

        if let Some(coeffs) = self.fe_coefficients(fe)? {
            diagnostics.insert("coefficients".into(), coeffs);
        }

        println!("\n── Tests Not Available");
        println!("   Residuals not stored in panel model result.");
        println!("   • Hausman FE vs RE: use hausman(fe_model, re_model)");
        println!("   • JB / Ljung-Box: run on manually extracted residuals");
        println!("\n{thin}");
        println!("   *** p<0.01  ** p<0.05  * p<0.10");
        println!("{thick}\n");
        Ok(diagnostics)
    }
    fn fe_coefficients(
        &self,
        fe: &hayashi_lang::lang::interpreter::model_view::ModelView,
    ) -> Result<Option<Value>> {
        let k = fe.params.len();
        let names = &fe.variable_names;
        println!("\n── Coefficient Significance");
        println!(
            "   {:<22} {:>10} {:>8} {:>4}",
            "Variable", "coef", "p-value", ""
        );
        println!("   {}", "─".repeat(48));
        let mut fe_var = Vec::new();
        let mut fe_coef = Vec::new();
        let mut fe_p = Vec::new();
        let mut fe_sig = Vec::new();
        for i in 0..k {
            let name = names.get(i).map(|s| s.as_str()).unwrap_or("?");
            let p_value = fe.p_values.get(i).copied().unwrap_or(f64::NAN);
            let s = Self::sig_stars(p_value);
            println!(
                "   {:<22} {:>10.4} {:>8.4} {:>4}",
                name, fe.params[i], p_value, s
            );
            fe_var.push(Value::Str(name.to_string()));
            fe_coef.push(Value::Float(fe.params[i]));
            fe_p.push(Value::Float(p_value));
            fe_sig.push(Value::Str(s.to_string()));
        }
        if fe_var.is_empty() {
            return Ok(None);
        }
        let mut fe_columns = HashMap::new();
        fe_columns.insert("variable".into(), Value::List(Arc::new(fe_var)));
        fe_columns.insert("coef".into(), Value::List(Arc::new(fe_coef)));
        fe_columns.insert("p_value".into(), Value::List(Arc::new(fe_p)));
        fe_columns.insert("significance".into(), Value::List(Arc::new(fe_sig)));
        let fe_df = self.host.dict_to_dataframe(&fe_columns)?;
        Ok(Some(Value::DataFrame(Arc::new(fe_df))))
    }
    pub(super) fn diagnostics_re(
        &mut self,
        re: &hayashi_lang::lang::interpreter::model_view::ModelView,
        thick: &str,
        thin: &str,
    ) -> Result<HashMap<String, Value>> {
        let mut diagnostics: HashMap<String, Value> = HashMap::new();
        let k = re.params.len();
        let fit_f64 = |key: &str| match re.fit.get(key) {
            Some(Value::Float(value)) => Some(*value),
            Some(Value::Int(value)) => Some(*value as f64),
            _ => None,
        };
        let r_squared_overall = fit_f64("r_squared_overall").unwrap_or(f64::NAN);
        let sigma_e = fit_f64("sigma_e").unwrap_or(f64::NAN);
        let sigma_u = fit_f64("sigma_u").unwrap_or(f64::NAN);
        let theta = fit_f64("theta").unwrap_or(f64::NAN);

        // Variance decomposition
        let var_e = sigma_e * sigma_e;
        let var_u = sigma_u * sigma_u;
        let var_tot = var_e + var_u;
        let icc = if var_tot > 1e-15 {
            var_e / var_tot
        } else {
            0.0
        };

        println!("\n{thick}");
        println!(" DIAGNOSTICS — Random Effects  (k={})", k);
        println!("{thick}");

        diagnostics.insert("model".into(), Value::Str("Random Effects".into()));
        diagnostics.insert("k".into(), Value::Int(k as i64));
        diagnostics.insert("r2_overall".into(), Value::Float(r_squared_overall));
        diagnostics.insert("sigma_e".into(), Value::Float(sigma_e));
        diagnostics.insert("sigma_u".into(), Value::Float(sigma_u));
        diagnostics.insert("var_e".into(), Value::Float(var_e));
        diagnostics.insert("var_u".into(), Value::Float(var_u));
        diagnostics.insert("icc".into(), Value::Float(icc));
        diagnostics.insert("theta".into(), Value::Float(theta));

        println!("\n── Fit");
        println!("   Overall R² = {:.4}", r_squared_overall);

        println!("\n── Variance Decomposition");
        println!(
            "   σ_e  (individual effects) = {:.6}   σ_e² = {:.6}",
            sigma_e, var_e
        );
        println!(
            "   σ_u  (idiosyncratic)     = {:.6}   σ_u² = {:.6}",
            sigma_u, var_u
        );
        println!(
            "   ICC  = σ_e²/(σ_e²+σ_u²)   = {:.4}   ({:.1}% of variance is between entities)",
            icc,
            icc * 100.0
        );
        println!(
            "   θ    (GLS weight)            = {:.4}   (0→OLS  1→FE)",
            theta
        );

        if let Some(coeffs) = self.re_coefficients(re)? {
            diagnostics.insert("coefficients".into(), coeffs);
        }

        println!("\n── Tests Not Available");
        println!("   • Hausman FE vs RE: use hausman(fe_model, re_model)");
        println!("   • BP LM test (H₀: no individual effects): σ_e²/σ_u² above suggests effects");
        println!("\n{thin}");
        println!("   *** p<0.01  ** p<0.05  * p<0.10");
        println!("{thick}\n");
        Ok(diagnostics)
    }
    fn re_coefficients(
        &self,
        re: &hayashi_lang::lang::interpreter::model_view::ModelView,
    ) -> Result<Option<Value>> {
        let k = re.params.len();
        println!("\n── Coefficient Significance");
        println!(
            "   {:<22} {:>10} {:>8} {:>4}",
            "Variable", "coef", "p-value", ""
        );
        println!("   {}", "─".repeat(48));
        let mut re_var = Vec::new();
        let mut re_coef = Vec::new();
        let mut re_p = Vec::new();
        let mut re_sig = Vec::new();
        for i in 0..k {
            let name = re
                .variable_names
                .get(i)
                .map(|s| s.as_str())
                .unwrap_or("const");
            let p_value = re.p_values.get(i).copied().unwrap_or(f64::NAN);
            let s = Self::sig_stars(p_value);
            println!(
                "   {:<22} {:>10.4} {:>8.4} {:>4}",
                name, re.params[i], p_value, s
            );
            re_var.push(Value::Str(name.to_string()));
            re_coef.push(Value::Float(re.params[i]));
            re_p.push(Value::Float(p_value));
            re_sig.push(Value::Str(s.to_string()));
        }
        if re_var.is_empty() {
            return Ok(None);
        }
        let mut re_columns = HashMap::new();
        re_columns.insert("variable".into(), Value::List(Arc::new(re_var)));
        re_columns.insert("coef".into(), Value::List(Arc::new(re_coef)));
        re_columns.insert("p_value".into(), Value::List(Arc::new(re_p)));
        re_columns.insert("significance".into(), Value::List(Arc::new(re_sig)));
        let re_df = self.host.dict_to_dataframe(&re_columns)?;
        Ok(Some(Value::DataFrame(Arc::new(re_df))))
    }
    pub(super) fn varma(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 3 {
            return Err(HayashiError::Runtime(
                "varma(df, y1, y2, ..., p=1, q=1)".into(),
            ));
        }
        let df_name = match &args[0] {
            Expr::Var(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "first argument must be a DataFrame".into(),
                ))
            }
        };
        let df = match self.host.get_value(&df_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => {
                return Err(self
                    .host
                    .runtime_error(format!("'{df_name}' is not a DataFrame")))
            }
        };
        let var_names = self.host.resolve_var_list(&args[1..], &df)?;
        let mut plugin_options = HashMap::new();
        for key in ["p", "q"] {
            if let Some(value) = opt_map.get(key) {
                plugin_options.insert(key.to_string(), value.clone());
            }
        }
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::List(Arc::new(var_names.into_iter().map(Value::Str).collect())),
        ];
        if let Some(value) = self
            .host
            .call_builtin_plugin("varma", plugin_args, plugin_options)?
        {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "varma: no plugin registered for builtin 'varma' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }
    pub(super) fn decompose(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 2 {
            return Err(HayashiError::Runtime(
                "decompose(df, var, period=12, model=additive)".into(),
            ));
        }
        self.series_plugin_model(
            "decompose",
            args,
            opt_map,
            &["period", "model"],
            "decompose",
        )
    }
    pub(super) fn stl(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 2 {
            return Err(HayashiError::Runtime(
                "stl(df, var, period=12, sw=7, tw=0)".into(),
            ));
        }
        self.series_plugin_model("stl", args, opt_map, &["period", "sw", "tw"], "stl")
    }
    pub(super) fn mstl(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 2 {
            return Err(HayashiError::Runtime(
                "mstl(df, var, periods=[7,365])".into(),
            ));
        }
        self.series_plugin_model("mstl", args, opt_map, &["periods"], "mstl")
    }

    pub(super) fn proptest(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 2 {
            return Err(HayashiError::Runtime("proptest(count, n, mu=0.5)".into()));
        }
        let count = match self.host.eval_expr(&args[0])? {
            Value::Int(v) => v as usize,
            Value::Float(v) => v as usize,
            _ => return Err(HayashiError::Type("count must be integer".into())),
        };
        let n = match self.host.eval_expr(&args[1])? {
            Value::Int(v) => v as usize,
            Value::Float(v) => v as usize,
            _ => return Err(HayashiError::Type("n must be integer".into())),
        };
        let mu = match opt_map.get("mu") {
            Some(Value::Float(v)) => *v,
            Some(Value::Int(v)) => *v as f64,
            _ => 0.5,
        };

        let helper = self.host.call_helper(
            "ts_diag",
            vec![
                Value::Int(count as i64),
                Value::Int(n as i64),
                Value::Float(mu),
            ],
            HashMap::from([("op".to_string(), Value::Str("prop_ztest_1".into()))]),
        )?;
        let z = HostContext::helper_f64(&helper, "z")?;
        let p = HostContext::helper_f64(&helper, "p_value")?;
        let p_hat = count as f64 / n as f64;
        let sep = "─".repeat(56);
        let mut display = String::new();
        display.push_str("\nProportion Test (1 sample)\n");
        display.push_str(&format!("{sep}\n"));
        display.push_str(&format!("  H₀: p = {mu:.4}\n"));
        display.push_str(&format!("  p̂ = {p_hat:.4}  (count={count}, n={n})\n"));
        display.push_str(&format!("{sep}\n"));
        display.push_str(&format!(
            "{:<26} {:>10} {:>10} {:>4}\n",
            "Test", "Statistic", "p-value", ""
        ));
        display.push_str(&format!("{sep}\n"));
        display.push_str(&format!(
            "{:<26} {:>10.4} {:>10.4} {:>4}\n",
            "z",
            z,
            p,
            Self::sig_stars(p)
        ));
        display.push_str(&format!("{sep}\n"));
        display.push_str("(*** p<0.01  ** p<0.05  * p<0.10)\n");
        display.push('\n');

        let summary = format!(
            "Proportion Test 1-sample(count={}, n={}, mu={:.4}), p_hat={:.4}, z={:.4}, p={:.4}",
            count, n, mu, p_hat, z, p
        );
        let fields = vec![(
            "fit".into(),
            model_expansion::fit_dict(&[
                ("count", Value::Int(count as i64)),
                ("n", Value::Int(n as i64)),
                ("mu", Value::Float(mu)),
                ("p_hat", Value::Float(p_hat)),
                ("z", Value::Float(z)),
                ("p_value", Value::Float(p)),
            ]),
        )];
        Ok(model_expansion::model_result(
            display,
            summary,
            "PropTestResult",
            fields,
        ))
    }

    pub(super) fn proptest2(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 4 {
            return Err(HayashiError::Runtime(
                "proptest2(count1, n1, count2, n2)".into(),
            ));
        }
        let to_usize = |v: Value| -> Result<usize> {
            match v {
                Value::Int(i) => Ok(i as usize),
                Value::Float(f) => Ok(f as usize),
                _ => Err(HayashiError::Type(
                    "proptest2() arguments must be integers".into(),
                )),
            }
        };
        let c1 = to_usize(self.host.eval_expr(&args[0])?)?;
        let n1 = to_usize(self.host.eval_expr(&args[1])?)?;
        let c2 = to_usize(self.host.eval_expr(&args[2])?)?;
        let n2 = to_usize(self.host.eval_expr(&args[3])?)?;

        let helper = self.host.call_helper(
            "ts_diag",
            vec![
                Value::Int(c1 as i64),
                Value::Int(n1 as i64),
                Value::Int(c2 as i64),
                Value::Int(n2 as i64),
            ],
            HashMap::from([("op".to_string(), Value::Str("prop_ztest_2".into()))]),
        )?;
        let z = HostContext::helper_f64(&helper, "z")?;
        let p = HostContext::helper_f64(&helper, "p_value")?;
        let p1 = c1 as f64 / n1 as f64;
        let p2 = c2 as f64 / n2 as f64;
        let sep = "─".repeat(56);
        let mut display = String::new();
        display.push_str("\nProportion Test (2 samples)\n");
        display.push_str(&format!("{sep}\n"));
        display.push_str("  H₀: p₁ = p₂\n");
        display.push_str(&format!("  p̂₁ = {p1:.4}  (count={c1}, n={n1})\n"));
        display.push_str(&format!("  p̂₂ = {p2:.4}  (count={c2}, n={n2})\n"));
        display.push_str(&format!("{sep}\n"));
        display.push_str(&format!(
            "{:<26} {:>10} {:>10} {:>4}\n",
            "Test", "Statistic", "p-value", ""
        ));
        display.push_str(&format!("{sep}\n"));
        display.push_str(&format!(
            "{:<26} {:>10.4} {:>10.4} {:>4}\n",
            "z (bicaudal)",
            z,
            p,
            Self::sig_stars(p)
        ));
        display.push_str(&format!("{sep}\n"));
        display.push_str("(*** p<0.01  ** p<0.05  * p<0.10)\n");
        display.push('\n');

        let summary = format!(
            "Proportion Test 2-sample(c1={}, n1={}, c2={}, n2={}), p1={:.4}, p2={:.4}, z={:.4}, p={:.4}",
            c1, n1, c2, n2, p1, p2, z, p
        );
        let fields = vec![(
            "fit".into(),
            model_expansion::fit_dict(&[
                ("c1", Value::Int(c1 as i64)),
                ("n1", Value::Int(n1 as i64)),
                ("c2", Value::Int(c2 as i64)),
                ("n2", Value::Int(n2 as i64)),
                ("p1", Value::Float(p1)),
                ("p2", Value::Float(p2)),
                ("z", Value::Float(z)),
                ("p_value", Value::Float(p)),
            ]),
        )];
        Ok(model_expansion::model_result(
            display,
            summary,
            "PropTest2Result",
            fields,
        ))
    }

    pub(super) fn propci(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 2 {
            return Err(HayashiError::Runtime("propci(count, n, alpha=0.05)".into()));
        }
        let count = match self.host.eval_expr(&args[0])? {
            Value::Int(v) => v as usize,
            Value::Float(v) => v as usize,
            _ => return Err(HayashiError::Type("count must be integer".into())),
        };
        let n = match self.host.eval_expr(&args[1])? {
            Value::Int(v) => v as usize,
            Value::Float(v) => v as usize,
            _ => return Err(HayashiError::Type("n must be integer".into())),
        };
        let alpha = match opt_map.get("alpha") {
            Some(Value::Float(v)) => *v,
            Some(Value::Int(v)) => *v as f64,
            _ => 0.05,
        };

        let helper = self.host.call_helper(
            "ts_diag",
            vec![
                Value::Int(count as i64),
                Value::Int(n as i64),
                Value::Float(alpha),
            ],
            HashMap::from([("op".to_string(), Value::Str("prop_confint".into()))]),
        )?;
        let lo = HostContext::helper_f64(&helper, "lo")?;
        let hi = HostContext::helper_f64(&helper, "hi")?;
        let p_hat = count as f64 / n as f64;
        let pct = (1.0 - alpha) * 100.0;
        let sep = "─".repeat(56);
        let mut display = String::new();
        display.push_str(&format!("\nProportion CI — Wilson Score ({pct:.0}%)\n"));
        display.push_str(&format!("{sep}\n"));
        display.push_str(&format!("  p̂ = {p_hat:.4}  (count={count}, n={n})\n"));
        display.push_str(&format!("  CI [{pct:.0}%]: [{lo:.4}, {hi:.4}]\n"));
        display.push_str(&format!("{sep}\n"));
        display.push('\n');

        let summary = format!(
            "Proportion CI(count={}, n={}, alpha={:.4}), p_hat={:.4}, CI=[{:.4}, {:.4}]",
            count, n, alpha, p_hat, lo, hi
        );
        let fields = vec![(
            "fit".into(),
            model_expansion::fit_dict(&[
                ("count", Value::Int(count as i64)),
                ("n", Value::Int(n as i64)),
                ("alpha", Value::Float(alpha)),
                ("p_hat", Value::Float(p_hat)),
                ("ci_low", Value::Float(lo)),
                ("ci_high", Value::Float(hi)),
            ]),
        )];
        Ok(model_expansion::model_result(
            display,
            summary,
            "PropCIResult",
            fields,
        ))
    }

    pub(super) fn chisq2x2(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 4 {
            return Err(HayashiError::Runtime("chisq2x2(a, b, c, d)".into()));
        }
        let to_usize = |v: Value| -> Result<usize> {
            match v {
                Value::Int(i) => Ok(i as usize),
                Value::Float(f) => Ok(f as usize),
                _ => Err(HayashiError::Type("table cells must be integers".into())),
            }
        };
        let a = to_usize(self.host.eval_expr(&args[0])?)?;
        let b = to_usize(self.host.eval_expr(&args[1])?)?;
        let c = to_usize(self.host.eval_expr(&args[2])?)?;
        let d = to_usize(self.host.eval_expr(&args[3])?)?;

        let helper = self.host.call_helper(
            "ts_diag",
            vec![
                Value::Int(a as i64),
                Value::Int(b as i64),
                Value::Int(c as i64),
                Value::Int(d as i64),
            ],
            HashMap::from([("op".to_string(), Value::Str("chi2_contingency".into()))]),
        )?;
        let chi2 = HostContext::helper_f64(&helper, "chi2")?;
        let p = HostContext::helper_f64(&helper, "p_value")?;

        let sep = "─".repeat(56);
        let mut display = String::new();
        display.push_str("\nChi-Square Test — 2×2 Table\n");
        display.push_str(&format!("{sep}\n"));
        display.push_str("       | Col 0 | Col 1 |  Total\n");
        display.push_str(&format!("  Row 0|  {:>5} |  {:>5} |  {:>5}\n", a, b, a + b));
        display.push_str(&format!("  Row 1|  {:>5} |  {:>5} |  {:>5}\n", c, d, c + d));
        display.push_str(&format!(
            "  Total|  {:>5} |  {:>5} |  {:>5}\n",
            a + c,
            b + d,
            a + b + c + d
        ));
        display.push_str(&format!("{sep}\n"));
        display.push_str(&format!(
            "{:<26} {:>10} {:>10} {:>4}\n",
            "Test", "Statistic", "p-value", ""
        ));
        display.push_str(&format!("{sep}\n"));
        display.push_str(&format!(
            "{:<26} {:>10.4} {:>10.4} {:>4}\n",
            "χ²(1)",
            chi2,
            p,
            Self::sig_stars(p)
        ));
        display.push_str(&format!("{sep}\n"));
        display.push_str("(*** p<0.01  ** p<0.05  * p<0.10)\n");
        display.push('\n');

        let mut table_arr = ndarray::Array2::<f64>::zeros((2, 2));
        table_arr[[0, 0]] = a as f64;
        table_arr[[0, 1]] = b as f64;
        table_arr[[1, 0]] = c as f64;
        table_arr[[1, 1]] = d as f64;
        let summary = format!("Chi-Square 2x2, chi2={:.4}, p={:.4}", chi2, p);
        let fields: Vec<(String, Value)> = vec![
            (
                "table".into(),
                model_expansion::array2_to_dataframe_named(
                    &table_arr,
                    &["Col0".into(), "Col1".into()],
                ),
            ),
            (
                "fit".into(),
                model_expansion::fit_dict(&[
                    ("chi2", Value::Float(chi2)),
                    ("p_value", Value::Float(p)),
                ]),
            ),
        ];
        Ok(model_expansion::model_result(
            display,
            summary,
            "ChiSq2x2Result",
            fields,
        ))
    }

    pub(super) fn multipletests(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime(
                "multipletests(pvalues, method=bonferroni, alpha=0.05)".into(),
            ));
        }
        let pvals_val = self.host.eval_expr(&args[0])?;
        let pvals: Vec<f64> = match pvals_val {
            Value::List(lst) => lst
                .iter()
                .map(|v| match v {
                    Value::Float(f) => Ok(*f),
                    Value::Int(i) => Ok(*i as f64),
                    _ => Err(HayashiError::Type(
                        "pvalues must be a list de floats".into(),
                    )),
                })
                .collect::<Result<_>>()?,
            _ => {
                return Err(HayashiError::Type(
                    "first argument must be lista de p-values".into(),
                ))
            }
        };
        let alpha = match opt_map.get("alpha") {
            Some(Value::Float(v)) => *v,
            Some(Value::Int(v)) => *v as f64,
            _ => 0.05,
        };
        let (method_key, method_name) = match opt_map.get("method") {
            Some(Value::Str(s)) => match s.to_lowercase().as_str() {
                "bonferroni" => ("bonferroni", "Bonferroni"),
                "sidak" => ("sidak", "Sidak"),
                "holm" | "holm_bonferroni" | "holmbonferroni" => {
                    ("holm_bonferroni", "HolmBonferroni")
                }
                "bh" | "benjamini_hochberg" | "fdr_bh" => {
                    ("benjamini_hochberg", "BenjaminiHochberg")
                }
                "by" | "benjamini_yekutieli" | "fdr_by" => {
                    ("benjamini_yekutieli", "BenjaminiYekutieli")
                }
                other => {
                    return Err(HayashiError::Runtime(format!(
                        "unknown method: '{other}' — use bonferroni, sidak, holm, bh, by"
                    )))
                }
            },
            _ => ("bonferroni", "Bonferroni"),
        };

        let helper = self.host.call_helper(
            "ts_diag",
            vec![
                HostContext::f64_value_list(&pvals),
                Value::Float(alpha),
                Value::Str(method_key.into()),
            ],
            HashMap::from([("op".to_string(), Value::Str("multipletests".into()))]),
        )?;
        let rejects = HostContext::helper_bool_vec(&helper, "rejects")?;
        let pvals_adj = HostContext::helper_vec_f64(&helper, "pvals_adj")?;

        let sep = "─".repeat(64);
        let mut display = String::new();
        display.push_str(&format!("\nMultiple Tests — {method_name}  (α={alpha})\n"));
        display.push_str(&format!("{sep}\n"));
        display.push_str(&format!(
            "{:>5}  {:>12}  {:>12}  {:>8}\n",
            "#", "p unadjusted", "p adjusted", "Reject?"
        ));
        display.push_str(&format!("{sep}\n"));
        for (i, ((p_orig, p_adj), rej)) in pvals
            .iter()
            .zip(pvals_adj.iter())
            .zip(rejects.iter())
            .enumerate()
        {
            let mark = if *rej { "  YES ***" } else { "  no" };
            display.push_str(&format!(
                "{:>5}  {:>12.6}  {:>12.6}  {}\n",
                i + 1,
                p_orig,
                p_adj,
                mark
            ));
        }
        display.push_str(&format!("{sep}\n"));
        display.push('\n');

        let reject_list: Vec<Value> = rejects.iter().map(|&b| Value::Bool(b)).collect();
        let summary = format!(
            "Multiple Tests(method={}, alpha={:.4}, n={})",
            method_name,
            alpha,
            pvals.len()
        );
        let fields: Vec<(String, Value)> = vec![
            (
                "p_values".into(),
                model_expansion::series_from_vec("p_values", &pvals),
            ),
            (
                "adjusted_p_values".into(),
                model_expansion::series_from_vec("adjusted_p_values", &pvals_adj),
            ),
            ("reject".into(), Value::List(Arc::new(reject_list))),
            (
                "fit".into(),
                model_expansion::fit_dict(&[
                    ("method", Value::Str(method_name.into())),
                    ("alpha", Value::Float(alpha)),
                ]),
            ),
        ];
        Ok(model_expansion::model_result(
            display,
            summary,
            "MultipleTestsResult",
            fields,
        ))
    }
    pub(super) fn ucm(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 2 {
            return Err(HayashiError::Runtime(
                "ucm(df, var, level=local_linear, seasonal=stochastic, period=12)".into(),
            ));
        }
        self.series_plugin_model(
            "ucm",
            args,
            opt_map,
            &["level", "seasonal", "period"],
            "ucm",
        )
    }
    pub(super) fn gam(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.host.extract_formula_args(args, opts, false)?;
        let (df, g_formula, display_names) = self.host.prepare_formula(&formula_ast, &df)?;
        let mut plugin_options = HashMap::new();
        for key in [
            "smooth",
            "spline_df",
            "degree",
            "alpha",
            "power",
            "family",
            "link",
        ] {
            if let Some(value) = opt_map.get(key) {
                plugin_options.insert(key.to_string(), value.clone());
            }
        }
        plugin_options.insert("intercept".into(), Value::Bool(g_formula.intercept));
        plugin_options.insert(
            "terms".into(),
            Value::List(Arc::new(
                display_names.iter().cloned().map(Value::Str).collect(),
            )),
        );
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::Str(g_formula.dependent),
            Value::List(Arc::new(
                g_formula
                    .independents
                    .iter()
                    .cloned()
                    .map(Value::Str)
                    .collect(),
            )),
        ];
        if let Some(value) = self
            .host
            .call_builtin_plugin("gam", plugin_args, plugin_options)?
        {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "gam: no plugin registered for builtin 'gam' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }
    pub(super) fn mice(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime(
                "mice(df, vars=[\"x1\",\"x2\"], m=5, iter=10)".into(),
            ));
        }
        let df_name = match &args[0] {
            Expr::Var(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "first argument must be a DataFrame".into(),
                ))
            }
        };
        let df = match self.host.get_value(&df_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => {
                return Err(self
                    .host
                    .runtime_error(format!("'{df_name}' is not a DataFrame")))
            }
        };
        let var_names: Vec<String> = match opt_map.get("vars") {
            Some(Value::List(lst)) => lst
                .iter()
                .map(|v| match v {
                    Value::Str(s) => Ok(s.clone()),
                    _ => Err(HayashiError::Type("vars= must be a list of strings".into())),
                })
                .collect::<Result<_>>()?,
            Some(Value::Str(s)) => vec![s.clone()],
            None => {
                if args.len() > 1 {
                    self.host.resolve_var_list(&args[1..], &df)?
                } else {
                    return Err(HayashiError::Runtime(
                        "mice: specify vars=[\"x1\",\"x2\",...] or list variables after df".into(),
                    ));
                }
            }
            _ => return Err(HayashiError::Type("vars= must be a list of strings".into())),
        };
        let m = match opt_map.get("m") {
            Some(Value::Int(v)) => *v as usize,
            Some(Value::Float(v)) => *v as usize,
            _ => 5,
        };
        let iter = match opt_map.get("iter") {
            Some(Value::Int(v)) => *v as usize,
            Some(Value::Float(v)) => *v as usize,
            _ => 10,
        };

        let plugin_options = HashMap::from([
            ("m".to_string(), Value::Int(m as i64)),
            ("iter".to_string(), Value::Int(iter as i64)),
        ]);
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::List(Arc::new(var_names.into_iter().map(Value::Str).collect())),
        ];
        if let Some(value) = self
            .host
            .call_builtin_plugin("mice", plugin_args, plugin_options)?
        {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "mice: no plugin registered for builtin 'mice' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }
    pub(super) fn msauto(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 2 {
            return Err(HayashiError::Runtime("msauto(df, var, k=2, p=1)".into()));
        }
        self.series_plugin_model("msauto", args, opt_map, &["k", "p"], "msauto")
    }
    pub(super) fn svar(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 3 {
            return Err(HayashiError::Runtime(
                "svar(df, y1, y2, ..., lags=1, id=cholesky)".into(),
            ));
        }
        let df_name = match &args[0] {
            Expr::Var(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "first argument must be a DataFrame".into(),
                ))
            }
        };
        let df = match self.host.get_value(&df_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => {
                return Err(self
                    .host
                    .runtime_error(format!("'{df_name}' is not a DataFrame")))
            }
        };
        let var_names = self.host.resolve_var_list(&args[1..], &df)?;
        let mut plugin_options = HashMap::new();
        for key in ["lags", "id"] {
            if let Some(value) = opt_map.get(key) {
                plugin_options.insert(key.to_string(), value.clone());
            }
        }
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::List(Arc::new(var_names.into_iter().map(Value::Str).collect())),
        ];
        if let Some(value) = self
            .host
            .call_builtin_plugin("svar", plugin_args, plugin_options)?
        {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "svar: no plugin registered for builtin 'svar' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }
    pub(super) fn sirf(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime("sirf(model, steps=10)".into()));
        }
        let model_val = self.host.eval_expr(&args[0])?;
        if !matches!(&model_val, Value::Model(m) if m.type_name() == "SVarResult") {
            return Err(HayashiError::Type("sirf() requires an SVAR model".into()));
        }
        let steps = match opt_map.get("steps") {
            Some(Value::Int(v)) => *v as usize,
            Some(Value::Float(v)) => *v as usize,
            _ => 10,
        };
        let (tensor, k, names, lags, identification) = self
            .host
            .plugin_tensor_result("svar", "svar_irf", model_val, steps, "sirf")?;
        let identification = identification.unwrap_or_default();
        let sep = "─".repeat(14 + k * 12);
        println!(
            "\nSVAR Structural IRF — VAR({}) — id: {} — {} steps",
            lags, identification, steps
        );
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
            println!("  {:>6}  {header}", "h");
            println!("  {sep}");
            for h in 0..steps {
                let row: String = (0..k)
                    .map(|i| {
                        h_vec.push(h as i64);
                        impulse_vec.push(Value::Str(names[j].clone()));
                        response_vec.push(Value::Str(names[i].clone()));
                        irf_vec.push(Value::Float(tensor[[h, i, j]]));
                        format!("{:>12.4}", tensor[[h, i, j]])
                    })
                    .collect::<Vec<_>>()
                    .join("");
                println!("  {:>6}  {row}", h);
            }
        }
        println!();
        let mut columns = HashMap::new();
        columns.insert(
            "h".into(),
            Value::List(Arc::new(h_vec.into_iter().map(Value::Int).collect())),
        );
        columns.insert("impulse".into(), Value::List(Arc::new(impulse_vec)));
        columns.insert("response".into(), Value::List(Arc::new(response_vec)));
        columns.insert("sirf".into(), Value::List(Arc::new(irf_vec)));
        let df = self.host.dict_to_dataframe(&columns)?;
        Ok(Value::DataFrame(Arc::new(df)))
    }
    pub(super) fn sfevd(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime("sfevd(model, steps=10)".into()));
        }
        let model_val = self.host.eval_expr(&args[0])?;
        if !matches!(&model_val, Value::Model(m) if m.type_name() == "SVarResult") {
            return Err(HayashiError::Type("sfevd() requires an SVAR model".into()));
        }
        let steps = match opt_map.get("steps") {
            Some(Value::Int(v)) => *v as usize,
            Some(Value::Float(v)) => *v as usize,
            _ => 10,
        };
        let (tensor, k, names, lags, identification) =
            self.host
                .plugin_tensor_result("svar", "svar_fevd", model_val, steps, "sfevd")?;
        let identification = identification.unwrap_or_default();
        let sep = "─".repeat(14 + k * 12);
        println!(
            "\nSVAR Structural FEVD — VAR({}) — id: {}",
            lags, identification
        );
        let mut h_vec = Vec::new();
        let mut response_vec = Vec::new();
        let mut source_vec = Vec::new();
        let mut fevd_vec = Vec::new();
        for i in 0..k {
            println!("\n  Response: {}", names[i]);
            println!("  {sep}");
            let header: String = names
                .iter()
                .map(|n| format!("{:>12}", n))
                .collect::<Vec<_>>()
                .join("");
            println!("  {:>6}  {header}", "h");
            println!("  {sep}");
            for h in 0..steps {
                let row: String = (0..k)
                    .map(|j| {
                        h_vec.push(h as i64);
                        response_vec.push(Value::Str(names[i].clone()));
                        source_vec.push(Value::Str(names[j].clone()));
                        fevd_vec.push(Value::Float(tensor[[h, i, j]]));
                        format!("{:>12.4}", tensor[[h, i, j]])
                    })
                    .collect::<Vec<_>>()
                    .join("");
                println!("  {:>6}  {row}", h);
            }
        }
        println!();
        let mut columns = HashMap::new();
        columns.insert(
            "h".into(),
            Value::List(Arc::new(h_vec.into_iter().map(Value::Int).collect())),
        );
        columns.insert("response".into(), Value::List(Arc::new(response_vec)));
        columns.insert("source".into(), Value::List(Arc::new(source_vec)));
        columns.insert("sfevd".into(), Value::List(Arc::new(fevd_vec)));
        let df = self.host.dict_to_dataframe(&columns)?;
        Ok(Value::DataFrame(Arc::new(df)))
    }
    pub(super) fn threesl(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 3 {
            return Err(HayashiError::Runtime(
                "threesl(df, y1~x1+z1, y2~x2+z2, instruments=[\"z1\",\"z2\"])".into(),
            ));
        }
        let df_name = match &args[0] {
            Expr::Var(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "first argument must be a DataFrame".into(),
                ))
            }
        };
        let df = match self.host.get_value(&df_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => {
                return Err(self
                    .host
                    .runtime_error(format!("'{df_name}' is not a DataFrame")))
            }
        };

        // Parse instruments= option
        let instr_names: Vec<String> = match opt_map.get("instruments") {
            Some(Value::List(lst)) => lst
                .iter()
                .map(|v| match v {
                    Value::Str(s) => Ok(s.clone()),
                    _ => Err(HayashiError::Type(
                        "instruments= must be a list of strings".into(),
                    )),
                })
                .collect::<Result<_>>()?,
            Some(Value::Str(s)) => vec![s.clone()],
            None => return Err(HayashiError::Runtime(
                "threesl requires instruments=[\"z1\",\"z2\",...] — list of exogenous variables"
                    .into(),
            )),
            _ => {
                return Err(HayashiError::Type(
                    "instruments= must be a list of strings".into(),
                ))
            }
        };

        // Build global instrument matrix Z (n × q)
        let n = df.n_rows();
        let mut z_instr = ndarray::Array2::<f64>::zeros((n, instr_names.len()));
        for (j, zname) in instr_names.iter().enumerate() {
            let col = self.host.column_f64(&df, zname)?;
            for (i, &v) in col.iter().enumerate() {
                z_instr[[i, j]] = v;
            }
        }

        let z_table = self.host.matrix_value_table("z", &z_instr)?;
        let mut equation_tables: Vec<Value> = Vec::new();
        let mut names: Vec<String> = Vec::new();
        let mut eq_var_names: Vec<Vec<String>> = Vec::new();
        for arg in &args[1..] {
            let formula_ast = self.host.resolve_formula(arg)?;
            let (df, g_formula, _display) = self.host.prepare_formula(&formula_ast, &df)?;
            let (y, x) = df
                .to_design_matrix(&g_formula)
                .map_err(|e| HayashiError::Runtime(e.to_string()))?;
            let var_names = df
                .formula_var_names(&g_formula)
                .map_err(|e| HayashiError::Runtime(e.to_string()))?;
            equation_tables.push(self.host.equation_value_table(&y, &x)?);
            names.push(formula_ast.lhs.clone());
            eq_var_names.push(var_names);
        }
        let nested_var_names: Vec<Value> = eq_var_names
            .iter()
            .map(|names| Value::List(Arc::new(names.iter().cloned().map(Value::Str).collect())))
            .collect();
        let plugin_args = vec![
            z_table,
            Value::List(Arc::new(equation_tables)),
            Value::List(Arc::new(names.into_iter().map(Value::Str).collect())),
            Value::List(Arc::new(nested_var_names)),
        ];
        if let Some(value) =
            self.host
                .call_builtin_plugin("threesl", plugin_args, HashMap::new())?
        {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "threesl: no plugin registered for builtin 'threesl' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }
    pub(super) fn dfm(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 3 {
            return Err(HayashiError::Runtime(
                "dfm(df, y1, y2, ..., factors=2, order=1)".into(),
            ));
        }
        let df_name = match &args[0] {
            Expr::Var(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "first argument must be a DataFrame".into(),
                ))
            }
        };
        let df = match self.host.get_value(&df_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => {
                return Err(self
                    .host
                    .runtime_error(format!("'{df_name}' is not a DataFrame")))
            }
        };
        let var_names: Vec<String> = args[1..]
            .iter()
            .map(|a| match a {
                Expr::Var(n) | Expr::Str(n) => Ok(n.clone()),
                _ => Err(HayashiError::Type(
                    "dfm() variables must be identifiers".into(),
                )),
            })
            .collect::<Result<_>>()?;
        let k_factors = match opt_map.get("factors") {
            Some(Value::Int(v)) => *v as usize,
            Some(Value::Float(v)) => *v as usize,
            _ => 2,
        };
        let factor_order = match opt_map.get("order") {
            Some(Value::Int(v)) => *v as usize,
            Some(Value::Float(v)) => *v as usize,
            _ => 1,
        };
        let _ = (k_factors, factor_order);
        let mut plugin_options = HashMap::new();
        plugin_options.insert("factors".into(), Value::Int(k_factors as i64));
        plugin_options.insert("order".into(), Value::Int(factor_order as i64));
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::List(Arc::new(var_names.into_iter().map(Value::Str).collect())),
        ];
        if let Some(value) = self
            .host
            .call_builtin_plugin("dfm", plugin_args, plugin_options)?
        {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "dfm: no plugin registered for builtin 'dfm' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }
    pub(super) fn adtest(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 2 {
            return Err(HayashiError::Runtime("adtest(df, var)".into()));
        }
        let df_name = match &args[0] {
            Expr::Var(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "first argument must be a DataFrame".into(),
                ))
            }
        };
        let df = match self.host.get_value(&df_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => {
                return Err(self
                    .host
                    .runtime_error(format!("'{df_name}' is not a DataFrame")))
            }
        };
        let var_name = match &args[1] {
            Expr::Var(n) | Expr::Str(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "second argument must be a variable name".into(),
                ))
            }
        };
        let data = self.host.column_f64(&df, &var_name)?;

        let helper = self.host.call_helper(
            "ts_diag",
            vec![HostContext::f64_value_list(&data.to_vec())],
            HashMap::from([("op".to_string(), Value::Str("anderson_darling".into()))]),
        )?;
        let r_statistic = HostContext::helper_f64(&helper, "statistic")?;
        let r_n_obs = HostContext::helper_i64(&helper, "n_obs")? as usize;
        let critical_values = HostContext::helper_vec_f64(&helper, "critical_values")?;
        let significance_levels = HostContext::helper_vec_f64(&helper, "significance_levels")?;

        let sep = "─".repeat(56);
        let mut display = String::new();
        display.push_str("\nAnderson-Darling Test (normality)\n");
        display.push_str(&format!("{sep}\n"));
        display.push_str("  H₀: data come from normal distribution\n");
        display.push_str(&format!(
            "  A² (adjusted) = {:.4}  (n={})\n",
            r_statistic, r_n_obs
        ));
        display.push_str(&format!("{sep}\n"));
        display.push_str(&format!("{:<12} {:>10}\n", "α", "A²*_critical"));
        display.push_str(&format!("{sep}\n"));
        for (&sig, &cv) in significance_levels.iter().zip(critical_values.iter()) {
            let mark = if r_statistic > cv { " ← REJECT" } else { "" };
            display.push_str(&format!("{:<12.3} {:>10.3}{mark}\n", sig, cv));
        }
        display.push_str(&format!("{sep}\n"));
        display.push_str("(Reject H₀ when A²* > critical value)\n");
        display.push('\n');

        let summary = format!("Anderson-Darling(n={}), A2={:.4}", r_n_obs, r_statistic);
        let fields: Vec<(String, Value)> = vec![
            (
                "critical_values".into(),
                model_expansion::series_from_vec("critical_values", &critical_values),
            ),
            (
                "significance_levels".into(),
                model_expansion::series_from_vec("significance_levels", &significance_levels),
            ),
            (
                "fit".into(),
                model_expansion::fit_dict(&[
                    ("statistic", Value::Float(r_statistic)),
                    ("n_obs", Value::Int(r_n_obs as i64)),
                ]),
            ),
        ];
        Ok(model_expansion::model_result(
            display,
            summary,
            "AndersonDarlingResult",
            fields,
        ))
    }
    pub(super) fn lilliefors(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 2 {
            return Err(HayashiError::Runtime("lilliefors(df, var)".into()));
        }
        let df_name = match &args[0] {
            Expr::Var(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "first argument must be a DataFrame".into(),
                ))
            }
        };
        let df = match self.host.get_value(&df_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => {
                return Err(self
                    .host
                    .runtime_error(format!("'{df_name}' is not a DataFrame")))
            }
        };
        let var_name = match &args[1] {
            Expr::Var(n) | Expr::Str(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "second argument must be a variable name".into(),
                ))
            }
        };
        let data = self.host.column_f64(&df, &var_name)?;

        let helper = self.host.call_helper(
            "ts_diag",
            vec![HostContext::f64_value_list(&data.to_vec())],
            HashMap::from([("op".to_string(), Value::Str("lilliefors".into()))]),
        )?;
        let stat = HostContext::helper_f64(&helper, "statistic")?;
        let p = HostContext::helper_f64(&helper, "p_value")?;
        let sig = if p < 0.01 {
            "***"
        } else if p < 0.05 {
            "**"
        } else if p < 0.10 {
            "*"
        } else {
            ""
        };
        let sep = "─".repeat(56);
        let mut display = String::new();
        display.push_str("\nLilliefors Test (normality — KS with estimated parameters)\n");
        display.push_str(&format!("{sep}\n"));
        display.push_str("  H₀: data come from normal distribution\n");
        display.push_str(&format!("{sep}\n"));
        display.push_str(&format!(
            "{:<26} {:>10} {:>10} {:>4}\n",
            "Test", "Statistic", "p-value", ""
        ));
        display.push_str(&format!("{sep}\n"));
        display.push_str(&format!(
            "{:<26} {:>10.4} {:>10.4} {:>4}\n",
            "KS (Lilliefors)", stat, p, sig
        ));
        display.push_str(&format!("{sep}\n"));
        display.push_str("(*** p<0.01  ** p<0.05  * p<0.10)\n");
        display.push('\n');

        let summary = format!("Lilliefors(statistic={:.4}, p={:.4})", stat, p);
        let fields = vec![(
            "fit".into(),
            model_expansion::fit_dict(&[
                ("statistic", Value::Float(stat)),
                ("p_value", Value::Float(p)),
            ]),
        )];
        Ok(model_expansion::model_result(
            display,
            summary,
            "LillieforsResult",
            fields,
        ))
    }
    pub(super) fn omnibus(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime("omnibus(model)".into()));
        }
        let resids = match self.host.eval_expr(&args[0])? {
            Value::Model(m) => m
                .residuals()
                .ok_or_else(|| HayashiError::Runtime("model has no residuals".into()))?
                .to_vec(),
            _ => {
                return Err(HayashiError::Type(
                    "omnibus() only supports OLS models".into(),
                ))
            }
        };

        let helper = self.host.call_helper(
            "ts_diag",
            vec![HostContext::f64_value_list(&resids)],
            HashMap::from([("op".to_string(), Value::Str("omnibus".into()))]),
        )?;
        let k2 = HostContext::helper_f64(&helper, "statistic")?;
        let p = HostContext::helper_f64(&helper, "p_value")?;
        let sig = if p < 0.01 {
            "***"
        } else if p < 0.05 {
            "**"
        } else if p < 0.10 {
            "*"
        } else {
            ""
        };
        let sep = "─".repeat(56);
        let mut display = String::new();
        display.push_str("\nD'Agostino-Pearson Omnibus Test (normality of residuals)\n");
        display.push_str(&format!("{sep}\n"));
        display.push_str("  H₀: residuals are normally distributed\n");
        display.push_str("  (combines skewness and kurtosis via K² ~ χ²(2))\n");
        display.push_str(&format!("{sep}\n"));
        display.push_str(&format!(
            "{:<26} {:>10} {:>10} {:>4}\n",
            "Test", "Statistic", "p-value", ""
        ));
        display.push_str(&format!("{sep}\n"));
        display.push_str(&format!(
            "{:<26} {:>10.4} {:>10.4} {:>4}\n",
            "K² ~ χ²(2)", k2, p, sig
        ));
        display.push_str(&format!("{sep}\n"));
        display.push_str("(*** p<0.01  ** p<0.05  * p<0.10)\n");
        display.push('\n');

        let summary = format!("Omnibus(K2={:.4}, p={:.4})", k2, p);
        let fields = vec![(
            "fit".into(),
            model_expansion::fit_dict(&[
                ("statistic", Value::Float(k2)),
                ("p_value", Value::Float(p)),
            ]),
        )];
        Ok(model_expansion::model_result(
            display,
            summary,
            "OmnibusResult",
            fields,
        ))
    }
    pub(super) fn swilk(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 2 {
            return Err(HayashiError::Runtime("swilk(df, var)".into()));
        }
        let df_name = match &args[0] {
            Expr::Var(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "first argument must be a DataFrame".into(),
                ))
            }
        };
        let df = match self.host.get_value(&df_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => {
                return Err(self
                    .host
                    .runtime_error(format!("'{df_name}' is not a DataFrame")))
            }
        };
        let var_name = match &args[1] {
            Expr::Var(n) | Expr::Str(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "second argument must be a variable name".into(),
                ))
            }
        };
        let data = self.host.column_f64(&df, &var_name)?;

        let helper = self.host.call_helper(
            "ts_diag",
            vec![HostContext::f64_value_list(&data.to_vec())],
            HashMap::from([("op".to_string(), Value::Str("shapiro_wilk".into()))]),
        )?;
        let res_w = HostContext::helper_f64(&helper, "w")?;
        let res_p_value = HostContext::helper_f64(&helper, "p_value")?;
        let res_n_obs = HostContext::helper_i64(&helper, "n_obs")? as usize;
        let sig = if res_p_value < 0.01 {
            "***"
        } else if res_p_value < 0.05 {
            "**"
        } else if res_p_value < 0.10 {
            "*"
        } else {
            ""
        };
        let sep = "─".repeat(56);
        let mut display = String::new();
        display.push_str("\nShapiro-Wilk Test for Normality\n");
        display.push_str(&format!("{sep}\n"));
        display.push_str(&format!("  H₀: {var_name} is normally distributed\n"));
        display.push_str(&format!("  n = {}\n", res_n_obs));
        display.push_str(&format!("{sep}\n"));
        display.push_str(&format!(
            "{:<26} {:>10} {:>10} {:>4}\n",
            "Test", "W", "p-value", ""
        ));
        display.push_str(&format!("{sep}\n"));
        display.push_str(&format!(
            "{:<26} {:>10.6} {:>10.4} {:>4}\n",
            "Shapiro-Wilk", res_w, res_p_value, sig
        ));
        display.push_str(&format!("{sep}\n"));
        display.push_str("(*** p<0.01  ** p<0.05  * p<0.10)\n");
        display.push('\n');

        let summary = format!(
            "Shapiro-Wilk(n={}), W={:.6}, p={:.4}",
            res_n_obs, res_w, res_p_value
        );
        let fields = vec![(
            "fit".into(),
            model_expansion::fit_dict(&[
                ("statistic", Value::Float(res_w)),
                ("p_value", Value::Float(res_p_value)),
                ("n_obs", Value::Int(res_n_obs as i64)),
            ]),
        )];
        Ok(model_expansion::model_result(
            display,
            summary,
            "ShapiroWilkResult",
            fields,
        ))
    }
    pub(super) fn sfrancia(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 2 {
            return Err(HayashiError::Runtime("sfrancia(df, var)".into()));
        }
        let df_name = match &args[0] {
            Expr::Var(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "first argument must be a DataFrame".into(),
                ))
            }
        };
        let df = match self.host.get_value(&df_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => {
                return Err(self
                    .host
                    .runtime_error(format!("'{df_name}' is not a DataFrame")))
            }
        };
        let var_name = match &args[1] {
            Expr::Var(n) | Expr::Str(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "second argument must be a variable name".into(),
                ))
            }
        };
        let data = self.host.column_f64(&df, &var_name)?;

        let helper = self.host.call_helper(
            "ts_diag",
            vec![HostContext::f64_value_list(&data.to_vec())],
            HashMap::from([("op".to_string(), Value::Str("shapiro_francia".into()))]),
        )?;
        let res_w_prime = HostContext::helper_f64(&helper, "w_prime")?;
        let res_p_value = HostContext::helper_f64(&helper, "p_value")?;
        let res_n_obs = HostContext::helper_i64(&helper, "n_obs")? as usize;
        let sig = if res_p_value < 0.01 {
            "***"
        } else if res_p_value < 0.05 {
            "**"
        } else if res_p_value < 0.10 {
            "*"
        } else {
            ""
        };
        let sep = "─".repeat(56);
        let mut display = String::new();
        display.push_str("\nShapiro-Francia Test for Normality\n");
        display.push_str(&format!("{sep}\n"));
        display.push_str(&format!("  H₀: {var_name} is normally distributed\n"));
        display.push_str(&format!("  n = {}\n", res_n_obs));
        display.push_str(&format!("{sep}\n"));
        display.push_str(&format!(
            "{:<26} {:>10} {:>10} {:>4}\n",
            "Test", "W'", "p-value", ""
        ));
        display.push_str(&format!("{sep}\n"));
        display.push_str(&format!(
            "{:<26} {:>10.6} {:>10.4} {:>4}\n",
            "Shapiro-Francia", res_w_prime, res_p_value, sig
        ));
        display.push_str(&format!("{sep}\n"));
        display.push_str("(*** p<0.01  ** p<0.05  * p<0.10)\n");
        display.push('\n');

        let summary = format!(
            "Shapiro-Francia(n={}), W'={:.6}, p={:.4}",
            res_n_obs, res_w_prime, res_p_value
        );
        let fields = vec![(
            "fit".into(),
            model_expansion::fit_dict(&[
                ("statistic", Value::Float(res_w_prime)),
                ("p_value", Value::Float(res_p_value)),
                ("n_obs", Value::Int(res_n_obs as i64)),
            ]),
        )];
        Ok(model_expansion::model_result(
            display,
            summary,
            "ShapiroFranciaResult",
            fields,
        ))
    }

    pub(super) fn sktest(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 2 {
            return Err(HayashiError::Runtime("sktest(df, var)".into()));
        }
        let df_name = match &args[0] {
            Expr::Var(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "first argument must be a DataFrame".into(),
                ))
            }
        };
        let df = match self.host.get_value(&df_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => {
                return Err(self
                    .host
                    .runtime_error(format!("'{df_name}' is not a DataFrame")))
            }
        };
        let var_name = match &args[1] {
            Expr::Var(n) | Expr::Str(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "second argument must be a variable name".into(),
                ))
            }
        };
        let data = self.host.column_f64(&df, &var_name)?;
        let helper = self.host.call_helper(
            "ts_diag",
            vec![HostContext::f64_value_list(&data.to_vec())],
            HashMap::from([("op".to_string(), Value::Str("moments".into()))]),
        )?;
        let skew = HostContext::helper_f64(&helper, "skewness")?;
        let kurt = HostContext::helper_f64(&helper, "kurtosis")?;
        let jb = HostContext::helper_f64(&helper, "jb")?;
        let jb_p = HostContext::helper_f64(&helper, "jb_p")?;
        let k2 = HostContext::helper_f64(&helper, "k2")?;
        let k2_p = HostContext::helper_f64(&helper, "k2_p")?;
        let n = data.len();
        let sep = "─".repeat(66);
        let mut display = String::new();
        display.push_str("\nSkewness/Kurtosis Tests for Normality\n");
        display.push_str(&format!("{sep}\n"));
        display.push_str(&format!("  Variable: {var_name}    n = {n}\n"));
        display.push_str(&format!("{sep}\n"));
        display.push_str(&format!(
            "{:<16} {:>10} {:>10} {:>12} {:>8}\n",
            "", "Statistic", "Value", "chi2(2)", "p-value"
        ));
        display.push_str(&format!("{sep}\n"));
        display.push_str(&format!("{:<16} {:>10} {:>10.4}\n", "Skewness", "", skew));
        display.push_str(&format!(
            "{:<16} {:>10} {:>10.4}\n",
            "Kurtosis",
            "",
            kurt + 3.0
        ));
        let jb_sig = if jb_p < 0.01 {
            "***"
        } else if jb_p < 0.05 {
            "**"
        } else if jb_p < 0.10 {
            "*"
        } else {
            ""
        };
        let k2_sig = if k2_p < 0.01 {
            "***"
        } else if k2_p < 0.05 {
            "**"
        } else if k2_p < 0.10 {
            "*"
        } else {
            ""
        };
        display.push_str(&format!("{sep}\n"));
        display.push_str(&format!(
            "{:<16} {:>10} {:>10} {:>12.4} {:>8.4} {jb_sig}\n",
            "Jarque-Bera", "JB", "", jb, jb_p
        ));
        display.push_str(&format!(
            "{:<16} {:>10} {:>10} {:>12.4} {:>8.4} {k2_sig}\n",
            "D'Agostino", "K²", "", k2, k2_p
        ));
        display.push_str(&format!("{sep}\n"));
        display.push_str("(*** p<0.01  ** p<0.05  * p<0.10)\n");
        display.push_str("(Kurtosis shown as excess+3, i.e. Normal=3)\n");
        display.push('\n');

        let summary = format!(
            "Skewness/Kurtosis(n={}), skew={:.4}, kurt={:.4}, jb={:.4}, k2={:.4}",
            n,
            skew,
            kurt + 3.0,
            jb,
            k2
        );
        let fields = vec![(
            "fit".into(),
            model_expansion::fit_dict(&[
                ("skewness", Value::Float(skew)),
                ("kurtosis", Value::Float(kurt + 3.0)),
                ("jb", Value::Float(jb)),
                ("jb_p", Value::Float(jb_p)),
                ("k2", Value::Float(k2)),
                ("k2_p", Value::Float(k2_p)),
                ("n", Value::Int(n as i64)),
            ]),
        )];
        Ok(model_expansion::model_result(
            display,
            summary,
            "SkewnessKurtosisResult",
            fields,
        ))
    }
    pub(super) fn harveycollier(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime("harveycollier(model)".into()));
        }
        let model_val = self.host.eval_expr(&args[0])?;
        let ols = OlsView::require(&model_val, "harveycollier")?;
        // reconstruct y = ŷ + residuals (OlsModel does not store y directly)
        let y_obs = ols.y_obs();

        let helper = self.host.call_helper(
            "ts_diag",
            vec![
                HostContext::f64_value_list(&y_obs.to_vec()),
                self.host.matrix_value_table("x", &ols.x)?,
            ],
            HashMap::from([("op".to_string(), Value::Str("harvey_collier".into()))]),
        )?;
        let t = HostContext::helper_f64(&helper, "statistic")?;
        let p = HostContext::helper_f64(&helper, "p_value")?;
        let sig = if p < 0.01 {
            "***"
        } else if p < 0.05 {
            "**"
        } else if p < 0.10 {
            "*"
        } else {
            ""
        };
        let sep = "─".repeat(56);
        let mut display = String::new();
        display.push_str("\nHarvey-Collier Test (linearity of specification)\n");
        display.push_str(&format!("{sep}\n"));
        display.push_str("  H₀: functional specification is correct (linear)\n");
        display.push_str("  (tests whether mean of recursive residuals is zero)\n");
        display.push_str(&format!("{sep}\n"));
        display.push_str(&format!(
            "{:<26} {:>10} {:>10} {:>4}\n",
            "Test", "Statistic", "p-value", ""
        ));
        display.push_str(&format!("{sep}\n"));
        display.push_str(&format!(
            "{:<26} {:>10.4} {:>10.4} {:>4}\n",
            "t (HC)", t, p, sig
        ));
        display.push_str(&format!("{sep}\n"));
        display.push_str("(*** p<0.01  ** p<0.05  * p<0.10)\n");
        display.push('\n');

        let summary = format!("Harvey-Collier(t={:.4}, p={:.4})", t, p);
        let fields = vec![(
            "fit".into(),
            model_expansion::fit_dict(&[
                ("statistic", Value::Float(t)),
                ("p_value", Value::Float(p)),
            ]),
        )];
        Ok(model_expansion::model_result(
            display,
            summary,
            "HarveyCollierResult",
            fields,
        ))
    }
}
