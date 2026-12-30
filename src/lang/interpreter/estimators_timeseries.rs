use super::helpers::*;
use super::*;
use crate::lang::dap::model_expansion;
#[allow(unused_imports)]
use crate::lang::interpreter::ols_view::OlsView;

fn extra_f64_matrix(value: Option<&Value>, label: &str) -> Result<Vec<Vec<f64>>> {
    match value {
        Some(Value::DataFrame(df)) => {
            let names = df.column_names();
            if names.is_empty() {
                return Ok(Vec::new());
            }
            let mut columns = Vec::with_capacity(names.len());
            for name in names {
                columns.push(get_col_f64(df, &name)?);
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

/// GARCH/EGARCH/GJR-GARCH, VARMA, seasonal decomposition, MSTL, proportion
/// tests, multiple tests, UCM, GAM, MICE, Markov Switching, SVAR, 3SLS,
/// DFM and minor normality / functional-form diagnostics.
/// Extracted from `eval_call` (see src/lang/interpreter.rs).
impl Interpreter {
    #[cfg(feature = "greeners-timeseries")]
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
        let df = match self.env.get(&df_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => return Err(self.rt_err(format!("'{df_name}' is not a DataFrame"))),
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
        if let Some(value) = self.call_builtin_plugin(kind, plugin_args, plugin_options)? {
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
            #[cfg(feature = "greeners-timeseries")]
            "garch" | "egarch" | "gjrgarch" => self.garch(func, args, opts, opt_map),
            #[cfg(feature = "greeners-diagnostics")]
            "ljungbox" | "ljung_box" | "portmanteau" => self.ljungbox(func, args, opts, opt_map),
            #[cfg(feature = "greeners-diagnostics")]
            "leverage" => self.leverage(func, args, opts, opt_map),
            #[cfg(feature = "greeners-diagnostics")]
            "cooks" => self.cooks(func, args, opts, opt_map),
            #[cfg(feature = "greeners-diagnostics")]
            "vif" => self.vif(func, args, opts, opt_map),
            #[cfg(feature = "greeners-diagnostics")]
            "condnum" => self.condnum(func, args, opts, opt_map),
            #[cfg(feature = "greeners-diagnostics")]
            "durbinwatson" | "dw" => self.durbinwatson(func, args, opts, opt_map),
            #[cfg(feature = "greeners-diagnostics")]
            "white" => self.white(func, args, opts, opt_map),
            #[cfg(feature = "greeners-diagnostics")]
            "reset" => self.reset(func, args, opts, opt_map),
            #[cfg(feature = "greeners-diagnostics")]
            "jb" => self.jb(func, args, opts, opt_map),
            #[cfg(feature = "greeners-diagnostics")]
            "bgodfrey" => self.bgodfrey(func, args, opts, opt_map),
            #[cfg(feature = "greeners-diagnostics")]
            "bgtest" | "bg" | "breusch_godfrey" => {
                return self.eval_call("bgodfrey", args, opts).map(Some);
            }
            #[cfg(feature = "greeners-diagnostics")]
            "archtest" | "arch_test" | "engle_arch" => self.archtest(func, args, opts, opt_map),
            #[cfg(feature = "greeners-timeseries")]
            "acf" => self.acf(func, args, opts, opt_map),
            #[cfg(feature = "greeners-timeseries")]
            "pacf" => self.pacf(func, args, opts, opt_map),
            #[cfg(feature = "greeners-diagnostics")]
            "cusumtest" | "cusum_test" => self.cusumtest(func, args, opts, opt_map),
            #[cfg(feature = "greeners-timeseries")]
            "forecast_vol" => self.forecast_vol(func, args, opts, opt_map),
            #[cfg(feature = "greeners-diagnostics")]
            "diagnostics" => self.diagnostics(func, args, opts, opt_map),
            #[cfg(feature = "greeners-timeseries")]
            "varma" | "varmax" => self.varma(func, args, opts, opt_map),
            #[cfg(feature = "greeners-timeseries")]
            "decompose" | "seasonal_decompose" => self.decompose(func, args, opts, opt_map),
            #[cfg(feature = "greeners-timeseries")]
            "stl" => self.stl(func, args, opts, opt_map),
            #[cfg(feature = "greeners-timeseries")]
            "mstl" => self.mstl(func, args, opts, opt_map),
            "proptest" | "prtest" => self.proptest(func, args, opts, opt_map),
            "proptest2" | "prtest2" => self.proptest2(func, args, opts, opt_map),
            "propci" => self.propci(func, args, opts, opt_map),
            "chisq2x2" | "chi2_2x2" => self.chisq2x2(func, args, opts, opt_map),
            "multipletests" | "multtest" => self.multipletests(func, args, opts, opt_map),
            #[cfg(feature = "greeners-timeseries")]
            "ucm" | "uc" | "structural_ts" => self.ucm(func, args, opts, opt_map),
            #[cfg(feature = "greeners-glm")]
            "gam" | "gamfit" => self.gam(func, args, opts, opt_map),
            #[cfg(feature = "greeners-imputation")]
            "mice" | "mi" | "multiple_imputation" => self.mice(func, args, opts, opt_map),
            #[cfg(feature = "greeners-timeseries")]
            "msauto" | "markov_ar" | "ms_ar" | "hamilton" => self.msauto(func, args, opts, opt_map),
            #[cfg(feature = "greeners-timeseries")]
            "svar" | "svec" => self.svar(func, args, opts, opt_map),
            #[cfg(feature = "greeners-timeseries")]
            "sirf" | "svar_irf" => self.sirf(func, args, opts, opt_map),
            #[cfg(feature = "greeners-timeseries")]
            "sfevd" | "svar_fevd" => self.sfevd(func, args, opts, opt_map),
            #[cfg(feature = "greeners-ols")]
            "threesl" | "three_sls" | "3sls" | "reg3" => self.threesl(func, args, opts, opt_map),
            #[cfg(feature = "greeners-timeseries")]
            "dfm" | "dynamic_factor" => self.dfm(func, args, opts, opt_map),
            #[cfg(feature = "greeners-diagnostics")]
            "adtest" | "anderson_darling" => self.adtest(func, args, opts, opt_map),
            #[cfg(feature = "greeners-diagnostics")]
            "lilliefors" | "lillie" => self.lilliefors(func, args, opts, opt_map),
            #[cfg(feature = "greeners-diagnostics")]
            "omnibus" | "dagostino" => self.omnibus(func, args, opts, opt_map),
            #[cfg(feature = "greeners-diagnostics")]
            "swilk" | "shapiro_wilk" | "shapiro" => self.swilk(func, args, opts, opt_map),
            #[cfg(feature = "greeners-diagnostics")]
            "sfrancia" | "shapiro_francia" => self.sfrancia(func, args, opts, opt_map),
            "sktest" => self.sktest(func, args, opts, opt_map),
            #[cfg(feature = "greeners-diagnostics")]
            "harveycollier" | "harvey_collier" | "hctest" => {
                self.harveycollier(func, args, opts, opt_map)
            }
            _ => return Ok(None),
        };
        result.map(Some)
    }

    #[cfg(feature = "greeners-timeseries")]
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

        let df = match self.eval_expr(&args[0])? {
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
        if let Some(value) = self.call_builtin_plugin(func, plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(format!(
            "{func}: no plugin registered for builtin '{func}' (register GreenersPlugin as 'greeners')"
        )))
    }

    #[cfg(feature = "greeners-diagnostics")]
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

        let series = match self.eval_expr(&args[0])? {
            Value::DataFrame(df) => {
                let col_name = match args.get(1) {
                    Some(Expr::Var(n)) => n.clone(),
                    _ => {
                        return Err(HayashiError::Runtime(
                            "ljungbox(df, varname): second argument must be a column name".into(),
                        ))
                    }
                };
                Array1::from(self.eval_col_expr(&Expr::Var(col_name), &df)?)
            }
            // GARCH standardized residuals
            #[cfg(feature = "greeners-timeseries")]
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

        let helper = self.call_greeners_helper(
            "ts_diag",
            vec![Self::f64_value_list(&series.to_vec())],
            HashMap::from([
                ("op".to_string(), Value::Str("ljung_box".into())),
                ("lags".to_string(), Value::Int(lags as i64)),
            ]),
        )?;
        let res_lags = Self::helper_i64(&helper, "lags")? as usize;
        let res_n_obs = Self::helper_i64(&helper, "n_obs")? as usize;
        let res_q_stat = Self::helper_f64(&helper, "q_stat")?;
        let res_p_value = Self::helper_f64(&helper, "p_value")?;
        let res_acf = Self::helper_vec_f64(&helper, "acf")?;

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
            let p_k = chi2_pvalue(q_accum, k as f64);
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

    #[cfg(feature = "greeners-diagnostics")]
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
        let model_val = self.eval_expr(&args[0])?;
        let ols = OlsView::require(&model_val, "leverage")?;

        let threshold = match opt_map.get("threshold") {
            Some(Value::Float(v)) => *v,
            Some(Value::Int(v)) => *v as f64,
            _ => 2.0,
        };

        let helper = self.call_greeners_helper(
            "ts_diag",
            vec![self.matrix_value_table("x", &ols.x)?],
            HashMap::from([("op".to_string(), Value::Str("leverage".into()))]),
        )?;
        let h = Self::helper_vec_f64(&helper, "values")?;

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

    #[cfg(feature = "greeners-diagnostics")]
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
        let model_val = self.eval_expr(&args[0])?;
        let ols = OlsView::require(&model_val, "cooks")?;

        let mse = ols.sigma * ols.sigma;

        let helper = self.call_greeners_helper(
            "ts_diag",
            vec![
                Self::f64_value_list(&ols.residuals.to_vec()),
                self.matrix_value_table("x", &ols.x)?,
                Value::Float(mse),
            ],
            HashMap::from([("op".to_string(), Value::Str("cooks_distance".into()))]),
        )?;
        let d = Self::helper_vec_f64(&helper, "values")?;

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

    #[cfg(feature = "greeners-diagnostics")]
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
        let model_val = self.eval_expr(&args[0])?;
        let ols = OlsView::require(&model_val, "vif")?;

        let helper = self.call_greeners_helper(
            "ts_diag",
            vec![self.matrix_value_table("x", &ols.x)?],
            HashMap::from([("op".to_string(), Value::Str("vif".into()))]),
        )?;
        let vifs = Self::helper_vec_f64(&helper, "values")?;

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
        let df = self.dict_to_dataframe(&columns)?;
        Ok(Value::DataFrame(Arc::new(df)))
    }

    #[cfg(feature = "greeners-diagnostics")]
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
        let model_val = self.eval_expr(&args[0])?;
        let ols = OlsView::require(&model_val, "condnum")?;

        let helper = self.call_greeners_helper(
            "ts_diag",
            vec![self.matrix_value_table("x", &ols.x)?],
            HashMap::from([("op".to_string(), Value::Str("condition_number".into()))]),
        )?;
        let kappa = Self::helper_f64(&helper, "value")?;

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

    #[cfg(feature = "greeners-diagnostics")]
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
        let model_val = self.eval_expr(&args[0])?;
        let ols = OlsView::require(&model_val, "durbinwatson")?;

        let helper = self.call_greeners_helper(
            "ts_diag",
            vec![Self::f64_value_list(&ols.residuals.to_vec())],
            HashMap::from([("op".to_string(), Value::Str("durbin_watson".into()))]),
        )?;
        let dw = Self::helper_f64(&helper, "value")?;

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

    #[cfg(feature = "greeners-diagnostics")]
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
        let model_val = self.eval_expr(&args[0])?;
        let ols = OlsView::require(&model_val, "white")?;

        let helper = self.call_greeners_helper(
            "ts_diag",
            vec![
                Self::f64_value_list(&ols.residuals.to_vec()),
                self.matrix_value_table("x", &ols.x)?,
            ],
            HashMap::from([("op".to_string(), Value::Str("white_test".into()))]),
        )?;
        let lm = Self::helper_f64(&helper, "lm_stat")?;
        let p = Self::helper_f64(&helper, "p_value")?;
        let df = Self::helper_i64(&helper, "df")? as usize;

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

    #[cfg(feature = "greeners-diagnostics")]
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
        let model_val = self.eval_expr(&args[0])?;
        let ols = OlsView::require(&model_val, "reset")?;

        let power = match opt_map.get("power") {
            Some(Value::Int(v)) => (*v as usize).max(2),
            Some(Value::Float(v)) => (*v as usize).max(2),
            _ => 3,
        };

        let fitted = ols.fitted();
        let y = ols.y_obs();

        let helper = self.call_greeners_helper(
            "ts_diag",
            vec![
                Self::f64_value_list(&y.to_vec()),
                self.matrix_value_table("x", &ols.x)?,
                Self::f64_value_list(&fitted.to_vec()),
            ],
            HashMap::from([
                ("op".to_string(), Value::Str("reset_test".into())),
                ("power".to_string(), Value::Int(power as i64)),
            ]),
        )?;
        let f = Self::helper_f64(&helper, "f_stat")?;
        let p = Self::helper_f64(&helper, "p_value")?;
        let df1 = Self::helper_i64(&helper, "df1")? as usize;
        let df2 = Self::helper_i64(&helper, "df2")? as usize;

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

    #[cfg(feature = "greeners-diagnostics")]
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

        let series = match self.eval_expr(&args[0])? {
            Value::DataFrame(df) => {
                let col_name = match args.get(1) {
                    Some(Expr::Var(n)) => n.clone(),
                    _ => {
                        return Err(HayashiError::Runtime(
                            "jb(df, varname): second argument must be a column name".into(),
                        ))
                    }
                };
                Array1::from(self.eval_col_expr(&Expr::Var(col_name), &df)?)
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

        let helper = self.call_greeners_helper(
            "ts_diag",
            vec![Self::f64_value_list(&series.to_vec())],
            HashMap::from([("op".to_string(), Value::Str("jarque_bera".into()))]),
        )?;
        let jb = Self::helper_f64(&helper, "stat")?;
        let p = Self::helper_f64(&helper, "p_value")?;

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

    #[cfg(feature = "greeners-diagnostics")]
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

        let model_val = self.eval_expr(&args[0])?;
        let ols = OlsView::require(&model_val, "bgodfrey")?;

        let lags = match opt_map.get("lags") {
            Some(Value::Int(v)) => *v as usize,
            Some(Value::Float(v)) => *v as usize,
            _ => 4,
        };

        let helper = self.call_greeners_helper(
            "ts_diag",
            vec![
                Self::f64_value_list(&ols.residuals.to_vec()),
                self.matrix_value_table("x", &ols.x)?,
            ],
            HashMap::from([
                ("op".to_string(), Value::Str("breusch_godfrey".into())),
                ("lags".to_string(), Value::Int(lags as i64)),
            ]),
        )?;
        let lm = Self::helper_f64(&helper, "lm_stat")?;
        let p = Self::helper_f64(&helper, "p_value")?;
        let df = Self::helper_i64(&helper, "df")? as usize;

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

    #[cfg(feature = "greeners-diagnostics")]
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

        let series = match self.eval_expr(&args[0])? {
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
                Array1::from(self.eval_col_expr(&Expr::Var(col_name), &df)?)
            }
            // GARCH residuals: archtest(model, lags=5)
            // uses standardized residuals z_t = ε_t/√h_t — under H₀ of
            // correct specification, z_t² should have no autocorrelation
            #[cfg(feature = "greeners-timeseries")]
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

        let helper = self.call_greeners_helper(
            "ts_diag",
            vec![Self::f64_value_list(&series.to_vec())],
            HashMap::from([
                ("op".to_string(), Value::Str("arch_test".into())),
                ("lags".to_string(), Value::Int(lags as i64)),
            ]),
        )?;
        let res_lags = Self::helper_i64(&helper, "lags")? as usize;
        let res_n_obs = Self::helper_i64(&helper, "n_obs")? as usize;
        let res_lm_stat = Self::helper_f64(&helper, "lm_stat")?;
        let res_lm_pvalue = Self::helper_f64(&helper, "lm_pvalue")?;
        let res_f_stat = Self::helper_f64(&helper, "f_stat")?;
        let res_f_pvalue = Self::helper_f64(&helper, "f_pvalue")?;
        let res_r_squared = Self::helper_f64(&helper, "r_squared")?;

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

    #[cfg(feature = "greeners-timeseries")]
    pub(super) fn acf(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(self.rt_err("acf(df, var, lags=20) or acf(model, lags=20)"));
        }
        let series = match self.eval_expr(&args[0])? {
            Value::DataFrame(df) => {
                let col_name = match args.get(1) {
                    Some(Expr::Var(n)) => n.clone(),
                    _ => {
                        return Err(
                            self.rt_err("acf(df, var): second argument must be a column name")
                        )
                    }
                };
                Array1::from(self.eval_col_expr(&Expr::Var(col_name), &df)?)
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
        let helper = self.call_greeners_helper(
            "ts_diag",
            vec![Self::f64_value_list(&series.to_vec())],
            HashMap::from([
                ("op".to_string(), Value::Str("acf".into())),
                ("lags".to_string(), Value::Int(lags as i64)),
            ]),
        )?;
        let vals = Self::transform_f64_vec(&helper)?;
        let list: Vec<Value> = vals.iter().map(|&v| Value::Float(v)).collect();
        Ok(Value::List(Arc::new(list)))
    }

    #[cfg(feature = "greeners-timeseries")]
    pub(super) fn pacf(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(self.rt_err("pacf(df, var, lags=20) or pacf(model, lags=20)"));
        }
        let series = match self.eval_expr(&args[0])? {
            Value::DataFrame(df) => {
                let col_name = match args.get(1) {
                    Some(Expr::Var(n)) => n.clone(),
                    _ => {
                        return Err(
                            self.rt_err("pacf(df, var): second argument must be a column name")
                        )
                    }
                };
                Array1::from(self.eval_col_expr(&Expr::Var(col_name), &df)?)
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
        let helper = self.call_greeners_helper(
            "ts_diag",
            vec![Self::f64_value_list(&series.to_vec())],
            HashMap::from([
                ("op".to_string(), Value::Str("pacf".into())),
                ("lags".to_string(), Value::Int(lags as i64)),
            ]),
        )?;
        let vals = Self::transform_f64_vec(&helper)?;
        let list: Vec<Value> = vals.iter().map(|&v| Value::Float(v)).collect();
        Ok(Value::List(Arc::new(list)))
    }

    #[cfg(feature = "greeners-diagnostics")]
    pub(super) fn cusumtest(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(self.rt_err("cusumtest(model) requires an OLS model"));
        }
        let model_val = self.eval_expr(&args[0])?;
        let ols = OlsView::require(&model_val, "cusumtest")?;
        // Reconstruct y from residuals + fitted (x · params)
        let y = ols.y_obs();

        let helper = self.call_greeners_helper(
            "ts_diag",
            vec![
                Self::f64_value_list(&y.to_vec()),
                self.matrix_value_table("x", &ols.x)?,
            ],
            HashMap::from([("op".to_string(), Value::Str("cusum_test".into()))]),
        )?;
        let display = Self::helper_str(&helper, "display")?;
        let is_stable = Self::helper_bool(&helper, "is_stable")?;
        let n_obs = Self::helper_i64(&helper, "n_obs")?;
        let cusum = Self::helper_vec_f64(&helper, "cusum")?;
        let upper_bound = Self::helper_vec_f64(&helper, "upper_bound")?;
        let lower_bound = Self::helper_vec_f64(&helper, "lower_bound")?;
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

    #[cfg(feature = "greeners-timeseries")]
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

        let model_val = self.eval_expr(&args[0])?;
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
        let forecast_value = self
            .call_builtin_peer(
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

    #[cfg(feature = "greeners-diagnostics")]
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

        let diagnostics = match self.eval_expr(&args[0])? {
            #[cfg(all(feature = "greeners-diagnostics", feature = "greeners-ols"))]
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

    #[cfg(all(feature = "greeners-diagnostics", feature = "greeners-ols"))]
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

    #[cfg(all(feature = "greeners-diagnostics", feature = "greeners-ols"))]
    fn ols_jarque_bera(&mut self, ols: &OlsView) -> Result<Value> {
        println!("\n── Residual Normality (Jarque-Bera)");
        match self.call_greeners_helper(
            "ts_diag",
            vec![Self::f64_value_list(&ols.residuals.to_vec())],
            HashMap::from([("op".to_string(), Value::Str("jarque_bera".into()))]),
        ) {
            Ok(helper) => {
                let jb = Self::helper_f64(&helper, "stat")?;
                let p = Self::helper_f64(&helper, "p_value")?;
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

    #[cfg(all(feature = "greeners-diagnostics", feature = "greeners-ols"))]
    fn ols_durbin_watson(&mut self, ols: &OlsView) -> Value {
        let dw = self
            .call_greeners_helper(
                "ts_diag",
                vec![Self::f64_value_list(&ols.residuals.to_vec())],
                HashMap::from([("op".to_string(), Value::Str("durbin_watson".into()))]),
            )
            .ok()
            .and_then(|helper| Self::helper_f64(&helper, "value").ok())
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

    #[cfg(all(feature = "greeners-diagnostics", feature = "greeners-ols"))]
    fn ols_breusch_godfrey(&mut self, ols: &OlsView) -> Result<Value> {
        println!("\n── Serial Autocorrelation (Breusch-Godfrey, lags=4)");
        match self.call_greeners_helper(
            "ts_diag",
            vec![
                Self::f64_value_list(&ols.residuals.to_vec()),
                self.matrix_value_table("x", &ols.x)?,
            ],
            HashMap::from([
                ("op".to_string(), Value::Str("breusch_godfrey".into())),
                ("lags".to_string(), Value::Int(4)),
            ]),
        ) {
            Ok(helper) => {
                let lm = Self::helper_f64(&helper, "lm_stat")?;
                let p = Self::helper_f64(&helper, "p_value")?;
                let df = Self::helper_i64(&helper, "df")? as usize;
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

    #[cfg(all(feature = "greeners-diagnostics", feature = "greeners-ols"))]
    fn ols_white(&mut self, ols: &OlsView) -> Result<Value> {
        println!("\n── Heteroskedasticity (White)");
        match self.call_greeners_helper(
            "ts_diag",
            vec![
                Self::f64_value_list(&ols.residuals.to_vec()),
                self.matrix_value_table("x", &ols.x)?,
            ],
            HashMap::from([("op".to_string(), Value::Str("white_test".into()))]),
        ) {
            Ok(helper) => {
                let lm = Self::helper_f64(&helper, "lm_stat")?;
                let p = Self::helper_f64(&helper, "p_value")?;
                let df = Self::helper_i64(&helper, "df")? as usize;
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

    #[cfg(all(feature = "greeners-diagnostics", feature = "greeners-ols"))]
    fn ols_reset(&mut self, ols: &OlsView) -> Result<Value> {
        println!("\n── Functional Specification (RESET, power=3)");
        let fitted = ols.fitted();
        let y = ols.y_obs();
        match self.call_greeners_helper(
            "ts_diag",
            vec![
                Self::f64_value_list(&y.to_vec()),
                self.matrix_value_table("x", &ols.x)?,
                Self::f64_value_list(&fitted.to_vec()),
            ],
            HashMap::from([
                ("op".to_string(), Value::Str("reset_test".into())),
                ("power".to_string(), Value::Int(3)),
            ]),
        ) {
            Ok(helper) => {
                let f = Self::helper_f64(&helper, "f_stat")?;
                let p = Self::helper_f64(&helper, "p_value")?;
                let df1 = Self::helper_i64(&helper, "df1")? as usize;
                let df2 = Self::helper_i64(&helper, "df2")? as usize;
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

    #[cfg(all(feature = "greeners-diagnostics", feature = "greeners-ols"))]
    fn ols_vif(&mut self, ols: &OlsView) -> Result<Option<Value>> {
        println!("\n── Multicollinearity (VIF)");
        let names = ols.variable_names.as_slice();
        let mut vif_var = Vec::new();
        let mut vif_val = Vec::new();
        let mut vif_diag = Vec::new();
        match self.call_greeners_helper(
            "ts_diag",
            vec![self.matrix_value_table("x", &ols.x)?],
            HashMap::from([("op".to_string(), Value::Str("vif".into()))]),
        ) {
            Ok(helper) => {
                let vifs = Self::helper_vec_f64(&helper, "values")?;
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
        let vif_df = self.dict_to_dataframe(&vif_columns)?;
        Ok(Some(Value::DataFrame(Arc::new(vif_df))))
    }

    #[cfg(all(feature = "greeners-diagnostics", feature = "greeners-ols"))]
    fn ols_cooks(&mut self, ols: &OlsView) -> Result<Option<Value>> {
        let n = ols.residuals.len();
        let mse = ols.sigma * ols.sigma;
        let cutoff = 4.0 / n as f64;
        println!("\n── Influential Observations (Cook's D > {:.4})", cutoff);
        let mut cook_obs = Vec::new();
        let mut cook_d = Vec::new();
        let mut cook_label = Vec::new();
        match self.call_greeners_helper(
            "ts_diag",
            vec![
                Self::f64_value_list(&ols.residuals.to_vec()),
                self.matrix_value_table("x", &ols.x)?,
                Value::Float(mse),
            ],
            HashMap::from([("op".to_string(), Value::Str("cooks_distance".into()))]),
        ) {
            Ok(helper) => {
                let d = Self::helper_vec_f64(&helper, "values")?;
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
        let cook_df = self.dict_to_dataframe(&cook_columns)?;
        Ok(Some(Value::DataFrame(Arc::new(cook_df))))
    }
    #[cfg(all(feature = "greeners-diagnostics", feature = "greeners-timeseries"))]
    pub(super) fn diagnostics_garch(
        &mut self,
        m: &crate::lang::interpreter::model_view::ModelView,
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

    #[cfg(feature = "greeners-diagnostics")]
    fn garch_ljung_box(&mut self, std_res: &ndarray::Array1<f64>) -> Result<Value> {
        println!("\n── Autocorrelation in Standardized Residuals (Ljung-Box, lags=10)");
        match self.call_greeners_helper(
            "ts_diag",
            vec![Self::f64_value_list(&std_res.to_vec())],
            HashMap::from([
                ("op".to_string(), Value::Str("ljung_box".into())),
                ("lags".to_string(), Value::Int(10)),
            ]),
        ) {
            Ok(helper) => {
                let r_q_stat = Self::helper_f64(&helper, "q_stat")?;
                let r_p_value = Self::helper_f64(&helper, "p_value")?;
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

    #[cfg(feature = "greeners-diagnostics")]
    fn garch_arch_test(&mut self, std_res: &ndarray::Array1<f64>) -> Result<Value> {
        println!("\n── ARCH Residual Effects (Engle LM, lags=5)");
        match self.call_greeners_helper(
            "ts_diag",
            vec![Self::f64_value_list(&std_res.to_vec())],
            HashMap::from([
                ("op".to_string(), Value::Str("arch_test".into())),
                ("lags".to_string(), Value::Int(5)),
            ]),
        ) {
            Ok(helper) => {
                let r_lags = Self::helper_i64(&helper, "lags")?;
                let r_lm_stat = Self::helper_f64(&helper, "lm_stat")?;
                let r_lm_pvalue = Self::helper_f64(&helper, "lm_pvalue")?;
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

    #[cfg(feature = "greeners-diagnostics")]
    fn garch_jarque_bera(&mut self, std_res: &ndarray::Array1<f64>) -> Result<Value> {
        println!("\n── Standardized Residual Normality (Jarque-Bera)");
        match self.call_greeners_helper(
            "ts_diag",
            vec![Self::f64_value_list(&std_res.to_vec())],
            HashMap::from([("op".to_string(), Value::Str("jarque_bera".into()))]),
        ) {
            Ok(helper) => {
                let jb = Self::helper_f64(&helper, "stat")?;
                let p = Self::helper_f64(&helper, "p_value")?;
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
    #[cfg(all(feature = "greeners-diagnostics", feature = "greeners-timeseries"))]
    pub(super) fn diagnostics_arima(
        &mut self,
        m: &crate::lang::interpreter::model_view::ModelView,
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

    #[cfg(feature = "greeners-diagnostics")]
    fn arima_ljung_box(&mut self, resid: &ndarray::Array1<f64>) -> Result<Value> {
        println!("\n── Autocorrelation in Residuals (Ljung-Box, lags=10)");
        match self.call_greeners_helper(
            "ts_diag",
            vec![Self::f64_value_list(&resid.to_vec())],
            HashMap::from([
                ("op".to_string(), Value::Str("ljung_box".into())),
                ("lags".to_string(), Value::Int(10)),
            ]),
        ) {
            Ok(helper) => {
                let r_q_stat = Self::helper_f64(&helper, "q_stat")?;
                let r_p_value = Self::helper_f64(&helper, "p_value")?;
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

    #[cfg(feature = "greeners-diagnostics")]
    fn arima_jarque_bera(&mut self, resid: &ndarray::Array1<f64>) -> Result<Value> {
        println!("\n── Residual Normality (Jarque-Bera)");
        match self.call_greeners_helper(
            "ts_diag",
            vec![Self::f64_value_list(&resid.to_vec())],
            HashMap::from([("op".to_string(), Value::Str("jarque_bera".into()))]),
        ) {
            Ok(helper) => {
                let jb = Self::helper_f64(&helper, "stat")?;
                let p = Self::helper_f64(&helper, "p_value")?;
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
    #[cfg(feature = "greeners-timeseries")]
    pub(super) fn diagnostics_var(
        &mut self,
        m: &crate::lang::interpreter::model_view::ModelView,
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
            let sd_df = self.dict_to_dataframe(&sd_columns)?;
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
            let corr_df = self.dict_to_dataframe(&corr_columns)?;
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
    #[cfg(feature = "greeners-timeseries")]
    pub(super) fn diagnostics_vecm(
        &mut self,
        m: &crate::lang::interpreter::model_view::ModelView,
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

    #[cfg(feature = "greeners-timeseries")]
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
        let joh_df = self.dict_to_dataframe(&joh_columns)?;
        Ok(Value::DataFrame(Arc::new(joh_df)))
    }

    #[cfg(feature = "greeners-timeseries")]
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
        let alpha_df = self.dict_to_dataframe(&alpha_columns)?;
        Ok(Value::DataFrame(Arc::new(alpha_df)))
    }

    #[cfg(feature = "greeners-timeseries")]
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
        let beta_df = self.dict_to_dataframe(&beta_columns)?;
        Ok(Value::DataFrame(Arc::new(beta_df)))
    }
    #[cfg(feature = "greeners-ols")]
    pub(super) fn diagnostics_iv(
        &mut self,
        iv: &crate::lang::interpreter::model_view::ModelView,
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

    #[cfg(feature = "greeners-ols")]
    fn iv_coefficients(
        &self,
        iv: &crate::lang::interpreter::model_view::ModelView,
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
        let iv_df = self.dict_to_dataframe(&iv_columns)?;
        Ok(Some(Value::DataFrame(Arc::new(iv_df))))
    }

    #[cfg(feature = "greeners-panel")]
    pub(super) fn diagnostics_panel(
        &mut self,
        fe: &crate::lang::interpreter::model_view::ModelView,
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

    #[cfg(feature = "greeners-panel")]
    fn fe_coefficients(
        &self,
        fe: &crate::lang::interpreter::model_view::ModelView,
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
        let fe_df = self.dict_to_dataframe(&fe_columns)?;
        Ok(Some(Value::DataFrame(Arc::new(fe_df))))
    }

    #[cfg(feature = "greeners-panel")]
    pub(super) fn diagnostics_re(
        &mut self,
        re: &crate::lang::interpreter::model_view::ModelView,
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

    #[cfg(feature = "greeners-panel")]
    fn re_coefficients(
        &self,
        re: &crate::lang::interpreter::model_view::ModelView,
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
        let re_df = self.dict_to_dataframe(&re_columns)?;
        Ok(Some(Value::DataFrame(Arc::new(re_df))))
    }

    #[cfg(feature = "greeners-timeseries")]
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
        let df = match self.env.get(&df_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => return Err(self.rt_err(format!("'{df_name}' is not a DataFrame"))),
        };
        let var_names = self.resolve_var_list(&args[1..], &df)?;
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
        if let Some(value) = self.call_builtin_plugin("varma", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "varma: no plugin registered for builtin 'varma' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-timeseries")]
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

    #[cfg(feature = "greeners-timeseries")]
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

    #[cfg(feature = "greeners-timeseries")]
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
        let count = match self.eval_expr(&args[0])? {
            Value::Int(v) => v as usize,
            Value::Float(v) => v as usize,
            _ => return Err(HayashiError::Type("count must be integer".into())),
        };
        let n = match self.eval_expr(&args[1])? {
            Value::Int(v) => v as usize,
            Value::Float(v) => v as usize,
            _ => return Err(HayashiError::Type("n must be integer".into())),
        };
        let mu = match opt_map.get("mu") {
            Some(Value::Float(v)) => *v,
            Some(Value::Int(v)) => *v as f64,
            _ => 0.5,
        };

        let helper = self.call_greeners_helper(
            "ts_diag",
            vec![
                Value::Int(count as i64),
                Value::Int(n as i64),
                Value::Float(mu),
            ],
            HashMap::from([("op".to_string(), Value::Str("prop_ztest_1".into()))]),
        )?;
        let z = Self::helper_f64(&helper, "z")?;
        let p = Self::helper_f64(&helper, "p_value")?;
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
        let c1 = to_usize(self.eval_expr(&args[0])?)?;
        let n1 = to_usize(self.eval_expr(&args[1])?)?;
        let c2 = to_usize(self.eval_expr(&args[2])?)?;
        let n2 = to_usize(self.eval_expr(&args[3])?)?;

        let helper = self.call_greeners_helper(
            "ts_diag",
            vec![
                Value::Int(c1 as i64),
                Value::Int(n1 as i64),
                Value::Int(c2 as i64),
                Value::Int(n2 as i64),
            ],
            HashMap::from([("op".to_string(), Value::Str("prop_ztest_2".into()))]),
        )?;
        let z = Self::helper_f64(&helper, "z")?;
        let p = Self::helper_f64(&helper, "p_value")?;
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
        let count = match self.eval_expr(&args[0])? {
            Value::Int(v) => v as usize,
            Value::Float(v) => v as usize,
            _ => return Err(HayashiError::Type("count must be integer".into())),
        };
        let n = match self.eval_expr(&args[1])? {
            Value::Int(v) => v as usize,
            Value::Float(v) => v as usize,
            _ => return Err(HayashiError::Type("n must be integer".into())),
        };
        let alpha = match opt_map.get("alpha") {
            Some(Value::Float(v)) => *v,
            Some(Value::Int(v)) => *v as f64,
            _ => 0.05,
        };

        let helper = self.call_greeners_helper(
            "ts_diag",
            vec![
                Value::Int(count as i64),
                Value::Int(n as i64),
                Value::Float(alpha),
            ],
            HashMap::from([("op".to_string(), Value::Str("prop_confint".into()))]),
        )?;
        let lo = Self::helper_f64(&helper, "lo")?;
        let hi = Self::helper_f64(&helper, "hi")?;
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
        let a = to_usize(self.eval_expr(&args[0])?)?;
        let b = to_usize(self.eval_expr(&args[1])?)?;
        let c = to_usize(self.eval_expr(&args[2])?)?;
        let d = to_usize(self.eval_expr(&args[3])?)?;

        let helper = self.call_greeners_helper(
            "ts_diag",
            vec![
                Value::Int(a as i64),
                Value::Int(b as i64),
                Value::Int(c as i64),
                Value::Int(d as i64),
            ],
            HashMap::from([("op".to_string(), Value::Str("chi2_contingency".into()))]),
        )?;
        let chi2 = Self::helper_f64(&helper, "chi2")?;
        let p = Self::helper_f64(&helper, "p_value")?;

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
        let pvals_val = self.eval_expr(&args[0])?;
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

        let helper = self.call_greeners_helper(
            "ts_diag",
            vec![
                Self::f64_value_list(&pvals),
                Value::Float(alpha),
                Value::Str(method_key.into()),
            ],
            HashMap::from([("op".to_string(), Value::Str("multipletests".into()))]),
        )?;
        let rejects = Self::helper_bool_vec(&helper, "rejects")?;
        let pvals_adj = Self::helper_vec_f64(&helper, "pvals_adj")?;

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

    #[cfg(feature = "greeners-timeseries")]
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

    #[cfg(feature = "greeners-glm")]
    pub(super) fn gam(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, display_names) = self.prepare_formula(&formula_ast, &df)?;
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
        if let Some(value) = self.call_builtin_plugin("gam", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "gam: no plugin registered for builtin 'gam' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-imputation")]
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
        let df = match self.env.get(&df_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => return Err(self.rt_err(format!("'{df_name}' is not a DataFrame"))),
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
                    self.resolve_var_list(&args[1..], &df)?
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
        if let Some(value) = self.call_builtin_plugin("mice", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "mice: no plugin registered for builtin 'mice' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-timeseries")]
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

    #[cfg(feature = "greeners-timeseries")]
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
        let df = match self.env.get(&df_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => return Err(self.rt_err(format!("'{df_name}' is not a DataFrame"))),
        };
        let var_names = self.resolve_var_list(&args[1..], &df)?;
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
        if let Some(value) = self.call_builtin_plugin("svar", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "svar: no plugin registered for builtin 'svar' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-timeseries")]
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
        let model_val = self.eval_expr(&args[0])?;
        if !matches!(&model_val, Value::Model(m) if m.type_name() == "SVarResult") {
            return Err(HayashiError::Type("sirf() requires an SVAR model".into()));
        }
        let steps = match opt_map.get("steps") {
            Some(Value::Int(v)) => *v as usize,
            Some(Value::Float(v)) => *v as usize,
            _ => 10,
        };
        let (tensor, k, names, lags, identification) =
            self.plugin_tensor_result("svar", "svar_irf", model_val, steps, "sirf")?;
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
        let df = self.dict_to_dataframe(&columns)?;
        Ok(Value::DataFrame(Arc::new(df)))
    }

    #[cfg(feature = "greeners-timeseries")]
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
        let model_val = self.eval_expr(&args[0])?;
        if !matches!(&model_val, Value::Model(m) if m.type_name() == "SVarResult") {
            return Err(HayashiError::Type("sfevd() requires an SVAR model".into()));
        }
        let steps = match opt_map.get("steps") {
            Some(Value::Int(v)) => *v as usize,
            Some(Value::Float(v)) => *v as usize,
            _ => 10,
        };
        let (tensor, k, names, lags, identification) =
            self.plugin_tensor_result("svar", "svar_fevd", model_val, steps, "sfevd")?;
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
        let df = self.dict_to_dataframe(&columns)?;
        Ok(Value::DataFrame(Arc::new(df)))
    }

    #[cfg(feature = "greeners-ols")]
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
        let df = match self.env.get(&df_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => return Err(self.rt_err(format!("'{df_name}' is not a DataFrame"))),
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
            let col = get_col_f64(&df, zname)?;
            for (i, &v) in col.iter().enumerate() {
                z_instr[[i, j]] = v;
            }
        }

        let z_table = self.matrix_value_table("z", &z_instr)?;
        let mut equation_tables: Vec<Value> = Vec::new();
        let mut names: Vec<String> = Vec::new();
        let mut eq_var_names: Vec<Vec<String>> = Vec::new();
        for arg in &args[1..] {
            let formula_ast = self.resolve_formula(arg)?;
            let (df, g_formula, _display) = self.prepare_formula(&formula_ast, &df)?;
            let (y, x) = df
                .to_design_matrix(&g_formula)
                .map_err(|e| HayashiError::Runtime(e.to_string()))?;
            let var_names = df
                .formula_var_names(&g_formula)
                .map_err(|e| HayashiError::Runtime(e.to_string()))?;
            equation_tables.push(self.equation_value_table(&y, &x)?);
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
        if let Some(value) = self.call_builtin_plugin("threesl", plugin_args, HashMap::new())? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "threesl: no plugin registered for builtin 'threesl' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-timeseries")]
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
        let df = match self.env.get(&df_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => return Err(self.rt_err(format!("'{df_name}' is not a DataFrame"))),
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
        if let Some(value) = self.call_builtin_plugin("dfm", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "dfm: no plugin registered for builtin 'dfm' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-diagnostics")]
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
        let df = match self.env.get(&df_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => return Err(self.rt_err(format!("'{df_name}' is not a DataFrame"))),
        };
        let var_name = match &args[1] {
            Expr::Var(n) | Expr::Str(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "second argument must be a variable name".into(),
                ))
            }
        };
        let data = get_col_f64(&df, &var_name)?;

        let helper = self.call_greeners_helper(
            "ts_diag",
            vec![Self::f64_value_list(&data.to_vec())],
            HashMap::from([("op".to_string(), Value::Str("anderson_darling".into()))]),
        )?;
        let r_statistic = Self::helper_f64(&helper, "statistic")?;
        let r_n_obs = Self::helper_i64(&helper, "n_obs")? as usize;
        let critical_values = Self::helper_vec_f64(&helper, "critical_values")?;
        let significance_levels = Self::helper_vec_f64(&helper, "significance_levels")?;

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

    #[cfg(feature = "greeners-diagnostics")]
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
        let df = match self.env.get(&df_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => return Err(self.rt_err(format!("'{df_name}' is not a DataFrame"))),
        };
        let var_name = match &args[1] {
            Expr::Var(n) | Expr::Str(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "second argument must be a variable name".into(),
                ))
            }
        };
        let data = get_col_f64(&df, &var_name)?;

        let helper = self.call_greeners_helper(
            "ts_diag",
            vec![Self::f64_value_list(&data.to_vec())],
            HashMap::from([("op".to_string(), Value::Str("lilliefors".into()))]),
        )?;
        let stat = Self::helper_f64(&helper, "statistic")?;
        let p = Self::helper_f64(&helper, "p_value")?;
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

    #[cfg(feature = "greeners-diagnostics")]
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
        let resids = match self.eval_expr(&args[0])? {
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

        let helper = self.call_greeners_helper(
            "ts_diag",
            vec![Self::f64_value_list(&resids)],
            HashMap::from([("op".to_string(), Value::Str("omnibus".into()))]),
        )?;
        let k2 = Self::helper_f64(&helper, "statistic")?;
        let p = Self::helper_f64(&helper, "p_value")?;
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

    #[cfg(feature = "greeners-diagnostics")]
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
        let df = match self.env.get(&df_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => return Err(self.rt_err(format!("'{df_name}' is not a DataFrame"))),
        };
        let var_name = match &args[1] {
            Expr::Var(n) | Expr::Str(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "second argument must be a variable name".into(),
                ))
            }
        };
        let data = get_col_f64(&df, &var_name)?;

        let helper = self.call_greeners_helper(
            "ts_diag",
            vec![Self::f64_value_list(&data.to_vec())],
            HashMap::from([("op".to_string(), Value::Str("shapiro_wilk".into()))]),
        )?;
        let res_w = Self::helper_f64(&helper, "w")?;
        let res_p_value = Self::helper_f64(&helper, "p_value")?;
        let res_n_obs = Self::helper_i64(&helper, "n_obs")? as usize;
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

    #[cfg(feature = "greeners-diagnostics")]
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
        let df = match self.env.get(&df_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => return Err(self.rt_err(format!("'{df_name}' is not a DataFrame"))),
        };
        let var_name = match &args[1] {
            Expr::Var(n) | Expr::Str(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "second argument must be a variable name".into(),
                ))
            }
        };
        let data = get_col_f64(&df, &var_name)?;

        let helper = self.call_greeners_helper(
            "ts_diag",
            vec![Self::f64_value_list(&data.to_vec())],
            HashMap::from([("op".to_string(), Value::Str("shapiro_francia".into()))]),
        )?;
        let res_w_prime = Self::helper_f64(&helper, "w_prime")?;
        let res_p_value = Self::helper_f64(&helper, "p_value")?;
        let res_n_obs = Self::helper_i64(&helper, "n_obs")? as usize;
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
        let df = match self.env.get(&df_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => return Err(self.rt_err(format!("'{df_name}' is not a DataFrame"))),
        };
        let var_name = match &args[1] {
            Expr::Var(n) | Expr::Str(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "second argument must be a variable name".into(),
                ))
            }
        };
        let data = get_col_f64(&df, &var_name)?;
        let helper = self.call_greeners_helper(
            "ts_diag",
            vec![Self::f64_value_list(&data.to_vec())],
            HashMap::from([("op".to_string(), Value::Str("moments".into()))]),
        )?;
        let skew = Self::helper_f64(&helper, "skewness")?;
        let kurt = Self::helper_f64(&helper, "kurtosis")?;
        let jb = Self::helper_f64(&helper, "jb")?;
        let jb_p = Self::helper_f64(&helper, "jb_p")?;
        let k2 = Self::helper_f64(&helper, "k2")?;
        let k2_p = Self::helper_f64(&helper, "k2_p")?;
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

    #[cfg(feature = "greeners-diagnostics")]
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
        let model_val = self.eval_expr(&args[0])?;
        let ols = OlsView::require(&model_val, "harveycollier")?;
        // reconstruct y = ŷ + residuals (OlsModel does not store y directly)
        let y_obs = ols.y_obs();

        let helper = self.call_greeners_helper(
            "ts_diag",
            vec![
                Self::f64_value_list(&y_obs.to_vec()),
                self.matrix_value_table("x", &ols.x)?,
            ],
            HashMap::from([("op".to_string(), Value::Str("harvey_collier".into()))]),
        )?;
        let t = Self::helper_f64(&helper, "statistic")?;
        let p = Self::helper_f64(&helper, "p_value")?;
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
