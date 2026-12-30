use super::super::helpers::*;
#[allow(unused_imports)]
use super::super::*;
use crate::lang::dap::model_expansion;

impl Interpreter {
    #[cfg(feature = "greeners-ols")]
    pub(super) fn ols(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 2 {
            return Err(HayashiError::Runtime(
                "ols() requires (formula, dataframe)".into(),
            ));
        }
        let formula_ast = self.resolve_formula_allow_no_intercept(&args[0])?;
        let df_name = match &args[1] {
            Expr::Var(name) => name.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "second argument must be a DataFrame variable".into(),
                ))
            }
        };
        let df_raw = match self.env.get(&df_name) {
            Some(Value::DataFrame(df)) => df.clone(),
            _ => return Err(self.rt_err(format!("'{df_name}' is not a DataFrame"))),
        };
        let df_raw2 = self.maybe_filter_df(&df_raw, opts)?;
        let (df, g_formula, display_names) =
            self.prepare_formula_allow_no_intercept(&formula_ast, &df_raw2)?;

        // Prefer the in-process Greeners plugin bound to the global `ols`
        // builtin. The host owns formula materialization and legacy
        // compatibility; the plugin performs estimation.
        let mut plugin_options = HashMap::new();
        for key in ["cov", "cluster", "cluster2", "nw"] {
            if let Some(value) = opt_map.get(key) {
                plugin_options.insert(key.to_string(), value.clone());
            }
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
            Value::DataFrame(df.clone()),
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
        if let Some(value) = self.call_builtin_plugin("ols", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "ols: no plugin registered for builtin 'ols' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-ols")]
    pub(super) fn iv(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 3 {
            return Err(HayashiError::Runtime(
                "iv() requires (endog_formula, instrument_formula, dataframe)".into(),
            ));
        }
        let endog_ast = self.resolve_formula_allow_no_intercept(&args[0])?;
        let instr_ast = self.resolve_formula_allow_no_intercept(&args[1])?;
        let df_name = match &args[2] {
            Expr::Var(name) => name.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "third argument must be a DataFrame variable".into(),
                ))
            }
        };
        let df = match self.env.get(&df_name) {
            Some(Value::DataFrame(df)) => df.clone(),
            _ => return Err(self.rt_err(format!("'{df_name}' is not a DataFrame"))),
        };
        let (df_endog, g_endog, _) = self.prepare_formula_allow_no_intercept(&endog_ast, &df)?;

        // Instrumento pode ter LHS vazio (~ z1 + z2)
        let g_instr = if instr_ast.lhs.is_empty() {
            let (df_instr, g_i, _) = self.prepare_formula_allow_no_intercept(&instr_ast, &df)?;
            let _ = df_instr; // df aumentado não é necessário para instrumento
            GFormula {
                dependent: String::new(),
                independents: g_i.independents,
                intercept: g_i.intercept,
            }
        } else {
            let (_, g_i, _) = self.prepare_formula_allow_no_intercept(&instr_ast, &df)?;
            g_i
        };

        let mut plugin_options = HashMap::new();
        for key in ["cov", "cluster", "cluster2", "nw"] {
            if let Some(value) = opt_map.get(key) {
                plugin_options.insert(key.to_string(), value.clone());
            }
        }
        plugin_options.insert("intercept".into(), Value::Bool(g_endog.intercept));
        plugin_options.insert("instr_intercept".into(), Value::Bool(g_instr.intercept));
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
            Value::List(Arc::new(
                g_instr
                    .independents
                    .iter()
                    .cloned()
                    .map(Value::Str)
                    .collect(),
            )),
        ];
        if let Some(value) = self.call_builtin_plugin("iv", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "iv: no plugin registered for builtin 'iv' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-ols")]
    pub(super) fn qreg(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, display_names) = self.prepare_formula(&formula_ast, &df)?;
        let mut plugin_options = HashMap::new();
        for key in ["tau", "boot"] {
            if let Some(value) = opt_map.get(key) {
                plugin_options.insert(key.to_string(), value.clone());
            }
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
        if let Some(value) = self.call_builtin_plugin("qreg", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "qreg: no plugin registered for builtin 'qreg' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-ols")]
    pub(super) fn wls(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, display_names) = self.prepare_formula(&formula_ast, &df)?;
        let w_name = match opt_map.get("weights") {
            Some(Value::Str(s)) => s.clone(),
            None => {
                return Err(HayashiError::Runtime(
                    "wls() requires weights=\"weights_column\"".into(),
                ))
            }
            _ => return Err(HayashiError::Type("weights= must be string".into())),
        };
        let mut plugin_options = HashMap::new();
        for key in ["cov", "cluster", "cluster2", "nw"] {
            if let Some(value) = opt_map.get(key) {
                plugin_options.insert(key.to_string(), value.clone());
            }
        }
        plugin_options.insert("weights".into(), Value::Str(w_name));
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
        if let Some(value) = self.call_builtin_plugin("wls", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "wls: no plugin registered for builtin 'wls' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    pub(super) fn testparm(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 2 {
            return Err(HayashiError::Runtime(
                "testparm(model, [\"x1\", \"x2\"]) requires model + list of variables".into(),
            ));
        }
        let model_val = self.eval_expr(&args[0])?;
        let tested: Vec<String> = match self.eval_expr(&args[1])? {
            Value::List(lst) => lst
                .iter()
                .map(|v| match v {
                    Value::Str(s) => Ok(s.clone()),
                    _ => Err(HayashiError::Type(
                        "testparm: list must contain strings".into(),
                    )),
                })
                .collect::<Result<_>>()?,
            _ => {
                return Err(HayashiError::Type(
                    "testparm: second argument must be list of strings".into(),
                ))
            }
        };
        let ols = crate::lang::interpreter::ols_view::OlsView::require(&model_val, "testparm")?;
        {
            let vnames = &ols.variable_names;
            let indices: Vec<usize> = tested
                .iter()
                .map(|v| {
                    vnames.iter().position(|n| n == v).ok_or_else(|| {
                        HayashiError::Runtime(format!(
                            "testparm: variable '{v}' not found in model"
                        ))
                    })
                })
                .collect::<Result<_>>()?;
            let (f_stat, p_val) = ols.f_test(&indices)?;
            let df1 = indices.len();
            let df2 = ols.df_resid;
            println!("\n{:=^62}", " testparm — Joint F Test ");
            println!(" H0: {} = 0 (simultaneously)", tested.join(" = "));
            println!("{:-^62}", "");
            println!(" F({df1}, {df2})  =  {f_stat:.4}");
            println!(" Prob > F      =  {p_val:.4}");
            let verdict = if p_val < 0.01 {
                "rejects H0 at 1%"
            } else if p_val < 0.05 {
                "rejects H0 at 5%"
            } else if p_val < 0.10 {
                "rejects H0 at 10%"
            } else {
                "does not reject H0 at 10%"
            };
            println!(" Result: {verdict}");
            println!("{:=^62}", "");
            let mut map = HashMap::new();
            map.insert("test".into(), Value::Str("testparm — Joint F Test".into()));
            map.insert("f_stat".into(), Value::Float(f_stat));
            map.insert("df1".into(), Value::Int(df1 as i64));
            map.insert("df2".into(), Value::Int(df2 as i64));
            map.insert("p_value".into(), Value::Float(p_val));
            map.insert(
                "variables".into(),
                Value::List(Arc::new(tested.into_iter().map(Value::Str).collect())),
            );
            map.insert("conclusion".into(), Value::Str(verdict.into()));
            Ok(Value::Dict(Arc::new(map)))
        }
    }

    pub(super) fn anova(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 2 {
            return Err(HayashiError::Runtime("anova(df, outcome, by=group)".into()));
        }
        let df_name = match &args[0] {
            Expr::Var(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "anova(): first argument must be a DataFrame".into(),
                ))
            }
        };
        let df = match self.env.get(&df_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => return Err(self.rt_err(format!("'{df_name}' is not a DataFrame"))),
        };
        let outcome_name = match &args[1] {
            Expr::Var(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "second argument must be outcome variable name".into(),
                ))
            }
        };
        let outcome = get_col_f64(&df, &outcome_name)?;
        let by_col = match opt_map.get("by") {
            Some(Value::Str(s)) => s.clone(),
            None => {
                return Err(HayashiError::Runtime(
                    "anova() requires by=\"group_column\"".into(),
                ))
            }
            _ => return Err(HayashiError::Type("by= must be string".into())),
        };
        let group_vals = get_col_f64(&df, &by_col)?;
        let mut gmap: std::collections::HashMap<i64, usize> = std::collections::HashMap::new();
        let mut next_g = 0usize;
        let groups: Vec<i64> = group_vals
            .iter()
            .map(|&v| {
                let key = v as i64;
                *gmap.entry(key).or_insert_with(|| {
                    let g = next_g;
                    next_g += 1;
                    g
                }) as i64
            })
            .collect();
        let helper = self.call_greeners_helper(
            "stats_helper",
            vec![
                Self::f64_value_list(&outcome.to_vec()),
                Self::i64_list_value(&groups),
            ],
            HashMap::from([("op".to_string(), Value::Str("anova_oneway".into()))]),
        )?;
        println!("{}", Self::helper_str(&helper, "display")?);
        let mut map = HashMap::new();
        map.insert("test".into(), Value::Str("One-Way ANOVA".into()));
        map.insert(
            "ss_between".into(),
            Value::Float(Self::helper_f64(&helper, "ss_between")?),
        );
        map.insert(
            "ss_within".into(),
            Value::Float(Self::helper_f64(&helper, "ss_within")?),
        );
        map.insert(
            "ss_total".into(),
            Value::Float(Self::helper_f64(&helper, "ss_total")?),
        );
        map.insert(
            "df_between".into(),
            Value::Int(Self::helper_i64(&helper, "df_between")?),
        );
        map.insert(
            "df_within".into(),
            Value::Int(Self::helper_i64(&helper, "df_within")?),
        );
        map.insert(
            "ms_between".into(),
            Value::Float(Self::helper_f64(&helper, "ms_between")?),
        );
        map.insert(
            "ms_within".into(),
            Value::Float(Self::helper_f64(&helper, "ms_within")?),
        );
        map.insert(
            "f_stat".into(),
            Value::Float(Self::helper_f64(&helper, "f_stat")?),
        );
        map.insert(
            "p_value".into(),
            Value::Float(Self::helper_f64(&helper, "p_value")?),
        );
        map.insert(
            "n_groups".into(),
            Value::Int(Self::helper_i64(&helper, "n_groups")?),
        );
        map.insert(
            "n_obs".into(),
            Value::Int(Self::helper_i64(&helper, "n_obs")?),
        );
        Ok(Value::Dict(Arc::new(map)))
    }

    pub(super) fn manova(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 2 {
            return Err(HayashiError::Runtime(
                "manova(df, y1, y2, ..., by=\"group_col\")".into(),
            ));
        }
        let df = match self.eval_expr(&args[0])? {
            Value::DataFrame(d) => d,
            _ => {
                return Err(HayashiError::Type(
                    "manova: first argument must be a DataFrame".into(),
                ))
            }
        };
        let group_col = match opt_map.get("by") {
            Some(Value::Str(s)) => s.clone(),
            None => {
                return Err(HayashiError::Runtime(
                    "manova() requires by=\"group_column\"".into(),
                ))
            }
            _ => return Err(HayashiError::Type("manova: by= must be string".into())),
        };
        let outcome_names = self.resolve_var_list(&args[1..], &df)?;
        let n = df.n_rows();
        let q = outcome_names.len();
        let mut y_mat = ndarray::Array2::<f64>::zeros((n, q));
        for (j, vname) in outcome_names.iter().enumerate() {
            let col = get_col_f64(&df, vname)?;
            for (i, &v) in col.iter().enumerate() {
                y_mat[[i, j]] = v;
            }
        }
        let group_vals = get_col_f64(&df, &group_col)?;
        let mut gmap: std::collections::HashMap<i64, usize> = std::collections::HashMap::new();
        let mut gnext = 0usize;
        let groups: Vec<i64> = group_vals
            .iter()
            .map(|&v| {
                let key = v as i64;
                *gmap.entry(key).or_insert_with(|| {
                    let g = gnext;
                    gnext += 1;
                    g
                }) as i64
            })
            .collect();
        let helper = self.call_greeners_helper(
            "stats_helper",
            vec![
                self.matrix_value_table("y", &y_mat)?,
                Self::i64_list_value(&groups),
            ],
            HashMap::from([("op".to_string(), Value::Str("manova".into()))]),
        )?;
        let n_obs = Self::helper_i64(&helper, "n_obs")?;
        let n_groups = Self::helper_i64(&helper, "n_groups")?;
        let n_vars = Self::helper_i64(&helper, "n_vars")?;
        let wilks_lambda = Self::helper_f64(&helper, "wilks_lambda")?;
        let pillai_trace = Self::helper_f64(&helper, "pillai_trace")?;
        let summary = format!(
            "MANOVA(groups={n_groups}, vars={n_vars}, n={n_obs}), Wilks={wilks_lambda:.4}, Pillai={pillai_trace:.4}"
        );
        let test_names: Vec<String> = vec![
            "Wilks' Lambda".into(),
            "Pillai's trace".into(),
            "Hotelling-Lawley".into(),
            "Roy's largest root".into(),
        ];
        let f_values = Self::helper_vec_f64(&helper, "f_values")?;
        let p_values = Self::helper_vec_f64(&helper, "p_values")?;
        let fields = vec![
            (
                "fit".into(),
                model_expansion::fit_dict(&[
                    ("n_obs", Value::Int(n_obs)),
                    ("n_groups", Value::Int(n_groups)),
                    ("n_vars", Value::Int(n_vars)),
                    ("wilks_lambda", Value::Float(wilks_lambda)),
                    ("pillai_trace", Value::Float(pillai_trace)),
                    (
                        "hotelling_lawley",
                        Value::Float(Self::helper_f64(&helper, "hotelling_lawley")?),
                    ),
                    (
                        "roys_largest_root",
                        Value::Float(Self::helper_f64(&helper, "roys_largest_root")?),
                    ),
                ]),
            ),
            (
                "test_names".into(),
                Value::List(Arc::new(test_names.into_iter().map(Value::Str).collect())),
            ),
            (
                "f_values".into(),
                model_expansion::series_from_vec("f_values", &f_values),
            ),
            (
                "p_values".into(),
                model_expansion::series_from_vec("p_values", &p_values),
            ),
        ];
        Ok(model_expansion::model_result(
            Self::helper_str(&helper, "display")?,
            summary,
            "ManovaResult",
            fields,
        ))
    }
}
