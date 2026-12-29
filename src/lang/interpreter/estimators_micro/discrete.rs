use super::super::*;

impl Interpreter {
    #[cfg(feature = "greeners-glm")]
    fn binary_plugin(&mut self, kind: &str, args: &[Expr], opts: &[Opt]) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered_allow_no_intercept(args, opts)?;
        let (df, g_formula, display_names) =
            self.prepare_formula_allow_no_intercept(&formula_ast, &df)?;
        let mut plugin_options = HashMap::new();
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
        if let Some(value) = self.call_builtin_plugin(kind, plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(format!(
            "{kind}: no plugin registered for builtin '{kind}' (register GreenersPlugin as 'greeners')"
        )))
    }

    #[cfg(feature = "greeners-glm")]
    pub(super) fn logit(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        self.binary_plugin("logit", args, opts)
    }

    #[cfg(feature = "greeners-glm")]
    pub(super) fn probit(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        self.binary_plugin("probit", args, opts)
    }

    #[cfg(all(feature = "greeners-glm", feature = "greeners-ols"))]
    pub(super) fn heckman(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 3 {
            return Err(HayashiError::Runtime(
                "heckman() requires (outcome_formula, selection_formula, df)".into(),
            ));
        }
        let out_ast = self.resolve_formula_allow_no_intercept(&args[0])?;
        let sel_ast = self.resolve_formula_allow_no_intercept(&args[1])?;
        let df_name = match &args[2] {
            Expr::Var(name) => name.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "heckman(): third argument must be DataFrame name".into(),
                ))
            }
        };
        let df = match self.env.get(&df_name) {
            Some(Value::DataFrame(df)) => df.clone(),
            _ => {
                return Err(HayashiError::Runtime(format!(
                    "heckman: '{df_name}' is not a DataFrame"
                )))
            }
        };

        // Outcome equation
        let (df_out, g_out, out_display) =
            self.prepare_formula_allow_no_intercept(&out_ast, &df)?;
        let (y_vec_raw, x_out) = df_out
            .to_design_matrix(&g_out)
            .map_err(|e| HayashiError::Runtime(e.to_string()))?;
        let mut out_names = out_display;
        if g_out.intercept {
            out_names.insert(0, "_cons".to_string());
        }

        // Selection equation
        let (df_sel, g_sel, sel_display) =
            self.prepare_formula_allow_no_intercept(&sel_ast, &df)?;
        let (z_vec, x_sel) = df_sel
            .to_design_matrix(&g_sel)
            .map_err(|e| HayashiError::Runtime(e.to_string()))?;
        let mut sel_names = sel_display;
        if g_sel.intercept {
            sel_names.insert(0, "_cons".to_string());
        }

        // Heckman: y and x_out may contain NaN for unselected obs (z=0).
        // Replace NaN/Inf with 0.0 in those rows (values are not used in outcome equation).
        let y_vec = y_vec_raw.mapv(|v| if v.is_finite() { v } else { 0.0 });
        let x_out = x_out.mapv(|v| if v.is_finite() { v } else { 0.0 });

        let result = greeners::heckman::Heckman::fit(
            &y_vec,
            &x_out,
            &z_vec,
            &x_sel,
            Some(out_names),
            Some(sel_names),
        )
        .map_err(|e| HayashiError::Runtime(e.to_string()))?;

        Ok(Value::HeckmanResult(Arc::new(result)))
    }

    #[cfg(all(feature = "greeners-glm", feature = "greeners-ols"))]
    pub(super) fn tobit(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, _display) = self.prepare_formula(&formula_ast, &df)?;
        let (y_vec, x_mat) = df
            .to_design_matrix(&g_formula)
            .map_err(|e| HayashiError::Runtime(e.to_string()))?;
        let var_names = df
            .formula_var_names(&g_formula)
            .map_err(|e| HayashiError::Runtime(e.to_string()))?;
        let ll_limit = match opt_map.get("ll") {
            Some(Value::Float(v)) => *v,
            Some(Value::Int(v)) => *v as f64,
            None => 0.0,
            _ => return Err(HayashiError::Runtime("tobit(): ll must be numeric".into())),
        };
        let result = greeners::tobit::Tobit::fit(&y_vec, &x_mat, ll_limit, Some(var_names))
            .map_err(|e| HayashiError::Runtime(e.to_string()))?;
        Ok(Value::TobitResult(Arc::new(result)))
    }

    #[cfg(feature = "greeners-glm")]
    fn count_plugin(
        &mut self,
        kind: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, display_names) = self.prepare_formula(&formula_ast, &df)?;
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
        if let Some(value) = self.call_builtin_plugin(kind, plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(format!(
            "{kind}: no plugin registered for builtin '{kind}' (register GreenersPlugin as 'greeners')"
        )))
    }

    #[cfg(feature = "greeners-glm")]
    pub(super) fn poisson(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        self.count_plugin("poisson", args, opts, opt_map)
    }

    #[cfg(feature = "greeners-glm")]
    pub(super) fn nbreg(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        self.count_plugin("nbreg", args, opts, opt_map)
    }

    #[cfg(feature = "greeners-glm")]
    fn ordered_plugin(&mut self, kind: &str, args: &[Expr], opts: &[Opt]) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, display_names) = self.prepare_formula(&formula_ast, &df)?;
        let plugin_options = HashMap::from([(
            "terms".to_string(),
            Value::List(Arc::new(
                display_names.iter().cloned().map(Value::Str).collect(),
            )),
        )]);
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
        if let Some(value) = self.call_builtin_plugin(kind, plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(format!(
            "{kind}: no plugin registered for builtin '{kind}' (register GreenersPlugin as 'greeners')"
        )))
    }

    #[cfg(feature = "greeners-glm")]
    pub(super) fn ologit(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        self.ordered_plugin("ologit", args, opts)
    }

    #[cfg(feature = "greeners-glm")]
    pub(super) fn oprobit(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        self.ordered_plugin("oprobit", args, opts)
    }

    #[cfg(feature = "greeners-glm")]
    pub(super) fn mlogit(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, display_names) = self.prepare_formula(&formula_ast, &df)?;
        let mut plugin_options = HashMap::new();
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
        if let Some(value) = self.call_builtin_plugin("mlogit", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "mlogit: no plugin registered for builtin 'mlogit' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-glm")]
    pub(super) fn xtlogit(
        &mut self,
        func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let id_col = match opt_map.get("id") {
            Some(Value::Str(s)) => s.clone(),
            None => {
                return Err(HayashiError::Runtime(format!(
                    "{}() requires id=group_column option",
                    func
                )))
            }
            _ => return Err(HayashiError::Type("id= must be string".into())),
        };
        let (df, g_formula, display_names) = self.prepare_formula(&formula_ast, &df)?;
        let mut plugin_options = HashMap::new();
        for key in ["family", "corr"] {
            if let Some(value) = opt_map.get(key) {
                plugin_options.insert(key.to_string(), value.clone());
            }
        }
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
        if let Some(value) = self.call_builtin_plugin(func, plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(format!(
            "{func}: no plugin registered for builtin '{func}' (register GreenersPlugin as 'greeners')"
        )))
    }

    #[cfg(feature = "greeners-glm")]
    fn zero_inflated_plugin(
        &mut self,
        kind: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, display_names) = self.prepare_formula(&formula_ast, &df)?;
        let mut plugin_options = HashMap::new();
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
        if let Some(inflate) = opt_map.get("inflate") {
            plugin_options.insert("inflate".into(), inflate.clone());
        }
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
        if let Some(value) = self.call_builtin_plugin(kind, plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(format!(
            "{kind}: no plugin registered for builtin '{kind}' (register GreenersPlugin as 'greeners')"
        )))
    }

    #[cfg(feature = "greeners-glm")]
    pub(super) fn zip(
        &mut self,
        func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        self.zero_inflated_plugin(func, args, opts, opt_map)
    }
}
