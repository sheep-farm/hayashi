use super::super::*;

impl Interpreter {
    fn formula_plugin_model(
        &mut self,
        kind: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
        keys: &[&str],
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, display_names) = self.prepare_formula(&formula_ast, &df)?;
        let mut plugin_options = HashMap::new();
        for key in keys {
            if let Some(value) = opt_map.get(*key) {
                plugin_options.insert((*key).to_string(), value.clone());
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

    #[cfg(feature = "greeners-ols")]
    #[cfg(feature = "greeners-ols")]
    pub(super) fn rlm(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        self.formula_plugin_model(
            "rlm",
            args,
            opts,
            opt_map,
            &["norm", "cov", "cluster", "cluster2", "nw", "nw_lags"],
        )
    }

    #[cfg(feature = "greeners-glm")]
    pub(super) fn gee(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let id_col = match opt_map.get("id") {
            Some(Value::Str(s)) => s.clone(),
            None => {
                return Err(HayashiError::Runtime(
                    "gee() requires id=group_column option".into(),
                ))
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
        if let Some(value) = self.call_builtin_plugin("gee", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "gee: no plugin registered for builtin 'gee' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-bayesian")]
    #[cfg(feature = "greeners-bayesian")]
    pub(super) fn mixed(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if !matches!(opt_map.get("id"), Some(Value::Str(_))) {
            return match opt_map.get("id") {
                None => Err(HayashiError::Runtime(
                    "mixed() requires id=\"group_column\"".into(),
                )),
                _ => Err(HayashiError::Type("id= must be string".into())),
            };
        }
        self.formula_plugin_model("mixed", args, opts, opt_map, &["id", "re"])
    }

    #[cfg(feature = "greeners-ols")]
    #[cfg(feature = "greeners-ols")]
    pub(super) fn glsar(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        self.formula_plugin_model("glsar", args, opts, opt_map, &["ar", "lags", "iter"])
    }

    #[cfg(feature = "greeners-glm")]
    #[cfg(feature = "greeners-glm")]
    pub(super) fn betareg(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        self.formula_plugin_model("betareg", args, opts, opt_map, &["link"])
    }

    #[cfg(feature = "greeners-glm")]
    pub(super) fn glm(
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
            "family", "link", "alpha", "power", "cov", "cluster", "cluster2", "nw",
        ] {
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
        if let Some(value) = self.call_builtin_plugin("glm", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "glm: no plugin registered for builtin 'glm' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }
}
