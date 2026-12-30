use super::super::*;

impl Interpreter {
    #[cfg(feature = "greeners-ml")]
    pub(super) fn rf(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, display_names) = self.prepare_formula(&formula_ast, &df)?;
        let mut plugin_options = HashMap::new();
        plugin_options.insert(
            "terms".into(),
            Value::List(Arc::new(
                display_names.into_iter().map(Value::Str).collect(),
            )),
        );
        if let Some(value) = opt_map.get("trees") {
            plugin_options.insert("trees".into(), value.clone());
        }
        if let Some(value) = opt_map.get("depth") {
            plugin_options.insert("depth".into(), value.clone());
        }
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::Str(g_formula.dependent),
            Value::List(Arc::new(
                g_formula.independents.into_iter().map(Value::Str).collect(),
            )),
        ];
        if let Some(value) = self.call_builtin_plugin("rf", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "rf: no plugin registered for builtin 'rf' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-ml")]
    pub(super) fn gbm(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, display_names) = self.prepare_formula(&formula_ast, &df)?;
        let mut plugin_options = HashMap::new();
        plugin_options.insert(
            "terms".into(),
            Value::List(Arc::new(
                display_names.into_iter().map(Value::Str).collect(),
            )),
        );
        if let Some(value) = opt_map.get("trees") {
            plugin_options.insert("trees".into(), value.clone());
        }
        if let Some(value) = opt_map.get("lr") {
            plugin_options.insert("lr".into(), value.clone());
        }
        if let Some(value) = opt_map.get("depth") {
            plugin_options.insert("depth".into(), value.clone());
        }
        if let Some(value) = opt_map.get("subsample") {
            plugin_options.insert("subsample".into(), value.clone());
        }
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::Str(g_formula.dependent),
            Value::List(Arc::new(
                g_formula.independents.into_iter().map(Value::Str).collect(),
            )),
        ];
        if let Some(value) = self.call_builtin_plugin("gbm", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "gbm: no plugin registered for builtin 'gbm' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-ml")]
    pub(super) fn mlp(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, display_names) = self.prepare_formula(&formula_ast, &df)?;
        let mut plugin_options = HashMap::new();
        plugin_options.insert(
            "terms".into(),
            Value::List(Arc::new(
                display_names.into_iter().map(Value::Str).collect(),
            )),
        );
        if let Some(value) = opt_map.get("hidden") {
            plugin_options.insert("hidden".into(), value.clone());
        }
        if let Some(value) = opt_map.get("lr") {
            plugin_options.insert("lr".into(), value.clone());
        }
        if let Some(value) = opt_map.get("epochs") {
            plugin_options.insert("epochs".into(), value.clone());
        }
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::Str(g_formula.dependent),
            Value::List(Arc::new(
                g_formula.independents.into_iter().map(Value::Str).collect(),
            )),
        ];
        if let Some(value) = self.call_builtin_plugin("mlp", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "mlp: no plugin registered for builtin 'mlp' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-ml")]
    pub(super) fn qrf(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, display_names) = self.prepare_formula(&formula_ast, &df)?;
        let mut plugin_options = HashMap::new();
        plugin_options.insert(
            "terms".into(),
            Value::List(Arc::new(
                display_names.into_iter().map(Value::Str).collect(),
            )),
        );
        if let Some(value) = opt_map.get("quantiles") {
            plugin_options.insert("quantiles".into(), value.clone());
        }
        if let Some(value) = opt_map.get("trees") {
            plugin_options.insert("trees".into(), value.clone());
        }
        if let Some(value) = opt_map.get("depth") {
            plugin_options.insert("depth".into(), value.clone());
        }
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::Str(g_formula.dependent),
            Value::List(Arc::new(
                g_formula.independents.into_iter().map(Value::Str).collect(),
            )),
        ];
        if let Some(value) = self.call_builtin_plugin("qrf", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "qrf: no plugin registered for builtin 'qrf' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-ml")]
    pub(super) fn xgboost(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, display_names) = self.prepare_formula(&formula_ast, &df)?;
        let mut plugin_options = HashMap::new();
        plugin_options.insert(
            "terms".into(),
            Value::List(Arc::new(
                display_names.into_iter().map(Value::Str).collect(),
            )),
        );
        if let Some(value) = opt_map.get("trees") {
            plugin_options.insert("trees".into(), value.clone());
        }
        if let Some(value) = opt_map.get("lr") {
            plugin_options.insert("lr".into(), value.clone());
        }
        if let Some(value) = opt_map.get("depth") {
            plugin_options.insert("depth".into(), value.clone());
        }
        if let Some(value) = opt_map.get("lambda") {
            plugin_options.insert("lambda".into(), value.clone());
        }
        if let Some(value) = opt_map.get("alpha") {
            plugin_options.insert("alpha".into(), value.clone());
        }
        if let Some(value) = opt_map.get("gamma") {
            plugin_options.insert("gamma".into(), value.clone());
        }
        if let Some(value) = opt_map.get("subsample") {
            plugin_options.insert("subsample".into(), value.clone());
        }
        if let Some(value) = opt_map.get("colsample") {
            plugin_options.insert("colsample".into(), value.clone());
        }
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::Str(g_formula.dependent),
            Value::List(Arc::new(
                g_formula.independents.into_iter().map(Value::Str).collect(),
            )),
        ];
        if let Some(value) = self.call_builtin_plugin("xgboost", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "xgboost: no plugin registered for builtin 'xgboost' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(all(feature = "greeners-ml", feature = "greeners-timeseries"))]
    #[cfg(feature = "experimental")]
    pub(super) fn lstm(
        &mut self,
        func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime(format!(
                "{func}() requires (df, var)"
            )));
        }
        let df_name = match &args[0] {
            Expr::Var(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(format!(
                    "{func}: first arg must be DataFrame"
                )))
            }
        };
        let df = match self.env.get(&df_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => return Err(self.rt_err(format!("'{df_name}' is not a DataFrame"))),
        };
        let y_var = match &args[1] {
            Expr::Var(n) | Expr::Str(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(format!(
                    "{func}: var must be identifier"
                )))
            }
        };
        let mut plugin_options = HashMap::new();
        for key in ["hidden", "seqlen", "lr", "epochs", "forecast"] {
            if let Some(value) = opt_map.get(key) {
                plugin_options.insert(key.to_string(), value.clone());
            }
        }
        let plugin_args = vec![Value::DataFrame(df), Value::Str(y_var)];
        if let Some(value) = self.call_builtin_plugin("lstm", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "lstm: no plugin registered for builtin 'lstm' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(all(feature = "greeners-causal", feature = "greeners-ml"))]
    pub(super) fn causalforest(
        &mut self,
        func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, _display) = self.prepare_formula(&formula_ast, &df)?;
        let y_var = g_formula.dependent.clone();
        let t_var = g_formula
            .independents
            .first()
            .ok_or_else(|| HayashiError::Runtime(format!("{func}: need treatment variable")))?
            .clone();
        let x_str = match opt_map.get("x") {
            Some(Value::Str(s)) => s.clone(),
            _ => {
                return Err(HayashiError::Runtime(format!(
                    "{func}() requires x=\"x1,x2\" option (features)"
                )))
            }
        };
        let x_vars: Vec<String> = x_str
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        let mut plugin_options = HashMap::new();
        if let Some(value) = opt_map.get("trees") {
            plugin_options.insert("trees".into(), value.clone());
        }
        if let Some(value) = opt_map.get("depth") {
            plugin_options.insert("depth".into(), value.clone());
        }
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::Str(y_var),
            Value::Str(t_var),
            Value::List(Arc::new(x_vars.into_iter().map(Value::Str).collect())),
        ];
        if let Some(value) =
            self.call_builtin_plugin("causalforest", plugin_args, plugin_options)?
        {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "causalforest: no plugin registered for builtin 'causalforest' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(all(feature = "greeners-causal", feature = "greeners-ml"))]
    pub(super) fn grf(
        &mut self,
        func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, _display) = self.prepare_formula(&formula_ast, &df)?;
        let y_var = g_formula.dependent.clone();
        let t_var = g_formula
            .independents
            .first()
            .ok_or_else(|| HayashiError::Runtime(format!("{func}: need treatment variable")))?
            .clone();
        let x_str = match opt_map.get("x") {
            Some(Value::Str(s)) => s.clone(),
            _ => {
                return Err(HayashiError::Runtime(format!(
                    "{func}() requires x=\"x1,x2\" option (features)"
                )))
            }
        };
        let x_vars: Vec<String> = x_str
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        let mut plugin_options = HashMap::new();
        if let Some(value) = opt_map.get("trees") {
            plugin_options.insert("trees".into(), value.clone());
        }
        if let Some(value) = opt_map.get("depth") {
            plugin_options.insert("depth".into(), value.clone());
        }
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::Str(y_var),
            Value::Str(t_var),
            Value::List(Arc::new(x_vars.into_iter().map(Value::Str).collect())),
        ];
        if let Some(value) = self.call_builtin_plugin("grf", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "grf: no plugin registered for builtin 'grf' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(all(feature = "greeners-causal", feature = "greeners-ml"))]
    pub(super) fn conformal(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, display_names) = self.prepare_formula(&formula_ast, &df)?;
        let mut plugin_options = HashMap::new();
        for key in ["alpha", "calib"] {
            if let Some(value) = opt_map.get(key) {
                plugin_options.insert(key.to_string(), value.clone());
            }
        }
        plugin_options.insert(
            "terms".into(),
            Value::List(Arc::new(
                display_names.into_iter().map(Value::Str).collect(),
            )),
        );
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::Str(g_formula.dependent),
            Value::List(Arc::new(
                g_formula.independents.into_iter().map(Value::Str).collect(),
            )),
        ];
        if let Some(value) = self.call_builtin_plugin("conformal", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "conformal: no plugin registered for builtin 'conformal' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-ml")]
    #[cfg(feature = "experimental")]
    pub(super) fn transformer(
        &mut self,
        func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime(format!(
                "{func}() requires (df, var)"
            )));
        }
        let df_name = match &args[0] {
            Expr::Var(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(format!(
                    "{func}: first arg must be DataFrame"
                )))
            }
        };
        let df = match self.env.get(&df_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => return Err(self.rt_err(format!("'{df_name}' is not a DataFrame"))),
        };
        let y_var = match &args[1] {
            Expr::Var(n) | Expr::Str(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(format!(
                    "{func}: var must be identifier"
                )))
            }
        };
        let mut plugin_options = HashMap::new();
        for key in ["d_model", "seqlen", "lr", "epochs", "forecast"] {
            if let Some(value) = opt_map.get(key) {
                plugin_options.insert(key.to_string(), value.clone());
            }
        }
        let plugin_args = vec![Value::DataFrame(df), Value::Str(y_var)];
        if let Some(value) = self.call_builtin_plugin("transformer", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "transformer: no plugin registered for builtin 'transformer' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(all(feature = "greeners-causal", feature = "greeners-ml"))]
    pub(super) fn dr_learner(
        &mut self,
        func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, _display) = self.prepare_formula(&formula_ast, &df)?;
        let y_var = g_formula.dependent.clone();
        let t_var = g_formula
            .independents
            .first()
            .ok_or_else(|| HayashiError::Runtime(format!("{func}: need treatment variable")))?
            .clone();
        let x_str = match opt_map.get("x") {
            Some(Value::Str(s)) => s.clone(),
            _ => {
                return Err(HayashiError::Runtime(format!(
                    "{func}() requires x=\"x1,x2\" option (features)"
                )))
            }
        };
        let x_vars: Vec<String> = x_str
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        let mut plugin_options = HashMap::new();
        if let Some(value) = opt_map.get("folds") {
            plugin_options.insert("folds".into(), value.clone());
        }
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::Str(y_var),
            Value::Str(t_var),
            Value::List(Arc::new(x_vars.into_iter().map(Value::Str).collect())),
        ];
        if let Some(value) = self.call_builtin_plugin("dr_learner", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "dr_learner: no plugin registered for builtin 'dr_learner' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-ml")]
    pub(super) fn bart(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, _display) = self.prepare_formula(&formula_ast, &df)?;
        let mut plugin_options = HashMap::new();
        for key in ["trees", "depth", "iter", "burnin"] {
            if let Some(value) = opt_map.get(key) {
                plugin_options.insert(key.to_string(), value.clone());
            }
        }
        plugin_options.insert("intercept".into(), Value::Bool(g_formula.intercept));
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
        if let Some(value) = self.call_builtin_plugin("bart", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "bart: no plugin registered for builtin 'bart' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-ml")]
    pub(super) fn gp(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, _display) = self.prepare_formula(&formula_ast, &df)?;
        let plugin_options =
            HashMap::from([("intercept".to_string(), Value::Bool(g_formula.intercept))]);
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
        if let Some(value) = self.call_builtin_plugin("gp", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "gp: no plugin registered for builtin 'gp' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(all(feature = "greeners-causal", feature = "greeners-ml"))]
    pub(super) fn tmle(
        &mut self,
        func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, _display) = self.prepare_formula(&formula_ast, &df)?;
        let y_var = g_formula.dependent.clone();
        let t_var = g_formula
            .independents
            .first()
            .ok_or_else(|| HayashiError::Runtime(format!("{func}: need treatment variable")))?
            .clone();
        let w_str = match opt_map.get("w") {
            Some(Value::Str(s)) => s.clone(),
            _ => {
                return Err(HayashiError::Runtime(format!(
                    "{func}() requires w=\"x1,x2\" option (confounders)"
                )))
            }
        };
        let w_vars: Vec<String> = w_str
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::Str(y_var),
            Value::Str(t_var),
            Value::List(Arc::new(w_vars.into_iter().map(Value::Str).collect())),
        ];
        if let Some(value) = self.call_builtin_plugin("tmle", plugin_args, HashMap::new())? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "tmle: no plugin registered for builtin 'tmle' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-ml")]
    pub(super) fn orf(
        &mut self,
        func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, _display) = self.prepare_formula(&formula_ast, &df)?;
        let y_var = g_formula.dependent.clone();
        let t_var = g_formula
            .independents
            .first()
            .ok_or_else(|| HayashiError::Runtime(format!("{func}: need treatment variable")))?
            .clone();
        let x_str = match opt_map.get("x") {
            Some(Value::Str(s)) => s.clone(),
            _ => {
                return Err(HayashiError::Runtime(format!(
                    "{func}() requires x=\"x1,x2\" option (features)"
                )))
            }
        };
        let x_vars: Vec<String> = x_str
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        let w_str = match opt_map.get("w") {
            Some(Value::Str(s)) => s.clone(),
            _ => {
                return Err(HayashiError::Runtime(format!(
                    "{func}() requires w=\"c1,c2\" option (confounders)"
                )))
            }
        };
        let w_vars: Vec<String> = w_str
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        let mut plugin_options = HashMap::new();
        for key in ["trees", "depth"] {
            if let Some(value) = opt_map.get(key) {
                plugin_options.insert(key.to_string(), value.clone());
            }
        }
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::Str(y_var),
            Value::Str(t_var),
            Value::List(Arc::new(x_vars.into_iter().map(Value::Str).collect())),
            Value::List(Arc::new(w_vars.into_iter().map(Value::Str).collect())),
        ];
        if let Some(value) = self.call_builtin_plugin("orf", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "orf: no plugin registered for builtin 'orf' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(all(feature = "greeners-ml", feature = "greeners-timeseries"))]
    #[cfg(feature = "experimental")]
    pub(super) fn spectral(
        &mut self,
        func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime(format!("{func}() requires (df)")));
        }
        let df_name = match &args[0] {
            Expr::Var(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(format!(
                    "{func}: first arg must be DataFrame"
                )))
            }
        };
        let df = match self.env.get(&df_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => return Err(self.rt_err(format!("'{df_name}' is not a DataFrame"))),
        };
        let mut plugin_options = HashMap::new();
        for key in ["x", "k", "sigma"] {
            if let Some(value) = opt_map.get(key) {
                plugin_options.insert(key.to_string(), value.clone());
            }
        }
        let plugin_args = vec![Value::DataFrame(df)];
        if let Some(value) = self.call_builtin_plugin("spectral", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "spectral: no plugin registered for builtin 'spectral' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-ml")]
    pub(super) fn isotonic(
        &mut self,
        func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, _display) = self.prepare_formula(&formula_ast, &df)?;
        let y_var = g_formula.dependent.clone();
        let x_var = g_formula
            .independents
            .first()
            .cloned()
            .ok_or_else(|| HayashiError::Runtime(format!("{func}: need x variable")))?;
        let plugin_options = HashMap::from([(
            "decreasing".to_string(),
            Value::Bool(opt_map.get("decreasing").is_some()),
        )]);
        let plugin_args = vec![Value::DataFrame(df), Value::Str(y_var), Value::Str(x_var)];
        if let Some(value) = self.call_builtin_plugin("isotonic", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "isotonic: no plugin registered for builtin 'isotonic' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(all(feature = "greeners-imputation", feature = "greeners-ml"))]
    pub(super) fn mice_chained(
        &mut self,
        func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime(format!("{func}() requires (df)")));
        }
        let df_name = match &args[0] {
            Expr::Var(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(format!(
                    "{func}: first arg must be DataFrame"
                )))
            }
        };
        let df = match self.env.get(&df_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => return Err(self.rt_err(format!("'{df_name}' is not a DataFrame"))),
        };
        let vars_str = match opt_map.get("vars") {
            Some(Value::Str(s)) => s.clone(),
            _ => {
                return Err(HayashiError::Runtime(format!(
                    "{func}() requires vars=\"x1,x2\" option"
                )))
            }
        };
        let var_names: Vec<String> = vars_str
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        let mut plugin_options = HashMap::new();
        for key in ["m", "iter"] {
            if let Some(value) = opt_map.get(key) {
                plugin_options.insert(key.to_string(), value.clone());
            }
        }
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::List(Arc::new(var_names.into_iter().map(Value::Str).collect())),
        ];
        if let Some(value) =
            self.call_builtin_plugin("mice_chained", plugin_args, plugin_options)?
        {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "mice_chained: no plugin registered for builtin 'mice_chained' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-ml")]
    pub(super) fn kmeans(
        &mut self,
        func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime(format!("{func}() requires (df)")));
        }
        let df_name = match &args[0] {
            Expr::Var(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(format!(
                    "{func}: first arg must be DataFrame"
                )))
            }
        };
        let df = match self.env.get(&df_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => return Err(self.rt_err(format!("'{df_name}' is not a DataFrame"))),
        };
        let x_str = match opt_map.get("x") {
            Some(Value::Str(s)) => s.clone(),
            _ => {
                return Err(HayashiError::Runtime(format!(
                    "{func}() requires x=\"x1,x2\" option (features)"
                )))
            }
        };
        let k = match opt_map.get("k") {
            Some(Value::Int(v)) => *v,
            Some(Value::Float(v)) => *v as i64,
            _ => {
                return Err(HayashiError::Runtime(format!(
                    "{func}() requires k=N option (number of clusters)"
                )))
            }
        };
        let mut plugin_options = HashMap::from([
            ("x".to_string(), Value::Str(x_str)),
            ("k".to_string(), Value::Int(k)),
        ]);
        for key in ["iter", "tol"] {
            if let Some(value) = opt_map.get(key) {
                plugin_options.insert(key.to_string(), value.clone());
            }
        }
        let plugin_args = vec![Value::DataFrame(df)];
        if let Some(value) = self.call_builtin_plugin("kmeans", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "kmeans: no plugin registered for builtin 'kmeans' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-ml")]
    pub(super) fn dbscan(
        &mut self,
        func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime(format!("{func}() requires (df)")));
        }
        let df_name = match &args[0] {
            Expr::Var(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(format!(
                    "{func}: first arg must be DataFrame"
                )))
            }
        };
        let df = match self.env.get(&df_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => return Err(self.rt_err(format!("'{df_name}' is not a DataFrame"))),
        };
        let x_str = match opt_map.get("x") {
            Some(Value::Str(s)) => s.clone(),
            _ => {
                return Err(HayashiError::Runtime(format!(
                    "{func}() requires x=\"x1,x2\" option (features)"
                )))
            }
        };
        let eps = match opt_map.get("eps") {
            Some(Value::Float(v)) => *v,
            Some(Value::Int(v)) => *v as f64,
            _ => {
                return Err(HayashiError::Runtime(format!(
                    "{func}() requires eps=N option (neighborhood radius)"
                )))
            }
        };
        let min_pts = match opt_map.get("minpts") {
            Some(Value::Int(v)) => *v,
            Some(Value::Float(v)) => *v as i64,
            _ => {
                return Err(HayashiError::Runtime(format!(
                    "{func}() requires minpts=N option (min points)"
                )))
            }
        };
        let plugin_options = HashMap::from([
            ("x".to_string(), Value::Str(x_str)),
            ("eps".to_string(), Value::Float(eps)),
            ("minpts".to_string(), Value::Int(min_pts)),
        ]);
        let plugin_args = vec![Value::DataFrame(df)];
        if let Some(value) = self.call_builtin_plugin("dbscan", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "dbscan: no plugin registered for builtin 'dbscan' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-ml")]
    pub(super) fn gmm_clust(
        &mut self,
        func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime(format!("{func}() requires (df)")));
        }
        let df_name = match &args[0] {
            Expr::Var(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(format!(
                    "{func}: first arg must be DataFrame"
                )))
            }
        };
        let df = match self.env.get(&df_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => return Err(self.rt_err(format!("'{df_name}' is not a DataFrame"))),
        };
        let x_str = match opt_map.get("x") {
            Some(Value::Str(s)) => s.clone(),
            _ => {
                return Err(HayashiError::Runtime(format!(
                    "{func}() requires x=\"x1,x2\" option (features)"
                )))
            }
        };
        let k = match opt_map.get("k") {
            Some(Value::Int(v)) => *v,
            Some(Value::Float(v)) => *v as i64,
            _ => {
                return Err(HayashiError::Runtime(format!(
                    "{func}() requires k=N option (number of clusters)"
                )))
            }
        };
        let mut plugin_options = HashMap::from([
            ("x".to_string(), Value::Str(x_str)),
            ("k".to_string(), Value::Int(k)),
        ]);
        for key in ["iter", "tol"] {
            if let Some(value) = opt_map.get(key) {
                plugin_options.insert(key.to_string(), value.clone());
            }
        }
        let plugin_args = vec![Value::DataFrame(df)];
        if let Some(value) = self.call_builtin_plugin("gmm_clust", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "gmm_clust: no plugin registered for builtin 'gmm_clust' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-ml")]
    pub(super) fn reg_path(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, display_names) = self.prepare_formula(&formula_ast, &df)?;
        let mut plugin_options = HashMap::new();
        plugin_options.insert(
            "terms".into(),
            Value::List(Arc::new(
                display_names.into_iter().map(Value::Str).collect(),
            )),
        );
        if let Some(value) = opt_map.get("type") {
            plugin_options.insert("type".into(), value.clone());
        }
        if let Some(value) = opt_map.get("alpha") {
            plugin_options.insert("alpha".into(), value.clone());
        }
        if let Some(value) = opt_map.get("nlambda") {
            plugin_options.insert("nlambda".into(), value.clone());
        }
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::Str(g_formula.dependent),
            Value::List(Arc::new(
                g_formula.independents.into_iter().map(Value::Str).collect(),
            )),
        ];
        if let Some(value) = self.call_builtin_plugin("reg_path", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "reg_path: no plugin registered for builtin 'reg_path' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-ml")]
    pub(super) fn qrf_inf(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, display_names) = self.prepare_formula(&formula_ast, &df)?;
        let mut plugin_options = HashMap::new();
        plugin_options.insert(
            "terms".into(),
            Value::List(Arc::new(
                display_names.into_iter().map(Value::Str).collect(),
            )),
        );
        if let Some(value) = opt_map.get("q") {
            plugin_options.insert("q".into(), value.clone());
        }
        if let Some(value) = opt_map.get("boot") {
            plugin_options.insert("boot".into(), value.clone());
        }
        if let Some(value) = opt_map.get("trees") {
            plugin_options.insert("trees".into(), value.clone());
        }
        if let Some(value) = opt_map.get("depth") {
            plugin_options.insert("depth".into(), value.clone());
        }
        if let Some(value) = opt_map.get("conf") {
            plugin_options.insert("conf".into(), value.clone());
        }
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::Str(g_formula.dependent),
            Value::List(Arc::new(
                g_formula.independents.into_iter().map(Value::Str).collect(),
            )),
        ];
        if let Some(value) = self.call_builtin_plugin("qrf_inf", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "qrf_inf: no plugin registered for builtin 'qrf_inf' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-ml")]
    pub(super) fn hclust(
        &mut self,
        func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime(format!("{func}() requires (df)")));
        }
        let df_name = match &args[0] {
            Expr::Var(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(format!(
                    "{func}: first arg must be DataFrame"
                )))
            }
        };
        let df = match self.env.get(&df_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => return Err(self.rt_err(format!("'{df_name}' is not a DataFrame"))),
        };
        let mut plugin_options = HashMap::new();
        for key in ["x", "linkage", "cut"] {
            if let Some(value) = opt_map.get(key) {
                plugin_options.insert(key.to_string(), value.clone());
            }
        }
        let plugin_args = vec![Value::DataFrame(df)];
        if let Some(value) = self.call_builtin_plugin("hclust", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "hclust: no plugin registered for builtin 'hclust' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-ml")]
    pub(super) fn tsne(
        &mut self,
        func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime(format!("{func}() requires (df)")));
        }
        let df_name = match &args[0] {
            Expr::Var(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(format!(
                    "{func}: first arg must be DataFrame"
                )))
            }
        };
        let df = match self.env.get(&df_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => return Err(self.rt_err(format!("'{df_name}' is not a DataFrame"))),
        };
        if !matches!(opt_map.get("x"), Some(Value::Str(_))) {
            return Err(HayashiError::Runtime(format!(
                "{func}() requires x=\"x1,x2\" option (features)"
            )));
        }
        let mut plugin_options = HashMap::new();
        if let Some(value) = opt_map.get("x") {
            plugin_options.insert("x".into(), value.clone());
        }
        if let Some(value) = opt_map.get("perplexity") {
            plugin_options.insert("perplexity".into(), value.clone());
        }
        if let Some(value) = opt_map.get("iter") {
            plugin_options.insert("iter".into(), value.clone());
        }
        if let Some(value) = opt_map.get("lr") {
            plugin_options.insert("lr".into(), value.clone());
        }
        let plugin_args = vec![Value::DataFrame(df)];
        if let Some(value) = self.call_builtin_plugin("tsne", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "tsne: no plugin registered for builtin 'tsne' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-ml")]
    pub(super) fn umap(
        &mut self,
        func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime(format!("{func}() requires (df)")));
        }
        let df_name = match &args[0] {
            Expr::Var(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(format!(
                    "{func}: first arg must be DataFrame"
                )))
            }
        };
        let df = match self.env.get(&df_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => return Err(self.rt_err(format!("'{df_name}' is not a DataFrame"))),
        };
        if !matches!(opt_map.get("x"), Some(Value::Str(_))) {
            return Err(HayashiError::Runtime(format!(
                "{func}() requires x=\"x1,x2\" option (features)"
            )));
        }
        let mut plugin_options = HashMap::new();
        if let Some(value) = opt_map.get("x") {
            plugin_options.insert("x".into(), value.clone());
        }
        if let Some(value) = opt_map.get("neighbors") {
            plugin_options.insert("neighbors".into(), value.clone());
        }
        if let Some(value) = opt_map.get("iter") {
            plugin_options.insert("iter".into(), value.clone());
        }
        let plugin_args = vec![Value::DataFrame(df)];
        if let Some(value) = self.call_builtin_plugin("umap", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "umap: no plugin registered for builtin 'umap' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-ml")]
    pub(super) fn biplot(
        &mut self,
        func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime(format!("{func}() requires (df)")));
        }
        let df_name = match &args[0] {
            Expr::Var(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(format!(
                    "{func}: first arg must be DataFrame"
                )))
            }
        };
        let df = match self.env.get(&df_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => return Err(self.rt_err(format!("'{df_name}' is not a DataFrame"))),
        };
        if !matches!(opt_map.get("x"), Some(Value::Str(_))) {
            return Err(HayashiError::Runtime(format!(
                "{func}() requires x=\"x1,x2\" option (features)"
            )));
        }
        let mut plugin_options = HashMap::new();
        if let Some(value) = opt_map.get("x") {
            plugin_options.insert("x".into(), value.clone());
        }
        if let Some(value) = opt_map.get("type") {
            plugin_options.insert("type".into(), value.clone());
        }
        let plugin_args = vec![Value::DataFrame(df)];
        if let Some(value) = self.call_builtin_plugin("biplot", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "biplot: no plugin registered for builtin 'biplot' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-ml")]
    pub(super) fn lowess(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 3 {
            return Err(HayashiError::Runtime(
                "lowess(df, y_var, x_var, frac=0.67, it=3)".into(),
            ));
        }
        let df_name = match &args[0] {
            Expr::Var(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "lowess: first argument must be a DataFrame".into(),
                ))
            }
        };
        let df = match self.env.get(&df_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => return Err(self.rt_err(format!("'{df_name}' is not a DataFrame"))),
        };
        let y_name = match &args[1] {
            Expr::Var(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "lowess: second argument must be y column name".into(),
                ))
            }
        };
        let x_name = match &args[2] {
            Expr::Var(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "lowess: third argument must be x column name".into(),
                ))
            }
        };
        let mut plugin_options = HashMap::new();
        for key in ["frac", "it"] {
            if let Some(value) = opt_map.get(key) {
                plugin_options.insert(key.to_string(), value.clone());
            }
        }
        let plugin_args = vec![Value::DataFrame(df), Value::Str(y_name), Value::Str(x_name)];
        if let Some(value) = self.call_builtin_plugin("lowess", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "lowess: no plugin registered for builtin 'lowess' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-ml")]
    pub(super) fn kde(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 2 {
            return Err(HayashiError::Runtime(
                "kde(df, var, bw=auto, kernel=gaussian)".into(),
            ));
        }
        let df_name = match &args[0] {
            Expr::Var(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "kde: first argument must be a DataFrame".into(),
                ))
            }
        };
        let df = match self.env.get(&df_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => return Err(self.rt_err(format!("'{df_name}' is not a DataFrame"))),
        };
        let var_name = match &args[1] {
            Expr::Var(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "kde: second argument must be column name".into(),
                ))
            }
        };
        let mut plugin_options = HashMap::new();
        for key in ["bw", "kernel"] {
            if let Some(value) = opt_map.get(key) {
                plugin_options.insert(key.to_string(), value.clone());
            }
        }
        let plugin_args = vec![Value::DataFrame(df), Value::Str(var_name)];
        if let Some(value) = self.call_builtin_plugin("kde", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "kde: no plugin registered for builtin 'kde' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-ml")]
    pub(super) fn pca(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 2 {
            return Err(HayashiError::Runtime("pca(df, x1, x2, ...)".into()));
        }
        let df = match self.eval_expr(&args[0])? {
            Value::DataFrame(d) => d,
            _ => {
                return Err(HayashiError::Type(
                    "pca: first argument must be a DataFrame".into(),
                ))
            }
        };
        let var_names = self.resolve_var_list(&args[1..], &df)?;
        let mut plugin_options = HashMap::new();
        if let Some(value) = opt_map.get("n") {
            plugin_options.insert("n".into(), value.clone());
        }
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::List(Arc::new(var_names.into_iter().map(Value::Str).collect())),
        ];
        if let Some(value) = self.call_builtin_plugin("pca", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "pca: no plugin registered for builtin 'pca' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-ml")]
    pub(super) fn factor(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 2 {
            return Err(HayashiError::Runtime("factor(df, x1, x2, ...)".into()));
        }
        let df = match self.eval_expr(&args[0])? {
            Value::DataFrame(d) => d,
            _ => {
                return Err(HayashiError::Type(
                    "factor: first argument must be a DataFrame".into(),
                ))
            }
        };
        let var_names = self.resolve_var_list(&args[1..], &df)?;
        let mut plugin_options = HashMap::new();
        if let Some(value) = opt_map.get("n") {
            plugin_options.insert("n".into(), value.clone());
        }
        if let Some(value) = opt_map.get("rotation") {
            plugin_options.insert("rotation".into(), value.clone());
        }
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::List(Arc::new(var_names.into_iter().map(Value::Str).collect())),
        ];
        if let Some(value) = self.call_builtin_plugin("factor", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "factor: no plugin registered for builtin 'factor' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }
}
