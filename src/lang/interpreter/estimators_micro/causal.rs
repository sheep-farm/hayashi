use super::super::*;

impl Interpreter {
    #[cfg(feature = "greeners-causal")]
    pub(super) fn rd(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 3 {
            return Err(HayashiError::Runtime(
                "rd() requires arguments: formula, cutoff, df [, bw=..., poly=..., kernel=...]"
                    .into(),
            ));
        }
        let formula_ast = self.resolve_formula(&args[0])?;
        let cutoff = match self.eval_expr(&args[1])? {
            Value::Float(v) => v,
            Value::Int(v) => v as f64,
            _ => {
                return Err(HayashiError::Type(
                    "rd(): second argument must be cutoff (number)".into(),
                ))
            }
        };
        let df = match self.eval_expr(&args[2])? {
            Value::DataFrame(df) => df,
            _ => {
                return Err(HayashiError::Type(
                    "rd(): third argument must be DataFrame".into(),
                ))
            }
        };

        // Extract names directly from Hayashi formula AST
        let outcome_name = formula_ast.lhs.clone();
        let running_name = formula_ast
            .rhs
            .first()
            .and_then(|t| t.as_var().map(|s| s.to_string()))
            .ok_or_else(|| {
                HayashiError::Runtime(
                    "rd(): formula must have exactly one variable on the right side (running var)"
                        .into(),
                )
            })?;

        let y = df
            .get(&outcome_name)
            .map_err(|e| HayashiError::Runtime(e.to_string()))?
            .to_owned();
        let x = df
            .get(&running_name)
            .map_err(|e| HayashiError::Runtime(e.to_string()))?
            .to_owned();

        let _ = (y, x);
        let mut plugin_options = HashMap::new();
        for key in ["bw", "poly", "kernel"] {
            if let Some(value) = opt_map.get(key) {
                plugin_options.insert(key.to_string(), value.clone());
            }
        }
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::Str(outcome_name),
            Value::Str(running_name),
            Value::Float(cutoff),
        ];
        if let Some(value) = self.call_builtin_plugin("rd", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "rd: no plugin registered for builtin 'rd' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-causal")]
    pub(super) fn fuzzy_rd(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 4 {
            return Err(HayashiError::Runtime(
                "fuzzy_rd() requires arguments: formula, \"treatment\", cutoff, df [, bw=..., poly=...]"
                    .into(),
            ));
        }
        let formula_ast = self.resolve_formula(&args[0])?;
        let treatment_name = match self.eval_expr(&args[1])? {
            Value::Str(s) => s,
            _ => {
                return Err(HayashiError::Type(
                    "fuzzy_rd(): second argument must be the treatment column name (string)".into(),
                ))
            }
        };
        let cutoff = match self.eval_expr(&args[2])? {
            Value::Float(v) => v,
            Value::Int(v) => v as f64,
            _ => {
                return Err(HayashiError::Type(
                    "fuzzy_rd(): third argument must be cutoff (number)".into(),
                ))
            }
        };
        let df = match self.eval_expr(&args[3])? {
            Value::DataFrame(df) => df,
            _ => {
                return Err(HayashiError::Type(
                    "fuzzy_rd(): fourth argument must be DataFrame".into(),
                ))
            }
        };

        let outcome_name = formula_ast.lhs.clone();
        let running_name = formula_ast.rhs.first()
        .and_then(|t| t.as_var().map(|s| s.to_string()))
        .ok_or_else(|| HayashiError::Runtime(
            "fuzzy_rd(): formula must have exactly one variable on the right side (running var)".into()
        ))?;

        let y = df
            .get(&outcome_name)
            .map_err(|e| HayashiError::Runtime(e.to_string()))?
            .to_owned();
        let d = df
            .get(&treatment_name)
            .map_err(|e| HayashiError::Runtime(e.to_string()))?
            .to_owned();
        let x = df
            .get(&running_name)
            .map_err(|e| HayashiError::Runtime(e.to_string()))?
            .to_owned();

        let _ = (y, d, x);
        let mut plugin_options = HashMap::new();
        for key in ["bw", "poly", "kernel"] {
            if let Some(value) = opt_map.get(key) {
                plugin_options.insert(key.to_string(), value.clone());
            }
        }
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::Str(outcome_name),
            Value::Str(running_name),
            Value::Str(treatment_name),
            Value::Float(cutoff),
        ];
        if let Some(value) = self.call_builtin_plugin("fuzzy_rd", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "fuzzy_rd: no plugin registered for builtin 'fuzzy_rd' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-causal")]
    pub(super) fn psm(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 2 {
            return Err(HayashiError::Runtime(
                "psm() requires arguments: formula, df [, k=..., caliper=..., replace=..., boot=...]".into(),
            ));
        }
        let formula_ast = self.resolve_formula(&args[0])?;
        let df = match self.eval_expr(&args[1])? {
            Value::DataFrame(df) => df,
            _ => {
                return Err(HayashiError::Type(
                    "psm(): second argument must be DataFrame".into(),
                ))
            }
        };

        let outcome_name = formula_ast.lhs.clone();
        // First RHS = treatment; remaining = covariates
        let mut rhs_names: Vec<String> = formula_ast
            .rhs
            .iter()
            .filter_map(|t| t.as_var().map(|s| s.to_string()))
            .collect();
        if rhs_names.is_empty() {
            return Err(HayashiError::Runtime(
                "psm(): formula must have at least 'outcome ~ treatment'".into(),
            ));
        }
        let treatment_name = rhs_names.remove(0);
        let covariate_names = rhs_names;

        if covariate_names.is_empty() {
            return Err(HayashiError::Runtime(
                "psm(): provide at least one covariate: outcome ~ treatment + cov1 + ...".into(),
            ));
        }

        let y = df
            .get(&outcome_name)
            .map_err(|e| HayashiError::Runtime(e.to_string()))?
            .to_owned();
        let d = df
            .get(&treatment_name)
            .map_err(|e| HayashiError::Runtime(e.to_string()))?
            .to_owned();

        let x = {
            let owned_cols: Vec<ndarray::Array1<f64>> = covariate_names
                .iter()
                .map(|c| {
                    df.get(c)
                        .map(|a| a.to_owned())
                        .map_err(|e| HayashiError::Runtime(e.to_string()))
                })
                .collect::<Result<Vec<_>>>()?;
            let views: Vec<ndarray::ArrayView1<f64>> =
                owned_cols.iter().map(|a| a.view()).collect();
            ndarray::stack(ndarray::Axis(1), &views)
                .map_err(|e| HayashiError::Runtime(e.to_string()))?
        };

        let k = match opt_map.get("k") {
            Some(Value::Int(v)) => *v as usize,
            Some(Value::Float(v)) => *v as usize,
            None => 1,
            _ => return Err(HayashiError::Runtime("psm: k must be integer".into())),
        };
        let caliper: Option<f64> = match opt_map.get("caliper") {
            Some(Value::Float(v)) => Some(*v),
            Some(Value::Int(v)) => Some(*v as f64),
            None => None,
            _ => return Err(HayashiError::Runtime("psm: caliper must be numeric".into())),
        };
        let with_replacement = match opt_map.get("replace") {
            Some(Value::Bool(b)) => *b,
            None => false,
            _ => return Err(HayashiError::Runtime("psm: replace must be boolean".into())),
        };
        let n_boot = match opt_map.get("boot") {
            Some(Value::Int(v)) => *v as usize,
            Some(Value::Float(v)) => *v as usize,
            None => 200,
            _ => return Err(HayashiError::Runtime("psm: boot must be integer".into())),
        };

        let _ = (y, d, x, k, caliper, with_replacement, n_boot);
        let mut plugin_options = HashMap::new();
        for key in ["k", "caliper", "replace", "boot"] {
            if let Some(value) = opt_map.get(key) {
                plugin_options.insert(key.to_string(), value.clone());
            }
        }
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::Str(outcome_name),
            Value::Str(treatment_name),
            Value::List(Arc::new(
                covariate_names.into_iter().map(Value::Str).collect(),
            )),
        ];
        if let Some(value) = self.call_builtin_plugin("psm", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "psm: no plugin registered for builtin 'psm' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-causal")]
    pub(super) fn synth(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 4 {
            return Err(HayashiError::Runtime(
                "synth() requires arguments: outcome, treated_id, t0, df, id=col, time=col [, covs=[...]]"
                    .into(),
            ));
        }
        let outcome_col = match self.eval_expr(&args[0])? {
            Value::Str(s) => s,
            _ => {
                return Err(HayashiError::Type(
                    "synth(): first argument must be outcome column name (string)".into(),
                ))
            }
        };
        let treated_unit = match self.eval_expr(&args[1])? {
            Value::Str(s) => s,
            Value::Int(v) => v.to_string(),
            Value::Float(v) => (v as i64).to_string(),
            _ => {
                return Err(HayashiError::Type(
                    "synth(): second argument must be treated unit ID".into(),
                ))
            }
        };
        let t0 = match self.eval_expr(&args[2])? {
            Value::Float(v) => v,
            Value::Int(v) => v as f64,
            _ => {
                return Err(HayashiError::Type(
                    "synth(): third argument must be treatment start period (number)".into(),
                ))
            }
        };
        let df = match self.eval_expr(&args[3])? {
            Value::DataFrame(df) => df,
            _ => {
                return Err(HayashiError::Type(
                    "synth(): fourth argument must be DataFrame".into(),
                ))
            }
        };

        let id_col = match opt_map.get("id") {
            Some(Value::Str(s)) => s.clone(),
            _ => {
                return Err(HayashiError::Runtime(
                    "synth(): id=column option is required".into(),
                ))
            }
        };
        let time_col = match opt_map.get("time") {
            Some(Value::Str(s)) => s.clone(),
            _ => {
                return Err(HayashiError::Runtime(
                    "synth(): time=column option is required".into(),
                ))
            }
        };
        let cov_cols: Option<Vec<String>> = match opt_map.get("covs") {
            Some(Value::List(lst)) => Some(
                lst.iter()
                    .map(|v| match v {
                        Value::Str(s) => Ok(s.clone()),
                        _ => Err(HayashiError::Type(
                            "synth(): covs must be a list of strings".into(),
                        )),
                    })
                    .collect::<Result<Vec<_>>>()?,
            ),
            None => None,
            _ => return Err(HayashiError::Runtime("synth(): covs must be a list".into())),
        };

        let mut plugin_options = HashMap::new();
        plugin_options.insert("id".into(), Value::Str(id_col));
        plugin_options.insert("time".into(), Value::Str(time_col));
        if let Some(covs) = cov_cols {
            plugin_options.insert(
                "covs".into(),
                Value::List(Arc::new(covs.into_iter().map(Value::Str).collect())),
            );
        }
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::Str(outcome_col),
            Value::Str(treated_unit),
            Value::Float(t0),
        ];
        if let Some(value) = self.call_builtin_plugin("synth", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "synth: no plugin registered for builtin 'synth' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-causal")]
    pub(super) fn did(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 2 {
            return Err(HayashiError::Runtime(
                "did(outcome ~ treated + post, df) requires formula and DataFrame".into(),
            ));
        }
        let formula_ast = self.resolve_formula(&args[0])?;
        let df = match self.eval_expr(&args[1])? {
            Value::DataFrame(d) => d,
            _ => {
                return Err(HayashiError::Type(
                    "did(): second argument must be DataFrame".into(),
                ))
            }
        };
        // formula: outcome ~ treated_col + post_col
        let rhs_vars: Vec<String> = formula_ast
            .rhs
            .iter()
            .filter_map(|t| t.as_var().map(|s| s.to_string()))
            .collect();
        if rhs_vars.len() < 2 {
            return Err(HayashiError::Runtime(
                "did(): formula must have exactly 2 variables on RHS: treated + post".into(),
            ));
        }
        let mut plugin_options = HashMap::new();
        for key in ["cov", "cluster", "cluster2", "nw"] {
            if let Some(value) = opt_map.get(key) {
                plugin_options.insert(key.to_string(), value.clone());
            }
        }
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::Str(formula_ast.lhs),
            Value::Str(rhs_vars[0].clone()),
            Value::Str(rhs_vars[1].clone()),
        ];
        if let Some(value) = self.call_builtin_plugin("did", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "did: no plugin registered for builtin 'did' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(all(feature = "greeners-causal", feature = "greeners-ols"))]
    pub(super) fn eventstudy(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 2 {
            return Err(HayashiError::Runtime(
                "eventstudy(y ~ event_time + controls, df) requires formula and DataFrame".into(),
            ));
        }
        let formula_ast = self.resolve_formula(&args[0])?;
        let df = match self.eval_expr(&args[1])? {
            Value::DataFrame(d) => d,
            _ => {
                return Err(HayashiError::Type(
                    "eventstudy(): second argument must be DataFrame".into(),
                ))
            }
        };
        let rhs_vars: Vec<String> = formula_ast
            .rhs
            .iter()
            .filter_map(|t| t.as_var().map(|s| s.to_string()))
            .collect();
        if rhs_vars.is_empty() {
            return Err(HayashiError::Runtime(
                "eventstudy(): formula must have at least event_time on RHS".into(),
            ));
        }
        let event_col = rhs_vars[0].clone();
        let controls = rhs_vars[1..].to_vec();
        let mut plugin_options = HashMap::new();
        for key in [
            "ref", "min", "max", "cov", "cov_type", "cluster", "cluster2", "nw", "nw_lags",
        ] {
            if let Some(value) = opt_map.get(key) {
                plugin_options.insert(key.to_string(), value.clone());
            }
        }
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::Str(formula_ast.lhs),
            Value::Str(event_col),
            Value::List(Arc::new(controls.into_iter().map(Value::Str).collect())),
        ];
        if let Some(value) = self.call_builtin_plugin("eventstudy", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "eventstudy: no plugin registered for builtin 'eventstudy' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-causal")]
    pub(super) fn double_ml(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, _display) = self.prepare_formula(&formula_ast, &df)?;
        let independents = &g_formula.independents;
        if independents.len() < 2 {
            return Err(HayashiError::Runtime(
                "double_ml() requires y ~ d + x1 + x2 + ... (treatment + controls)".into(),
            ));
        }
        let d_var = independents[0].clone();
        let x_vars: Vec<String> = independents[1..].to_vec();
        let mut plugin_options = HashMap::new();
        for key in ["folds", "poly"] {
            if let Some(value) = opt_map.get(key) {
                plugin_options.insert(key.to_string(), value.clone());
            }
        }
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::Str(g_formula.dependent),
            Value::Str(d_var),
            Value::List(Arc::new(x_vars.into_iter().map(Value::Str).collect())),
        ];
        if let Some(value) = self.call_builtin_plugin("double_ml", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "double_ml: no plugin registered for builtin 'double_ml' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-causal")]
    pub(super) fn synthdid(
        &mut self,
        func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 3 {
            return Err(HayashiError::Runtime(
                "synthdid(df, y_var, treated_var, treatment_period)".into(),
            ));
        }
        let df_name = match &args[0] {
            Expr::Var(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "synthdid: first arg must be DataFrame".into(),
                ))
            }
        };
        let df = match self.env.get(&df_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => return Err(self.rt_err(format!("'{df_name}' is not a DataFrame"))),
        };
        let y_var = match &args[1] {
            Expr::Var(n) | Expr::Str(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "synthdid: y_var must be identifier".into(),
                ))
            }
        };
        let treated_var = match &args[2] {
            Expr::Var(n) | Expr::Str(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "synthdid: treated_var must be identifier".into(),
                ))
            }
        };
        let treatment_period = match &args[3] {
            Expr::Int(v) => *v,
            Expr::Float(v) => *v as i64,
            _ => {
                return Err(HayashiError::Type(
                    "synthdid: treatment_period must be integer".into(),
                ))
            }
        };
        let unit_col = match opt_map.get("unit") {
            Some(Value::Str(s)) => s.clone(),
            _ => {
                return Err(HayashiError::Runtime(format!(
                    "{func}() requires unit=\"column\" option"
                )))
            }
        };
        let period_col = match opt_map.get("period") {
            Some(Value::Str(s)) => s.clone(),
            _ => {
                return Err(HayashiError::Runtime(format!(
                    "{func}() requires period=\"column\" option"
                )))
            }
        };
        let mut plugin_options = HashMap::new();
        plugin_options.insert("unit".into(), Value::Str(unit_col));
        plugin_options.insert("period".into(), Value::Str(period_col));
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::Str(y_var),
            Value::Str(treated_var),
            Value::Int(treatment_period),
        ];
        if let Some(value) = self.call_builtin_plugin("synthdid", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "synthdid: no plugin registered for builtin 'synthdid' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-causal")]
    pub(super) fn cuped(
        &mut self,
        func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, _display) = self.prepare_formula(&formula_ast, &df)?;
        let treated_col = match opt_map.get("treated") {
            Some(Value::Str(s)) => s.clone(),
            _ => {
                return Err(HayashiError::Runtime(format!(
                    "{func}() requires treated=\"column\" option"
                )))
            }
        };
        let x_var = g_formula
            .independents
            .first()
            .ok_or_else(|| HayashiError::Runtime(format!("{func}: need at least 1 covariate")))?
            .clone();
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::Str(g_formula.dependent),
            Value::Str(x_var),
            Value::Str(treated_col),
        ];
        if let Some(value) = self.call_builtin_plugin("cuped", plugin_args, HashMap::new())? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "cuped: no plugin registered for builtin 'cuped' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-causal")]
    pub(super) fn dml_crossfit(
        &mut self,
        func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, _display) = self.prepare_formula(&formula_ast, &df)?;
        let y_var = g_formula.dependent.clone();
        let d_var = g_formula
            .independents
            .first()
            .ok_or_else(|| HayashiError::Runtime(format!("{func}: need treatment variable")))?
            .clone();
        let x_str = match opt_map.get("x") {
            Some(Value::Str(s)) => s.clone(),
            _ => {
                return Err(HayashiError::Runtime(format!(
                    "{func}() requires x=\"x1,x2\" option (confounders)"
                )))
            }
        };
        let x_vars: Vec<String> = x_str
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        let mut plugin_options = HashMap::new();
        if let Some(folds) = opt_map.get("folds") {
            plugin_options.insert("folds".into(), folds.clone());
        }
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::Str(y_var),
            Value::Str(d_var),
            Value::List(Arc::new(x_vars.into_iter().map(Value::Str).collect())),
        ];
        if let Some(value) =
            self.call_builtin_plugin("dml_crossfit", plugin_args, plugin_options)?
        {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "dml_crossfit: no plugin registered for builtin 'dml_crossfit' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(all(feature = "greeners-bayesian", feature = "greeners-causal"))]
    #[cfg(feature = "experimental")]
    pub(super) fn bsc(
        &mut self,
        func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 4 {
            return Err(HayashiError::Runtime(
                "bsc(df, y_var, control_vars, treatment_period [, prior=1.0])".into(),
            ));
        }
        let df_name = match &args[0] {
            Expr::Var(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "bsc: first arg must be DataFrame".into(),
                ))
            }
        };
        let df = match self.env.get(&df_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => return Err(self.rt_err(format!("'{df_name}' is not a DataFrame"))),
        };
        let y_var = match &args[1] {
            Expr::Var(n) | Expr::Str(n) => n.clone(),
            _ => return Err(HayashiError::Type("bsc: y_var must be identifier".into())),
        };
        let control_vars_str = match &args[2] {
            Expr::Str(s) => s.clone(),
            Expr::Var(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "bsc: control_vars must be string".into(),
                ))
            }
        };
        let treatment_period = match &args[3] {
            Expr::Int(v) => *v,
            Expr::Float(v) => *v as i64,
            _ => {
                return Err(HayashiError::Type(
                    "bsc: treatment_period must be integer".into(),
                ))
            }
        };
        let control_vars: Vec<String> = control_vars_str
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        let mut plugin_options = HashMap::new();
        if let Some(prior) = opt_map.get("prior") {
            plugin_options.insert("prior".into(), prior.clone());
        }
        let _ = func;
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::Str(y_var),
            Value::List(Arc::new(control_vars.into_iter().map(Value::Str).collect())),
            Value::Int(treatment_period),
        ];
        if let Some(value) = self.call_builtin_plugin("bsc", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "bsc: no plugin registered for builtin 'bsc' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-causal")]
    pub(super) fn causal_impact(
        &mut self,
        func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime(format!(
                "{func}() requires (df, y_var)"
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
        let controls_str = match opt_map.get("controls") {
            Some(Value::Str(s)) => s.clone(),
            _ => {
                return Err(HayashiError::Runtime(format!(
                    "{func}() requires controls=\"c1,c2\" option"
                )))
            }
        };
        let control_vars: Vec<String> = controls_str
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        let treatment_period = match opt_map.get("period") {
            Some(Value::Int(v)) => *v,
            Some(Value::Float(v)) => *v as i64,
            _ => {
                return Err(HayashiError::Runtime(format!(
                    "{func}() requires period=N option (treatment start index)"
                )))
            }
        };
        let mut plugin_options = HashMap::new();
        plugin_options.insert("period".into(), Value::Int(treatment_period));
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::Str(y_var),
            Value::List(Arc::new(control_vars.into_iter().map(Value::Str).collect())),
        ];
        if let Some(value) =
            self.call_builtin_plugin("causal_impact", plugin_args, plugin_options)?
        {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "causal_impact: no plugin registered for builtin 'causal_impact' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-causal")]
    pub(super) fn lpdid(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 2 {
            return Err(HayashiError::Runtime(
                "lpdid(outcome ~ unit + time + [treat_col], df [, options])".into(),
            ));
        }
        let formula_ast = self.resolve_formula(&args[0])?;
        let df = match self.eval_expr(&args[1])? {
            Value::DataFrame(d) => d,
            _ => {
                return Err(HayashiError::Type(
                    "lpdid(): second argument must be DataFrame".into(),
                ))
            }
        };

        let rhs_vars: Vec<String> = formula_ast
            .rhs
            .iter()
            .filter_map(|t| t.as_var().map(|s| s.to_string()))
            .collect();
        if rhs_vars.len() < 2 {
            return Err(HayashiError::Runtime(
                "lpdid(): formula must have at least outcome ~ unit + time".into(),
            ));
        }

        let outcome = &formula_ast.lhs;
        let unit = &rhs_vars[0];
        let time = &rhs_vars[1];

        let mut first_treat: Option<String> = rhs_vars.get(2).cloned();
        if let Some(Value::Str(s)) = opt_map.get("first_treat") {
            first_treat = Some(s.clone());
        }

        let mut treatment: Option<String> = None;
        if let Some(Value::Str(s)) = opt_map.get("treatment") {
            treatment = Some(s.clone());
        }

        if first_treat.is_none() && treatment.is_none() {
            return Err(HayashiError::Runtime(
                "lpdid(): provide a third formula term or the treatment/first_treat option".into(),
            ));
        }

        let covariates: Vec<String> = match opt_map.get("covariates") {
            Some(Value::List(lst)) => lst
                .iter()
                .filter_map(|v| match v {
                    Value::Str(s) => Some(s.clone()),
                    _ => None,
                })
                .collect(),
            Some(Value::Str(s)) => vec![s.clone()],
            None => Vec::new(),
            _ => {
                return Err(HayashiError::Runtime(
                    "lpdid(): covariates must be a list of strings".into(),
                ))
            }
        };

        let mut plugin_options = HashMap::new();
        if let Some(first) = &first_treat {
            plugin_options.insert("first_treat".into(), Value::Str(first.clone()));
        }
        if let Some(treat) = &treatment {
            plugin_options.insert("treatment".into(), Value::Str(treat.clone()));
        }
        if !covariates.is_empty() {
            plugin_options.insert(
                "covariates".into(),
                Value::List(Arc::new(
                    covariates.iter().cloned().map(Value::Str).collect(),
                )),
            );
        }
        for key in [
            "estimand",
            "base_period",
            "clean_control",
            "nonabsorbing",
            "effect_stabilization",
            "anticipation",
            "include_lagged_outcome_change",
            "n_lagged_outcome_changes",
            "lag_covariates",
            "fixed_composition",
            "control_pool",
            "switch_in",
            "max_pre",
            "max_post",
            "alpha",
            "inference",
            "n_bootstrap",
            "seed",
        ] {
            if let Some(value) = opt_map.get(key) {
                plugin_options.insert(key.to_string(), value.clone());
            }
        }
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::Str(outcome.clone()),
            Value::Str(unit.clone()),
            Value::Str(time.clone()),
        ];
        if let Some(value) = self.call_builtin_plugin("lpdid", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "lpdid: no plugin registered for builtin 'lpdid' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }
}
