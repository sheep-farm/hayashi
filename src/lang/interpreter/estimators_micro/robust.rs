use super::super::helpers::*;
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
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, _display) = self.prepare_formula(&formula_ast, &df)?;

        // id= required: group column
        let id_col = match opt_map.get("id") {
            Some(Value::Str(s)) => s.clone(),
            None => {
                return Err(HayashiError::Runtime(
                    "mixed() requires id=\"group_column\"".into(),
                ))
            }
            _ => return Err(HayashiError::Type("id= must be string".into())),
        };

        // re= optional: list of variables with random slope effect
        // Se omitido, modelo de random intercept apenas (re = [1])
        let re_vars: Vec<String> = match opt_map.get("re") {
            Some(Value::List(lst)) => lst
                .iter()
                .map(|v| match v {
                    Value::Str(s) => Ok(s.clone()),
                    _ => Err(HayashiError::Type("re= must be a list of strings".into())),
                })
                .collect::<Result<_>>()?,
            None => vec![],
            _ => return Err(HayashiError::Type("re= must be a list of strings".into())),
        };

        let (y_vec, x_fixed) = df
            .to_design_matrix(&g_formula)
            .map_err(|e| HayashiError::Runtime(e.to_string()))?;
        let var_names = df
            .formula_var_names(&g_formula)
            .map_err(|e| HayashiError::Runtime(e.to_string()))?;

        // Convert id to group indices
        let id_vals = get_col_f64(&df, &id_col)?;
        let mut id_map: std::collections::HashMap<i64, usize> = std::collections::HashMap::new();
        let mut next_id = 0usize;
        let groups: ndarray::Array1<usize> = id_vals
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

        // Build x_random: intercept + specified slopes
        let n = df.n_rows();
        let q = re_vars.len() + 1; // +1 para random intercept
        let mut x_random = ndarray::Array2::<f64>::ones((n, q));
        for (j, name) in re_vars.iter().enumerate() {
            x_random.column_mut(j + 1).assign(&get_col_f64(&df, name)?);
        }

        let result = greeners::MixedLM::fit_with_names(
            &y_vec,
            &x_fixed,
            &groups,
            &x_random,
            Some(var_names),
        )
        .map_err(|e| HayashiError::Runtime(e.to_string()))?;
        Ok(Value::MixedResult(Arc::new(result)))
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
