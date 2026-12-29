use super::*;

impl Interpreter {
    /// `rolling` / `rols` — OLS with rolling window.
    #[cfg(feature = "greeners-ols")]
    pub(super) fn eval_rolling(
        &mut self,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, display_names) = self.prepare_formula(&formula_ast, &df)?;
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
        if let Some(value) = self.call_builtin_plugin("rolling", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "rolling: no plugin registered for builtin 'rolling' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    /// `recursive` / `recols` — recursive OLS (Kalman).
    #[cfg(feature = "greeners-ols")]
    pub(super) fn eval_recursive(
        &mut self,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, display_names) = self.prepare_formula(&formula_ast, &df)?;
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
        if let Some(value) = self.call_builtin_plugin("recursive", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "recursive: no plugin registered for builtin 'recursive' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }
}
