use super::super::*;

impl Interpreter {
    #[cfg(feature = "greeners-ols")]
    pub(super) fn nls_exp(
        &mut self,
        func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, _display) = self.prepare_formula(&formula_ast, &df)?;
        let mut plugin_options = HashMap::new();
        for key in ["start", "max_iter", "tol"] {
            if let Some(value) = opt_map.get(key) {
                plugin_options.insert(key.to_string(), value.clone());
            }
        }
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::Str(g_formula.dependent),
            Value::List(Arc::new(
                g_formula.independents.into_iter().map(Value::Str).collect(),
            )),
        ];
        if let Some(value) = self.call_builtin_plugin(func, plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(format!(
            "{func}: no plugin registered for builtin '{func}' (register GreenersPlugin as 'greeners')"
        )))
    }
}
