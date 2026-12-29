use super::super::*;

impl Interpreter {
    #[cfg(feature = "greeners-survival")]
    pub(super) fn km(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 3 {
            return Err(HayashiError::Runtime(
                "km(time, event, df) requires 3 arguments".into(),
            ));
        }
        let time_name = match &args[0] {
            Expr::Var(v) | Expr::Str(v) => v.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "km(): first argument must be the time column name".into(),
                ))
            }
        };
        let event_name = match &args[1] {
            Expr::Var(v) | Expr::Str(v) => v.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "km(): second argument must be the event column name".into(),
                ))
            }
        };
        let df = match self.eval_expr(&args[2])? {
            Value::DataFrame(d) => d,
            _ => {
                return Err(HayashiError::Type(
                    "km(): third argument must be DataFrame".into(),
                ))
            }
        };
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::Str(time_name),
            Value::Str(event_name),
        ];
        if let Some(value) = self.call_builtin_plugin("km", plugin_args, HashMap::new())? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "km: no plugin registered for builtin 'km' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-survival")]
    pub(super) fn cox(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 2 {
            return Err(HayashiError::Runtime(
                "cox(time ~ x1 + x2, df, event=col) requires formula and DataFrame".into(),
            ));
        }
        let formula_ast = self.resolve_formula(&args[0])?;
        let df = match self.eval_expr(&args[1])? {
            Value::DataFrame(d) => d,
            _ => {
                return Err(HayashiError::Type(
                    "cox(): second argument must be DataFrame".into(),
                ))
            }
        };
        let event_col = match opt_map.get("event") {
            Some(Value::Str(s)) => s.clone(),
            None => {
                return Err(HayashiError::Runtime(
                    "cox() requires event=column option".into(),
                ))
            }
            _ => return Err(HayashiError::Type("event= must be string".into())),
        };
        let rhs_vars: Vec<String> = formula_ast
            .rhs
            .iter()
            .filter_map(|t| t.as_var().map(|s| s.to_string()))
            .collect();
        if rhs_vars.is_empty() {
            return Err(HayashiError::Runtime(
                "cox(): formula needs at least one covariate on RHS".into(),
            ));
        }
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::Str(formula_ast.lhs),
            Value::Str(event_col),
            Value::List(Arc::new(rhs_vars.into_iter().map(Value::Str).collect())),
        ];
        if let Some(value) = self.call_builtin_plugin("cox", plugin_args, HashMap::new())? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "cox: no plugin registered for builtin 'cox' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }
}
