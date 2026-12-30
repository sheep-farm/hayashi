use super::*;
use std::sync::Arc;

impl Interpreter {
    pub(crate) fn eval_call(&mut self, func: &str, args: &[Expr], opts: &[Opt]) -> Result<Value> {
        if let Some(pos) = func.find("::") {
            let ns = &func[..pos];
            let member = &func[pos + 2..];
            if self.plugins.contains_key(ns) {
                let mut evaluated_args = Vec::new();
                for arg in args {
                    evaluated_args.push(self.eval_expr(arg)?);
                }
                let mut plugin_options = HashMap::new();
                for opt in opts {
                    let value = self.eval_expr(&opt.value).or_else(|error| {
                        if let Expr::Var(name) = &opt.value {
                            Ok(Value::Str(name.clone()))
                        } else {
                            Err(error)
                        }
                    })?;
                    plugin_options.insert(opt.name.clone(), value);
                }
                // Injeta __seed__ como argumento extra quando set_seed() foi chamado.
                // Plugins que declaram `seed: Option<Seed>` como último parâmetro
                // receberão a semente; os demais ignoram o argumento extra silenciosamente.
                if let Some(s) = self.rng_seed {
                    evaluated_args.push(Value::Int(s as i64));
                }
                let mut plugin = self
                    .plugins
                    .remove(ns)
                    .expect("plugin namespace verified by contains_key but missing on remove");
                let res = plugin
                    .call_with_options(member, &evaluated_args, &plugin_options)
                    .map_err(|e| HayashiError::Runtime(format!("plugin '{ns}' error: {e}")));
                self.plugins.insert(ns.to_string(), plugin);
                return res;
            }
        }

        let is_mutate = func == "mutate" || func == "generate";
        let opt_map: HashMap<String, Value> = opts
            .iter()
            .filter(|o| o.name != "if" && o.name != "dydx" && !is_mutate)
            .map(|o| {
                let val = self.eval_expr(&o.value).or_else(|e| {
                    if let Expr::Var(name) = &o.value {
                        Ok(Value::Str(name.clone()))
                    } else {
                        Err(e)
                    }
                })?;
                Ok((o.name.clone(), val))
            })
            .collect::<Result<_>>()?;

        macro_rules! try_group {
            ($m:ident) => {
                if let Some(v) = self.$m(func, args, opts, &opt_map)? {
                    return Ok(v);
                }
            };
        }
        try_group!(eval_call_visualization);
        try_group!(eval_call_data_manipulation);
        try_group!(eval_call_descriptive_lang);
        try_group!(eval_call_builtins);
        if let Some(v) = self.call_extensions(func, args, opts, &opt_map)? {
            return Ok(v);
        }

        // ── User-defined function ───────────────────────────────────────
        let other = func;
        {
            // scalar math: sqrt(4), ln(2.7), abs(-3), etc.
            if args.len() == 1 {
                if let Ok(v) = self.eval_expr(&args[0]) {
                    let x = match &v {
                        Value::Float(f) => Some(*f),
                        Value::Int(i) => Some(*i as f64),
                        _ => None,
                    };
                    if let Some(x) = x {
                        if let Ok(result) = self.call_transform_plugin(
                            "apply",
                            vec![Value::Str(other.to_string()), Self::f64_value_list(&[x])],
                        ) {
                            if let Ok(values) = Self::transform_f64_vec(&result) {
                                if let Some(value) = values.first() {
                                    return Ok(Value::Float(*value));
                                }
                            }
                        }
                    }
                }
            } else if args.len() == 2 {
                if let (Ok(va), Ok(vb)) = (self.eval_expr(&args[0]), self.eval_expr(&args[1])) {
                    let xa = match &va {
                        Value::Float(f) => Some(*f),
                        Value::Int(i) => Some(*i as f64),
                        _ => None,
                    };
                    let xb = match &vb {
                        Value::Float(f) => Some(*f),
                        Value::Int(i) => Some(*i as f64),
                        _ => None,
                    };
                    if let (Some(a), Some(b)) = (xa, xb) {
                        if let Ok(result) = self.call_transform_plugin(
                            "apply2",
                            vec![
                                Value::Str(other.to_string()),
                                Self::f64_value_list(&[a]),
                                Self::f64_value_list(&[b]),
                            ],
                        ) {
                            if let Ok(values) = Self::transform_f64_vec(&result) {
                                if let Some(value) = values.first() {
                                    return Ok(Value::Float(*value));
                                }
                            }
                        }
                    }
                }
            }

            let user_fn = match self.env.get(other).cloned() {
                Some(Value::UserFn(f)) => f,
                _ => {
                    if let Some(value) =
                        self.try_call_using_namespace(other, args, opts, &opt_map)?
                    {
                        return Ok(value);
                    }
                    let mut known = self.env.all_names();
                    known.extend(BUILTIN_NAMES.iter().map(|s| s.to_string()));
                    known.extend(
                        self.extension_builtin_names()
                            .into_iter()
                            .map(|s| s.to_string()),
                    );
                    let hint = Self::suggest(other, &known)
                        .map(|s| format!(" — did you mean '{s}'?"))
                        .unwrap_or_default();
                    return Err(self.rt_err(format!("undefined function '{other}'{hint}")));
                }
            };

            if args.len() > user_fn.params.len() {
                return Err(HayashiError::Runtime(format!(
                    "fn '{other}': expected at most {} argument(s), got {}",
                    user_fn.params.len(),
                    args.len()
                )));
            }

            // Evaluate arguments before mutating env
            let arg_vals: Vec<Value> = args
                .iter()
                .map(|e| self.eval_expr(e))
                .collect::<Result<_>>()?;

            let call_scope_depth = self.env.scope_count();
            self.call_stack
                .push((other.to_string(), self.current_line, call_scope_depth));
            self.env.push_scope();
            for (param, val) in user_fn.params.iter().zip(arg_vals.iter()) {
                self.env.declare_const(param, val.clone());
            }
            for i in arg_vals.len()..user_fn.params.len() {
                let param = &user_fn.params[i];
                let val = if let Some(default_expr) = &user_fn.defaults[i] {
                    self.eval_expr(default_expr)?
                } else {
                    return Err(HayashiError::Runtime(format!(
                        "fn '{other}': missing required argument '{param}'"
                    )));
                };
                self.env.declare_const(param, val);
            }

            let body = user_fn.body.clone();
            let mut exec_err: Option<HayashiError> = None;
            for s in &body {
                match self.exec(s) {
                    Ok(()) => {}
                    Err(HayashiError::Return) => break,
                    Err(HayashiError::Break | HayashiError::Continue) => {
                        exec_err = Some(HayashiError::Runtime(
                            "break/continue outside of a loop".into(),
                        ));
                        break;
                    }
                    Err(e) => {
                        exec_err = Some(e);
                        break;
                    }
                }
            }

            self.env.pop_scope();
            self.call_stack.pop();

            if let Some(e) = exec_err {
                let frame = format!("  in {other}() at line {}", self.current_line);
                let msg = format!("{e}");
                let annotated = if msg.contains("Stack trace:") {
                    format!("{msg}\n{frame}")
                } else {
                    format!("{msg}\nStack trace:\n{frame}")
                };
                return Err(HayashiError::Runtime(annotated));
            }

            Ok(self.return_value.take().unwrap_or(Value::Nil))
        }
    }

    fn is_unknown_plugin_function_error(error: &str) -> bool {
        let lower = error.to_lowercase();
        lower.contains("unknown function")
            || lower.contains("undefined symbol")
            || lower.contains("symbol not found")
    }

    fn try_call_using_namespace(
        &mut self,
        func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Option<Value>> {
        let namespaces = self.env.using_namespaces();
        if namespaces.is_empty() {
            return Ok(None);
        }
        for namespace in &namespaces {
            if !self.plugins.contains_key(namespace) {
                return Err(self.rt_err(format!(
                    "using namespace: namespace '{namespace}' is not registered"
                )));
            }
        }
        let mut evaluated_args = Vec::with_capacity(args.len());
        for arg in args {
            evaluated_args.push(self.eval_expr(arg)?);
        }
        if let Some(seed) = self.rng_seed {
            evaluated_args.push(Value::Int(seed as i64));
        }
        let mut plugin_options = opt_map.clone();
        // Plugin option values already live in opt_map; keep sync with opts
        // for options excluded by core dispatch (e.g. if/dydx).
        for opt in opts {
            if opt.name == "if" || opt.name == "dydx" {
                let value = self.eval_expr(&opt.value).or_else(|error| {
                    if let Expr::Var(name) = &opt.value {
                        Ok(Value::Str(name.clone()))
                    } else {
                        Err(error)
                    }
                })?;
                plugin_options.insert(opt.name.clone(), value);
            }
        }
        let mut matches: Vec<(String, Value)> = Vec::new();
        for namespace in &namespaces {
            match self.call_plugin_in_namespace(
                namespace,
                func,
                evaluated_args.clone(),
                plugin_options.clone(),
            ) {
                Ok(Some(value)) => {
                    matches.push((namespace.clone(), value));
                    if matches.len() > 1 {
                        break;
                    }
                }
                Ok(None) => {}
                Err(error) => {
                    let message = error.to_string();
                    if Self::is_unknown_plugin_function_error(&message) {
                        continue;
                    }
                    return Err(error);
                }
            }
        }
        match matches.len() {
            0 => Ok(None),
            1 => Ok(matches.pop().map(|(_, value)| value)),
            _ => {
                let names: Vec<String> = matches.into_iter().map(|(ns, _)| ns).collect();
                Err(HayashiError::Runtime(format!(
                    "function '{func}' is ambiguous between using namespaces: {}",
                    names.join(", ")
                )))
            }
        }
    }

    // ── Panel helpers (depend on interpreter state) ───────────────────────

    pub(crate) fn extract_panel_args(
        &mut self,
        args: &[Expr],
        opt_map: &HashMap<String, Value>,
    ) -> Result<(Formula, Arc<DataFrame>, String, String)> {
        self.extract_panel_args_with_policy(args, opt_map, FormulaInterceptPolicy::RequireIntercept)
    }

    #[allow(dead_code)]
    pub(crate) fn extract_panel_args_allow_no_intercept(
        &mut self,
        args: &[Expr],
        opt_map: &HashMap<String, Value>,
    ) -> Result<(Formula, Arc<DataFrame>, String, String)> {
        self.extract_panel_args_with_policy(args, opt_map, FormulaInterceptPolicy::AllowNoIntercept)
    }

    fn extract_panel_args_with_policy(
        &mut self,
        args: &[Expr],
        opt_map: &HashMap<String, Value>,
        policy: FormulaInterceptPolicy,
    ) -> Result<(Formula, Arc<DataFrame>, String, String)> {
        if args.len() < 2 {
            return Err(HayashiError::Runtime(
                "panel estimator requires (formula, dataframe [, id=col])".into(),
            ));
        }
        let formula_ast = self.resolve_formula_with_policy(&args[0], policy)?;
        let df_name = match &args[1] {
            Expr::Var(name) => name.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "second argument must be a DataFrame variable".into(),
                ))
            }
        };
        let df = match self.env.get(&df_name) {
            Some(Value::DataFrame(df)) => df.clone(),
            _ => return Err(self.rt_err(format!("'{df_name}' is not a DataFrame"))),
        };
        let id_col = match opt_map.get("id") {
            Some(Value::Str(s)) => s.clone(),
            _ => self
                .panel_info
                .get(&df_name)
                .map(|(id, _)| id.clone())
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    HayashiError::Runtime(format!(
                        "panel estimator requires id=col or xtset({df_name}, id, time) first"
                    ))
                })?,
        };
        Ok((formula_ast, df, df_name, id_col))
    }

    pub(crate) fn get_time_col(
        &self,
        df_name: &str,
        opt_map: &HashMap<String, Value>,
    ) -> Result<String> {
        match opt_map.get("time") {
            Some(Value::Str(s)) => Ok(s.clone()),
            _ => self
                .panel_info
                .get(df_name)
                .map(|(_, t)| t.clone())
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    HayashiError::Runtime(format!(
                        "panel estimator requires time=col or xtset({df_name}, id, time) first"
                    ))
                }),
        }
    }

    // ── ASCII visualization helpers ─────────────────────────────────────────
}
