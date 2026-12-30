use super::super::*;
use crate::lang::ast::{Expr as AstExpr, RhsTerm};

impl Interpreter {
    #[cfg(feature = "greeners-timeseries")]
    pub(super) fn midas(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        // MIDAS can take data from two DataFrames of different lengths.
        // Legacy: midas(y ~ x, df, ...)
        // New:     midas(y ~ x, y_df="low", x_df="high", ...)
        let (formula_ast, y_df, x_df) = self.extract_midas_args(args, opts, opt_map)?;
        let y_col = &formula_ast.lhs;
        let x_col = match formula_ast.rhs.first() {
            Some(RhsTerm::Expr(expr)) => match expr.as_ref() {
                AstExpr::Var(name) => name.as_str(),
                _ => {
                    return Err(HayashiError::Runtime(
                        "midas: high-frequency regressor must be a simple variable".into(),
                    ));
                }
            },
            _ => {
                return Err(HayashiError::Runtime(
                    "midas: exactly one high-frequency regressor required".into(),
                ));
            }
        };
        let mut plugin_options = HashMap::new();
        for key in ["freq", "lags", "poly"] {
            if let Some(value) = opt_map.get(key) {
                plugin_options.insert(key.to_string(), value.clone());
            }
        }
        let plugin_args = vec![
            Value::DataFrame(y_df),
            Value::Str(y_col.clone()),
            Value::DataFrame(x_df),
            Value::Str(x_col.to_string()),
        ];
        if let Some(value) = self.call_builtin_plugin("midas", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "midas: no plugin registered for builtin 'midas' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-timeseries")]
    pub(super) fn tvp(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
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
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::Str(g_formula.dependent),
            Value::List(Arc::new(
                g_formula.independents.into_iter().map(Value::Str).collect(),
            )),
        ];
        if let Some(value) = self.call_builtin_plugin("tvp", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "tvp: no plugin registered for builtin 'tvp' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-timeseries")]
    pub(super) fn setar(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, _display_names) = self.prepare_formula(&formula_ast, &df)?;
        let mut plugin_options = HashMap::new();
        for key in ["order", "delay"] {
            if let Some(value) = opt_map.get(key) {
                plugin_options.insert(key.to_string(), value.clone());
            }
        }
        let plugin_args = vec![Value::DataFrame(df), Value::Str(g_formula.dependent)];
        if let Some(value) = self.call_builtin_plugin("setar", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "setar: no plugin registered for builtin 'setar' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-timeseries")]
    pub(super) fn msvar(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, _display) = self.prepare_formula(&formula_ast, &df)?;
        let mut all_cols: Vec<String> = vec![g_formula.dependent];
        all_cols.extend(g_formula.independents);
        let mut plugin_options = HashMap::new();
        if let Some(value) = opt_map.get("regimes") {
            plugin_options.insert("regimes".into(), value.clone());
        }
        if let Some(value) = opt_map.get("lags") {
            plugin_options.insert("lags".into(), value.clone());
        }
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::List(Arc::new(all_cols.into_iter().map(Value::Str).collect())),
        ];
        if let Some(value) = self.call_builtin_plugin("msvar", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "msvar: no plugin registered for builtin 'msvar' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(all(feature = "greeners-bayesian", feature = "greeners-timeseries"))]
    pub(super) fn favar(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, _display) = self.prepare_formula(&formula_ast, &df)?;
        let observed = match opt_map.get("observed") {
            Some(Value::Str(value)) => value.clone(),
            _ => {
                return Err(HayashiError::Runtime(
                    "favar() requires observed=\"column\" option".into(),
                ))
            }
        };
        let mut x_cols: Vec<String> = vec![g_formula.dependent];
        x_cols.extend(g_formula.independents);
        let mut plugin_options = HashMap::new();
        plugin_options.insert("observed".into(), Value::Str(observed));
        for key in ["factors", "lags", "irf"] {
            if let Some(value) = opt_map.get(key) {
                plugin_options.insert(key.to_string(), value.clone());
            }
        }
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::List(Arc::new(x_cols.into_iter().map(Value::Str).collect())),
        ];
        if let Some(value) = self.call_builtin_plugin("favar", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "favar: no plugin registered for builtin 'favar' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-timeseries")]
    #[cfg(feature = "experimental")]
    pub(super) fn johansen_break(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, _display) = self.prepare_formula(&formula_ast, &df)?;
        let mut all_cols: Vec<String> = vec![g_formula.dependent];
        all_cols.extend(g_formula.independents);
        let mut plugin_options = HashMap::new();
        if let Some(value) = opt_map.get("lags") {
            plugin_options.insert("lags".into(), value.clone());
        }
        if let Some(value) = opt_map.get("breaks") {
            plugin_options.insert("breaks".into(), value.clone());
        }
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::List(Arc::new(all_cols.into_iter().map(Value::Str).collect())),
        ];
        if let Some(value) =
            self.call_builtin_plugin("johansen_break", plugin_args, plugin_options)?
        {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "johansen_break: no plugin registered for builtin 'johansen_break' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-timeseries")]
    #[cfg(feature = "experimental")]
    pub(super) fn tvp_var(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, _display) = self.prepare_formula(&formula_ast, &df)?;
        let mut all_cols: Vec<String> = vec![g_formula.dependent];
        all_cols.extend(g_formula.independents);
        let mut plugin_options = HashMap::new();
        if let Some(value) = opt_map.get("lags") {
            plugin_options.insert("lags".into(), value.clone());
        }
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::List(Arc::new(all_cols.into_iter().map(Value::Str).collect())),
        ];
        if let Some(value) = self.call_builtin_plugin("tvp_var", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "tvp_var: no plugin registered for builtin 'tvp_var' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-timeseries")]
    pub(super) fn qvar(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, _display) = self.prepare_formula(&formula_ast, &df)?;
        let mut all_cols: Vec<String> = vec![g_formula.dependent];
        all_cols.extend(g_formula.independents);
        let mut plugin_options = HashMap::new();
        if let Some(value) = opt_map.get("lags") {
            plugin_options.insert("lags".into(), value.clone());
        }
        if let Some(value) = opt_map.get("tau") {
            plugin_options.insert("tau".into(), value.clone());
        }
        if let Some(value) = opt_map.get("boot") {
            plugin_options.insert("boot".into(), value.clone());
        }
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::List(Arc::new(all_cols.into_iter().map(Value::Str).collect())),
        ];
        if let Some(value) = self.call_builtin_plugin("qvar", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "qvar: no plugin registered for builtin 'qvar' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-timeseries")]
    pub(super) fn modwt(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 2 {
            return Err(HayashiError::Runtime("modwt(df, var, scales=4)".into()));
        }
        let df_name = match &args[0] {
            Expr::Var(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "modwt: first argument must be a DataFrame".into(),
                ))
            }
        };
        let df = match self.env.get(&df_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => return Err(self.rt_err(format!("'{df_name}' is not a DataFrame"))),
        };
        let var_name = match &args[1] {
            Expr::Var(n) | Expr::Str(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "modwt: second argument must be a variable name".into(),
                ))
            }
        };
        let mut plugin_options = HashMap::new();
        if let Some(scales) = opt_map.get("scales") {
            plugin_options.insert("scales".into(), scales.clone());
        }
        let plugin_args = vec![Value::DataFrame(df), Value::Str(var_name)];
        if let Some(value) = self.call_builtin_plugin("modwt", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "modwt: no plugin registered for builtin 'modwt' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-timeseries")]
    pub(super) fn copula(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, _display) = self.prepare_formula(&formula_ast, &df)?;
        let mut all_cols: Vec<String> = vec![g_formula.dependent];
        all_cols.extend(g_formula.independents);
        let mut plugin_options = HashMap::new();
        if let Some(copula_type) = opt_map.get("type") {
            plugin_options.insert("type".into(), copula_type.clone());
        }
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::List(Arc::new(all_cols.into_iter().map(Value::Str).collect())),
        ];
        if let Some(value) = self.call_builtin_plugin("copula", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "copula: no plugin registered for builtin 'copula' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-timeseries")]
    pub(super) fn nardl(
        &mut self,
        func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, _display) = self.prepare_formula(&formula_ast, &df)?;
        if g_formula.independents.len() != 1 {
            return Err(HayashiError::Runtime(format!(
                "{func}: requires exactly one regressor (y ~ x)"
            )));
        }
        let x_name = g_formula.independents[0].clone();
        let mut plugin_options = HashMap::new();
        if let Some(lags) = opt_map.get("lags") {
            plugin_options.insert("lags".into(), lags.clone());
        }
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::Str(g_formula.dependent),
            Value::Str(x_name),
        ];
        if let Some(value) = self.call_builtin_plugin("nardl", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "nardl: no plugin registered for builtin 'nardl' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-timeseries")]
    pub(super) fn dcc_garch(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, _display) = self.prepare_formula(&formula_ast, &df)?;
        let mut all_cols: Vec<String> = vec![g_formula.dependent];
        all_cols.extend(g_formula.independents);
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::List(Arc::new(all_cols.into_iter().map(Value::Str).collect())),
        ];
        if let Some(value) = self.call_builtin_plugin("dcc_garch", plugin_args, HashMap::new())? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "dcc_garch: no plugin registered for builtin 'dcc_garch' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-timeseries")]
    pub(super) fn tvar(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, _display) = self.prepare_formula(&formula_ast, &df)?;
        let q_col = match opt_map.get("q") {
            Some(Value::Str(value)) => value.clone(),
            _ => {
                return Err(HayashiError::Runtime(
                    "tvar() requires q=\"threshold_var\" option".into(),
                ))
            }
        };
        let mut all_cols: Vec<String> = vec![g_formula.dependent];
        all_cols.extend(g_formula.independents);
        let mut plugin_options = HashMap::new();
        plugin_options.insert("q".into(), Value::Str(q_col));
        for key in ["lags", "delay"] {
            if let Some(value) = opt_map.get(key) {
                plugin_options.insert(key.to_string(), value.clone());
            }
        }
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::List(Arc::new(all_cols.into_iter().map(Value::Str).collect())),
        ];
        if let Some(value) = self.call_builtin_plugin("tvar", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "tvar: no plugin registered for builtin 'tvar' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(all(feature = "greeners-bayesian", feature = "greeners-timeseries"))]
    #[cfg(feature = "experimental")]
    pub(super) fn bvar(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, _display) = self.prepare_formula(&formula_ast, &df)?;
        let mut all_cols: Vec<String> = vec![g_formula.dependent];
        all_cols.extend(g_formula.independents);
        let mut plugin_options = HashMap::new();
        if let Some(value) = opt_map.get("lags") {
            plugin_options.insert("lags".into(), value.clone());
        }
        if let Some(value) = opt_map.get("lambda1") {
            plugin_options.insert("lambda1".into(), value.clone());
        }
        if let Some(value) = opt_map.get("lambda2") {
            plugin_options.insert("lambda2".into(), value.clone());
        }
        if let Some(value) = opt_map.get("lambda3") {
            plugin_options.insert("lambda3".into(), value.clone());
        }
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::List(Arc::new(all_cols.into_iter().map(Value::Str).collect())),
        ];
        if let Some(value) = self.call_builtin_plugin("bvar", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "bvar: no plugin registered for builtin 'bvar' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-timeseries")]
    #[cfg(feature = "experimental")]
    pub(super) fn tvcopula(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, _display) = self.prepare_formula(&formula_ast, &df)?;
        let mut all_cols: Vec<String> = vec![g_formula.dependent];
        all_cols.extend(g_formula.independents);
        let mut plugin_options = HashMap::new();
        if let Some(value) = opt_map.get("type") {
            plugin_options.insert("type".into(), value.clone());
        }
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::List(Arc::new(all_cols.into_iter().map(Value::Str).collect())),
        ];
        if let Some(value) = self.call_builtin_plugin("tvcopula", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "tvcopula: no plugin registered for builtin 'tvcopula' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-timeseries")]
    pub(super) fn sv(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 2 {
            return Err(HayashiError::Runtime("sv(df, var, iter=100)".into()));
        }
        let df_name = match &args[0] {
            Expr::Var(n) => n.clone(),
            _ => return Err(HayashiError::Type("sv: first arg must be DataFrame".into())),
        };
        let df = match self.env.get(&df_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => return Err(self.rt_err(format!("'{df_name}' is not a DataFrame"))),
        };
        let var_name = match &args[1] {
            Expr::Var(n) | Expr::Str(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "sv: second arg must be variable name".into(),
                ))
            }
        };
        let mut plugin_options = HashMap::new();
        if let Some(iter) = opt_map.get("iter") {
            plugin_options.insert("iter".into(), iter.clone());
        }
        let plugin_args = vec![Value::DataFrame(df), Value::Str(var_name)];
        if let Some(value) = self.call_builtin_plugin("sv", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "sv: no plugin registered for builtin 'sv' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-timeseries")]
    pub(super) fn hawkes(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 2 {
            return Err(HayashiError::Runtime(
                "hawkes(df, time_var [, T=100])".into(),
            ));
        }
        let df_name = match &args[0] {
            Expr::Var(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "hawkes: first arg must be DataFrame".into(),
                ))
            }
        };
        let df = match self.env.get(&df_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => return Err(self.rt_err(format!("'{df_name}' is not a DataFrame"))),
        };
        let var_name = match &args[1] {
            Expr::Var(n) | Expr::Str(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "hawkes: second arg must be variable name".into(),
                ))
            }
        };
        let mut plugin_options = HashMap::new();
        if let Some(t_window) = opt_map.get("T") {
            plugin_options.insert("T".into(), t_window.clone());
        }
        let plugin_args = vec![Value::DataFrame(df), Value::Str(var_name)];
        if let Some(value) = self.call_builtin_plugin("hawkes", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "hawkes: no plugin registered for builtin 'hawkes' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }
}
