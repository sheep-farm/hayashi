use super::super::*;

impl Interpreter {
    #[cfg(feature = "greeners-panel")]
    pub(super) fn panel_tobit(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, display_names) = self.prepare_formula(&formula_ast, &df)?;
        let id_col = match opt_map.get("id") {
            Some(Value::Str(value)) => value.clone(),
            _ => {
                return Err(HayashiError::Runtime(
                    "panel_tobit() requires id=\"column\" option".into(),
                ))
            }
        };
        let mut plugin_options = HashMap::new();
        plugin_options.insert("id".into(), Value::Str(id_col));
        if let Some(censor) = opt_map.get("censor") {
            plugin_options.insert("censor".into(), censor.clone());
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
        if let Some(value) = self.call_builtin_plugin("panel_tobit", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "panel_tobit: no plugin registered for builtin 'panel_tobit' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-panel")]
    pub(super) fn panel_heckman(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered_allow_no_intercept(args, opts)?;
        if !formula_ast.intercept {
            return Err(HayashiError::Runtime(
                "panel_heckman() does not support no-intercept outcome formulas".into(),
            ));
        }
        let (df, g_formula, display_names) = self.prepare_formula(&formula_ast, &df)?;

        let id_col = match opt_map.get("id") {
            Some(Value::Str(value)) => value.clone(),
            _ => {
                return Err(HayashiError::Runtime(
                    "panel_heckman() requires id=\"column\" option".into(),
                ))
            }
        };
        let sel_formula_str = match opt_map.get("sel") {
            Some(Value::Str(value)) => value.clone(),
            _ => {
                return Err(HayashiError::Runtime(
                    "panel_heckman() requires sel=\"z ~ w1 + w2\" option".into(),
                ))
            }
        };
        let sel_hayashi_formula = crate::lang::parser::parse_formula_text(&sel_formula_str)?;
        if !sel_hayashi_formula.intercept {
            return Err(HayashiError::Runtime(
                "panel_heckman() does not support no-intercept selection formulas".into(),
            ));
        }
        if !sel_hayashi_formula.fe.is_empty() {
            return Err(HayashiError::Runtime(
                "panel_heckman() does not support fixed effects in selection formulas".into(),
            ));
        }
        let (df_sel, sel_g_formula, sel_display_names) =
            self.prepare_formula(&sel_hayashi_formula, &df)?;
        let mut plugin_options = HashMap::new();
        plugin_options.insert("id".into(), Value::Str(id_col));
        plugin_options.insert("outcome_y".into(), Value::Str(g_formula.dependent));
        plugin_options.insert(
            "outcome_x".into(),
            Value::List(Arc::new(
                g_formula
                    .independents
                    .iter()
                    .cloned()
                    .map(Value::Str)
                    .collect(),
            )),
        );
        plugin_options.insert(
            "outcome_terms".into(),
            Value::List(Arc::new(
                display_names.into_iter().map(Value::Str).collect(),
            )),
        );
        plugin_options.insert(
            "selection_z".into(),
            Value::Str(sel_g_formula.dependent.clone()),
        );
        plugin_options.insert(
            "selection_w".into(),
            Value::List(Arc::new(
                sel_g_formula
                    .independents
                    .iter()
                    .cloned()
                    .map(Value::Str)
                    .collect(),
            )),
        );
        plugin_options.insert(
            "selection_terms".into(),
            Value::List(Arc::new(
                sel_display_names.into_iter().map(Value::Str).collect(),
            )),
        );
        let plugin_args = vec![Value::DataFrame(df), Value::DataFrame(df_sel)];
        if let Some(value) =
            self.call_builtin_plugin("panel_heckman", plugin_args, plugin_options)?
        {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "panel_heckman: no plugin registered for builtin 'panel_heckman' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-panel")]
    pub(super) fn panel_qreg(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, display_names) = self.prepare_formula(&formula_ast, &df)?;
        let id_col = match opt_map.get("id") {
            Some(Value::Str(value)) => value.clone(),
            _ => {
                return Err(HayashiError::Runtime(
                    "panel_qreg() requires id=\"column\" option".into(),
                ))
            }
        };
        let mut plugin_options = HashMap::new();
        plugin_options.insert("id".into(), Value::Str(id_col));
        if let Some(tau) = opt_map.get("tau") {
            plugin_options.insert("tau".into(), tau.clone());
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
        if let Some(value) = self.call_builtin_plugin("panel_qreg", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "panel_qreg: no plugin registered for builtin 'panel_qreg' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(all(feature = "greeners-ols", feature = "greeners-panel"))]
    #[cfg(feature = "experimental")]
    pub(super) fn fmols(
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
        let _ = opt_map;
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::Str(g_formula.dependent),
            Value::List(Arc::new(
                g_formula.independents.into_iter().map(Value::Str).collect(),
            )),
        ];
        if let Some(value) = self.call_builtin_plugin("fmols", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "fmols: no plugin registered for builtin 'fmols' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-panel")]
    pub(super) fn pstr(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, display_names) = self.prepare_formula(&formula_ast, &df)?;
        let id_col = match opt_map.get("id") {
            Some(Value::Str(value)) => value.clone(),
            _ => {
                return Err(HayashiError::Runtime(
                    "pstr() requires id=\"column\" option".into(),
                ))
            }
        };
        let q_col = match opt_map.get("q") {
            Some(Value::Str(value)) => value.clone(),
            _ => {
                return Err(HayashiError::Runtime(
                    "pstr() requires q=\"transition_var\" option".into(),
                ))
            }
        };
        let mut plugin_options = HashMap::new();
        plugin_options.insert("id".into(), Value::Str(id_col));
        plugin_options.insert("q".into(), Value::Str(q_col));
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
        if let Some(value) = self.call_builtin_plugin("pstr", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "pstr: no plugin registered for builtin 'pstr' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-panel")]
    pub(super) fn pvar(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, _display_names) = self.prepare_formula(&formula_ast, &df)?;
        let id_col = match opt_map.get("id") {
            Some(Value::Str(value)) => value.clone(),
            _ => {
                return Err(HayashiError::Runtime(
                    "pvar() requires id=\"column\" option".into(),
                ))
            }
        };
        let mut plugin_options = HashMap::new();
        plugin_options.insert("id".into(), Value::Str(id_col));
        if let Some(lags) = opt_map.get("lags") {
            plugin_options.insert("lags".into(), lags.clone());
        }
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::Str(g_formula.dependent),
            Value::List(Arc::new(
                g_formula.independents.into_iter().map(Value::Str).collect(),
            )),
        ];
        if let Some(value) = self.call_builtin_plugin("pvar", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "pvar: no plugin registered for builtin 'pvar' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-panel")]
    #[cfg(feature = "experimental")]
    pub(super) fn fcoef(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, display_names) = self.prepare_formula(&formula_ast, &df)?;
        let z_col = match opt_map.get("z") {
            Some(Value::Str(value)) => value.clone(),
            _ => {
                return Err(HayashiError::Runtime(
                    "fcoef() requires z=\"moderator\" option".into(),
                ))
            }
        };
        let mut plugin_options = HashMap::new();
        plugin_options.insert("z".into(), Value::Str(z_col));
        if let Some(points) = opt_map.get("points") {
            plugin_options.insert("points".into(), points.clone());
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
        if let Some(value) = self.call_builtin_plugin("fcoef", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "fcoef: no plugin registered for builtin 'fcoef' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(all(feature = "greeners-bayesian", feature = "greeners-panel"))]
    #[cfg(feature = "experimental")]
    pub(super) fn mfvar(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 4 {
            return Err(HayashiError::Runtime(
                "mfvar(df_low, y_low1, ..., df_high, y_high1, ..., agg=3, lags=1)".into(),
            ));
        }
        let df_low_name = match &args[0] {
            Expr::Var(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "mfvar: first arg must be DataFrame".into(),
                ))
            }
        };
        let df_low = match self.env.get(&df_low_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => return Err(self.rt_err(format!("'{df_low_name}' is not a DataFrame"))),
        };

        // Find second DataFrame in args
        let mut df_high_name = String::new();
        let mut df_high_idx = 0;
        for (i, a) in args.iter().enumerate().skip(1) {
            if let Expr::Var(n) = a {
                if let Some(Value::DataFrame(_)) = self.env.get(n) {
                    if n != &df_low_name {
                        df_high_name = n.clone();
                        df_high_idx = i;
                        break;
                    }
                }
            }
        }
        if df_high_name.is_empty() {
            return Err(HayashiError::Runtime(
                "mfvar: need second DataFrame for high-freq".into(),
            ));
        }
        let df_high = match self.env.get(&df_high_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => return Err(self.rt_err(format!("'{df_high_name}' is not a DataFrame"))),
        };

        // Low-freq variables: args[1..df_high_idx]
        let low_vars: Vec<String> = args[1..df_high_idx]
            .iter()
            .map(|a| match a {
                Expr::Var(n) | Expr::Str(n) => Ok(n.clone()),
                _ => Err(HayashiError::Type(
                    "mfvar: variables must be identifiers".into(),
                )),
            })
            .collect::<Result<_>>()?;

        // High-freq variables: args[df_high_idx+1..]
        let high_vars: Vec<String> = args[df_high_idx + 1..]
            .iter()
            .map(|a| match a {
                Expr::Var(n) | Expr::Str(n) => Ok(n.clone()),
                _ => Err(HayashiError::Type(
                    "mfvar: variables must be identifiers".into(),
                )),
            })
            .collect::<Result<_>>()?;

        let agg_ratio = match opt_map.get("agg") {
            Some(Value::Int(v)) => *v as usize,
            Some(Value::Float(v)) => *v as usize,
            _ => 3,
        };
        let lags = match opt_map.get("lags") {
            Some(Value::Int(v)) => *v as usize,
            Some(Value::Float(v)) => *v as usize,
            _ => 1,
        };

        let mut plugin_options = HashMap::new();
        plugin_options.insert("agg".into(), Value::Int(agg_ratio as i64));
        plugin_options.insert("lags".into(), Value::Int(lags as i64));
        let plugin_args = vec![
            Value::DataFrame(df_low),
            Value::List(Arc::new(low_vars.into_iter().map(Value::Str).collect())),
            Value::DataFrame(df_high),
            Value::List(Arc::new(high_vars.into_iter().map(Value::Str).collect())),
        ];
        if let Some(value) = self.call_builtin_plugin("mfvar", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "mfvar: no plugin registered for builtin 'mfvar' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }

    #[cfg(feature = "greeners-panel")]
    #[cfg(feature = "experimental")]
    pub(super) fn fapanel(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, display_names) = self.prepare_formula(&formula_ast, &df)?;
        let aux_name = match opt_map.get("aux") {
            Some(Value::Str(s)) => s.clone(),
            _ => {
                return Err(HayashiError::Runtime(
                    "fapanel() requires aux=\"aux_df\" option".into(),
                ))
            }
        };
        let id_col = match opt_map.get("id") {
            Some(Value::Str(s)) => s.clone(),
            _ => {
                return Err(HayashiError::Runtime(
                    "fapanel() requires id=\"column\" option".into(),
                ))
            }
        };
        let period_col = match opt_map.get("period") {
            Some(Value::Str(s)) => s.clone(),
            _ => {
                return Err(HayashiError::Runtime(
                    "fapanel() requires period=\"column\" option".into(),
                ))
            }
        };
        let aux_df = match self.env.get(&aux_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => return Err(self.rt_err(format!("'{aux_name}' is not a DataFrame"))),
        };
        let mut plugin_options = HashMap::new();
        plugin_options.insert("id".into(), Value::Str(id_col));
        plugin_options.insert("period".into(), Value::Str(period_col));
        if let Some(factors) = opt_map.get("factors") {
            plugin_options.insert("factors".into(), factors.clone());
        }
        plugin_options.insert(
            "terms".into(),
            Value::List(Arc::new(
                display_names.into_iter().map(Value::Str).collect(),
            )),
        );
        let plugin_args = vec![
            Value::DataFrame(df),
            Value::DataFrame(aux_df),
            Value::Str(g_formula.dependent),
            Value::List(Arc::new(
                g_formula.independents.into_iter().map(Value::Str).collect(),
            )),
        ];
        if let Some(value) = self.call_builtin_plugin("fapanel", plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(
            "fapanel: no plugin registered for builtin 'fapanel' (register GreenersPlugin as 'greeners')"
                .into(),
        ))
    }
}
