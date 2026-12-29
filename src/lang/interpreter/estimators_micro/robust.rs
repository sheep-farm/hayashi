use super::super::helpers::*;
use super::super::*;

impl Interpreter {
    #[cfg(feature = "greeners-ols")]
    #[cfg(feature = "greeners-ols")]
    pub(super) fn rlm(
        &mut self,
        _func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, _display) = self.prepare_formula(&formula_ast, &df)?;
        let (y_vec, x_mat) = df
            .to_design_matrix(&g_formula)
            .map_err(|e| HayashiError::Runtime(e.to_string()))?;
        let var_names = df
            .formula_var_names(&g_formula)
            .map_err(|e| HayashiError::Runtime(e.to_string()))?;
        let norm = match opt_map.get("norm") {
            None => greeners::RobustNorm::Huber(1.345),
            Some(Value::Str(s)) => match s.as_str() {
                "huber" => greeners::RobustNorm::Huber(1.345),
                "tukey" | "bisquare" => greeners::RobustNorm::Tukey(4.685),
                "andrews" | "wave" => greeners::RobustNorm::AndrewWave(std::f64::consts::PI),
                "hampel" => greeners::RobustNorm::Hampel(2.0, 4.0, 8.0),
                "ols" | "leastsq" => greeners::RobustNorm::LeastSquares,
                other => {
                    return Err(HayashiError::Runtime(format!(
                        "norm='{other}' unknown — use: huber, tukey, andrews, hampel, ols"
                    )))
                }
            },
            _ => return Err(HayashiError::Type("norm= must be string".into())),
        };
        let cov = resolve_cov_full(opt_map, &df)?;
        let result = greeners::RLM::fit_with_names(&y_vec, &x_mat, &norm, cov, Some(var_names))
            .map_err(|e| HayashiError::Runtime(e.to_string()))?;
        Ok(Value::RlmResult(Arc::new(result)))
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
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, _display) = self.prepare_formula(&formula_ast, &df)?;
        let (y_vec, x_mat) = df
            .to_design_matrix(&g_formula)
            .map_err(|e| HayashiError::Runtime(e.to_string()))?;
        let var_names = df
            .formula_var_names(&g_formula)
            .map_err(|e| HayashiError::Runtime(e.to_string()))?;
        let ar_order = match opt_map.get("ar") {
            Some(Value::Int(n)) => *n as usize,
            None => 1,
            _ => return Err(HayashiError::Type("ar= must be integer".into())),
        };
        let max_iter = match opt_map.get("iter") {
            Some(Value::Int(n)) => *n as usize,
            None => 50,
            _ => return Err(HayashiError::Type("iter= must be integer".into())),
        };
        let result =
            greeners::GLSAR::fit_with_names(&y_vec, &x_mat, ar_order, max_iter, Some(var_names))
                .map_err(|e| HayashiError::Runtime(e.to_string()))?;
        Ok(Value::GlsarResult(Arc::new(result)))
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
        let (formula_ast, df) = self.extract_binary_args_filtered(args, opts)?;
        let (df, g_formula, _display) = self.prepare_formula(&formula_ast, &df)?;
        let (y_vec, x_mat) = df
            .to_design_matrix(&g_formula)
            .map_err(|e| HayashiError::Runtime(e.to_string()))?;
        let var_names = df
            .formula_var_names(&g_formula)
            .map_err(|e| HayashiError::Runtime(e.to_string()))?;
        let link = match opt_map.get("link") {
            None => greeners::BetaLink::Logit,
            Some(Value::Str(s)) => match s.as_str() {
                "logit" => greeners::BetaLink::Logit,
                "probit" => greeners::BetaLink::Probit,
                "cloglog" => greeners::BetaLink::CLogLog,
                other => {
                    return Err(HayashiError::Runtime(format!(
                        "betareg: link='{other}' unknown — use: logit, probit, cloglog"
                    )))
                }
            },
            _ => greeners::BetaLink::Logit,
        };
        let result = greeners::BetaModel::fit_with_names(&y_vec, &x_mat, &link, Some(var_names))
            .map_err(|e| HayashiError::Runtime(e.to_string()))?;
        Ok(Value::BetaResult(Arc::new(result)))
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
