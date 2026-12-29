use super::super::*;
impl Interpreter {
    #[cfg(all(
        feature = "greeners-bayesian",
        feature = "greeners-causal",
        feature = "greeners-glm",
        feature = "greeners-imputation",
        feature = "greeners-ols",
        feature = "greeners-panel",
        feature = "greeners-survival",
        feature = "greeners-timeseries"
    ))]
    #[allow(clippy::needless_range_loop)]
    pub(super) fn tidy(
        &mut self,
        func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        match func {
            "tidy" => {
                if args.len() != 1 {
                    return Err(HayashiError::Runtime(
                        "tidy(model) requires 1 argument".into(),
                    ));
                }
                let val = self.eval_expr(&args[0])?;

                // Diagnostic and generic model results already expose their
                // structured fields as a dict; tidy() just returns it.
                if let Value::DiagResult(r) = &val {
                    return Ok(Value::Dict(Arc::new(r.fields.clone())));
                }
                if let Value::ModelResult { fields, .. } = &val {
                    return Ok(Value::Dict(Arc::new(fields.as_ref().clone())));
                }
                if let Value::Dict(d) = val {
                    return Ok(Value::Dict(d));
                }

                let mut map = std::collections::HashMap::<String, Value>::new();

                if let Some(mv) = val.to_model_view() {
                    if mv.type_name == "RollingResult" {
                        let list_strings = |key: &str| -> Vec<String> {
                            match mv.extras.get(key) {
                                Some(Value::List(items)) => items
                                    .iter()
                                    .filter_map(|item| match item {
                                        Value::Str(name) => Some(name.clone()),
                                        _ => None,
                                    })
                                    .collect(),
                                _ => Vec::new(),
                            }
                        };
                        let list_f64 = |key: &str| -> Vec<f64> {
                            match mv.extras.get(key) {
                                Some(Value::List(items)) => items
                                    .iter()
                                    .filter_map(|item| match item {
                                        Value::Float(v) => Some(*v),
                                        Value::Int(v) => Some(*v as f64),
                                        _ => None,
                                    })
                                    .collect(),
                                _ => Vec::new(),
                            }
                        };
                        let dates = list_strings("dates");
                        let r2_hist = list_f64("r_squared_history");
                        let window = match mv.extras.get("window") {
                            Some(Value::Int(v)) => *v as usize,
                            Some(Value::Float(v)) => *v as usize,
                            _ => 0,
                        };
                        let n_obs = match mv.extras.get("n_obs") {
                            Some(Value::Int(v)) => *v as usize,
                            Some(Value::Float(v)) => *v as usize,
                            _ => 0,
                        };
                        let mut date_col = Vec::new();
                        let mut term_col = Vec::new();
                        let mut estimate_col = Vec::new();
                        let mut r2_col = Vec::new();
                        if let Some(Value::DataFrame(history)) = mv.extras.get("params_history") {
                            let k = mv.variable_names.len();
                            for t in window.saturating_sub(1)..n_obs {
                                let mut row = vec![f64::NAN; k];
                                let mut any_nan = true;
                                if let Ok(frame) =
                                    history.iloc(Some(&[t]), Some(&(0..k).collect::<Vec<_>>()))
                                {
                                    let _ = frame;
                                }
                                for j in 0..k {
                                    let name =
                                        mv.variable_names.get(j).cloned().unwrap_or_else(|| {
                                            if j == 0 {
                                                "const".into()
                                            } else {
                                                format!("x{j}")
                                            }
                                        });
                                    if let Ok(column) = history.get(&name) {
                                        let value = column.get(t).copied().unwrap_or(f64::NAN);
                                        row[j] = value;
                                        if !value.is_nan() {
                                            any_nan = false;
                                        }
                                    }
                                }
                                if any_nan {
                                    continue;
                                }
                                let d = dates.get(t).cloned().unwrap_or_else(|| format!("{t}"));
                                for j in 0..k {
                                    let name =
                                        mv.variable_names.get(j).cloned().unwrap_or_else(|| {
                                            if j == 0 {
                                                "const".into()
                                            } else {
                                                format!("x{j}")
                                            }
                                        });
                                    date_col.push(Value::Str(d.clone()));
                                    term_col.push(Value::Str(name));
                                    estimate_col.push(Value::Float(row[j]));
                                    r2_col.push(Value::Float(
                                        r2_hist.get(t).copied().unwrap_or(f64::NAN),
                                    ));
                                }
                            }
                        }
                        let n_rows = estimate_col.len();
                        let nan_col = vec![Value::Float(f64::NAN); n_rows];
                        map.insert("date".into(), Value::List(Arc::new(date_col)));
                        map.insert("term".into(), Value::List(Arc::new(term_col)));
                        map.insert("estimate".into(), Value::List(Arc::new(estimate_col)));
                        map.insert("std_error".into(), Value::List(Arc::new(nan_col.clone())));
                        map.insert("statistic".into(), Value::List(Arc::new(nan_col.clone())));
                        map.insert("p_value".into(), Value::List(Arc::new(nan_col.clone())));
                        map.insert("conf_low".into(), Value::List(Arc::new(nan_col.clone())));
                        map.insert("conf_high".into(), Value::List(Arc::new(nan_col)));
                        map.insert("r_squared".into(), Value::List(Arc::new(r2_col)));
                    } else if mv.type_name == "MNLogitResult" {
                        let list_strings = |key: &str| -> Vec<String> {
                            match mv.extras.get(key) {
                                Some(Value::List(items)) => items
                                    .iter()
                                    .filter_map(|item| match item {
                                        Value::Str(name) => Some(name.clone()),
                                        _ => None,
                                    })
                                    .collect(),
                                _ => Vec::new(),
                            }
                        };
                        let slope_names = list_strings("slope_names");
                        let outcomes = list_strings("outcome_labels");
                        let k_rows = slope_names.len().max(1);
                        let n = mv.params.len();
                        let mut term = Vec::with_capacity(n);
                        let mut outcome = Vec::with_capacity(n);
                        let mut estimate = Vec::with_capacity(n);
                        let mut se = Vec::with_capacity(n);
                        let mut stat = Vec::with_capacity(n);
                        let mut pval = Vec::with_capacity(n);
                        for idx in 0..n {
                            let col = idx / k_rows;
                            let row = idx % k_rows;
                            term.push(Value::Str(
                                slope_names
                                    .get(row)
                                    .cloned()
                                    .unwrap_or_else(|| format!("x{row}")),
                            ));
                            outcome.push(Value::Str(
                                outcomes
                                    .get(col)
                                    .cloned()
                                    .unwrap_or_else(|| format!("cat{col}")),
                            ));
                            estimate.push(Value::Float(mv.params[idx]));
                            se.push(Value::Float(
                                mv.std_errors.get(idx).copied().unwrap_or(f64::NAN),
                            ));
                            stat.push(Value::Float(
                                mv.test_values.get(idx).copied().unwrap_or(f64::NAN),
                            ));
                            pval.push(Value::Float(
                                mv.p_values.get(idx).copied().unwrap_or(f64::NAN),
                            ));
                        }
                        let nan_col = vec![Value::Float(f64::NAN); n];
                        map.insert("term".into(), Value::List(Arc::new(term)));
                        map.insert("outcome".into(), Value::List(Arc::new(outcome)));
                        map.insert("estimate".into(), Value::List(Arc::new(estimate)));
                        map.insert("std_error".into(), Value::List(Arc::new(se)));
                        map.insert("statistic".into(), Value::List(Arc::new(stat)));
                        map.insert("p_value".into(), Value::List(Arc::new(pval)));
                        map.insert("conf_low".into(), Value::List(Arc::new(nan_col.clone())));
                        map.insert("conf_high".into(), Value::List(Arc::new(nan_col)));
                    } else if mv.type_name == "PsmResult" {
                        if let Some(Value::DataFrame(balance)) = mv.extras.get("balance") {
                            let covs = balance.get_string("covariate").unwrap_or_default();
                            let before = balance.get("smd_before").cloned().unwrap_or_default();
                            let after = balance.get("smd_after").cloned().unwrap_or_default();
                            let n = covs.len();
                            let term: Vec<Value> = covs.into_iter().map(Value::Str).collect();
                            let estimate: Vec<Value> =
                                before.iter().map(|&v| Value::Float(v)).collect();
                            let smd_before: Vec<Value> =
                                before.iter().map(|&v| Value::Float(v)).collect();
                            let smd_after: Vec<Value> =
                                after.iter().map(|&v| Value::Float(v)).collect();
                            let nan_col = vec![Value::Float(f64::NAN); n];
                            map.insert("term".into(), Value::List(Arc::new(term)));
                            map.insert("estimate".into(), Value::List(Arc::new(estimate)));
                            map.insert("std_error".into(), Value::List(Arc::new(nan_col.clone())));
                            map.insert("statistic".into(), Value::List(Arc::new(nan_col.clone())));
                            map.insert("p_value".into(), Value::List(Arc::new(nan_col.clone())));
                            map.insert("conf_low".into(), Value::List(Arc::new(nan_col.clone())));
                            map.insert("conf_high".into(), Value::List(Arc::new(nan_col)));
                            map.insert("smd_before".into(), Value::List(Arc::new(smd_before)));
                            map.insert("smd_after".into(), Value::List(Arc::new(smd_after)));
                        } else {
                            map = mv.to_tidy_map();
                        }
                    } else if mv.type_name == "KMResult" {
                        let list_f64 = |key: &str| -> Vec<f64> {
                            match mv.extras.get(key) {
                                Some(Value::List(items)) => items
                                    .iter()
                                    .filter_map(|item| match item {
                                        Value::Float(v) => Some(*v),
                                        Value::Int(v) => Some(*v as f64),
                                        _ => None,
                                    })
                                    .collect(),
                                _ => Vec::new(),
                            }
                        };
                        let times = list_f64("times");
                        let probs = list_f64("survival_probs");
                        let ses = list_f64("std_errors");
                        let cls = list_f64("conf_lower");
                        let cus = list_f64("conf_upper");
                        let n = times.len();
                        let nan_col = vec![Value::Float(f64::NAN); n];
                        map.insert(
                            "time".into(),
                            Value::List(Arc::new(times.into_iter().map(Value::Float).collect())),
                        );
                        map.insert(
                            "estimate".into(),
                            Value::List(Arc::new(probs.into_iter().map(Value::Float).collect())),
                        );
                        map.insert(
                            "std_error".into(),
                            Value::List(Arc::new(ses.into_iter().map(Value::Float).collect())),
                        );
                        map.insert("statistic".into(), Value::List(Arc::new(nan_col.clone())));
                        map.insert("p_value".into(), Value::List(Arc::new(nan_col.clone())));
                        map.insert(
                            "conf_low".into(),
                            Value::List(Arc::new(cls.into_iter().map(Value::Float).collect())),
                        );
                        map.insert(
                            "conf_high".into(),
                            Value::List(Arc::new(cus.into_iter().map(Value::Float).collect())),
                        );
                    } else {
                        map = mv.to_tidy_map();
                    }
                } else {
                    match val {
                        #[cfg(feature = "greeners-timeseries")]
                        Value::ArimaResult(r) => {
                            // ARIMA has ar_params, ma_params, intercept — concatenate
                            let mut all_params = r.ar_params.to_vec();
                            all_params.extend(r.ma_params.iter().cloned());
                            all_params.push(r.intercept);
                            let params = ndarray::Array1::from_vec(all_params);
                            let p = r.p_values.len();
                            let se = if r.std_errors.len() >= p {
                                r.std_errors.slice(ndarray::s![..p]).to_owned()
                            } else {
                                ndarray::Array1::from_vec(vec![f64::NAN; p])
                            };
                            let tv = if r.t_values.len() >= p {
                                r.t_values.slice(ndarray::s![..p]).to_owned()
                            } else {
                                ndarray::Array1::from_vec(vec![f64::NAN; p])
                            };
                            let pv = if r.p_values.len() >= p {
                                r.p_values.slice(ndarray::s![..p]).to_owned()
                            } else {
                                ndarray::Array1::from_vec(vec![f64::NAN; p])
                            };
                            let names: Vec<String> = (0..params.len())
                                .map(|i| {
                                    if i < r.ar_params.len() {
                                        format!("ar{}", i + 1)
                                    } else if i < r.ar_params.len() + r.ma_params.len() {
                                        format!("ma{}", i - r.ar_params.len() + 1)
                                    } else {
                                        "intercept".into()
                                    }
                                })
                                .collect();
                            map = self.build_tidy_simple(names, &params, &se, &tv, &pv);
                        }
                        #[cfg(feature = "greeners-timeseries")]
                        Value::GarchResult(r) => {
                            map = self.build_tidy_simple(
                                r.variable_names.clone(),
                                &r.params,
                                &r.std_errors,
                                &r.z_values,
                                &r.p_values,
                            );
                        }
                        #[cfg(feature = "greeners-timeseries")]
                        Value::VarResult(r) => {
                            // VAR: params is (1+k*p) x k matrix — flatten column by column
                            let k = r.n_vars;
                            let p = r.lags;
                            let n_coef = (1 + p * k) * k;
                            let mut params = ndarray::Array1::<f64>::zeros(n_coef);
                            let mut ses = ndarray::Array1::<f64>::zeros(n_coef);
                            let mut names: Vec<String> = Vec::with_capacity(n_coef);
                            let mut idx = 0;
                            for eq in 0..k {
                                for row in 0..(1 + p * k) {
                                    params[idx] = r.params[(row, eq)];
                                    ses[idx] = r.std_errors[(row, eq)];
                                    if row == 0 {
                                        names.push(format!("const_{}", r.var_names[eq]));
                                    } else {
                                        let lag = (row - 1) / k;
                                        let src = (row - 1) % k;
                                        names.push(format!(
                                            "L{}.{}_{}",
                                            lag + 1,
                                            r.var_names[src],
                                            r.var_names[eq]
                                        ));
                                    }
                                    idx += 1;
                                }
                            }
                            let tv = ndarray::Array1::<f64>::zeros(n_coef);
                            let pv = ndarray::Array1::<f64>::zeros(n_coef);
                            map = self.build_tidy_simple(names, &params, &ses, &tv, &pv);
                        }
                        #[cfg(feature = "greeners-timeseries")]
                        Value::VecmResult(r) => {
                            // VECM: alpha (r x k), beta (r x k), gamma (k*(p-1) x k)
                            let k = r.n_vars;
                            let rank = r.rank;
                            let p = r.lags;
                            let n_alpha = rank * k;
                            let n_beta = rank * k;
                            let n_gamma = k * (p.saturating_sub(1)) * k;
                            let n_total = n_alpha + n_beta + n_gamma;
                            let mut params = ndarray::Array1::<f64>::zeros(n_total);
                            let mut ses = ndarray::Array1::<f64>::zeros(n_total);
                            let mut names: Vec<String> = Vec::with_capacity(n_total);
                            let mut idx = 0;
                            for j in 0..k {
                                for i in 0..rank {
                                    params[idx] = r.alpha[(i, j)];
                                    ses[idx] = r.std_errors_alpha[(i, j)];
                                    let vn = r
                                        .variable_names
                                        .get(j)
                                        .cloned()
                                        .unwrap_or_else(|| format!("v{j}"));
                                    names.push(format!("alpha_{}_{}", i + 1, vn));
                                    idx += 1;
                                }
                            }
                            for j in 0..k {
                                for i in 0..rank {
                                    params[idx] = r.beta[(i, j)];
                                    ses[idx] = r.std_errors_beta[(i, j)];
                                    let vn = r
                                        .variable_names
                                        .get(j)
                                        .cloned()
                                        .unwrap_or_else(|| format!("v{j}"));
                                    names.push(format!("beta_{}_{}", i + 1, vn));
                                    idx += 1;
                                }
                            }
                            for j in 0..k {
                                for i in 0..k * p.saturating_sub(1) {
                                    params[idx] = r.gamma[(i, j)];
                                    ses[idx] = r.std_errors_gamma[(i, j)];
                                    let vn = r
                                        .variable_names
                                        .get(j)
                                        .cloned()
                                        .unwrap_or_else(|| format!("v{j}"));
                                    names.push(format!("gamma_{}_{}", i + 1, vn));
                                    idx += 1;
                                }
                            }
                            let tv = ndarray::Array1::<f64>::zeros(n_total);
                            let pv = ndarray::Array1::<f64>::zeros(n_total);
                            map = self.build_tidy_simple(names, &params, &ses, &tv, &pv);
                        }
                        #[cfg(feature = "greeners-glm")]
                        Value::GamResult(r) => {
                            map = self.build_tidy_simple(
                                r.variable_names.clone().unwrap_or_default(),
                                &r.params,
                                &r.std_errors,
                                &r.z_values,
                                &r.p_values,
                            );
                        }
                        #[cfg(feature = "greeners-timeseries")]
                        Value::SVarResult(r) => {
                            let mut matrix = Vec::new();
                            let mut from = Vec::new();
                            let mut to = Vec::new();
                            let mut estimate = Vec::new();
                            let k = r.a_matrix.nrows();
                            let vnames = r.var_result.var_names.clone();
                            for i in 0..k {
                                for j in 0..k {
                                    matrix.push(Value::Str("A".into()));
                                    from.push(Value::Str(
                                        vnames.get(i).cloned().unwrap_or_else(|| format!("v{i}")),
                                    ));
                                    to.push(Value::Str(
                                        vnames.get(j).cloned().unwrap_or_else(|| format!("v{j}")),
                                    ));
                                    estimate.push(Value::Float(r.a_matrix[[i, j]]));
                                }
                            }
                            for i in 0..r.b_matrix.nrows() {
                                for j in 0..r.b_matrix.ncols() {
                                    matrix.push(Value::Str("B".into()));
                                    from.push(Value::Str(
                                        vnames.get(i).cloned().unwrap_or_else(|| format!("v{i}")),
                                    ));
                                    to.push(Value::Str(
                                        vnames.get(j).cloned().unwrap_or_else(|| format!("v{j}")),
                                    ));
                                    estimate.push(Value::Float(r.b_matrix[[i, j]]));
                                }
                            }
                            let n = estimate.len();
                            let nan_col = vec![Value::Float(f64::NAN); n];
                            map.insert("matrix".into(), Value::List(Arc::new(matrix)));
                            map.insert("from".into(), Value::List(Arc::new(from)));
                            map.insert("to".into(), Value::List(Arc::new(to)));
                            map.insert("estimate".into(), Value::List(Arc::new(estimate)));
                            map.insert("std_error".into(), Value::List(Arc::new(nan_col.clone())));
                            map.insert("statistic".into(), Value::List(Arc::new(nan_col.clone())));
                            map.insert("p_value".into(), Value::List(Arc::new(nan_col.clone())));
                            map.insert("conf_low".into(), Value::List(Arc::new(nan_col.clone())));
                            map.insert("conf_high".into(), Value::List(Arc::new(nan_col)));
                        }
                        _ => return Err(HayashiError::Type("tidy: unsupported model type".into())),
                    }
                }

                let df = self.dict_to_dataframe(&map)?;
                Ok(Value::DataFrame(Arc::new(df)))
            }
            _ => unreachable!(),
        }
    }
}
