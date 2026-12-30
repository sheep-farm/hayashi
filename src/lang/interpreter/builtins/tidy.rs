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
                    return Err(HayashiError::Type("tidy: unsupported model type".into()));
                }

                let df = self.dict_to_dataframe(&map)?;
                Ok(Value::DataFrame(Arc::new(df)))
            }
            _ => unreachable!(),
        }
    }
}
