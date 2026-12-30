use hayashi_lang::lang::ast::{Expr, Opt};
use hayashi_lang::lang::error::{HayashiError, Result};
use hayashi_lang::lang::host_extension::HostContext;
use hayashi_lang::lang::interpreter::value::Value;
use std::collections::HashMap;
use std::sync::Arc;

fn model_terms_and_values(value: &Value, want_se: bool) -> Result<Option<(Vec<String>, Vec<f64>)>> {
    if let Some(view) = value.to_model_view() {
        let terms = view.variable_names;
        let values = if want_se {
            view.std_errors.to_vec()
        } else {
            view.params.to_vec()
        };
        return Ok(Some((terms, values)));
    }
    if let Value::DataFrame(df) = value {
        let terms = df.get_column("term").ok().and_then(column_string_values);
        let value_key = if want_se {
            ["std_error", "std_err", "se"]
                .into_iter()
                .find_map(|key| df.get_column(key).ok())
        } else {
            ["estimate", "coef", "coefficient"]
                .into_iter()
                .find_map(|key| df.get_column(key).ok())
        };
        if let (Some(terms), Some(column)) = (terms, value_key) {
            if let Some(values) = column_f64_values(column) {
                return Ok(Some((terms, values)));
            }
        }
        return Ok(None);
    }
    if let Value::Dict(map) = value {
        let Some(terms) = map.get("term").and_then(value_as_string_list) else {
            return Ok(None);
        };
        let value_key = if want_se {
            ["std_error", "std_err", "se"]
                .into_iter()
                .find_map(|key| map.get(key))
        } else {
            ["estimate", "coef", "coefficient"]
                .into_iter()
                .find_map(|key| map.get(key))
        };
        let Some(values) = value_key.and_then(value_as_f64_list) else {
            return Ok(None);
        };
        return Ok(Some((terms, values)));
    }
    Ok(None)
}

fn value_as_string_list(value: &Value) -> Option<Vec<String>> {
    match value {
        Value::List(items) => items
            .iter()
            .map(|item| match item {
                Value::Str(text) => Some(text.clone()),
                _ => None,
            })
            .collect(),
        Value::Series(series) => series
            .values
            .iter()
            .map(|item| match item {
                Value::Str(text) => Some(text.clone()),
                _ => None,
            })
            .collect(),
        _ => None,
    }
}

fn value_as_f64_list(value: &Value) -> Option<Vec<f64>> {
    match value {
        Value::List(items) => items
            .iter()
            .map(|item| match item {
                Value::Float(number) => Some(*number),
                Value::Int(number) => Some(*number as f64),
                _ => None,
            })
            .collect(),
        Value::Series(series) => series
            .values
            .iter()
            .map(|item| match item {
                Value::Float(number) => Some(*number),
                Value::Int(number) => Some(*number as f64),
                _ => None,
            })
            .collect(),
        _ => None,
    }
}

fn column_string_values(column: &hay_data::Column) -> Option<Vec<String>> {
    match column {
        hay_data::Column::String(values) => Some(values.iter().cloned().collect()),
        hay_data::Column::Categorical(categorical) => Some(categorical.to_strings()),
        _ => None,
    }
}

fn column_f64_values(column: &hay_data::Column) -> Option<Vec<f64>> {
    match column {
        hay_data::Column::Float(values) => Some(values.iter().copied().collect()),
        hay_data::Column::Int(values) => Some(values.iter().map(|&v| v as f64).collect()),
        _ => None,
    }
}
#[allow(clippy::needless_range_loop)]
pub(crate) fn tidy(
    host: &mut HostContext<'_>,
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
            let val = host.eval_expr(&args[0])?;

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
                if mv.params.is_empty() && mv.extras.contains_key("fit") {
                    let mut fields = HashMap::new();
                    for (key, value) in &mv.extras {
                        if !key.starts_with('_') {
                            fields.insert(key.clone(), value.clone());
                        }
                    }
                    return Ok(Value::Dict(Arc::new(fields)));
                }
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
                                let name = mv.variable_names.get(j).cloned().unwrap_or_else(|| {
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
                                let name = mv.variable_names.get(j).cloned().unwrap_or_else(|| {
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

            let df = host.dict_to_dataframe(&map)?;
            Ok(Value::DataFrame(Arc::new(df)))
        }
        _ => unreachable!(),
    }
}

pub(crate) fn glance(
    host: &mut HostContext<'_>,
    func: &str,
    args: &[Expr],
    _opts: &[Opt],
    _opt_map: &HashMap<String, Value>,
) -> Result<Value> {
    match func {
        "glance" => {
            if args.len() != 1 {
                return Err(HayashiError::Runtime(
                    "glance(model) requires 1 argument".into(),
                ));
            }
            let val = host.eval_expr(&args[0])?;

            // Diagnostic and generic model results already expose their
            // structured fields as a dict; glance() just returns it.
            if let Value::DiagResult(r) = &val {
                return Ok(Value::Dict(Arc::new(r.fields.clone())));
            }
            if let Value::ModelResult { fields, .. } = &val {
                return Ok(Value::Dict(Arc::new(fields.as_ref().clone())));
            }
            if let Value::Dict(d) = val {
                return Ok(Value::Dict(d));
            }

            let map = match val.to_model_view() {
                Some(mv) => mv.to_glance_map(),
                None => return Err(HayashiError::Type("glance: unsupported model type".into())),
            };

            let df = host.dict_to_dataframe(&map)?;
            Ok(Value::DataFrame(Arc::new(df)))
        }
        _ => unreachable!(),
    }
}

/// Generic model access builtins: `coef(model, term)` and `se(model, term)`.
///
/// Works for any model exposing the canonical `ModelView` (including
/// in-process plugin models) and for `tidy()` dicts with
/// `term`/`estimate`/`std_error` columns.
pub(crate) fn model_access(
    host: &mut HostContext<'_>,
    func: &str,
    args: &[Expr],
    _opts: &[Opt],
    _opt_map: &HashMap<String, Value>,
) -> Result<Value> {
    if args.len() != 2 {
        return Err(host.runtime_error(format!("{func}(model, term) requires 2 arguments")));
    }
    let model = host.eval_expr(&args[0])?;
    let term = match host.eval_expr(&args[1])? {
        Value::Str(value) => value,
        other => return Err(host.type_mismatch("string", &other)),
    };
    let want_se = func == "se";
    let extracted = model_terms_and_values(&model, want_se)?
        .ok_or_else(|| host.type_error(format!("{func}() requires a model or tidy dict")))?;
    let (terms, values) = extracted;
    for (index, name) in terms.iter().enumerate() {
        if name == &term {
            return Ok(Value::Float(values.get(index).copied().unwrap_or(f64::NAN)));
        }
    }
    let available = terms.join(", ");
    Err(host.runtime_error(format!(
        "{func}: term '{term}' not found (available: {available})"
    )))
}
