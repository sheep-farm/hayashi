use super::distributions::{chi2_pvalue, f_pvalue, norm_pdf, t_pvalue_two, t_quantile};
use crate::lang::error::{HayashiError, Result};
use crate::lang::interpreter::value::Value;
use std::sync::Arc;

fn err(msg: impl Into<String>) -> HayashiError {
    HayashiError::Runtime(msg.into())
}

fn f64_vec(value: &Value, name: &str) -> Result<Vec<f64>> {
    match value {
        Value::List(items) => items
            .iter()
            .map(|item| match item {
                Value::Float(v) => Ok(*v),
                Value::Int(v) => Ok(*v as f64),
                _ => Err(err(format!("transform: {name} must contain numbers"))),
            })
            .collect(),
        Value::Series(series) => series
            .values
            .iter()
            .map(|item| match item {
                Value::Float(v) => Ok(*v),
                Value::Int(v) => Ok(*v as f64),
                _ => Err(err(format!("transform: {name} must contain numbers"))),
            })
            .collect(),
        _ => Err(err(format!("transform: {name} must be an array"))),
    }
}

fn string_vec(value: &Value, name: &str) -> Result<Vec<String>> {
    match value {
        Value::List(items) => items
            .iter()
            .map(|item| match item {
                Value::Str(s) => Ok(s.clone()),
                _ => Err(err(format!("transform: {name} must contain strings"))),
            })
            .collect(),
        Value::Series(series) => series
            .values
            .iter()
            .map(|item| match item {
                Value::Str(s) => Ok(s.clone()),
                _ => Err(err(format!("transform: {name} must contain strings"))),
            })
            .collect(),
        _ => Err(err(format!("transform: {name} must be an array"))),
    }
}

fn f64_list(values: Vec<f64>) -> Value {
    Value::List(Arc::new(values.into_iter().map(Value::Float).collect()))
}

fn string_list(values: Vec<String>) -> Value {
    Value::List(Arc::new(values.into_iter().map(Value::Str).collect()))
}

fn rank(vals: &[f64]) -> Vec<f64> {
    let n = vals.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| match (vals[a].is_nan(), vals[b].is_nan()) {
        (true, true) => std::cmp::Ordering::Equal,
        (true, false) => std::cmp::Ordering::Greater,
        (false, true) => std::cmp::Ordering::Less,
        (false, false) => vals[a].total_cmp(&vals[b]),
    });
    let mut ranks = vec![0.0; n];
    let mut i = 0;
    while i < n {
        if vals[order[i]].is_nan() {
            for k in i..n {
                ranks[order[k]] = f64::NAN;
            }
            break;
        }
        let mut j = i;
        while j < n && !vals[order[j]].is_nan() && (vals[order[j]] - vals[order[i]]).abs() < 1e-10 {
            j += 1;
        }
        let avg = ((i + 1) as f64 + j as f64) / 2.0;
        for k in i..j {
            ranks[order[k]] = avg;
        }
        i = j;
    }
    ranks
}

fn cumsum(vals: &[f64]) -> Vec<f64> {
    let mut s = 0.0;
    vals.iter()
        .map(|&v| {
            s += v;
            s
        })
        .collect()
}

fn standardize(vals: &[f64]) -> Vec<f64> {
    let clean: Vec<f64> = vals.iter().filter(|v| v.is_finite()).copied().collect();
    let n = clean.len() as f64;
    if n < 2.0 {
        return vals.iter().map(|_| f64::NAN).collect();
    }
    let mean = clean.iter().sum::<f64>() / n;
    let sd = (clean.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
    vals.iter()
        .map(|&v| {
            if v.is_finite() && sd > 1e-15 {
                (v - mean) / sd
            } else {
                f64::NAN
            }
        })
        .collect()
}

fn iqr(vals: &[f64]) -> f64 {
    let mut sorted: Vec<f64> = vals.iter().filter(|v| v.is_finite()).copied().collect();
    if sorted.is_empty() {
        return f64::NAN;
    }
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    let q25 = sorted[(0.25 * (n - 1) as f64).round() as usize];
    let q75 = sorted[(0.75 * (n - 1) as f64).round() as usize];
    q75 - q25
}

fn group(strs: &[String]) -> Vec<f64> {
    let mut unique: Vec<String> = strs
        .iter()
        .cloned()
        .collect::<std::collections::HashSet<_>>()
        .into_iter()
        .collect();
    if unique.iter().all(|s| s.parse::<f64>().is_ok()) {
        unique.sort_by(|a, b| {
            a.parse::<f64>()
                .unwrap_or(f64::NAN)
                .total_cmp(&b.parse::<f64>().unwrap_or(f64::NAN))
        });
    } else {
        unique.sort();
    }
    let lookup: std::collections::HashMap<String, f64> = unique
        .into_iter()
        .enumerate()
        .map(|(i, v)| (v, (i + 1) as f64))
        .collect();
    strs.iter()
        .map(|v| *lookup.get(v).unwrap_or(&f64::NAN))
        .collect()
}

fn row_columns(value: &Value) -> Result<Vec<Vec<f64>>> {
    match value {
        Value::List(items) => items.iter().map(|item| f64_vec(item, "columns")).collect(),
        _ => Err(err("transform: columns must be a list of arrays")),
    }
}

fn row_apply(cols: &[Vec<f64>], op: &str) -> Vec<f64> {
    let Some(first) = cols.first() else {
        return Vec::new();
    };
    let n = first.len();
    (0..n)
        .map(|i| {
            let row: Vec<f64> = cols.iter().map(|c| c[i]).collect();
            match op {
                "row_mean" => {
                    if row.iter().any(|v| !v.is_finite()) {
                        f64::NAN
                    } else {
                        row.iter().sum::<f64>() / cols.len() as f64
                    }
                }
                "row_sum" => {
                    if row.iter().any(|v| !v.is_finite()) {
                        f64::NAN
                    } else {
                        row.iter().sum::<f64>()
                    }
                }
                "row_min" => {
                    if row.iter().any(|v| !v.is_finite()) {
                        f64::NAN
                    } else {
                        row.iter().cloned().fold(f64::INFINITY, f64::min)
                    }
                }
                "row_max" => {
                    if row.iter().any(|v| !v.is_finite()) {
                        f64::NAN
                    } else {
                        row.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
                    }
                }
                "row_total" => cols
                    .iter()
                    .map(|c| if c[i].is_finite() { c[i] } else { 0.0 })
                    .sum::<f64>(),
                "row_miss" => cols.iter().filter(|c| !c[i].is_finite()).count() as f64,
                _ => f64::NAN,
            }
        })
        .collect()
}

fn apply_one(vals: &[f64], func: &str) -> Result<Vec<f64>> {
    let f: fn(f64) -> f64 = match func {
        "log" | "ln" => f64::ln,
        "log2" => f64::log2,
        "log10" => f64::log10,
        "exp" => f64::exp,
        "sqrt" => f64::sqrt,
        "abs" => f64::abs,
        "floor" => f64::floor,
        "ceil" => f64::ceil,
        "round" => f64::round,
        "sin" => f64::sin,
        "cos" => f64::cos,
        "tan" => f64::tan,
        "asin" => f64::asin,
        "acos" => f64::acos,
        "atan" => f64::atan,
        "sign" | "signum" => f64::signum,
        "factorial" => |x: f64| {
            let n = x as u64;
            (1..=n).product::<u64>() as f64
        },
        "normal" | "normalden" => norm_pdf,
        "invnormal" | "qnorm" => |p: f64| t_quantile(p, 1e12),
        _ => return Err(err(format!("unknown unary transform '{func}'"))),
    };
    Ok(vals.iter().map(|&v| f(v)).collect())
}

fn apply_two(a: &[f64], b: &[f64], func: &str) -> Result<Vec<f64>> {
    if func == "round" {
        if b.len() != 1 && b.len() != a.len() {
            return Err(err(format!(
                "round(x, digits): digits must be scalar or same length as x ({} vs {})",
                a.len(),
                b.len()
            )));
        }
        let digits: Vec<f64> = if b.len() == 1 {
            vec![b[0]; a.len()]
        } else {
            b.to_vec()
        };
        return Ok(a
            .iter()
            .zip(digits.iter())
            .map(|(&x, &d)| {
                if d.is_infinite() || d.is_nan() {
                    return x;
                }
                let mult = 10.0_f64.powf(d);
                (x * mult).round() / mult
            })
            .collect());
    }
    if a.len() != b.len() {
        return Err(err(format!(
            "apply2: mismatched lengths {} vs {}",
            a.len(),
            b.len()
        )));
    }
    let f: fn(f64, f64) -> f64 = match func {
        "pow" => f64::powf,
        "mod" | "fmod" => f64::rem_euclid,
        "atan2" => f64::atan2,
        "max" => f64::max,
        "min" => f64::min,
        "comb" => |n: f64, k: f64| {
            let (n, k) = (n as u64, k as u64);
            if k > n {
                return 0.0;
            }
            let k = k.min(n - k);
            (1..=k).fold(1u64, |acc, i| acc * (n - k + i) / i) as f64
        },
        "ttail" => |df_v: f64, x: f64| 1.0 - t_pvalue_two(x, df_v) / 2.0,
        "invttail" => |df_v: f64, p: f64| t_quantile(1.0 - p, df_v),
        "chi2tail" => |df_v: f64, x: f64| chi2_pvalue(x, df_v),
        "Ftail" | "ftail" => |df1: f64, x: f64| f_pvalue(x, df1, 1000.0),
        _ => return Err(err(format!("unknown binary transform '{func}'"))),
    };
    Ok(a.iter().zip(b.iter()).map(|(&x, &y)| f(x, y)).collect())
}

fn apply_three(a: &[f64], b: &[f64], c: &[f64], func: &str) -> Result<Vec<f64>> {
    if a.len() != b.len() || b.len() != c.len() {
        return Err(err(format!(
            "apply3: mismatched lengths {}, {}, {}",
            a.len(),
            b.len(),
            c.len()
        )));
    }
    match func {
        "cond" => Ok(a
            .iter()
            .zip(b.iter().zip(c.iter()))
            .map(|(&cond, (&t, &f))| if cond != 0.0 { t } else { f })
            .collect()),
        "Ftail" | "ftail" => Ok(a
            .iter()
            .zip(b.iter().zip(c.iter()))
            .map(|(&df1, (&df2, &x))| f_pvalue(x, df1, df2))
            .collect()),
        "binomial" | "binomialp" => Ok(a
            .iter()
            .zip(b.iter().zip(c.iter()))
            .map(|(&n, (&k, &p))| {
                let (n, k) = (n as u64, k as u64);
                if k > n {
                    return 0.0;
                }
                let comb = {
                    let kk = k.min(n - k);
                    (1..=kk).fold(1u64, |acc, i| acc * (n - kk + i) / i) as f64
                };
                comb * p.powi(k as i32) * (1.0 - p).powi((n - k) as i32)
            })
            .collect()),
        _ => Err(err(format!("unknown ternary transform '{func}'"))),
    }
}

pub(in crate::lang::interpreter) fn apply_transform(op: &str, args: &[Value]) -> Result<Value> {
    let arg = |index: usize, name: &str| -> Result<&Value> {
        args.get(index)
            .ok_or_else(|| err(format!("transform: missing argument '{name}'")))
    };
    match op {
        "row_mean" | "row_sum" | "row_min" | "row_max" | "row_total" | "row_miss" => {
            let cols = row_columns(arg(0, "columns")?)?;
            Ok(f64_list(row_apply(&cols, op)))
        }
        "rank" => Ok(f64_list(rank(&f64_vec(arg(0, "values")?, "values")?))),
        "cumsum" => Ok(f64_list(cumsum(&f64_vec(arg(0, "values")?, "values")?))),
        "standardize" => Ok(f64_list(standardize(&f64_vec(
            arg(0, "values")?,
            "values",
        )?))),
        "iqr" => Ok(Value::Float(iqr(&f64_vec(arg(0, "values")?, "values")?))),
        "group" => Ok(f64_list(group(&string_vec(arg(0, "values")?, "values")?))),
        "apply" => {
            let func = match arg(0, "func")? {
                Value::Str(s) => s,
                _ => return Err(err("transform: func must be text")),
            };
            let a = f64_vec(arg(1, "a")?, "a")?;
            Ok(f64_list(apply_one(&a, func)?))
        }
        "apply2" => {
            let func = match arg(0, "func")? {
                Value::Str(s) => s,
                _ => return Err(err("transform: func must be text")),
            };
            let a = f64_vec(arg(1, "a")?, "a")?;
            let b = f64_vec(arg(2, "b")?, "b")?;
            Ok(f64_list(apply_two(&a, &b, func)?))
        }
        "apply3" => {
            let func = match arg(0, "func")? {
                Value::Str(s) => s,
                _ => return Err(err("transform: func must be text")),
            };
            let a = f64_vec(arg(1, "a")?, "a")?;
            let b = f64_vec(arg(2, "b")?, "b")?;
            let c = f64_vec(arg(3, "c")?, "c")?;
            Ok(f64_list(apply_three(&a, &b, &c, func)?))
        }
        "regexm" | "regexr" | "regexra" | "regexs" => {
            let s = match arg(0, "s")? {
                Value::Str(s) => s,
                _ => return Err(err("transform: string must be text")),
            };
            let pattern = match arg(1, "pattern")? {
                Value::Str(s) => s,
                _ => return Err(err("transform: pattern must be text")),
            };
            let re = regex::Regex::new(pattern).ok();
            match op {
                "regexm" => Ok(Value::Bool(
                    re.as_ref().map(|re| re.is_match(s)).unwrap_or(false),
                )),
                "regexs" => Ok(Value::Str(
                    re.as_ref()
                        .and_then(|re| re.captures(s))
                        .and_then(|caps| {
                            caps.get(1)
                                .or_else(|| caps.get(0))
                                .map(|m| m.as_str().to_string())
                        })
                        .unwrap_or_default(),
                )),
                _ => {
                    let replacement = match arg(2, "replacement")? {
                        Value::Str(s) => s,
                        _ => return Err(err("transform: replacement must be text")),
                    };
                    let out = re
                        .as_ref()
                        .map(|re| {
                            if op == "regexr" {
                                re.replace(s, replacement).into_owned()
                            } else {
                                re.replace_all(s, replacement).into_owned()
                            }
                        })
                        .unwrap_or_else(|| s.clone());
                    Ok(Value::Str(out))
                }
            }
        }
        "regexm_vec" | "regexr_vec" | "regexra_vec" | "regexs_vec" => {
            let strings = string_vec(arg(0, "strings")?, "strings")?;
            let pattern = match arg(1, "pattern")? {
                Value::Str(s) => s,
                _ => return Err(err("transform: pattern must be text")),
            };
            let re = regex::Regex::new(pattern).ok();
            match op {
                "regexm_vec" => Ok(f64_list(
                    strings
                        .iter()
                        .map(|s| {
                            if re.as_ref().map(|r| r.is_match(s)).unwrap_or(false) {
                                1.0
                            } else {
                                0.0
                            }
                        })
                        .collect(),
                )),
                "regexs_vec" => Ok(string_list(
                    strings
                        .iter()
                        .map(|s| {
                            re.as_ref()
                                .and_then(|r| r.captures(s))
                                .and_then(|caps| {
                                    caps.get(1)
                                        .or_else(|| caps.get(0))
                                        .map(|m| m.as_str().to_string())
                                })
                                .unwrap_or_default()
                        })
                        .collect(),
                )),
                _ => {
                    let replacement = match arg(2, "replacement")? {
                        Value::Str(s) => s,
                        _ => return Err(err("transform: replacement must be text")),
                    };
                    let out = strings
                        .iter()
                        .map(|s| match re.as_ref() {
                            Some(r) if op == "regexr_vec" => r.replace(s, replacement).into_owned(),
                            Some(r) => r.replace_all(s, replacement).into_owned(),
                            None => s.clone(),
                        })
                        .collect();
                    Ok(string_list(out))
                }
            }
        }
        other => Err(err(format!("transform: unknown op '{other}'"))),
    }
}
