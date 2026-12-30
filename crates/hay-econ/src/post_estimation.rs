use hayashi_lang::lang::ast::Expr;
use hayashi_lang::lang::error::{HayashiError, Result};
use hayashi_lang::lang::host_extension::HostContext;
use hayashi_lang::lang::interpreter::ols_view::OlsView;
use hayashi_lang::lang::interpreter::value::Value;
use ndarray::Array1;
use std::collections::HashMap;
use std::sync::Arc;

pub(crate) fn nlcom(host: &mut HostContext<'_>, args: &[Expr]) -> Result<Value> {
    if args.len() < 2 {
        return Err(HayashiError::Runtime("nlcom(model, expression)".into()));
    }
    let model_val = host.eval_expr(&args[0])?;
    let ols = OlsView::require(&model_val, "nlcom")?;
    let names = ols.variable_names.clone();
    let params = ols.params.clone();
    let k = params.len();
    let expr = &args[1];

    // save existing variables and bind coefficients
    let mut saved: Vec<(String, Option<Value>)> = Vec::new();
    for (i, name) in names.iter().enumerate() {
        saved.push((name.clone(), host.get_value(name)));
        host.set_value(name, Value::Float(params[i]))?;
    }

    // avaliar g(β̂)
    let g = match host.eval_expr(expr)? {
        Value::Float(f) => f,
        Value::Int(i) => i as f64,
        _ => {
            for (name, old) in &saved {
                match old {
                    Some(v) => {
                        host.set_value(name, v.clone())?;
                    }
                    None => {
                        host.remove_value(name);
                    }
                }
            }
            return Err(HayashiError::Type(
                "nlcom: expression must evaluate to a number".into(),
            ));
        }
    };

    // numerical gradient (central differences)
    let h = 1e-7;
    let mut grad = ndarray::Array1::<f64>::zeros(k);
    for j in 0..k {
        let orig = params[j];
        host.set_value(&names[j], Value::Float(orig + h))?;
        let g_plus = match host.eval_expr(expr)? {
            Value::Float(f) => f,
            Value::Int(i) => i as f64,
            _ => g,
        };
        host.set_value(&names[j], Value::Float(orig - h))?;
        let g_minus = match host.eval_expr(expr)? {
            Value::Float(f) => f,
            Value::Int(i) => i as f64,
            _ => g,
        };
        grad[j] = (g_plus - g_minus) / (2.0 * h);
        host.set_value(&names[j], Value::Float(orig))?;
    }

    // restore variables
    for (name, old) in &saved {
        match old {
            Some(v) => {
                host.set_value(name, v.clone())?;
            }
            None => {
                host.remove_value(name);
            }
        }
    }

    // SE = sqrt(g' V g), V = σ²(X'X)⁻¹ (computed by Greeners plugin)
    let (se, t, p) = host.ols_delta_method(&ols, &grad, g)?;

    println!("\n{:=^60}", " nlcom ");
    println!("  g(β̂) = {g:.6}");
    println!("  SE    = {se:.6}   (delta method)");
    println!("  t     = {t:.4}   p = {p:.4}");
    let sig = if p < 0.01 {
        "***"
    } else if p < 0.05 {
        "**"
    } else if p < 0.10 {
        "*"
    } else {
        ""
    };
    if !sig.is_empty() {
        println!("  {sig}");
    }
    println!("{:=^60}\n", "");
    Ok(Value::Float(g))
}

pub(crate) fn lincom(
    host: &mut HostContext<'_>,
    args: &[Expr],
    opt_map: &HashMap<String, Value>,
) -> Result<Value> {
    if args.is_empty() {
        return Err(HayashiError::Runtime(
            "lincom() requires an OLS model".into(),
        ));
    }

    let model_val = host.eval_expr(&args[0])?;
    let ols = OlsView::require(&model_val, "lincom")?;

    let var_names: Vec<String> = ols.variable_names.clone();

    let k = var_names.len();

    // monta vetor de contraste c alinhado com var_names
    // aceita "const" (Greeners) e "_cons" (Stata-compat) como aliases
    let mut c = Array1::<f64>::zeros(k);
    let mut found = false;
    for (idx, greeners_name) in var_names.iter().enumerate() {
        let lookup = if greeners_name == "const" {
            "_cons"
        } else {
            greeners_name.as_str()
        };
        let val = opt_map
            .get(lookup)
            .or_else(|| opt_map.get(greeners_name.as_str()));
        if let Some(v) = val {
            let mult = match v {
                Value::Float(f) => *f,
                Value::Int(i) => *i as f64,
                _ => {
                    return Err(HayashiError::Type(format!(
                        "{greeners_name}= must be numeric"
                    )))
                }
            };
            c[idx] = mult;
            found = true;
        }
    }

    if !found {
        let available: Vec<&str> = var_names
            .iter()
            .map(|n| if n == "const" { "_cons" } else { n.as_str() })
            .collect();
        return Err(HayashiError::Runtime(format!(
            "no coefficients found — available: {}",
            available.join(", ")
        )));
    }

    // estimativa pontual c'β
    let estimate = c.dot(&ols.params);

    let (t, p) = host.ols_t_test(&ols, &c, 0.0)?;

    let se = if t.abs() > 1e-15 { estimate / t } else { 0.0 };
    let df_t = ols.df_resid as f64;
    let tc = HostContext::t_critical_95(df_t);

    // readable label for the combination
    let display_name = |n: &str| {
        if n == "const" {
            "_cons".to_string()
        } else {
            n.to_string()
        }
    };
    let expr_label: String = var_names
        .iter()
        .zip(c.iter())
        .filter(|(_, &m)| m != 0.0)
        .enumerate()
        .map(|(i, (name, &mult))| {
            let dname = display_name(name);
            let term = if mult == 1.0 {
                dname
            } else if mult == -1.0 {
                format!("-{dname}")
            } else {
                format!("{mult}*{dname}")
            };
            if i == 0 {
                term
            } else if mult < 0.0 {
                format!(" - {}", &term[1..])
            } else {
                format!(" + {term}")
            }
        })
        .collect();

    let sep = "─".repeat(64);
    println!("\nlincom: {expr_label}");
    println!("{sep}");
    println!(
        "{:<12} {:>10} {:>10} {:>8} {:>10}",
        "Estimate", "Std.Err.", "t", "df", "p"
    );
    println!("{sep}");
    println!(
        "{:<12.6} {:>10.6} {:>10.4} {:>8.1} {:>10.4}",
        estimate, se, t, df_t, p
    );
    println!("{sep}");
    let ci_lower = estimate - tc * se;
    let ci_upper = estimate + tc * se;
    println!("95% CI: [{:.6},  {:.6}]", ci_lower, ci_upper);
    println!();

    let mut map = HashMap::new();
    map.insert("estimate".into(), Value::Float(estimate));
    map.insert("std_err".into(), Value::Float(se));
    map.insert("t".into(), Value::Float(t));
    map.insert("df".into(), Value::Float(df_t));
    map.insert("p_value".into(), Value::Float(p));
    map.insert("ci_lower".into(), Value::Float(ci_lower));
    map.insert("ci_upper".into(), Value::Float(ci_upper));
    map.insert("expression".into(), Value::Str(expr_label));
    Ok(Value::Dict(Arc::new(map)))
}
