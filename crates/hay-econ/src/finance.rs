use hayashi_lang::lang::ast::{Expr, Opt};
use hayashi_lang::lang::error::{HayashiError, Result};
use hayashi_lang::lang::host_extension::HostContext;
use hayashi_lang::lang::interpreter::value::Value;
use std::collections::HashMap;
use std::sync::Arc;

pub(crate) fn fmb(
    host: &mut HostContext<'_>,
    _func: &str,
    args: &[Expr],
    _opts: &[Opt],
    opt_map: &HashMap<String, Value>,
) -> Result<Value> {
    if args.len() < 2 {
        return Err(HayashiError::Runtime("fmb(formula, df, time=col)".into()));
    }
    let formula_ast = host.resolve_formula(&args[0])?;
    let df_name = match &args[1] {
        Expr::Var(n) => n.clone(),
        _ => {
            return Err(HayashiError::Type(
                "second argument must be DataFrame".into(),
            ))
        }
    };
    let df = match host.get_value(&df_name) {
        Some(Value::DataFrame(d)) => d,
        _ => return Err(host.runtime_error(format!("'{df_name}' is not a DataFrame"))),
    };
    let time_col = match opt_map.get("time") {
        Some(Value::Str(s)) => s.clone(),
        _ => host.panel_time(&df_name).ok_or_else(|| {
            HayashiError::Runtime("fmb requires time=col or xtset(df, id, time)".into())
        })?,
    };
    let nw_lags: usize = match opt_map.get("nw") {
        Some(Value::Int(v)) => *v as usize,
        Some(Value::Float(v)) => *v as usize,
        Some(Value::Str(s)) => s.parse().unwrap_or(0),
        _ => 0,
    };
    let (df, g_formula, _display) = host.prepare_formula(&formula_ast, &df)?;
    let plugin_args = vec![
        Value::DataFrame(df),
        Value::Str(g_formula.dependent),
        Value::List(Arc::new(
            g_formula.independents.into_iter().map(Value::Str).collect(),
        )),
        Value::Str(time_col),
        Value::Int(nw_lags as i64),
    ];
    if let Some(value) = host.call_builtin_plugin("fmb", plugin_args, HashMap::new())? {
        return Ok(value);
    }
    Err(HayashiError::Runtime(
        "fmb: no plugin registered for builtin 'fmb' (register GreenersPlugin as 'greeners')"
            .into(),
    ))
}

pub(crate) fn portsort(
    host: &mut HostContext<'_>,
    _func: &str,
    args: &[Expr],
    opts: &[Opt],
    opt_map: &HashMap<String, Value>,
) -> Result<Value> {
    if args.len() < 3 {
        return Err(HayashiError::Runtime(
            "portsort(df, ret_var, sort_var, n=5)".into(),
        ));
    }
    let df_name = match &args[0] {
        Expr::Var(n) => n.clone(),
        _ => {
            return Err(HayashiError::Type(
                "first argument must be a DataFrame".into(),
            ))
        }
    };
    let df_raw = match host.get_value(&df_name) {
        Some(Value::DataFrame(d)) => d,
        _ => return Err(host.runtime_error(format!("'{df_name}' is not a DataFrame"))),
    };
    let df = host.maybe_filter_df(&df_raw, opts)?;
    let ret_name = match &args[1] {
        Expr::Var(n) | Expr::Str(n) => n.clone(),
        _ => {
            return Err(HayashiError::Type(
                "second argument must be return variable".into(),
            ))
        }
    };
    let sort_name = match &args[2] {
        Expr::Var(n) | Expr::Str(n) => n.clone(),
        _ => {
            return Err(HayashiError::Type(
                "third argument must be sort variable".into(),
            ))
        }
    };
    let n_ports: usize = match opt_map.get("n") {
        Some(Value::Int(v)) => (*v).max(2) as usize,
        Some(Value::Float(v)) => (*v as usize).max(2),
        _ => 5,
    };
    let ret_col = host.column_f64(&df, &ret_name)?;
    let sort_col = host.column_f64(&df, &sort_name)?;
    let value = host
        .call_plugin(
            "frenchrs",
            "portfolio_sort",
            vec![
                HostContext::f64_value_list(&ret_col.to_vec()),
                HostContext::f64_value_list(&sort_col.to_vec()),
                Value::Int(n_ports as i64),
                Value::Str(ret_name),
                Value::Str(sort_name),
            ],
            HashMap::new(),
        )?
        .ok_or_else(|| {
            host.runtime_error(
                "portsort: no plugin registered for namespace 'frenchrs' (register FrenchrsPlugin as 'frenchrs')",
            )
        })?;
    Ok(value)
}

pub(crate) fn doublesort(
    host: &mut HostContext<'_>,
    _func: &str,
    args: &[Expr],
    opts: &[Opt],
    opt_map: &HashMap<String, Value>,
) -> Result<Value> {
    if args.len() < 4 {
        return Err(HayashiError::Runtime(
            "doublesort(df, ret, sort1, sort2, n1=5, n2=5)".into(),
        ));
    }
    let df_name = match &args[0] {
        Expr::Var(n) => n.clone(),
        _ => {
            return Err(HayashiError::Type(
                "first argument must be a DataFrame".into(),
            ))
        }
    };
    let df_raw = match host.get_value(&df_name) {
        Some(Value::DataFrame(d)) => d,
        _ => return Err(host.runtime_error(format!("'{df_name}' is not a DataFrame"))),
    };
    let df = host.maybe_filter_df(&df_raw, opts)?;
    let ret_name = match &args[1] {
        Expr::Var(n) | Expr::Str(n) => n.clone(),
        _ => return Err(HayashiError::Type("ret var".into())),
    };
    let s1_name = match &args[2] {
        Expr::Var(n) | Expr::Str(n) => n.clone(),
        _ => return Err(HayashiError::Type("sort1 var".into())),
    };
    let s2_name = match &args[3] {
        Expr::Var(n) | Expr::Str(n) => n.clone(),
        _ => return Err(HayashiError::Type("sort2 var".into())),
    };
    let n1: usize = match opt_map.get("n1") {
        Some(Value::Int(v)) => (*v).max(2) as usize,
        _ => 5,
    };
    let n2: usize = match opt_map.get("n2") {
        Some(Value::Int(v)) => (*v).max(2) as usize,
        _ => 5,
    };
    let ret_col = host.column_f64(&df, &ret_name)?;
    let s1_col = host.column_f64(&df, &s1_name)?;
    let s2_col = host.column_f64(&df, &s2_name)?;
    let value = host
        .call_plugin(
            "frenchrs",
            "double_sort",
            vec![
                HostContext::f64_value_list(&ret_col.to_vec()),
                HostContext::f64_value_list(&s1_col.to_vec()),
                HostContext::f64_value_list(&s2_col.to_vec()),
                Value::Int(n1 as i64),
                Value::Int(n2 as i64),
                Value::Str(ret_name),
                Value::Str(s1_name),
                Value::Str(s2_name),
            ],
            HashMap::new(),
        )?
        .ok_or_else(|| {
            host.runtime_error(
                "doublesort: no plugin registered for namespace 'frenchrs' (register FrenchrsPlugin as 'frenchrs')",
            )
        })?;
    Ok(value)
}
