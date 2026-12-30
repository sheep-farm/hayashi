use hayashi_lang::lang::ast::{Expr, Opt};
use hayashi_lang::lang::error::{HayashiError, Result};
use hayashi_lang::lang::host_extension::HostContext;
use hayashi_lang::lang::interpreter::value::Value;
use std::collections::HashMap;
use std::sync::Arc;

pub(crate) fn sfa_production(
    host: &mut HostContext<'_>,
    func: &str,
    args: &[Expr],
    opts: &[Opt],
    opt_map: &HashMap<String, Value>,
) -> Result<Value> {
    let (formula_ast, df) = host.extract_formula_args(args, opts, false)?;
    let (df, g_formula, display_names) = host.prepare_formula(&formula_ast, &df)?;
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
    let builtin = if func == "sfa_cost" {
        "sfa_cost"
    } else {
        "sfa_production"
    };
    if let Some(value) = host.call_builtin_plugin(builtin, plugin_args, plugin_options)? {
        return Ok(value);
    }
    Err(HayashiError::Runtime(format!(
        "{builtin}: no plugin registered for builtin '{builtin}' (register GreenersPlugin as 'greeners')"
    )))
}

pub(crate) fn bayes_sfa_production(
    host: &mut HostContext<'_>,
    func: &str,
    args: &[Expr],
    opts: &[Opt],
    opt_map: &HashMap<String, Value>,
) -> Result<Value> {
    let (formula_ast, df) = host.extract_formula_args(args, opts, false)?;
    let (df, g_formula, display_names) = host.prepare_formula(&formula_ast, &df)?;
    let mut plugin_options = HashMap::new();
    for key in ["burn", "draws"] {
        if let Some(value) = opt_map.get(key) {
            plugin_options.insert(key.to_string(), value.clone());
        }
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
    let builtin = if func == "bayes_sfa_cost" {
        "bayes_sfa_cost"
    } else {
        "bayes_sfa_production"
    };
    if let Some(value) = host.call_builtin_plugin(builtin, plugin_args, plugin_options)? {
        return Ok(value);
    }
    Err(HayashiError::Runtime(format!(
        "{builtin}: no plugin registered for builtin '{builtin}' (register GreenersPlugin as 'greeners')"
    )))
}

pub(crate) fn bayes_lm(
    host: &mut HostContext<'_>,
    _func: &str,
    args: &[Expr],
    opts: &[Opt],
    _opt_map: &HashMap<String, Value>,
) -> Result<Value> {
    let (formula_ast, df) = host.extract_formula_args(args, opts, false)?;
    let (df, g_formula, display_names) = host.prepare_formula(&formula_ast, &df)?;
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
    if let Some(value) = host.call_builtin_plugin("bayes_lm", plugin_args, plugin_options)? {
        return Ok(value);
    }
    Err(HayashiError::Runtime(
        "bayes_lm: no plugin registered for builtin 'bayes_lm' (register GreenersPlugin as 'greeners')"
            .into(),
    ))
}
