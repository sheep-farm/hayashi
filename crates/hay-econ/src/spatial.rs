use hayashi_lang::lang::ast::{Expr, Opt};
use hayashi_lang::lang::error::{HayashiError, Result};
use hayashi_lang::lang::host_extension::HostContext;
use hayashi_lang::lang::interpreter::value::Value;
use std::collections::HashMap;
use std::sync::Arc;

pub(crate) fn spatial_panel_sar(
    host: &mut HostContext<'_>,
    func: &str,
    args: &[Expr],
    opts: &[Opt],
    opt_map: &HashMap<String, Value>,
) -> Result<Value> {
    let (formula_ast, df) = host.extract_formula_args(args, opts, false)?;
    let (df, g_formula, display_names) = host.prepare_formula(&formula_ast, &df)?;
    let id_col = match opt_map.get("id") {
        Some(Value::Str(s)) => s.clone(),
        _ => {
            return Err(HayashiError::Runtime(
                "spatial_panel requires id=\"column\" option".into(),
            ))
        }
    };
    let w_value = match opt_map.get("w") {
        Some(value) => value.clone(),
        None => {
            return Err(HayashiError::Runtime(format!(
                "{func}() requires w=W option with a spatial weights matrix (list of lists)"
            )))
        }
    };
    let mut plugin_options = HashMap::new();
    plugin_options.insert("id".into(), Value::Str(id_col));
    plugin_options.insert("w".into(), w_value);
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
    let builtin = if func == "spatial_panel_sem" {
        "spatial_panel_sem"
    } else {
        "spatial_panel_sar"
    };
    if let Some(value) = host.call_builtin_plugin(builtin, plugin_args, plugin_options)? {
        return Ok(value);
    }
    Err(HayashiError::Runtime(format!(
        "{builtin}: no plugin registered for builtin '{builtin}' (register GreenersPlugin as 'greeners')"
    )))
}

pub(crate) fn spatial_durbin(
    host: &mut HostContext<'_>,
    func: &str,
    args: &[Expr],
    opts: &[Opt],
    opt_map: &HashMap<String, Value>,
) -> Result<Value> {
    let (formula_ast, df) = host.extract_formula_args(args, opts, false)?;
    let (df, g_formula, display_names) = host.prepare_formula(&formula_ast, &df)?;
    let id_col = match opt_map.get("id") {
        Some(Value::Str(s)) => s.clone(),
        _ => {
            return Err(HayashiError::Runtime(format!(
                "{func}() requires id=\"column\" option"
            )))
        }
    };
    let w_value = match opt_map.get("w") {
        Some(value) => value.clone(),
        None => {
            return Err(HayashiError::Runtime(format!(
                "{func}() requires w=W option with a spatial weights matrix (list of lists)"
            )))
        }
    };
    let mut plugin_options = HashMap::new();
    plugin_options.insert("id".into(), Value::Str(id_col));
    plugin_options.insert("w".into(), w_value);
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
    if let Some(value) = host.call_builtin_plugin("spatial_durbin", plugin_args, plugin_options)? {
        return Ok(value);
    }
    Err(HayashiError::Runtime(
        "spatial_durbin: no plugin registered for builtin 'spatial_durbin' (register GreenersPlugin as 'greeners')"
            .into(),
    ))
}

pub(crate) fn spatial_durbin_error(
    host: &mut HostContext<'_>,
    func: &str,
    args: &[Expr],
    opts: &[Opt],
    opt_map: &HashMap<String, Value>,
) -> Result<Value> {
    let (formula_ast, df) = host.extract_formula_args(args, opts, false)?;
    let (df, g_formula, display_names) = host.prepare_formula(&formula_ast, &df)?;
    let id_col = match opt_map.get("id") {
        Some(Value::Str(s)) => s.clone(),
        _ => {
            return Err(HayashiError::Runtime(format!(
                "{func}() requires id=\"column\" option"
            )))
        }
    };
    let w_value = match opt_map.get("w") {
        Some(value) => value.clone(),
        None => {
            return Err(HayashiError::Runtime(format!(
                "{func}() requires w=W option with a spatial weights matrix (list of lists)"
            )))
        }
    };
    let mut plugin_options = HashMap::new();
    plugin_options.insert("id".into(), Value::Str(id_col));
    plugin_options.insert("w".into(), w_value);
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
    if let Some(value) =
        host.call_builtin_plugin("spatial_durbin_error", plugin_args, plugin_options)?
    {
        return Ok(value);
    }
    Err(HayashiError::Runtime(
        "spatial_durbin_error: no plugin registered for builtin 'spatial_durbin_error' (register GreenersPlugin as 'greeners')"
            .into(),
    ))
}

pub(crate) fn spatial_sar(
    host: &mut HostContext<'_>,
    func: &str,
    args: &[Expr],
    opts: &[Opt],
    opt_map: &HashMap<String, Value>,
) -> Result<Value> {
    let (formula_ast, df) = host.extract_formula_args(args, opts, false)?;
    let (df, g_formula, display_names) = host.prepare_formula(&formula_ast, &df)?;
    let w_value = match opt_map.get("w") {
        Some(value) => value.clone(),
        None => {
            return Err(HayashiError::Runtime(format!(
                "{func}() requires w=W option with a spatial weights matrix (list of lists)"
            )))
        }
    };
    let mut plugin_options = HashMap::new();
    plugin_options.insert("w".into(), w_value);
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
    let builtin = if func == "spatial_sem" {
        "spatial_sem"
    } else {
        "spatial_sar"
    };
    if let Some(value) = host.call_builtin_plugin(builtin, plugin_args, plugin_options)? {
        return Ok(value);
    }
    Err(HayashiError::Runtime(format!(
        "{builtin}: no plugin registered for builtin '{builtin}' (register GreenersPlugin as 'greeners')"
    )))
}
