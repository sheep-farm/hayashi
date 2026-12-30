use hayashi_lang::lang::ast::{Expr, Opt};
use hayashi_lang::lang::error::{HayashiError, Result};
use hayashi_lang::lang::host_extension::HostContext;
use hayashi_lang::lang::interpreter::value::Value;
use std::collections::HashMap;
use std::sync::Arc;

pub(crate) fn nls_exp(
    host: &mut HostContext<'_>,
    func: &str,
    args: &[Expr],
    opts: &[Opt],
    opt_map: &HashMap<String, Value>,
) -> Result<Value> {
    let (formula_ast, df) = host.extract_formula_args(args, opts, false)?;
    let (df, g_formula, _display) = host.prepare_formula(&formula_ast, &df)?;
    let mut plugin_options = HashMap::new();
    for key in ["start", "max_iter", "tol"] {
        if let Some(value) = opt_map.get(key) {
            plugin_options.insert(key.to_string(), value.clone());
        }
    }
    let plugin_args = vec![
        Value::DataFrame(df),
        Value::Str(g_formula.dependent),
        Value::List(Arc::new(
            g_formula.independents.into_iter().map(Value::Str).collect(),
        )),
    ];
    if let Some(value) = host.call_builtin_plugin(func, plugin_args, plugin_options)? {
        return Ok(value);
    }
    Err(HayashiError::Runtime(format!(
        "{func}: no plugin registered for builtin '{func}' (register GreenersPlugin as 'greeners')"
    )))
}
