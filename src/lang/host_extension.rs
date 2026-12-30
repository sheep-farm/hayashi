//! Generic host extension point for language-level commands.
//!
//! The neutral core owns syntax, values, execution and the plugin boundary.
//! Language-specific econometric commands (formula adaptation, diagnostics,
//! post-estimation and display) can live in a host extension crate such as
//! `hay-econ` and register themselves through this trait without the core
//! depending on plugins or on that crate.

use crate::lang::ast::{Expr, Formula, Opt, Stmt};
use crate::lang::error::{HayashiError, Result};
use crate::lang::interpreter::value::{DiagResult, Value};
use crate::lang::interpreter::Interpreter;
use hay_data::{DataFrame, Formula as DataFormula};
use ndarray::{Array1, Array2, Array3};
use std::collections::HashMap;
use std::sync::Arc;

/// A language-level command handler registered on an interpreter.
///
/// Extensions are checked after the core capability groups and before
/// user-defined functions. Every handler returns `Ok(None)` for names it does
/// not own so multiple extensions can be registered together.
pub trait HostExtension: Send + Sync {
    /// Stable extension name used for registration errors and diagnostics.
    fn name(&self) -> &str;

    /// Global builtin aliases provided by this extension (used for unknown
    /// function suggestions and discovery).
    fn builtin_names(&self) -> &'static [&'static str] {
        &[]
    }

    /// Handles `func(...)` when it belongs to this extension.
    #[allow(clippy::too_many_arguments)]
    fn try_call(
        &self,
        host: &mut HostContext<'_>,
        func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Option<Value>>;

    /// Handles a language statement not owned by the neutral core.
    ///
    /// Returning `Ok(None)` lets the core execute the statement normally.
    fn try_exec_stmt(&self, _host: &mut HostContext<'_>, _stmt: &Stmt) -> Result<Option<()>> {
        Ok(None)
    }
}

/// Narrow, stable surface exposed to [`HostExtension`] implementations.
///
/// The interpreter internals stay private; extensions receive evaluated
/// values, formula materialization, neutral plugin-helper calls, value
/// constructors and output capture through this wrapper.
pub struct HostContext<'a> {
    interp: &'a mut Interpreter,
}

impl<'a> HostContext<'a> {
    pub(crate) fn new(interp: &'a mut Interpreter) -> Self {
        Self { interp }
    }

    pub fn eval_expr(&mut self, expr: &Expr) -> Result<Value> {
        self.interp.eval_expr(expr)
    }

    pub fn resolve_formula_allow_no_intercept(&mut self, expr: &Expr) -> Result<Formula> {
        self.interp.resolve_formula_allow_no_intercept(expr)
    }
    pub fn resolve_formula(&mut self, expr: &Expr) -> Result<Formula> {
        self.interp.resolve_formula(expr)
    }

    pub fn maybe_filter_df(&mut self, df: &Arc<DataFrame>, opts: &[Opt]) -> Result<Arc<DataFrame>> {
        self.interp.maybe_filter_df(df, opts)
    }

    pub fn resolve_var_list(&mut self, args: &[Expr], df: &DataFrame) -> Result<Vec<String>> {
        self.interp.resolve_var_list(args, df)
    }

    pub fn extract_formula_args(
        &mut self,
        args: &[Expr],
        opts: &[Opt],
        allow_no_intercept: bool,
    ) -> Result<(Formula, Arc<DataFrame>)> {
        self.interp
            .extract_formula_args(args, opts, allow_no_intercept)
    }
    #[allow(clippy::type_complexity)]
    pub fn extract_midas_args(
        &mut self,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<(Formula, Arc<DataFrame>, Arc<DataFrame>)> {
        self.interp.extract_midas_args(args, opts, opt_map)
    }

    #[allow(clippy::type_complexity)]
    pub fn prepare_formula(
        &mut self,
        formula: &Formula,
        df: &Arc<DataFrame>,
    ) -> Result<(Arc<DataFrame>, DataFormula, Vec<String>)> {
        self.interp.prepare_formula(formula, df)
    }

    #[allow(clippy::type_complexity)]
    pub fn prepare_formula_allow_no_intercept(
        &mut self,
        formula: &Formula,
        df: &Arc<DataFrame>,
    ) -> Result<(Arc<DataFrame>, DataFormula, Vec<String>)> {
        self.interp.prepare_formula_allow_no_intercept(formula, df)
    }

    pub fn get_value(&self, name: &str) -> Option<Value> {
        self.interp.env.get(name).cloned()
    }

    pub fn set_value(&mut self, name: &str, value: Value) -> Result<()> {
        self.interp.env.set(name, value)
    }

    pub fn runtime_error(&self, msg: impl Into<String>) -> HayashiError {
        self.interp.rt_err(msg)
    }
    pub fn type_error(&self, msg: impl Into<String>) -> HayashiError {
        self.interp.type_err(msg)
    }

    pub fn type_mismatch(&self, expected: &str, got: &Value) -> HayashiError {
        self.interp.type_mismatch(expected, got)
    }

    pub fn call_helper(
        &mut self,
        function: &str,
        args: Vec<Value>,
        options: HashMap<String, Value>,
    ) -> Result<Value> {
        self.interp.call_greeners_helper(function, args, options)
    }
    pub fn call_builtin_plugin(
        &mut self,
        builtin: &str,
        args: Vec<Value>,
        options: HashMap<String, Value>,
    ) -> Result<Option<Value>> {
        self.interp.call_builtin_plugin(builtin, args, options)
    }
    pub fn call_plugin(
        &mut self,
        namespace: &str,
        function: &str,
        args: Vec<Value>,
        options: HashMap<String, Value>,
    ) -> Result<Option<Value>> {
        self.interp
            .call_plugin_in_namespace(namespace, function, args, options)
    }

    pub fn panel_time(&self, df_name: &str) -> Option<String> {
        self.interp.panel_time(df_name)
    }
    pub fn set_panel_info(&mut self, df_name: &str, id_col: &str, time_col: &str) {
        self.interp.set_panel_info(df_name, id_col, time_col);
    }

    pub fn panel_id(&self, df_name: &str) -> Option<String> {
        self.interp.panel_id(df_name)
    }

    pub fn t_pvalue_two(t: f64, df: f64) -> f64 {
        Interpreter::stats_t_pvalue_two(t, df)
    }
    pub fn f_pvalue(stat: f64, df1: f64, df2: f64) -> f64 {
        Interpreter::stats_f_pvalue(stat, df1, df2)
    }

    pub fn f64_list_value(values: &[f64]) -> Value {
        Interpreter::f64_list_value(values)
    }

    pub fn helper_bool(value: &Value, key: &str) -> Result<bool> {
        Interpreter::helper_bool(value, key)
    }

    pub fn helper_bool_vec(value: &Value, key: &str) -> Result<Vec<bool>> {
        Interpreter::helper_bool_vec(value, key)
    }

    pub fn transform_f64_vec(value: &Value) -> Result<Vec<f64>> {
        Interpreter::transform_f64_vec(value)
    }

    pub fn chi2_pvalue(stat: f64, df: f64) -> f64 {
        Interpreter::stats_chi2_pvalue(stat, df)
    }

    pub fn norm_cdf(x: f64) -> f64 {
        Interpreter::stats_norm_cdf(x)
    }

    pub fn nan_last_cmp(a: &f64, b: &f64) -> std::cmp::Ordering {
        Interpreter::stats_nan_last_cmp(a, b)
    }

    pub fn call_builtin_peer(
        &mut self,
        builtin: &str,
        function: &str,
        args: Vec<Value>,
        options: HashMap<String, Value>,
    ) -> Result<Option<Value>> {
        self.interp
            .call_builtin_peer(builtin, function, args, options)
    }

    #[allow(clippy::type_complexity)]
    pub fn plugin_tensor_result(
        &mut self,
        builtin: &str,
        helper: &str,
        model_val: Value,
        steps: usize,
        error_prefix: &str,
    ) -> Result<(Array3<f64>, usize, Vec<String>, usize, Option<String>)> {
        self.interp
            .plugin_tensor_result(builtin, helper, model_val, steps, error_prefix)
    }

    pub fn column_f64(&self, df: &DataFrame, name: &str) -> Result<Array1<f64>> {
        let col = df
            .get_column(name)
            .map_err(|_| HayashiError::Runtime(format!("column '{name}' not found")))?;
        Ok(col.to_float())
    }
    pub fn remove_value(&mut self, name: &str) {
        self.interp.env.remove(name);
    }

    pub fn ols_t_test(
        &mut self,
        ols: &crate::lang::interpreter::ols_view::OlsView,
        r: &Array1<f64>,
        q: f64,
    ) -> Result<(f64, f64)> {
        self.interp.ols_t_test(ols, r, q)
    }

    pub fn ols_delta_method(
        &mut self,
        ols: &crate::lang::interpreter::ols_view::OlsView,
        grad: &Array1<f64>,
        g_hat: f64,
    ) -> Result<(f64, f64, f64)> {
        self.interp.ols_delta_method(ols, grad, g_hat)
    }
    pub fn ols_f_test(
        &mut self,
        ols: &crate::lang::interpreter::ols_view::OlsView,
        indices: &[usize],
    ) -> Result<(f64, f64)> {
        self.interp.ols_f_test(ols, indices)
    }

    pub fn t_critical_95(df: f64) -> f64 {
        crate::lang::interpreter::t_critical_95(df)
    }

    pub fn matrix_value_table(&self, prefix: &str, matrix: &Array2<f64>) -> Result<Value> {
        self.interp.matrix_value_table(prefix, matrix)
    }
    pub fn dict_to_dataframe(&self, map: &HashMap<String, Value>) -> Result<DataFrame> {
        self.interp.dict_to_dataframe(map)
    }

    pub fn print(&self, text: &str) {
        crate::print_output(text);
    }

    pub fn f64_value_list(values: &[f64]) -> Value {
        Interpreter::f64_value_list(values)
    }

    pub fn i64_list_value(values: &[i64]) -> Value {
        Interpreter::i64_list_value(values)
    }

    pub fn string_value_list(values: &[String]) -> Value {
        Interpreter::string_value_list(values)
    }

    pub fn helper_f64(value: &Value, key: &str) -> Result<f64> {
        Interpreter::helper_f64(value, key)
    }

    pub fn helper_i64(value: &Value, key: &str) -> Result<i64> {
        Interpreter::helper_i64(value, key)
    }

    pub fn helper_str(value: &Value, key: &str) -> Result<String> {
        Interpreter::helper_str(value, key)
    }

    pub fn helper_vec_f64(value: &Value, key: &str) -> Result<Vec<f64>> {
        Interpreter::helper_vec_f64(value, key)
    }

    pub fn helper_string_vec(value: &Value, key: &str) -> Result<Vec<String>> {
        Interpreter::helper_string_vec(value, key)
    }
    pub fn helper_i64_vec(value: &Value, key: &str) -> Result<Vec<i64>> {
        Interpreter::helper_i64_vec(value, key)
    }

    pub fn helper_matrix(value: &Value, key: &str) -> Result<Array2<f64>> {
        Interpreter::helper_matrix(value, key)
    }

    pub fn diag_with(rendered: String, fields: HashMap<String, Value>) -> Value {
        Value::DiagResult(Arc::new(DiagResult { rendered, fields }))
    }
    pub fn is_capturing(&self) -> bool {
        self.interp.is_capturing()
    }

    pub fn stored_models_len(&self) -> usize {
        self.interp.stored_models_len()
    }

    pub fn push_stored_model(&mut self, value: Value) {
        self.interp.push_stored_model(value);
    }

    pub fn clear_stored_models(&mut self) {
        self.interp.clear_stored_models();
    }

    pub fn stored_models_clone(&self) -> Vec<Value> {
        self.interp.stored_models_clone()
    }

    pub fn var_labels(&self, df_name: &str) -> Option<HashMap<String, String>> {
        self.interp.var_labels(df_name)
    }

    pub fn set_var_label(&mut self, df_name: &str, var_name: &str, description: &str) {
        self.interp.set_var_label(df_name, var_name, description);
    }

    pub fn call_panel_helper(
        &mut self,
        op: &str,
        args: Vec<Value>,
        options: HashMap<String, Value>,
    ) -> Result<Value> {
        self.interp.call_panel_helper(op, args, options)
    }

    pub fn equation_value_table(&self, y: &Array1<f64>, x: &Array2<f64>) -> Result<Value> {
        self.interp.equation_value_table(y, x)
    }

    pub fn get_rng(&mut self) -> Box<dyn rand::RngCore> {
        self.interp.get_rng()
    }

    pub fn eval_call(&mut self, func: &str, args: &[Expr], opts: &[Opt]) -> Result<Value> {
        self.interp.eval_call(func, args, opts)
    }

    pub fn eval_col_expr(&mut self, expr: &Expr, df: &DataFrame) -> Result<Vec<f64>> {
        self.interp.eval_col_expr(expr, df)
    }

    #[allow(clippy::type_complexity)]
    pub fn extract_panel_args(
        &mut self,
        args: &[Expr],
        opt_map: &HashMap<String, Value>,
    ) -> Result<(Formula, Arc<DataFrame>, String, String)> {
        self.interp.extract_panel_args(args, opt_map)
    }

    #[allow(clippy::type_complexity)]
    pub fn extract_panel_args_allow_no_intercept(
        &mut self,
        args: &[Expr],
        opt_map: &HashMap<String, Value>,
    ) -> Result<(Formula, Arc<DataFrame>, String, String)> {
        self.interp
            .extract_panel_args_allow_no_intercept(args, opt_map)
    }

    pub fn get_time_col(&self, df_name: &str, opt_map: &HashMap<String, Value>) -> Result<String> {
        self.interp.get_time_col(df_name, opt_map)
    }
}

impl Interpreter {
    /// Registers a language-level host extension.
    pub fn register_extension(&mut self, extension: Arc<dyn HostExtension>) -> Result<()> {
        let name = extension.name().trim();
        if name.is_empty() {
            return Err(HayashiError::Runtime(
                "register_extension: name cannot be empty".into(),
            ));
        }
        if self
            .extensions
            .iter()
            .any(|existing| existing.name() == name)
        {
            return Err(HayashiError::Runtime(format!(
                "register_extension: extension '{name}' is already registered"
            )));
        }
        for builtin in extension.builtin_names() {
            if self
                .extensions
                .iter()
                .any(|existing| existing.builtin_names().contains(builtin))
            {
                return Err(HayashiError::Runtime(format!(
                    "register_extension: builtin '{builtin}' is already provided by another extension"
                )));
            }
        }
        self.extensions.push(extension);
        Ok(())
    }

    /// Removes a registered extension by name; returns true if it existed.
    pub fn unregister_extension(&mut self, name: &str) -> bool {
        let before = self.extensions.len();
        self.extensions.retain(|ext| ext.name() != name);
        self.extensions.len() != before
    }

    pub fn extension_builtin_names(&self) -> Vec<&'static str> {
        self.extensions
            .iter()
            .flat_map(|ext| ext.builtin_names().iter().copied())
            .collect()
    }

    pub(super) fn call_extensions(
        &mut self,
        func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Option<Value>> {
        let extensions = self.extensions.clone();
        for extension in extensions {
            let mut host = HostContext::new(self);
            if let Some(value) = extension.try_call(&mut host, func, args, opts, opt_map)? {
                return Ok(Some(value));
            }
        }
        Ok(None)
    }

    pub(super) fn call_stmt_extensions(&mut self, stmt: &Stmt) -> Result<bool> {
        let extensions = self.extensions.clone();
        for extension in extensions {
            let mut host = HostContext::new(self);
            if extension.try_exec_stmt(&mut host, stmt)?.is_some() {
                return Ok(true);
            }
        }
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct EchoExtension;

    impl HostExtension for EchoExtension {
        fn name(&self) -> &str {
            "echo"
        }

        fn builtin_names(&self) -> &'static [&'static str] {
            &["echo_ext"]
        }

        fn try_call(
            &self,
            _host: &mut HostContext<'_>,
            func: &str,
            _args: &[Expr],
            _opts: &[Opt],
            _opt_map: &HashMap<String, Value>,
        ) -> Result<Option<Value>> {
            if func == "echo_ext" {
                Ok(Some(Value::Int(42)))
            } else {
                Ok(None)
            }
        }
    }

    #[test]
    fn host_extension_dispatch_and_registration() {
        let mut interp = Interpreter::new();
        interp
            .register_extension(Arc::new(EchoExtension))
            .expect("register extension");
        crate::lang::run_source("let result = echo_ext()", &mut interp)
            .expect("extension dispatch");
        let value = interp.env.get("result").cloned().expect("result binding");
        assert!(matches!(value, Value::Int(42)));
        assert_eq!(interp.extension_builtin_names(), vec!["echo_ext"]);
        assert!(interp.register_extension(Arc::new(EchoExtension)).is_err());
        assert!(interp.unregister_extension("echo"));
        assert!(!interp.unregister_extension("echo"));
    }
}
