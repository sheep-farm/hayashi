//! Numerical linear algebra and ODE plugin for Hayashi.
//!
//! The crate is an independent in-process plugin registered as `num` by the
//! bundled hosts. It depends on neutral Arrow/plugin types plus pure-Rust
//! numerical crates (`nalgebra`, `faer`, `diffsol`, `ode_solvers` and
//! `meval`); it performs no network or filesystem access.
//!
//! Namespace: `num`. Functions:
//! - `solve`, `lstsq`, `inverse`, `det`, `lu`, `qr`, `cholesky`, `svd`,
//!   `eigen`, `pinv`, `rank`, `cond`, `matrix_exp`, `matmul` — dense linear
//!   algebra via nalgebra/faer;
//! - `dot`, `norm`, `transpose`, `trace`, `outer`, `diag` — vector/matrix helpers;
//! - `ode` — adaptive/fixed ODE integration with expression right-hand sides
//!   (`rk4`/`dopri5`/`dop853` via ode_solvers, `tsit45`/`trbdf2`/`esdirk34`/
//!   `bdf` via diffsol);
//! - `ode_linear` — linear ODE systems `y' = A y + b`;
//! - `ode_dae` — semi-explicit DAEs `M y' = f(t, y)` via diffsol;
//! - `info` — plugin/backends metadata.

use hay_plugin_api::{Plugin, PluginError, PluginValue};
use std::collections::BTreeMap;

mod linalg;
mod ode;
mod util;

/// Numerical linear algebra and ODE in-process plugin.
#[derive(Default)]
pub struct NumPlugin;

impl NumPlugin {
    pub fn new() -> Self {
        Self
    }
}

impl Plugin for NumPlugin {
    fn name(&self) -> &str {
        "num"
    }

    fn version(&self) -> &str {
        env!("CARGO_PKG_VERSION")
    }

    fn description(&self) -> Option<&str> {
        Some("Numerical linear algebra and ODE/DAE solvers backed by nalgebra, faer, diffsol and ode_solvers")
    }

    fn clone_box(&self) -> Option<Box<dyn Plugin>> {
        Some(Box::new(Self))
    }

    fn call(&mut self, func: &str, args: &[PluginValue]) -> Result<PluginValue, PluginError> {
        self.call_with_options(func, args, &BTreeMap::new())
    }

    fn call_with_options(
        &mut self,
        func: &str,
        args: &[PluginValue],
        options: &BTreeMap<String, PluginValue>,
    ) -> Result<PluginValue, PluginError> {
        let result = match func {
            "info" => handle_info(options),
            "solve" => linalg::handle_solve(args, options),
            "lstsq" => linalg::handle_lstsq(args, options),
            "inverse" => linalg::handle_inverse(args, options),
            "det" => linalg::handle_det(args, options),
            "lu" => linalg::handle_lu(args, options),
            "qr" => linalg::handle_qr(args, options),
            "cholesky" => linalg::handle_cholesky(args, options),
            "svd" => linalg::handle_svd(args, options),
            "eigen" => linalg::handle_eigen(args, options),
            "pinv" => linalg::handle_pinv(args, options),
            "rank" => linalg::handle_rank(args, options),
            "cond" => linalg::handle_cond(args, options),
            "matrix_exp" => linalg::handle_matrix_exp(args, options),
            "matmul" => linalg::handle_matmul(args, options),
            "dot" => linalg::handle_dot(args, options),
            "norm" => linalg::handle_norm(args, options),
            "transpose" => linalg::handle_transpose(args, options),
            "trace" => linalg::handle_trace(args, options),
            "outer" => linalg::handle_outer(args, options),
            "diag" => linalg::handle_diag(args, options),
            "ode" => ode::handle_ode(args, options),
            "ode_linear" => ode::handle_ode_linear(args, options),
            "ode_dae" => ode::handle_ode_dae(args, options),
            other => Err(format!("unknown function '{other}'")),
        };
        result.map_err(PluginError::new)
    }
}

fn handle_info(options: &BTreeMap<String, PluginValue>) -> Result<PluginValue, String> {
    util::reject_unknown_options(options, &[])?;
    Ok(PluginValue::dict(vec![
        ("plugin", PluginValue::Text("hay-num".into())),
        ("namespace", PluginValue::Text("num".into())),
        ("version", PluginValue::Text(env!("CARGO_PKG_VERSION").into())),
        (
            "description",
            PluginValue::Text(
                "Numerical linear algebra and ODE/DAE solvers backed by nalgebra, faer, diffsol and ode_solvers"
                    .into(),
            ),
        ),
        ("pure_rust", PluginValue::Bool(true)),
        ("offline", PluginValue::Bool(true)),
        (
            "backends",
            PluginValue::string_array(vec![
                "nalgebra".into(),
                "faer".into(),
                "diffsol".into(),
                "ode_solvers".into(),
                "meval".into(),
            ]),
        ),
        (
            "functions",
            PluginValue::string_array(vec![
                "info".into(),
                "solve".into(),
                "lstsq".into(),
                "inverse".into(),
                "det".into(),
                "lu".into(),
                "qr".into(),
                "cholesky".into(),
                "svd".into(),
                "eigen".into(),
                "pinv".into(),
                "rank".into(),
                "cond".into(),
                "matrix_exp".into(),
                "matmul".into(),
                "dot".into(),
                "norm".into(),
                "transpose".into(),
                "trace".into(),
                "outer".into(),
                "diag".into(),
                "ode".into(),
                "ode_linear".into(),
                "ode_dae".into(),
            ]),
        ),
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn info_lists_num_functions() {
        let mut plugin = NumPlugin::new();
        let info = plugin.call("info", &[]).expect("info should succeed");
        let dict = info.as_dict().expect("info is a dict");
        assert_eq!(dict["namespace"].as_str(), Some("num"));
        assert_eq!(dict["functions"].as_array().unwrap().len(), 24);
    }
}
