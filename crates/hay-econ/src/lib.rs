//! Language-level econometric adaptation layer for Hayashi hosts.
//!
//! The crate implements [`HostExtension`] on top of the neutral core API.
//! It owns formula adaptation, diagnostic display and post-estimation command
//! orchestration while numerical work stays in registered plugins.

mod diagnostics;
mod iv;
mod margins;
mod post_estimation;
mod predict;
mod timeseries;

use hayashi_lang::lang::ast::{Expr, Opt, Stmt};
use hayashi_lang::lang::error::Result;
use hayashi_lang::lang::host_extension::{HostContext, HostExtension};
use hayashi_lang::lang::interpreter::value::Value;
use std::collections::HashMap;

/// First-party language-level econometrics extension.
#[derive(Default)]
pub struct EconExtension;

impl EconExtension {
    pub fn new() -> Self {
        Self
    }
}

impl HostExtension for EconExtension {
    fn name(&self) -> &str {
        "hay-econ"
    }

    fn builtin_names(&self) -> &'static [&'static str] {
        &[
            "weak_iv",
            "estat_overid",
            "sargan",
            "overid",
            "sargan_test",
            "estat_endog",
            "endog_test",
            "dwh",
            "estat_classification",
            "classification",
            "lroc",
            "roc",
            "estat_roc",
            "estat_gof",
            "hosmer_lemeshow",
            "hltest",
            "linktest",
            "influence",
            "margins",
            "marginsplot",
            "margins_plot",
            "nlcom",
            "lincom",
            "vecm",
            "var",
            "irf",
            "fevd",
            "arima",
            "sarima",
            "autoreg",
            "ar",
            "ardl",
            "kalman",
            "kfilter",
            "ssm",
            "forecast",
            "fcast",
            "predict_h",
        ]
    }

    fn try_call(
        &self,
        host: &mut HostContext<'_>,
        func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Option<Value>> {
        let value = match func {
            "weak_iv" => Some(iv::weak_iv(host, args)?),
            "estat_overid" | "sargan" | "overid" | "sargan_test" => {
                Some(iv::estat_overid(host, args)?)
            }
            "estat_endog" | "endog_test" | "dwh" => Some(iv::estat_endog(host, args)?),
            "estat_classification" | "classification" => {
                Some(diagnostics::estat_classification(host, args, opt_map)?)
            }
            "lroc" | "roc" | "estat_roc" => Some(diagnostics::lroc(host, args)?),
            "estat_gof" | "hosmer_lemeshow" | "hltest" => {
                Some(diagnostics::estat_gof(host, args, opt_map)?)
            }
            "linktest" => Some(diagnostics::linktest(host, args)?),
            "influence" => Some(diagnostics::influence(host, args)?),
            "margins" => Some(margins::margins(host, args, opts, opt_map)?),
            "marginsplot" | "margins_plot" => Some(margins::marginsplot(host, args, opt_map)?),
            "nlcom" => Some(post_estimation::nlcom(host, args)?),
            "lincom" => Some(post_estimation::lincom(host, args, opt_map)?),
            "vecm" => Some(timeseries::vecm(host, args, opt_map)?),
            "var" => Some(timeseries::var(host, args, opt_map)?),
            "irf" => Some(timeseries::irf(host, args, opt_map)?),
            "fevd" => Some(timeseries::fevd(host, args, opt_map)?),
            "arima" | "sarima" => Some(timeseries::arima(host, func, args, opt_map)?),
            "autoreg" | "ar" => Some(timeseries::autoreg(host, args, opts, opt_map)?),
            "ardl" => Some(timeseries::ardl(host, args, opts, opt_map)?),
            "kalman" | "kfilter" | "ssm" => Some(timeseries::kalman(host, args, opt_map)?),
            "forecast" | "fcast" | "predict_h" => Some(timeseries::forecast(host, args, opt_map)?),
            _ => None,
        };
        Ok(value)
    }
    fn try_exec_stmt(&self, host: &mut HostContext<'_>, stmt: &Stmt) -> Result<Option<()>> {
        if let Stmt::Predict {
            df,
            varname,
            model,
            kind,
        } = stmt
        {
            predict::exec_predict(host, df, varname, model, kind)?;
            return Ok(Some(()));
        }
        Ok(None)
    }
}
