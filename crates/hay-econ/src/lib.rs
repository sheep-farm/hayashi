//! Language-level econometric adaptation layer for Hayashi hosts.
//!
//! The crate implements [`HostExtension`] on top of the neutral core API.
//! It owns formula adaptation, diagnostic display and post-estimation command
//! orchestration while numerical work stays in registered plugins.

mod diagnostics;
mod discrete;
mod iv;
mod margins;
mod nls;
mod post_estimation;
mod predict;
mod production;
mod robust;
mod spatial;
mod survival;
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
            "logit",
            "probit",
            "heckman",
            "heckit",
            "tobit",
            "poisson",
            "nbreg",
            "negbin",
            "ologit",
            "oprobit",
            "mlogit",
            "xtlogit",
            "xtprobit",
            "xtpoisson",
            "xtgee",
            "zip",
            "nls_exp",
            "nls_power",
            "nls_logistic",
            "nls_cobb_douglas",
            "nls_ces",
            "sfa_production",
            "sfa_cost",
            "frontier",
            "bayes_sfa_production",
            "bayes_sfa_cost",
            "bayes_frontier",
            "bayes_lm",
            "bayesian_lm",
            "km",
            "cox",
            "rlm",
            "gee",
            "mixed",
            "mixedlm",
            "glsar",
            "prais",
            "betareg",
            "beta",
            "glm",
            "spatial_panel_sar",
            "spatial_panel_sem",
            "spatial_durbin",
            "sdm",
            "spatial_durbin_error",
            "sdem",
            "spatial_sar",
            "spatial_sem",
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
            "logit" => Some(discrete::logit(host, func, args, opts, opt_map)?),
            "probit" => Some(discrete::probit(host, func, args, opts, opt_map)?),
            "heckman" | "heckit" => Some(discrete::heckman(host, func, args, opts, opt_map)?),
            "tobit" => Some(discrete::tobit(host, func, args, opts, opt_map)?),
            "poisson" => Some(discrete::poisson(host, func, args, opts, opt_map)?),
            "nbreg" | "negbin" => Some(discrete::nbreg(host, func, args, opts, opt_map)?),
            "ologit" => Some(discrete::ologit(host, func, args, opts, opt_map)?),
            "oprobit" => Some(discrete::oprobit(host, func, args, opts, opt_map)?),
            "mlogit" => Some(discrete::mlogit(host, func, args, opts, opt_map)?),
            "xtlogit" | "xtprobit" | "xtpoisson" | "xtgee" => {
                Some(discrete::xtlogit(host, func, args, opts, opt_map)?)
            }
            "zip" | "zinb" => Some(discrete::zip(host, func, args, opts, opt_map)?),
            "nls_exp" | "nls_power" | "nls_logistic" | "nls_cobb_douglas" | "nls_ces" => {
                Some(nls::nls_exp(host, func, args, opts, opt_map)?)
            }
            "sfa_production" | "sfa_cost" | "frontier" => {
                Some(production::sfa_production(host, func, args, opts, opt_map)?)
            }
            "bayes_sfa_production" | "bayes_sfa_cost" | "bayes_frontier" => Some(
                production::bayes_sfa_production(host, func, args, opts, opt_map)?,
            ),
            "bayes_lm" | "bayesian_lm" => {
                Some(production::bayes_lm(host, func, args, opts, opt_map)?)
            }
            "km" => Some(survival::km(host, func, args, opts, opt_map)?),
            "cox" => Some(survival::cox(host, func, args, opts, opt_map)?),
            "rlm" => Some(robust::rlm(host, func, args, opts, opt_map)?),
            "gee" => Some(robust::gee(host, func, args, opts, opt_map)?),
            "mixed" | "mixedlm" => Some(robust::mixed(host, func, args, opts, opt_map)?),
            "glsar" | "prais" => Some(robust::glsar(host, func, args, opts, opt_map)?),
            "betareg" | "beta" => Some(robust::betareg(host, func, args, opts, opt_map)?),
            "glm" => Some(robust::glm(host, func, args, opts, opt_map)?),
            "spatial_panel_sar" | "spatial_panel_sem" => {
                Some(spatial::spatial_panel_sar(host, func, args, opts, opt_map)?)
            }
            "spatial_durbin" | "sdm" => {
                Some(spatial::spatial_durbin(host, func, args, opts, opt_map)?)
            }
            "spatial_durbin_error" | "sdem" => Some(spatial::spatial_durbin_error(
                host, func, args, opts, opt_map,
            )?),
            "spatial_sar" | "spatial_sem" => {
                Some(spatial::spatial_sar(host, func, args, opts, opt_map)?)
            }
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
