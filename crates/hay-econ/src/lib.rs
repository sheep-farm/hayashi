//! Language-level econometric adaptation layer for Hayashi hosts.
//!
//! The crate implements [`HostExtension`] on top of the neutral core API.
//! It owns formula adaptation, diagnostic display and post-estimation command
//! orchestration while numerical work stays in registered plugins.

mod causal;
mod cross_section;
mod diagnostics;
mod discrete;
mod finance;
mod iv;
mod margins;
mod micro_timeseries;
mod ml;
mod nls;
mod panel;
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
            "bart",
            "bayesian_sc",
            "bayesian_trees",
            "bayesian_var",
            "biplot",
            "bsc",
            "bvar",
            "causal_forest",
            "causal_impact",
            "causalforest",
            "causalimpact",
            "conformal",
            "conformal_pred",
            "copula",
            "cuped",
            "dbscan",
            "dbscan_clust",
            "dcc",
            "dcc_garch",
            "did",
            "dml",
            "dml_cf",
            "dml_crossfit",
            "double_ml",
            "dr_learner",
            "drlearner",
            "es",
            "event_study",
            "eventstudy",
            "fa_panel",
            "factor",
            "fapanel",
            "favar",
            "fcoef",
            "fmols",
            "functional_coef",
            "fuzzy_rd",
            "gaussian_process",
            "gbm",
            "generalized_rf",
            "gmm_clust",
            "gmm_clustering",
            "gp",
            "gradient_boosting",
            "grf",
            "hawkes",
            "hclust",
            "hierarchical",
            "isotonic",
            "isotonic_reg",
            "johansen_break",
            "k_means",
            "kde",
            "kmeans",
            "lowess",
            "lpdid",
            "lstm",
            "mfvar",
            "mice_chained",
            "mice_eq",
            "midas",
            "mixed_freq_var",
            "mlp",
            "modwt",
            "ms_var",
            "msvar",
            "nardl",
            "neural_net",
            "ols",
            "orf",
            "orthogonal_forest",
            "panel_heckman",
            "panel_qreg",
            "panel_quantile",
            "panel_tobit",
            "panel_var",
            "pca",
            "pca_biplot",
            "princomp",
            "psm",
            "pstr",
            "pvar",
            "qrf",
            "qrf_inf",
            "qrf_inference",
            "quantile_forest",
            "quantile_var",
            "qvar",
            "random_forest",
            "rd",
            "reg_path",
            "regpath",
            "rf",
            "setar",
            "spectral",
            "spectral_clustering",
            "stochastic_vol",
            "sv",
            "synth",
            "synthdid",
            "synthetic_did",
            "t_sne",
            "threshold_var",
            "tmle",
            "transformer",
            "transformer_ts",
            "tsne",
            "tv_copula",
            "tvar",
            "tvcopula",
            "tvp",
            "tvp_var",
            "umap",
            "xgb",
            "xgboost",
            "reg",
            "regress",
            "iv",
            "qreg",
            "wls",
            "testparm",
            "anova",
            "manova",
            "fmb",
            "fama_macbeth",
            "xtfmb",
            "portsort",
            "portfolio_sort",
            "psort",
            "doublesort",
            "double_sort",
            "bivariate_sort",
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
            "reg" | "regress" => Some(cross_section::ols(host, func, args, opts, opt_map)?),
            "fmb" | "fama_macbeth" | "xtfmb" => {
                Some(finance::fmb(host, func, args, opts, opt_map)?)
            }
            "portsort" | "portfolio_sort" | "psort" => {
                Some(finance::portsort(host, func, args, opts, opt_map)?)
            }
            "doublesort" | "double_sort" | "bivariate_sort" => {
                Some(finance::doublesort(host, func, args, opts, opt_map)?)
            }
            "ols" => Some(cross_section::ols(host, func, args, opts, opt_map)?),
            "iv" => Some(cross_section::iv(host, func, args, opts, opt_map)?),
            "qreg" => Some(cross_section::qreg(host, func, args, opts, opt_map)?),
            "wls" => Some(cross_section::wls(host, func, args, opts, opt_map)?),
            "testparm" => Some(cross_section::testparm(host, func, args, opts, opt_map)?),
            "anova" => Some(cross_section::anova(host, func, args, opts, opt_map)?),
            "manova" => Some(cross_section::manova(host, func, args, opts, opt_map)?),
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
            "bart" => Some(ml::bart(host, func, args, opts, opt_map)?),
            "bayesian_sc" => Some(causal::bsc(host, func, args, opts, opt_map)?),
            "bayesian_trees" => Some(ml::bart(host, func, args, opts, opt_map)?),
            "bayesian_var" => Some(micro_timeseries::bvar(host, func, args, opts, opt_map)?),
            "biplot" => Some(ml::biplot(host, func, args, opts, opt_map)?),
            "bsc" => Some(causal::bsc(host, func, args, opts, opt_map)?),
            "bvar" => Some(micro_timeseries::bvar(host, func, args, opts, opt_map)?),
            "causal_forest" => Some(ml::causalforest(host, func, args, opts, opt_map)?),
            "causal_impact" => Some(causal::causal_impact(host, func, args, opts, opt_map)?),
            "causalforest" => Some(ml::causalforest(host, func, args, opts, opt_map)?),
            "causalimpact" => Some(causal::causal_impact(host, func, args, opts, opt_map)?),
            "conformal" => Some(ml::conformal(host, func, args, opts, opt_map)?),
            "conformal_pred" => Some(ml::conformal(host, func, args, opts, opt_map)?),
            "copula" => Some(micro_timeseries::copula(host, func, args, opts, opt_map)?),
            "cuped" => Some(causal::cuped(host, func, args, opts, opt_map)?),
            "dbscan" => Some(ml::dbscan(host, func, args, opts, opt_map)?),
            "dbscan_clust" => Some(ml::dbscan(host, func, args, opts, opt_map)?),
            "dcc" => Some(micro_timeseries::dcc_garch(
                host, func, args, opts, opt_map,
            )?),
            "dcc_garch" => Some(micro_timeseries::dcc_garch(
                host, func, args, opts, opt_map,
            )?),
            "did" => Some(causal::did(host, func, args, opts, opt_map)?),
            "dml" => Some(causal::double_ml(host, func, args, opts, opt_map)?),
            "dml_cf" => Some(causal::dml_crossfit(host, func, args, opts, opt_map)?),
            "dml_crossfit" => Some(causal::dml_crossfit(host, func, args, opts, opt_map)?),
            "double_ml" => Some(causal::double_ml(host, func, args, opts, opt_map)?),
            "dr_learner" => Some(ml::dr_learner(host, func, args, opts, opt_map)?),
            "drlearner" => Some(ml::dr_learner(host, func, args, opts, opt_map)?),
            "es" => Some(causal::eventstudy(host, func, args, opts, opt_map)?),
            "event_study" => Some(causal::eventstudy(host, func, args, opts, opt_map)?),
            "eventstudy" => Some(causal::eventstudy(host, func, args, opts, opt_map)?),
            "fa_panel" => Some(panel::fapanel(host, func, args, opts, opt_map)?),
            "factor" => Some(ml::factor(host, func, args, opts, opt_map)?),
            "fapanel" => Some(panel::fapanel(host, func, args, opts, opt_map)?),
            "favar" => Some(micro_timeseries::favar(host, func, args, opts, opt_map)?),
            "fcoef" => Some(panel::fcoef(host, func, args, opts, opt_map)?),
            "fmols" => Some(panel::fmols(host, func, args, opts, opt_map)?),
            "functional_coef" => Some(panel::fcoef(host, func, args, opts, opt_map)?),
            "fuzzy_rd" => Some(causal::fuzzy_rd(host, func, args, opts, opt_map)?),
            "gaussian_process" => Some(ml::gp(host, func, args, opts, opt_map)?),
            "gbm" => Some(ml::gbm(host, func, args, opts, opt_map)?),
            "generalized_rf" => Some(ml::grf(host, func, args, opts, opt_map)?),
            "gmm_clust" => Some(ml::gmm_clust(host, func, args, opts, opt_map)?),
            "gmm_clustering" => Some(ml::gmm_clust(host, func, args, opts, opt_map)?),
            "gp" => Some(ml::gp(host, func, args, opts, opt_map)?),
            "gradient_boosting" => Some(ml::gbm(host, func, args, opts, opt_map)?),
            "grf" => Some(ml::grf(host, func, args, opts, opt_map)?),
            "hawkes" => Some(micro_timeseries::hawkes(host, func, args, opts, opt_map)?),
            "hclust" => Some(ml::hclust(host, func, args, opts, opt_map)?),
            "hierarchical" => Some(ml::hclust(host, func, args, opts, opt_map)?),
            "isotonic" => Some(ml::isotonic(host, func, args, opts, opt_map)?),
            "isotonic_reg" => Some(ml::isotonic(host, func, args, opts, opt_map)?),
            "johansen_break" => Some(micro_timeseries::johansen_break(
                host, func, args, opts, opt_map,
            )?),
            "k_means" => Some(ml::kmeans(host, func, args, opts, opt_map)?),
            "kde" => Some(ml::kde(host, func, args, opts, opt_map)?),
            "kmeans" => Some(ml::kmeans(host, func, args, opts, opt_map)?),
            "lowess" => Some(ml::lowess(host, func, args, opts, opt_map)?),
            "lpdid" => Some(causal::lpdid(host, func, args, opts, opt_map)?),
            "lstm" => Some(ml::lstm(host, func, args, opts, opt_map)?),
            "mfvar" => Some(panel::mfvar(host, func, args, opts, opt_map)?),
            "mice_chained" => Some(ml::mice_chained(host, func, args, opts, opt_map)?),
            "mice_eq" => Some(ml::mice_chained(host, func, args, opts, opt_map)?),
            "midas" => Some(micro_timeseries::midas(host, func, args, opts, opt_map)?),
            "mixed_freq_var" => Some(panel::mfvar(host, func, args, opts, opt_map)?),
            "mlp" => Some(ml::mlp(host, func, args, opts, opt_map)?),
            "modwt" => Some(micro_timeseries::modwt(host, func, args, opts, opt_map)?),
            "ms_var" => Some(micro_timeseries::msvar(host, func, args, opts, opt_map)?),
            "msvar" => Some(micro_timeseries::msvar(host, func, args, opts, opt_map)?),
            "nardl" => Some(micro_timeseries::nardl(host, func, args, opts, opt_map)?),
            "neural_net" => Some(ml::mlp(host, func, args, opts, opt_map)?),
            "orf" => Some(ml::orf(host, func, args, opts, opt_map)?),
            "orthogonal_forest" => Some(ml::orf(host, func, args, opts, opt_map)?),
            "panel_heckman" => Some(panel::panel_heckman(host, func, args, opts, opt_map)?),
            "panel_qreg" => Some(panel::panel_qreg(host, func, args, opts, opt_map)?),
            "panel_quantile" => Some(panel::panel_qreg(host, func, args, opts, opt_map)?),
            "panel_tobit" => Some(panel::panel_tobit(host, func, args, opts, opt_map)?),
            "panel_var" => Some(panel::pvar(host, func, args, opts, opt_map)?),
            "pca" => Some(ml::pca(host, func, args, opts, opt_map)?),
            "pca_biplot" => Some(ml::biplot(host, func, args, opts, opt_map)?),
            "princomp" => Some(ml::pca(host, func, args, opts, opt_map)?),
            "psm" => Some(causal::psm(host, func, args, opts, opt_map)?),
            "pstr" => Some(panel::pstr(host, func, args, opts, opt_map)?),
            "pvar" => Some(panel::pvar(host, func, args, opts, opt_map)?),
            "qrf" => Some(ml::qrf(host, func, args, opts, opt_map)?),
            "qrf_inf" => Some(ml::qrf_inf(host, func, args, opts, opt_map)?),
            "qrf_inference" => Some(ml::qrf_inf(host, func, args, opts, opt_map)?),
            "quantile_forest" => Some(ml::qrf(host, func, args, opts, opt_map)?),
            "quantile_var" => Some(micro_timeseries::qvar(host, func, args, opts, opt_map)?),
            "qvar" => Some(micro_timeseries::qvar(host, func, args, opts, opt_map)?),
            "random_forest" => Some(ml::rf(host, func, args, opts, opt_map)?),
            "rd" => Some(causal::rd(host, func, args, opts, opt_map)?),
            "reg_path" => Some(ml::reg_path(host, func, args, opts, opt_map)?),
            "regpath" => Some(ml::reg_path(host, func, args, opts, opt_map)?),
            "rf" => Some(ml::rf(host, func, args, opts, opt_map)?),
            "setar" => Some(micro_timeseries::setar(host, func, args, opts, opt_map)?),
            "spectral" => Some(ml::spectral(host, func, args, opts, opt_map)?),
            "spectral_clustering" => Some(ml::spectral(host, func, args, opts, opt_map)?),
            "stochastic_vol" => Some(micro_timeseries::sv(host, func, args, opts, opt_map)?),
            "sv" => Some(micro_timeseries::sv(host, func, args, opts, opt_map)?),
            "synth" => Some(causal::synth(host, func, args, opts, opt_map)?),
            "synthdid" => Some(causal::synthdid(host, func, args, opts, opt_map)?),
            "synthetic_did" => Some(causal::synthdid(host, func, args, opts, opt_map)?),
            "t_sne" => Some(ml::tsne(host, func, args, opts, opt_map)?),
            "threshold_var" => Some(micro_timeseries::tvar(host, func, args, opts, opt_map)?),
            "tmle" => Some(ml::tmle(host, func, args, opts, opt_map)?),
            "transformer" => Some(ml::transformer(host, func, args, opts, opt_map)?),
            "transformer_ts" => Some(ml::transformer(host, func, args, opts, opt_map)?),
            "tsne" => Some(ml::tsne(host, func, args, opts, opt_map)?),
            "tv_copula" => Some(micro_timeseries::tvcopula(host, func, args, opts, opt_map)?),
            "tvar" => Some(micro_timeseries::tvar(host, func, args, opts, opt_map)?),
            "tvcopula" => Some(micro_timeseries::tvcopula(host, func, args, opts, opt_map)?),
            "tvp" => Some(micro_timeseries::tvp(host, func, args, opts, opt_map)?),
            "tvp_var" => Some(micro_timeseries::tvp_var(host, func, args, opts, opt_map)?),
            "umap" => Some(ml::umap(host, func, args, opts, opt_map)?),
            "xgb" => Some(ml::xgboost(host, func, args, opts, opt_map)?),
            "xgboost" => Some(ml::xgboost(host, func, args, opts, opt_map)?),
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
