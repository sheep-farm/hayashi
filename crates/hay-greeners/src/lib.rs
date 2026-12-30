//! In-process Hayashi plugin for Greeners.
//!
//! First slice: OLS with a neutral Arrow/table interface and a generic
//! `PluginModel` result. The plugin depends only on `hay-plugin-api` and
//! `greeners`; the host converts neutral values to Hayashi values.

use arrow::array::{Array, ArrayRef, BooleanArray, Float64Array, Int64Array, StringArray};
use greeners::{
    BetaLink, BetaModel, CorrStructure, CovarianceType, DataFrame, Family, FixedEffects, Formula,
    Link, Logit, MNLogit, NegBin, OrderedLogit, OrderedProbit, Poisson, Probit, RandomEffects,
    RobustNorm, GEE, GLM, GLSAR, IV, OLS, RLM, ZINB, ZIP,
};
use hay_plugin_api::{
    Plugin, PluginBuiltin, PluginError, PluginModel, PluginObject, PluginTable, PluginValue,
};
use indexmap::IndexMap;
use ndarray::{Array1, Array2};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

mod cross_section;
mod kernels;
mod micro_models;
mod ml_models;
mod panel_models;
mod peer_helpers;
mod timeseries_models;

type TableDesign = (Array1<f64>, Array2<f64>, Vec<String>);

/// Greeners in-process plugin.
#[derive(Default)]
pub struct GreenersPlugin;

impl GreenersPlugin {
    pub fn new() -> Self {
        Self
    }
}

impl Plugin for GreenersPlugin {
    fn name(&self) -> &str {
        "greeners"
    }

    fn version(&self) -> &str {
        env!("CARGO_PKG_VERSION")
    }

    fn description(&self) -> Option<&str> {
        Some("Greeners econometrics models (in-process slice)")
    }

    fn clone_box(&self) -> Option<Box<dyn Plugin>> {
        Some(Box::new(Self))
    }

    fn builtins(&self) -> &'static [PluginBuiltin] {
        &[
            PluginBuiltin {
                name: "ols",
                function: "ols",
            },
            PluginBuiltin {
                name: "fmb",
                function: "fmb",
            },
            PluginBuiltin {
                name: "iv",
                function: "iv",
            },
            PluginBuiltin {
                name: "logit",
                function: "logit",
            },
            PluginBuiltin {
                name: "probit",
                function: "probit",
            },
            PluginBuiltin {
                name: "wls",
                function: "wls",
            },
            PluginBuiltin {
                name: "qreg",
                function: "qreg",
            },
            PluginBuiltin {
                name: "fe",
                function: "fe",
            },
            PluginBuiltin {
                name: "re",
                function: "re",
            },
            PluginBuiltin {
                name: "gee",
                function: "gee",
            },
            PluginBuiltin {
                name: "xtlogit",
                function: "xtlogit",
            },
            PluginBuiltin {
                name: "xtprobit",
                function: "xtprobit",
            },
            PluginBuiltin {
                name: "xtpoisson",
                function: "xtpoisson",
            },
            PluginBuiltin {
                name: "xtgee",
                function: "xtgee",
            },
            PluginBuiltin {
                name: "glm",
                function: "glm",
            },
            PluginBuiltin {
                name: "gam",
                function: "gam",
            },
            PluginBuiltin {
                name: "poisson",
                function: "poisson",
            },
            PluginBuiltin {
                name: "nbreg",
                function: "nbreg",
            },
            PluginBuiltin {
                name: "ologit",
                function: "ologit",
            },
            PluginBuiltin {
                name: "oprobit",
                function: "oprobit",
            },
            PluginBuiltin {
                name: "mlogit",
                function: "mlogit",
            },
            PluginBuiltin {
                name: "zip",
                function: "zip",
            },
            PluginBuiltin {
                name: "zinb",
                function: "zinb",
            },
            PluginBuiltin {
                name: "rlm",
                function: "rlm",
            },
            PluginBuiltin {
                name: "betareg",
                function: "betareg",
            },
            PluginBuiltin {
                name: "glsar",
                function: "glsar",
            },
            PluginBuiltin {
                name: "tobit",
                function: "tobit",
            },
            PluginBuiltin {
                name: "heckman",
                function: "heckman",
            },
            PluginBuiltin {
                name: "mixed",
                function: "mixed",
            },
            PluginBuiltin {
                name: "be",
                function: "be",
            },
            PluginBuiltin {
                name: "ab",
                function: "ab",
            },
            PluginBuiltin {
                name: "sysgmm",
                function: "sysgmm",
            },
            PluginBuiltin {
                name: "feiv",
                function: "feiv",
            },
            PluginBuiltin {
                name: "pcse",
                function: "pcse",
            },
            PluginBuiltin {
                name: "xtgls",
                function: "xtgls",
            },
            PluginBuiltin {
                name: "pthresh",
                function: "pthresh",
            },
            PluginBuiltin {
                name: "clogit",
                function: "clogit",
            },
            PluginBuiltin {
                name: "cpoisson",
                function: "cpoisson",
            },
            PluginBuiltin {
                name: "cmnlogit",
                function: "cmnlogit",
            },
            PluginBuiltin {
                name: "gmm",
                function: "gmm",
            },
            PluginBuiltin {
                name: "autoreg",
                function: "autoreg",
            },
            PluginBuiltin {
                name: "ardl",
                function: "ardl",
            },
            PluginBuiltin {
                name: "ets",
                function: "ets",
            },
            PluginBuiltin {
                name: "decompose",
                function: "decompose",
            },
            PluginBuiltin {
                name: "stl",
                function: "stl",
            },
            PluginBuiltin {
                name: "mstl",
                function: "mstl",
            },
            PluginBuiltin {
                name: "ucm",
                function: "ucm",
            },
            PluginBuiltin {
                name: "markov",
                function: "markov",
            },
            PluginBuiltin {
                name: "msauto",
                function: "msauto",
            },
            PluginBuiltin {
                name: "varma",
                function: "varma",
            },
            PluginBuiltin {
                name: "locallevel",
                function: "locallevel",
            },
            PluginBuiltin {
                name: "kmeans",
                function: "kmeans",
            },
            PluginBuiltin {
                name: "dbscan",
                function: "dbscan",
            },
            PluginBuiltin {
                name: "gmm_clust",
                function: "gmm_clust",
            },
            PluginBuiltin {
                name: "kde",
                function: "kde",
            },
            PluginBuiltin {
                name: "isotonic",
                function: "isotonic",
            },
            PluginBuiltin {
                name: "bart",
                function: "bart",
            },
            PluginBuiltin {
                name: "gp",
                function: "gp",
            },
            PluginBuiltin {
                name: "hclust",
                function: "hclust",
            },
            PluginBuiltin {
                name: "spectral",
                function: "spectral",
            },
            PluginBuiltin {
                name: "lowess",
                function: "lowess",
            },
            PluginBuiltin {
                name: "mice",
                function: "mice",
            },
            PluginBuiltin {
                name: "rd",
                function: "rd",
            },
            PluginBuiltin {
                name: "fuzzy_rd",
                function: "fuzzy_rd",
            },
            PluginBuiltin {
                name: "psm",
                function: "psm",
            },
            PluginBuiltin {
                name: "synth",
                function: "synth",
            },
            PluginBuiltin {
                name: "did",
                function: "did",
            },
            PluginBuiltin {
                name: "km",
                function: "km",
            },
            PluginBuiltin {
                name: "cox",
                function: "cox",
            },
            PluginBuiltin {
                name: "sur",
                function: "sur",
            },
            PluginBuiltin {
                name: "threesl",
                function: "threesl",
            },
            PluginBuiltin {
                name: "dfm",
                function: "dfm",
            },
            PluginBuiltin {
                name: "mice_chained",
                function: "mice_chained",
            },
            PluginBuiltin {
                name: "reg_path",
                function: "reg_path",
            },
            PluginBuiltin {
                name: "qrf_inf",
                function: "qrf_inf",
            },
            PluginBuiltin {
                name: "tsne",
                function: "tsne",
            },
            PluginBuiltin {
                name: "umap",
                function: "umap",
            },
            PluginBuiltin {
                name: "biplot",
                function: "biplot",
            },
            PluginBuiltin {
                name: "pca",
                function: "pca",
            },
            PluginBuiltin {
                name: "factor",
                function: "factor",
            },
            PluginBuiltin {
                name: "lstm",
                function: "lstm",
            },
            PluginBuiltin {
                name: "causalforest",
                function: "causalforest",
            },
            PluginBuiltin {
                name: "grf",
                function: "grf",
            },
            PluginBuiltin {
                name: "conformal",
                function: "conformal",
            },
            PluginBuiltin {
                name: "transformer",
                function: "transformer",
            },
            PluginBuiltin {
                name: "dr_learner",
                function: "dr_learner",
            },
            PluginBuiltin {
                name: "tmle",
                function: "tmle",
            },
            PluginBuiltin {
                name: "orf",
                function: "orf",
            },
            PluginBuiltin {
                name: "rf",
                function: "rf",
            },
            PluginBuiltin {
                name: "gbm",
                function: "gbm",
            },
            PluginBuiltin {
                name: "mlp",
                function: "mlp",
            },
            PluginBuiltin {
                name: "qrf",
                function: "qrf",
            },
            PluginBuiltin {
                name: "xgboost",
                function: "xgboost",
            },
            PluginBuiltin {
                name: "adf",
                function: "adf",
            },
            PluginBuiltin {
                name: "kpss",
                function: "kpss",
            },
            PluginBuiltin {
                name: "pp",
                function: "pp",
            },
            PluginBuiltin {
                name: "za",
                function: "za",
            },
            PluginBuiltin {
                name: "granger",
                function: "granger",
            },
            PluginBuiltin {
                name: "engle_granger",
                function: "engle_granger",
            },
            PluginBuiltin {
                name: "johansen",
                function: "johansen",
            },
            PluginBuiltin {
                name: "cancorr",
                function: "cancorr",
            },
            PluginBuiltin {
                name: "summarize_w",
                function: "summarize_w",
            },
            PluginBuiltin {
                name: "hpfilter",
                function: "hpfilter",
            },
            PluginBuiltin {
                name: "bkfilter",
                function: "bkfilter",
            },
            PluginBuiltin {
                name: "cffilter",
                function: "cffilter",
            },
            PluginBuiltin {
                name: "nls_exp",
                function: "nls_exp",
            },
            PluginBuiltin {
                name: "nls_power",
                function: "nls_power",
            },
            PluginBuiltin {
                name: "nls_logistic",
                function: "nls_logistic",
            },
            PluginBuiltin {
                name: "nls_cobb_douglas",
                function: "nls_cobb_douglas",
            },
            PluginBuiltin {
                name: "nls_ces",
                function: "nls_ces",
            },
            PluginBuiltin {
                name: "eventstudy",
                function: "eventstudy",
            },
            PluginBuiltin {
                name: "double_ml",
                function: "double_ml",
            },
            PluginBuiltin {
                name: "synthdid",
                function: "synthdid",
            },
            PluginBuiltin {
                name: "cuped",
                function: "cuped",
            },
            PluginBuiltin {
                name: "dml_crossfit",
                function: "dml_crossfit",
            },
            PluginBuiltin {
                name: "bsc",
                function: "bsc",
            },
            PluginBuiltin {
                name: "causal_impact",
                function: "causal_impact",
            },
            PluginBuiltin {
                name: "sfa_production",
                function: "sfa_production",
            },
            PluginBuiltin {
                name: "sfa_cost",
                function: "sfa_cost",
            },
            PluginBuiltin {
                name: "bayes_sfa_production",
                function: "bayes_sfa_production",
            },
            PluginBuiltin {
                name: "bayes_sfa_cost",
                function: "bayes_sfa_cost",
            },
            PluginBuiltin {
                name: "bayes_lm",
                function: "bayes_lm",
            },
            PluginBuiltin {
                name: "msvar",
                function: "msvar",
            },
            PluginBuiltin {
                name: "favar",
                function: "favar",
            },
            PluginBuiltin {
                name: "johansen_break",
                function: "johansen_break",
            },
            PluginBuiltin {
                name: "tvp_var",
                function: "tvp_var",
            },
            PluginBuiltin {
                name: "qvar",
                function: "qvar",
            },
            PluginBuiltin {
                name: "tvar",
                function: "tvar",
            },
            PluginBuiltin {
                name: "bvar",
                function: "bvar",
            },
            PluginBuiltin {
                name: "tvcopula",
                function: "tvcopula",
            },
            PluginBuiltin {
                name: "midas",
                function: "midas",
            },
            PluginBuiltin {
                name: "tvp",
                function: "tvp",
            },
            PluginBuiltin {
                name: "setar",
                function: "setar",
            },
            PluginBuiltin {
                name: "modwt",
                function: "modwt",
            },
            PluginBuiltin {
                name: "copula",
                function: "copula",
            },
            PluginBuiltin {
                name: "nardl",
                function: "nardl",
            },
            PluginBuiltin {
                name: "dcc_garch",
                function: "dcc_garch",
            },
            PluginBuiltin {
                name: "sv",
                function: "sv",
            },
            PluginBuiltin {
                name: "hawkes",
                function: "hawkes",
            },
            PluginBuiltin {
                name: "spatial_panel_sar",
                function: "spatial_panel_sar",
            },
            PluginBuiltin {
                name: "spatial_panel_sem",
                function: "spatial_panel_sem",
            },
            PluginBuiltin {
                name: "spatial_durbin",
                function: "spatial_durbin",
            },
            PluginBuiltin {
                name: "spatial_durbin_error",
                function: "spatial_durbin_error",
            },
            PluginBuiltin {
                name: "spatial_sar",
                function: "spatial_sar",
            },
            PluginBuiltin {
                name: "spatial_sem",
                function: "spatial_sem",
            },
            PluginBuiltin {
                name: "fmols",
                function: "fmols",
            },
            PluginBuiltin {
                name: "fcoef",
                function: "fcoef",
            },
            PluginBuiltin {
                name: "mfvar",
                function: "mfvar",
            },
            PluginBuiltin {
                name: "fapanel",
                function: "fapanel",
            },
            PluginBuiltin {
                name: "panel_tobit",
                function: "panel_tobit",
            },
            PluginBuiltin {
                name: "panel_heckman",
                function: "panel_heckman",
            },
            PluginBuiltin {
                name: "panel_qreg",
                function: "panel_qreg",
            },
            PluginBuiltin {
                name: "pstr",
                function: "pstr",
            },
            PluginBuiltin {
                name: "pvar",
                function: "pvar",
            },
            PluginBuiltin {
                name: "var",
                function: "var",
            },
            PluginBuiltin {
                name: "vecm",
                function: "vecm",
            },
            PluginBuiltin {
                name: "svar",
                function: "svar",
            },
            PluginBuiltin {
                name: "arima",
                function: "arima",
            },
            PluginBuiltin {
                name: "sarima",
                function: "sarima",
            },
            PluginBuiltin {
                name: "garch",
                function: "garch",
            },
            PluginBuiltin {
                name: "egarch",
                function: "egarch",
            },
            PluginBuiltin {
                name: "gjrgarch",
                function: "gjrgarch",
            },
            PluginBuiltin {
                name: "lpdid",
                function: "lpdid",
            },
            PluginBuiltin {
                name: "rolling",
                function: "rolling",
            },
            PluginBuiltin {
                name: "recursive",
                function: "recursive",
            },
        ]
    }

    fn call(&mut self, func_name: &str, args: &[PluginValue]) -> Result<PluginValue, PluginError> {
        self.call_with_options(func_name, args, &BTreeMap::new())
    }

    fn call_with_options(
        &mut self,
        func_name: &str,
        args: &[PluginValue],
        options: &BTreeMap<String, PluginValue>,
    ) -> Result<PluginValue, PluginError> {
        match func_name {
            "ols" => micro_models::handle_ols(args, options),
            "fmb" | "fama_macbeth" => micro_models::handle_fmb(args, options),
            "iv" => micro_models::handle_iv(args, options),
            "logit" => micro_models::handle_binary("logit", args, options),
            "probit" => micro_models::handle_binary("probit", args, options),
            "wls" => micro_models::handle_wls(args, options),
            "qreg" => micro_models::handle_qreg(args, options),
            "fe" => micro_models::handle_fe(args, options),
            "re" => micro_models::handle_re(args, options),
            "gee" => micro_models::handle_gee("gee", args, options),
            "xtlogit" => micro_models::handle_gee("xtlogit", args, options),
            "xtprobit" => micro_models::handle_gee("xtprobit", args, options),
            "xtpoisson" => micro_models::handle_gee("xtpoisson", args, options),
            "xtgee" => micro_models::handle_gee("xtgee", args, options),
            "glm" => micro_models::handle_glm(args, options),
            "gam" => micro_models::handle_gam(args, options),
            "poisson" => micro_models::handle_count("poisson", args, options),
            "nbreg" | "negbin" => micro_models::handle_count("nbreg", args, options),
            "ologit" => micro_models::handle_ordered("ologit", args, options),
            "oprobit" => micro_models::handle_ordered("oprobit", args, options),
            "mlogit" => micro_models::handle_mnlogit(args, options),
            "zip" => micro_models::handle_zero_inflated("zip", args, options),
            "zinb" => micro_models::handle_zero_inflated("zinb", args, options),
            "rlm" => micro_models::handle_rlm(args, options),
            "betareg" => micro_models::handle_betareg(args, options),
            "glsar" => micro_models::handle_glsar(args, options),
            "tobit" => micro_models::handle_tobit(args, options),
            "heckman" => micro_models::handle_heckman(args, options),
            "mixed" => micro_models::handle_mixed(args, options),
            "be" => panel_models::handle_between(args, options),
            "ab" => panel_models::handle_ab(args, options),
            "sysgmm" => panel_models::handle_sysgmm(args, options),
            "feiv" => panel_models::handle_feiv(args, options),
            "pcse" => panel_models::handle_pcse(args, options),
            "xtgls" => panel_models::handle_xtgls(args, options),
            "pthresh" => panel_models::handle_pthresh(args, options),
            "clogit" => micro_models::handle_conditional("clogit", args, options),
            "cpoisson" => micro_models::handle_conditional("cpoisson", args, options),
            "cmnlogit" => micro_models::handle_conditional("cmnlogit", args, options),
            "gmm" => micro_models::handle_gmm(args, options),
            "autoreg" => timeseries_models::handle_autoreg(args, options),
            "ardl" => timeseries_models::handle_ardl(args, options),
            "ets" => timeseries_models::handle_ets(args, options),
            "decompose" => timeseries_models::handle_decompose("decompose", args, options),
            "stl" => timeseries_models::handle_decompose("stl", args, options),
            "mstl" => timeseries_models::handle_mstl(args, options),
            "ucm" => timeseries_models::handle_ucm(args, options),
            "markov" => timeseries_models::handle_markov(args, options),
            "msauto" => timeseries_models::handle_msauto(args, options),
            "varma" => timeseries_models::handle_varma(args, options),
            "locallevel" => timeseries_models::handle_locallevel(args, options),
            "kmeans" => cross_section::handle_kmeans(args, options),
            "dbscan" => cross_section::handle_dbscan(args, options),
            "gmm_clust" => cross_section::handle_gmm_clustering(args, options),
            "kde" => cross_section::handle_kde(args, options),
            "isotonic" => cross_section::handle_isotonic(args, options),
            "bart" => cross_section::handle_bart(args, options),
            "gp" => cross_section::handle_gp(args, options),
            "hclust" => cross_section::handle_hclust(args, options),
            "spectral" => cross_section::handle_spectral(args, options),
            "lowess" => cross_section::handle_lowess(args, options),
            "mice" => cross_section::handle_mice(args, options),
            "rd" => cross_section::handle_rd(false, args, options),
            "fuzzy_rd" => cross_section::handle_rd(true, args, options),
            "psm" => cross_section::handle_psm(args, options),
            "synth" => cross_section::handle_synth(args, options),
            "did" => cross_section::handle_did(args, options),
            "km" => cross_section::handle_km(args, options),
            "cox" => cross_section::handle_cox(args, options),
            "panel_diag" => panel_models::handle_panel_diag(args, options),
            "stats_helper" => peer_helpers::handle_stats_helper(args, options),
            "ts_diag" => peer_helpers::handle_ts_diag(args, options),
            "micro_diag" => peer_helpers::handle_micro_diag(args, options),
            "margins_peer" => peer_helpers::handle_margins_peer(args, options),
            "state_space" => peer_helpers::handle_state_space(args, options),
            "rolling_covariance" => kernels::handle_rolling_covariance(args),
            "predict" => peer_helpers::handle_predict(args, options),
            "ols_inference" => peer_helpers::handle_ols_inference(args, options),
            "sur" => panel_models::handle_sur(args, options),
            "threesl" => panel_models::handle_threesl(args, options),
            "dfm" => timeseries_models::handle_dfm(args, options),
            "mice_chained" => ml_models::handle_mice_chained(args, options),
            "reg_path" => ml_models::handle_reg_path(args, options),
            "qrf_inf" => ml_models::handle_qrf_inf(args, options),
            "tsne" => ml_models::handle_tsne(args, options),
            "umap" => ml_models::handle_umap(args, options),
            "biplot" => ml_models::handle_biplot(args, options),
            "pca" => ml_models::handle_pca(args, options),
            "factor" => ml_models::handle_factor(args, options),
            "lstm" => ml_models::handle_lstm(args, options),
            "causalforest" => ml_models::handle_causalforest(args, options),
            "grf" => ml_models::handle_grf(args, options),
            "conformal" => ml_models::handle_conformal(args, options),
            "transformer" => ml_models::handle_transformer(args, options),
            "dr_learner" => ml_models::handle_dr_learner(args, options),
            "tmle" => ml_models::handle_tmle(args, options),
            "orf" => ml_models::handle_orf(args, options),
            "rf" => ml_models::handle_rf(args, options),
            "gbm" => ml_models::handle_gbm(args, options),
            "mlp" => ml_models::handle_mlp(args, options),
            "qrf" => ml_models::handle_qrf(args, options),
            "xgboost" => ml_models::handle_xgboost(args, options),
            "adf" => timeseries_models::handle_adf(args, options),
            "kpss" => timeseries_models::handle_kpss(args, options),
            "pp" => timeseries_models::handle_pp(args, options),
            "za" => timeseries_models::handle_za(args, options),
            "granger" => timeseries_models::handle_granger(args, options),
            "engle_granger" => timeseries_models::handle_engle_granger(args, options),
            "johansen" => timeseries_models::handle_johansen(args, options),
            "cancorr" => timeseries_models::handle_cancorr(args, options),
            "summarize_w" => timeseries_models::handle_summarize_w(args, options),
            "hpfilter" => timeseries_models::handle_hpfilter(args, options),
            "bkfilter" => timeseries_models::handle_bkfilter(args, options),
            "cffilter" => timeseries_models::handle_cffilter(args, options),
            "nls_exp" => micro_models::handle_nls("nls_exp", args, options),
            "nls_power" => micro_models::handle_nls("nls_power", args, options),
            "nls_logistic" => micro_models::handle_nls("nls_logistic", args, options),
            "nls_cobb_douglas" => micro_models::handle_nls("nls_cobb_douglas", args, options),
            "nls_ces" => micro_models::handle_nls("nls_ces", args, options),
            "eventstudy" => cross_section::handle_eventstudy(args, options),
            "double_ml" => cross_section::handle_double_ml(args, options),
            "synthdid" => cross_section::handle_synthdid(args, options),
            "cuped" => cross_section::handle_cuped(args, options),
            "dml_crossfit" => cross_section::handle_dml_crossfit(args, options),
            "bsc" => cross_section::handle_bsc(args, options),
            "causal_impact" => cross_section::handle_causal_impact(args, options),
            "sfa_production" => micro_models::handle_sfa("production", args, options),
            "sfa_cost" => micro_models::handle_sfa("cost", args, options),
            "bayes_sfa_production" => micro_models::handle_bayes_sfa("production", args, options),
            "bayes_sfa_cost" => micro_models::handle_bayes_sfa("cost", args, options),
            "bayes_lm" => micro_models::handle_bayes_lm(args, options),
            "msvar" => timeseries_models::handle_msvar(args, options),
            "favar" => timeseries_models::handle_favar(args, options),
            "johansen_break" => timeseries_models::handle_johansen_break(args, options),
            "tvp_var" => timeseries_models::handle_tvp_var(args, options),
            "qvar" => timeseries_models::handle_qvar(args, options),
            "tvar" => timeseries_models::handle_tvar(args, options),
            "bvar" => timeseries_models::handle_bvar(args, options),
            "tvcopula" => timeseries_models::handle_tvcopula(args, options),
            "midas" => timeseries_models::handle_midas(args, options),
            "tvp" => timeseries_models::handle_tvp(args, options),
            "setar" => timeseries_models::handle_setar(args, options),
            "modwt" => timeseries_models::handle_modwt(args, options),
            "copula" => timeseries_models::handle_copula(args, options),
            "nardl" => timeseries_models::handle_nardl(args, options),
            "dcc_garch" => timeseries_models::handle_dcc_garch(args, options),
            "sv" => timeseries_models::handle_sv(args, options),
            "hawkes" => timeseries_models::handle_hawkes(args, options),
            "spatial_panel_sar" => cross_section::handle_spatial_panel("sar", args, options),
            "spatial_panel_sem" => cross_section::handle_spatial_panel("sem", args, options),
            "spatial_durbin" => cross_section::handle_spatial_durbin(args, options),
            "spatial_durbin_error" => cross_section::handle_spatial_durbin_error(args, options),
            "spatial_sar" => cross_section::handle_spatial("sar", args, options),
            "spatial_sem" => cross_section::handle_spatial("sem", args, options),
            "fmols" => panel_models::handle_fmols(args, options),
            "fcoef" => panel_models::handle_fcoef(args, options),
            "mfvar" => panel_models::handle_mfvar(args, options),
            "fapanel" => panel_models::handle_fapanel(args, options),
            "panel_tobit" => panel_models::handle_panel_tobit(args, options),
            "panel_heckman" => panel_models::handle_panel_heckman(args, options),
            "panel_qreg" => panel_models::handle_panel_qreg(args, options),
            "pstr" => panel_models::handle_pstr(args, options),
            "pvar" => panel_models::handle_pvar(args, options),
            "var" => timeseries_models::handle_var(args, options),
            "var_irf" => timeseries_models::handle_var_tensor("IRF", args, options, false, false),
            "var_fevd" => timeseries_models::handle_var_tensor("FEVD", args, options, false, true),
            "vecm" => timeseries_models::handle_vecm(args, options),
            "svar" => timeseries_models::handle_svar(args, options),
            "svar_irf" => timeseries_models::handle_var_tensor("sirf", args, options, true, false),
            "svar_fevd" => timeseries_models::handle_var_tensor("sfevd", args, options, true, true),
            "arima" => timeseries_models::handle_arima("arima", args, options),
            "sarima" => timeseries_models::handle_arima("sarima", args, options),
            "arima_forecast" => timeseries_models::handle_arima_forecast(args, options),
            "garch" => timeseries_models::handle_garch("garch", args, options),
            "egarch" => timeseries_models::handle_garch("egarch", args, options),
            "gjrgarch" => timeseries_models::handle_garch("gjrgarch", args, options),
            "garch_forecast" => timeseries_models::handle_garch_forecast(args, options),
            "lpdid" => panel_models::handle_lpdid(args, options),
            "rolling" => panel_models::handle_rolling(args, options),
            "recursive" => panel_models::handle_recursive(args, options),
            other => Err(PluginError::new(format!("unknown function '{other}'"))),
        }
    }
}

fn arg<'a>(
    args: &'a [PluginValue],
    index: usize,
    name: &str,
) -> Result<&'a PluginValue, PluginError> {
    args.get(index)
        .ok_or_else(|| PluginError::new(format!("missing argument '{name}'")))
}

fn parse_cov_type(value: Option<&PluginValue>) -> Result<CovarianceType, PluginError> {
    let Some(value) = value else {
        return Ok(CovarianceType::NonRobust);
    };
    if matches!(value, PluginValue::Nil) {
        return Ok(CovarianceType::NonRobust);
    }
    let text = value
        .as_str()
        .ok_or_else(|| PluginError::new("cov_type must be a string"))?
        .to_lowercase();
    match text.replace(['_', '-', ' '], "").as_str() {
        "ols" | "nonrobust" | "none" | "classical" | "" => Ok(CovarianceType::NonRobust),
        "robust" | "hc1" => Ok(CovarianceType::HC1),
        "hc2" => Ok(CovarianceType::HC2),
        "hc3" => Ok(CovarianceType::HC3),
        "hc4" => Ok(CovarianceType::HC4),
        other => Err(PluginError::new(format!(
            "unsupported covariance type '{other}' (use ols/nonrobust or HC1-HC4)"
        ))),
    }
}

fn column_f64(table: &PluginTable, name: &str) -> Result<Vec<f64>, PluginError> {
    let array = table
        .column(name)
        .ok_or_else(|| PluginError::new(format!("DataFrame has no column '{name}'")))?;
    if let Some(values) = array.as_any().downcast_ref::<Float64Array>() {
        return Ok(values.iter().map(|v| v.unwrap_or(f64::NAN)).collect());
    }
    if let Some(values) = array.as_any().downcast_ref::<Int64Array>() {
        return Ok(values.iter().map(|v| v.unwrap_or(0) as f64).collect());
    }
    if let Some(values) = array.as_any().downcast_ref::<BooleanArray>() {
        return Ok(values
            .iter()
            .map(|v| if v.unwrap_or(false) { 1.0 } else { 0.0 })
            .collect());
    }
    Err(PluginError::new(format!(
        "column '{name}' is not numeric (Arrow type {:?})",
        array.data_type()
    )))
}

fn is_numeric_column(array: &ArrayRef) -> bool {
    array.as_any().is::<Float64Array>()
        || array.as_any().is::<Int64Array>()
        || array.as_any().is::<BooleanArray>()
}

fn string_list(value: Option<&PluginValue>) -> Result<Option<Vec<String>>, PluginError> {
    let Some(value) = value else {
        return Ok(None);
    };
    match value {
        PluginValue::Nil => Ok(None),
        PluginValue::Text(text) => Ok(Some(vec![text.clone()])),
        PluginValue::List(items) => {
            let mut names = Vec::with_capacity(items.len());
            for item in items {
                names.push(
                    item.as_str()
                        .ok_or_else(|| PluginError::new("column list must contain strings"))?
                        .to_string(),
                );
            }
            Ok(Some(names))
        }
        PluginValue::Array(array) => {
            if let Some(values) = array.as_any().downcast_ref::<StringArray>() {
                Ok(Some(
                    values
                        .iter()
                        .map(|value| value.unwrap_or("").to_string())
                        .collect(),
                ))
            } else {
                Err(PluginError::new("column list must be strings"))
            }
        }
        _ => Err(PluginError::new("column list must be strings or nil")),
    }
}

fn numeric_columns(table: &PluginTable) -> Result<Vec<(String, Vec<f64>)>, PluginError> {
    let mut out = Vec::new();
    for (name, array) in &table.columns {
        if !is_numeric_column(array) {
            continue;
        }
        out.push((name.clone(), column_f64(table, name)?));
    }
    if out.is_empty() {
        return Err(PluginError::new("OLS: no numeric columns found"));
    }
    Ok(out)
}

fn build_design(intercept: bool, columns: &[(String, Vec<f64>)]) -> (Vec<String>, Array2<f64>) {
    let rows = columns.first().map(|(_, values)| values.len()).unwrap_or(0);
    let cols = columns.len() + usize::from(intercept);
    let mut names = Vec::with_capacity(cols);
    let mut data = Vec::with_capacity(rows * cols);
    if intercept {
        names.push("_cons".to_string());
    }
    for (name, _) in columns {
        names.push(name.clone());
    }
    for row in 0..rows {
        if intercept {
            data.push(1.0);
        }
        for (_, values) in columns {
            data.push(values[row]);
        }
    }
    (
        names,
        Array2::from_shape_vec((rows, cols), data).expect("design matrix shape"),
    )
}

fn parse_bool_option(
    options: &BTreeMap<String, PluginValue>,
    key: &str,
    default: bool,
) -> Result<bool, PluginError> {
    match options.get(key) {
        None | Some(PluginValue::Nil) => Ok(default),
        Some(PluginValue::Bool(value)) => Ok(*value),
        Some(PluginValue::Int(value)) => Ok(*value != 0),
        Some(PluginValue::Float(value)) => Ok(*value != 0.0),
        Some(PluginValue::Text(value)) => match value.to_lowercase().as_str() {
            "true" | "1" | "yes" => Ok(true),
            "false" | "0" | "no" => Ok(false),
            _ => Err(PluginError::new(format!("{key} must be boolean"))),
        },
        Some(_) => Err(PluginError::new(format!("{key} must be boolean"))),
    }
}

fn option_string(
    options: &BTreeMap<String, PluginValue>,
    key: &str,
) -> Result<Option<String>, PluginError> {
    match options.get(key) {
        None | Some(PluginValue::Nil) => Ok(None),
        Some(value) => value
            .as_str()
            .map(|text| Some(text.to_string()))
            .ok_or_else(|| PluginError::new(format!("{key} must be a string"))),
    }
}

fn parse_nonneg_usize(value: &PluginValue, key: &str) -> Result<usize, PluginError> {
    match value {
        PluginValue::Int(value) if *value >= 0 => Ok(*value as usize),
        PluginValue::Float(value) if *value >= 0.0 => Ok(*value as usize),
        PluginValue::Text(text) => text
            .trim()
            .parse::<usize>()
            .map_err(|_| PluginError::new(format!("{key} must be a non-negative integer"))),
        PluginValue::Nil => Ok(0),
        _ => Err(PluginError::new(format!(
            "{key} must be a non-negative integer"
        ))),
    }
}

fn parse_nw_lags(value: &PluginValue, rows: usize) -> Result<usize, PluginError> {
    match value {
        PluginValue::Text(text) if text.trim().is_empty() => Ok((rows as f64).powf(0.25) as usize),
        _ => parse_nonneg_usize(value, "nw"),
    }
}

fn cluster_ids(table: &PluginTable, column: &str) -> Result<Vec<usize>, PluginError> {
    let array = table
        .column(column)
        .ok_or_else(|| PluginError::new(format!("DataFrame has no column '{column}'")))?;
    let mut next = 0usize;
    if let Some(values) = array.as_any().downcast_ref::<Int64Array>() {
        let mut map = BTreeMap::new();
        return Ok(values
            .iter()
            .map(|value| {
                let key = value.unwrap_or(0);
                *map.entry(key).or_insert_with(|| {
                    let id = next;
                    next += 1;
                    id
                })
            })
            .collect());
    }
    if let Some(values) = array.as_any().downcast_ref::<Float64Array>() {
        let mut map = BTreeMap::new();
        return Ok(values
            .iter()
            .map(|value| {
                let key = value.unwrap_or(f64::NAN) as i64;
                *map.entry(key).or_insert_with(|| {
                    let id = next;
                    next += 1;
                    id
                })
            })
            .collect());
    }
    if let Some(values) = array.as_any().downcast_ref::<StringArray>() {
        let mut map = BTreeMap::new();
        return Ok(values
            .iter()
            .map(|value| {
                let key = value.unwrap_or("").to_string();
                *map.entry(key).or_insert_with(|| {
                    let id = next;
                    next += 1;
                    id
                })
            })
            .collect());
    }
    Err(PluginError::new(format!(
        "cluster column '{column}' must be int, float or string"
    )))
}

fn design_table(x: &Array2<f64>, names: &[String]) -> Result<PluginTable, PluginError> {
    let mut columns = Vec::with_capacity(x.ncols());
    for col in 0..x.ncols() {
        let values: Vec<f64> = x.column(col).iter().copied().collect();
        let array: ArrayRef = Arc::new(Float64Array::from(values));
        let name = names.get(col).cloned().unwrap_or_else(|| format!("x{col}"));
        columns.push((name, array));
    }
    PluginTable::try_new(columns)
}

fn cov_type_label(cov_type: &CovarianceType) -> &'static str {
    match cov_type {
        CovarianceType::NonRobust => "NonRobust",
        CovarianceType::HC1 => "HC1",
        CovarianceType::HC2 => "HC2",
        CovarianceType::HC3 => "HC3",
        CovarianceType::HC4 => "HC4",
        CovarianceType::NeweyWest(_) => "NeweyWest",
        CovarianceType::Clustered(_) => "Clustered",
        CovarianceType::ClusteredTwoWay(_, _) => "ClusteredTwoWay",
    }
}

fn expand_regressor(
    table: &PluginTable,
    name: &str,
) -> Result<Vec<(String, Vec<f64>)>, PluginError> {
    if !(name.starts_with("C(") && name.ends_with(')')) {
        return Ok(vec![(name.to_string(), column_f64(table, name)?)]);
    }
    let inner = name[2..name.len() - 1].trim();
    let array = table
        .column(inner)
        .ok_or_else(|| PluginError::new(format!("DataFrame has no column '{inner}'")))?;
    if let Some(values) = array.as_any().downcast_ref::<StringArray>() {
        let categories: BTreeSet<String> = values
            .iter()
            .map(|value| value.unwrap_or("").to_string())
            .collect();
        if categories.len() < 2 {
            return Err(PluginError::new(format!(
                "categorical variable '{inner}' must have at least 2 categories"
            )));
        }
        let mut out = Vec::new();
        for category in categories.into_iter().skip(1) {
            let dummy: Vec<f64> = values
                .iter()
                .map(|value| {
                    if value.unwrap_or("") == category {
                        1.0
                    } else {
                        0.0
                    }
                })
                .collect();
            out.push((format!("C({inner})[{category}]"), dummy));
        }
        return Ok(out);
    }
    let values = column_f64(table, inner)?;
    let codes: Vec<i64> = values.iter().map(|value| value.round() as i64).collect();
    let categories: BTreeSet<i64> = codes.iter().copied().collect();
    if categories.len() < 2 {
        return Err(PluginError::new(format!(
            "categorical variable '{inner}' must have at least 2 categories"
        )));
    }
    let mut out = Vec::new();
    for category in categories.into_iter().skip(1) {
        let dummy: Vec<f64> = codes
            .iter()
            .map(|&code| if code == category { 1.0 } else { 0.0 })
            .collect();
        out.push((format!("C({inner})[{category}]"), dummy));
    }
    Ok(out)
}

fn ols_model_from_result(
    result: greeners::OlsResult,
    x_used: Array2<f64>,
    residuals: Vec<f64>,
    fallback_terms: Vec<String>,
) -> Result<PluginValue, PluginError> {
    let display = result.to_string();
    let fitted = x_used.dot(&result.params);
    let terms = result.variable_names.clone().unwrap_or(fallback_terms);
    let design_names: Vec<String> = if terms.len() == x_used.ncols() {
        terms.clone()
    } else {
        (0..x_used.ncols()).map(|i| format!("x{i}")).collect()
    };
    let summary = format!(
        "OLS(k={}, n={}), R2={:.4}",
        result.params.len(),
        result.n_obs,
        result.r_squared
    );
    let cov_label = cov_type_label(&result.cov_type);
    let mut model = PluginModel::new("OlsResult", summary)
        .with_coefficients(
            terms,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display)
        .with_design_matrix(design_table(&x_used, &design_names)?);
    model.conf_lower = Some(result.conf_lower.to_vec());
    model.conf_upper = Some(result.conf_upper.to_vec());
    model.residuals = Some(residuals);
    model.fitted_values = Some(fitted.to_vec());
    model.fit.insert("r2".into(), result.r_squared);
    model.fit.insert("adj_r2".into(), result.adj_r_squared);
    model.fit.insert("n".into(), result.n_obs as f64);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model.fit.insert("df_resid".into(), result.df_resid as f64);
    model.fit.insert("df_model".into(), result.df_model as f64);
    model.fit.insert("f_stat".into(), result.f_statistic);
    model.fit.insert("prob_f".into(), result.prob_f);
    model.fit.insert("log_lik".into(), result.log_likelihood);
    model.fit.insert("aic".into(), result.aic);
    model.fit.insert("bic".into(), result.bic);
    model.fit.insert("sigma".into(), result.sigma);
    model
        .extras
        .insert("cov_type".into(), PluginValue::Text(cov_label.into()));
    model.extras.insert(
        "inference_type".into(),
        PluginValue::Text(format!("{:?}", result.inference_type)),
    );
    if let CovarianceType::NeweyWest(lags) = &result.cov_type {
        model
            .extras
            .insert("nw_lags".into(), PluginValue::Int(*lags as i64));
    }
    Ok(PluginValue::Model(model))
}

fn table_cov_type(
    table: &PluginTable,
    options: &BTreeMap<String, PluginValue>,
) -> Result<CovarianceType, PluginError> {
    let cov_option = options.get("cov").or_else(|| options.get("cov_type"));
    let cluster_option = option_string(options, "cluster")?;
    let cluster2_option = option_string(options, "cluster2")?;
    if cluster2_option.is_some() && cluster_option.is_none() {
        return Err(PluginError::new("cluster2 requires cluster"));
    }
    if let Some(cluster) = cluster_option {
        let ids = cluster_ids(table, &cluster)?;
        return Ok(if let Some(cluster2) = cluster2_option {
            CovarianceType::ClusteredTwoWay(ids, cluster_ids(table, &cluster2)?)
        } else {
            CovarianceType::Clustered(ids)
        });
    }
    if let Some(nw_value) = options.get("nw").or_else(|| options.get("nw_lags")) {
        return Ok(CovarianceType::NeweyWest(parse_nw_lags(
            nw_value,
            table.num_rows(),
        )?));
    }
    parse_cov_type(cov_option)
}

fn panel_terms_and_design(
    table: &PluginTable,
    y_name: &str,
    x_arg: Option<&PluginValue>,
    options: &BTreeMap<String, PluginValue>,
    context: &str,
) -> Result<TableDesign, PluginError> {
    let intercept = parse_bool_option(options, "intercept", true)?;
    build_table_design(table, y_name, x_arg, options, intercept, "_cons", context)
}

fn design_names_for(terms: &[String], cols: usize) -> Vec<String> {
    if terms.len() == cols {
        terms.to_vec()
    } else {
        (0..cols).map(|i| format!("x{i}")).collect()
    }
}

fn resolve_panel_columns(
    options: &BTreeMap<String, PluginValue>,
    kind: &str,
) -> Result<(String, String), PluginError> {
    let id_col = option_string(options, "id")?
        .ok_or_else(|| PluginError::new(format!("{kind}: id option is required")))?;
    let time_col = option_string(options, "time")?
        .ok_or_else(|| PluginError::new(format!("{kind}: time option is required")))?;
    Ok((id_col, time_col))
}

fn series_arg(
    args: &[PluginValue],
    index: usize,
    label: &str,
) -> Result<(Array1<f64>, String), PluginError> {
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(format!(
                "{label}: first argument must be a DataFrame/table"
            )))
        }
    };
    let col_name = arg(args, 1, "series")?
        .as_str()
        .ok_or_else(|| PluginError::new(format!("{label}: series column must be a string")))?
        .to_string();
    let values = column_f64(table, &col_name)?;
    let _ = index;
    Ok((Array1::from(values), col_name))
}

fn matrix_table(matrix: &Array2<f64>, names: &[String]) -> Result<PluginTable, PluginError> {
    let mut columns = Vec::with_capacity(matrix.ncols());
    for col in 0..matrix.ncols() {
        let array: ArrayRef = Arc::new(Float64Array::from(matrix.column(col).to_vec()));
        columns.push((
            names
                .get(col)
                .cloned()
                .unwrap_or_else(|| format!("col{col}")),
            array,
        ));
    }
    PluginTable::try_new(columns)
}

fn x_option_matrix(
    table: &PluginTable,
    options: &BTreeMap<String, PluginValue>,
    context: &str,
) -> Result<(Array2<f64>, Vec<String>), PluginError> {
    let x_str = option_string(options, "x")?
        .ok_or_else(|| PluginError::new(format!("{context}: x option is required")))?;
    let names: Vec<String> = x_str
        .split(',')
        .map(|part| part.trim().to_string())
        .filter(|name| !name.is_empty())
        .collect();
    let n = table.num_rows();
    let mut matrix = Array2::<f64>::zeros((n, names.len()));
    for (j, name) in names.iter().enumerate() {
        let values = column_f64(table, name)?;
        if values.len() != n {
            return Err(PluginError::new(format!(
                "{context}: column '{name}' length mismatch"
            )));
        }
        matrix.column_mut(j).assign(&Array1::from(values));
    }
    Ok((matrix, names))
}

fn plugin_table_to_greeners_df(table: &PluginTable) -> Result<greeners::DataFrame, PluginError> {
    let mut columns: IndexMap<String, greeners::Column> = IndexMap::new();
    for (name, array) in &table.columns {
        let column = if let Some(values) = array.as_any().downcast_ref::<Float64Array>() {
            greeners::Column::Float(Array1::from(
                values
                    .iter()
                    .map(|v| v.unwrap_or(f64::NAN))
                    .collect::<Vec<_>>(),
            ))
        } else if let Some(values) = array.as_any().downcast_ref::<Int64Array>() {
            greeners::Column::Int(Array1::from(
                values.iter().map(|v| v.unwrap_or(0)).collect::<Vec<_>>(),
            ))
        } else if let Some(values) = array.as_any().downcast_ref::<BooleanArray>() {
            greeners::Column::Bool(Array1::from(
                values
                    .iter()
                    .map(|v| v.unwrap_or(false))
                    .collect::<Vec<_>>(),
            ))
        } else if let Some(values) = array.as_any().downcast_ref::<StringArray>() {
            greeners::Column::String(Array1::from(
                values
                    .iter()
                    .map(|v| v.unwrap_or("").to_string())
                    .collect::<Vec<_>>(),
            ))
        } else {
            return Err(PluginError::new(format!(
                "unsupported DataFrame column type for '{name}'"
            )));
        };
        columns.insert(name.clone(), column);
    }
    greeners::DataFrame::from_columns(columns).map_err(|error| PluginError::new(error.to_string()))
}

fn column_bool_like(
    table: &PluginTable,
    name: &str,
    context: &str,
) -> Result<Vec<bool>, PluginError> {
    let array = table
        .column(name)
        .ok_or_else(|| PluginError::new(format!("{context}: DataFrame has no column '{name}'")))?;
    if let Some(values) = array.as_any().downcast_ref::<BooleanArray>() {
        return Ok(values.iter().map(|value| value.unwrap_or(false)).collect());
    }
    if let Some(values) = array.as_any().downcast_ref::<Float64Array>() {
        return Ok(values
            .iter()
            .map(|value| value.unwrap_or(f64::NAN) > 0.0)
            .collect());
    }
    if let Some(values) = array.as_any().downcast_ref::<Int64Array>() {
        return Ok(values.iter().map(|value| value.unwrap_or(0) != 0).collect());
    }
    Err(PluginError::new(format!(
        "{context}: column '{name}' must be numeric or boolean"
    )))
}

fn array3_to_plugin_tables(
    arr: &ndarray::Array3<f64>,
    names: &[String],
) -> Result<PluginValue, PluginError> {
    let (slices, rows, cols) = arr.dim();
    let mut list = Vec::with_capacity(slices);
    for slice in 0..slices {
        let mut columns = Vec::with_capacity(cols);
        for col in 0..cols {
            let values: Vec<f64> = (0..rows).map(|row| arr[[slice, row, col]]).collect();
            let name = names
                .get(col)
                .cloned()
                .unwrap_or_else(|| format!("col{col}"));
            columns.push((name, Arc::new(Float64Array::from(values)) as ArrayRef));
        }
        list.push(PluginValue::Table(PluginTable::try_new(columns)?));
    }
    Ok(PluginValue::List(list))
}

fn var_param_names_plugin(k: usize, p: usize, var_names: &[String]) -> Vec<String> {
    let mut names = Vec::with_capacity(1 + k * p);
    names.push("const".to_string());
    for lag in 1..=p {
        for name in var_names.iter().take(k) {
            names.push(format!("L{lag}.{name}"));
        }
    }
    names
}

fn parse_nonneg_option(
    options: &BTreeMap<String, PluginValue>,
    key: &str,
    default: usize,
    context: &str,
) -> Result<usize, PluginError> {
    match options.get(key) {
        Some(PluginValue::Int(value)) if *value >= 0 => Ok(*value as usize),
        Some(PluginValue::Float(value)) if *value >= 0.0 => Ok(*value as usize),
        None | Some(PluginValue::Nil) => Ok(default),
        _ => Err(PluginError::new(format!(
            "{context}: {key} must be a non-negative integer"
        ))),
    }
}

fn plugin_value_string_vec(value: &PluginValue, name: &str) -> Result<Vec<String>, PluginError> {
    match value {
        PluginValue::Array(array) => {
            if let Some(values) = array.as_any().downcast_ref::<StringArray>() {
                Ok(values.iter().map(|v| v.unwrap_or("").to_string()).collect())
            } else {
                Err(PluginError::new(format!("{name} must be strings")))
            }
        }
        PluginValue::List(items) => items
            .iter()
            .map(|item| {
                item.as_str()
                    .map(str::to_string)
                    .ok_or_else(|| PluginError::new(format!("{name} must be strings")))
            })
            .collect(),
        _ => Err(PluginError::new(format!("{name} must be a string array"))),
    }
}

fn plugin_value_i64_vec(value: &PluginValue, name: &str) -> Result<Vec<i64>, PluginError> {
    match value {
        PluginValue::Array(array) => {
            if let Some(values) = array.as_any().downcast_ref::<Int64Array>() {
                Ok(values.iter().map(|value| value.unwrap_or(0)).collect())
            } else if let Some(values) = array.as_any().downcast_ref::<Float64Array>() {
                Ok(values
                    .iter()
                    .map(|value| value.unwrap_or(f64::NAN) as i64)
                    .collect())
            } else {
                Err(PluginError::new(format!("{name} must be integer")))
            }
        }
        PluginValue::List(items) => items
            .iter()
            .map(|item| {
                item.as_i64()
                    .ok_or_else(|| PluginError::new(format!("{name} must be integer")))
            })
            .collect(),
        _ => Err(PluginError::new(format!("{name} must be an array"))),
    }
}

fn plugin_nested_string_lists(
    value: Option<&PluginValue>,
) -> Result<Vec<Vec<String>>, PluginError> {
    let items = match value {
        Some(PluginValue::List(items)) => items,
        _ => return Ok(Vec::new()),
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        match item {
            PluginValue::List(values) => {
                let mut row = Vec::with_capacity(values.len());
                for value in values {
                    row.push(
                        value
                            .as_str()
                            .ok_or_else(|| PluginError::new("variable names must be strings"))?
                            .to_string(),
                    );
                }
                out.push(row);
            }
            PluginValue::Array(array) => {
                if let Some(values) = array.as_any().downcast_ref::<StringArray>() {
                    out.push(values.iter().map(|v| v.unwrap_or("").to_string()).collect());
                } else {
                    return Err(PluginError::new("variable names must be strings"));
                }
            }
            PluginValue::Text(text) => out.push(vec![text.clone()]),
            _ => return Err(PluginError::new("variable names must be lists of strings")),
        }
    }
    Ok(out)
}

fn equation_table_yx(
    table: &PluginTable,
    context: &str,
) -> Result<(Array1<f64>, Array2<f64>), PluginError> {
    let names: Vec<String> = table.columns.iter().map(|(name, _)| name.clone()).collect();
    let y_name = names
        .first()
        .ok_or_else(|| PluginError::new(format!("{context}: empty equation table")))?;
    let y = Array1::from(column_f64(table, y_name)?);
    let x_names: Vec<String> = names.into_iter().skip(1).collect();
    let x = if x_names.is_empty() {
        Array2::zeros((y.len(), 0))
    } else {
        table_column_matrix(table, &x_names, context)?
    };
    Ok((y, x))
}

fn table_all_f64_matrix(table: &PluginTable, context: &str) -> Result<Array2<f64>, PluginError> {
    let names: Vec<String> = table.columns.iter().map(|(name, _)| name.clone()).collect();
    table_column_matrix(table, &names, context)
}

fn split_feature_list(
    options: &BTreeMap<String, PluginValue>,
    key: &str,
    context: &str,
) -> Result<Vec<String>, PluginError> {
    let text = option_string(options, key)?
        .ok_or_else(|| PluginError::new(format!("{context}: {key} option is required")))?;
    Ok(text
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect())
}

fn feature_importance_table(
    names: &[String],
    importance: &[f64],
) -> Result<PluginTable, PluginError> {
    let name_col: ArrayRef = Arc::new(StringArray::from(
        (0..importance.len())
            .map(|index| {
                names
                    .get(index)
                    .cloned()
                    .unwrap_or_else(|| format!("x{index}"))
            })
            .collect::<Vec<_>>(),
    ));
    let value_col: ArrayRef = Arc::new(Float64Array::from(importance.to_vec()));
    PluginTable::try_new(vec![
        ("variable".to_string(), name_col),
        ("importance".to_string(), value_col),
    ])
}

fn optional_f64_option(
    options: &BTreeMap<String, PluginValue>,
    key: &str,
    context: &str,
) -> Result<Option<f64>, PluginError> {
    match options.get(key) {
        Some(PluginValue::Float(value)) => Ok(Some(*value)),
        Some(PluginValue::Int(value)) => Ok(Some(*value as f64)),
        None | Some(PluginValue::Nil) => Ok(None),
        _ => Err(PluginError::new(format!(
            "{context}: {key} must be numeric"
        ))),
    }
}

fn optional_usize_option(
    options: &BTreeMap<String, PluginValue>,
    key: &str,
    context: &str,
) -> Result<Option<usize>, PluginError> {
    match options.get(key) {
        Some(PluginValue::Int(value)) if *value >= 0 => Ok(Some(*value as usize)),
        Some(PluginValue::Float(value)) if *value >= 0.0 => Ok(Some(*value as usize)),
        None | Some(PluginValue::Nil) => Ok(None),
        _ => Err(PluginError::new(format!(
            "{context}: {key} must be a non-negative integer"
        ))),
    }
}

fn optional_lags(
    options: &BTreeMap<String, PluginValue>,
    context: &str,
) -> Result<Option<usize>, PluginError> {
    match options.get("lags") {
        Some(PluginValue::Int(value)) if *value >= 0 => Ok(Some(*value as usize)),
        Some(PluginValue::Float(value)) if *value >= 0.0 => Ok(Some(*value as usize)),
        None | Some(PluginValue::Nil) => Ok(None),
        _ => Err(PluginError::new(format!(
            "{context}: lags must be a non-negative integer"
        ))),
    }
}

fn coefficients_table_plugin(names: &[String], values: &[f64]) -> Result<PluginTable, PluginError> {
    let name_col: ArrayRef = Arc::new(StringArray::from(
        (0..values.len())
            .map(|index| {
                names
                    .get(index)
                    .cloned()
                    .unwrap_or_else(|| format!("x{index}"))
            })
            .collect::<Vec<_>>(),
    ));
    let value_col: ArrayRef = Arc::new(Float64Array::from(values.to_vec()));
    PluginTable::try_new(vec![
        ("variable".to_string(), name_col),
        ("coef".to_string(), value_col),
    ])
}

fn coefficient_table_plugin(names: &[String], values: &[f64]) -> Result<PluginTable, PluginError> {
    let name_col: ArrayRef = Arc::new(StringArray::from(
        (0..values.len())
            .map(|index| {
                names
                    .get(index)
                    .cloned()
                    .unwrap_or_else(|| format!("x{index}"))
            })
            .collect::<Vec<_>>(),
    ));
    let value_col: ArrayRef = Arc::new(Float64Array::from(values.to_vec()));
    PluginTable::try_new(vec![
        ("variable".to_string(), name_col),
        ("coefficient".to_string(), value_col),
    ])
}

fn posterior_coef_table(
    names: &[String],
    mean: &[f64],
    sd: &[f64],
    ci_low: &[f64],
    ci_high: &[f64],
    p_positive: &[f64],
) -> Result<PluginTable, PluginError> {
    let name_col: ArrayRef = Arc::new(StringArray::from(
        (0..mean.len())
            .map(|index| {
                names
                    .get(index)
                    .cloned()
                    .unwrap_or_else(|| format!("x{index}"))
            })
            .collect::<Vec<_>>(),
    ));
    let float_col = |values: &[f64]| -> ArrayRef { Arc::new(Float64Array::from(values.to_vec())) };
    PluginTable::try_new(vec![
        ("variable".to_string(), name_col),
        ("mean".to_string(), float_col(mean)),
        ("sd".to_string(), float_col(sd)),
        ("ci_low".to_string(), float_col(ci_low)),
        ("ci_high".to_string(), float_col(ci_high)),
        ("p_positive".to_string(), float_col(p_positive)),
    ])
}

fn plugin_weight_matrix(value: &PluginValue, context: &str) -> Result<Array2<f64>, PluginError> {
    let rows = match value {
        PluginValue::List(rows) => rows,
        _ => {
            return Err(PluginError::new(format!(
                "{context}: W must be a list of lists (matrix)"
            )))
        }
    };
    let n = rows.len();
    let mut matrix = Array2::<f64>::zeros((n, n));
    for (i, row) in rows.iter().enumerate() {
        let values: Vec<f64> = match row {
            PluginValue::Array(array) => {
                if let Some(values) = array.as_any().downcast_ref::<Float64Array>() {
                    values
                        .iter()
                        .map(|value| value.unwrap_or(f64::NAN))
                        .collect()
                } else if let Some(values) = array.as_any().downcast_ref::<Int64Array>() {
                    values
                        .iter()
                        .map(|value| value.unwrap_or(0) as f64)
                        .collect()
                } else {
                    return Err(PluginError::new(format!(
                        "{context}: W matrix contains non-numeric values"
                    )));
                }
            }
            PluginValue::List(items) => items
                .iter()
                .map(|item| {
                    item.as_f64().ok_or_else(|| {
                        PluginError::new(format!("{context}: W matrix contains non-numeric values"))
                    })
                })
                .collect::<Result<_, _>>()?,
            _ => {
                return Err(PluginError::new(format!(
                    "{context}: W must be a list of lists (matrix)"
                )))
            }
        };
        if values.len() != n {
            return Err(PluginError::new(format!(
                "{context}: W must be square, row {i} has {} cols, expected {n}",
                values.len()
            )));
        }
        for (j, value) in values.into_iter().enumerate() {
            matrix[[i, j]] = value;
        }
    }
    Ok(matrix)
}

fn table_column_matrix(
    table: &PluginTable,
    names: &[String],
    context: &str,
) -> Result<Array2<f64>, PluginError> {
    if names.is_empty() {
        return Err(PluginError::new(format!(
            "{context}: variable list cannot be empty"
        )));
    }
    let rows = table.num_rows();
    let mut data = Array2::<f64>::zeros((rows, names.len()));
    for (j, name) in names.iter().enumerate() {
        let values = column_f64(table, name)
            .map_err(|error| PluginError::new(format!("{context}: {error}")))?;
        if values.len() != rows {
            return Err(PluginError::new(format!(
                "{context}: column '{name}' length mismatch"
            )));
        }
        for (i, value) in values.into_iter().enumerate() {
            data[[i, j]] = value;
        }
    }
    Ok(data)
}

fn flatten_var_fields(result: &greeners::var::VarResult) -> (Vec<String>, Vec<f64>, Vec<f64>) {
    let k = result.n_vars;
    let p = result.lags;
    let n_coef = (1 + p * k) * k;
    let mut params = Vec::with_capacity(n_coef);
    let mut ses = Vec::with_capacity(n_coef);
    let mut names = Vec::with_capacity(n_coef);
    for eq in 0..k {
        for row in 0..(1 + p * k) {
            params.push(result.params[(row, eq)]);
            ses.push(result.std_errors[(row, eq)]);
            if row == 0 {
                names.push(format!("const_{}", result.var_names[eq]));
            } else {
                let lag = (row - 1) / k;
                let src = (row - 1) % k;
                names.push(format!(
                    "L{}.{}/{}",
                    lag + 1,
                    result.var_names[src],
                    result.var_names[eq]
                ));
            }
        }
    }
    (names, params, ses)
}

fn flatten_vecm_fields(result: &greeners::vecm::VecmResult) -> (Vec<String>, Vec<f64>, Vec<f64>) {
    let k = result.n_vars;
    let rank = result.rank;
    let p_vecm = result.lags.saturating_sub(1);
    let mut params = Vec::new();
    let mut ses = Vec::new();
    let mut names = Vec::new();
    for i in 0..rank {
        for j in 0..k {
            params.push(result.alpha[(j, i)]);
            ses.push(result.std_errors_alpha[(j, i)]);
            names.push(format!(
                "alpha_{}_{}",
                i + 1,
                result
                    .variable_names
                    .get(j)
                    .cloned()
                    .unwrap_or_else(|| format!("x{j}"))
            ));
        }
    }
    for i in 0..rank {
        for j in 0..k {
            params.push(result.beta[(j, i)]);
            ses.push(result.std_errors_beta[(j, i)]);
            names.push(format!(
                "beta_{}_{}",
                i + 1,
                result
                    .variable_names
                    .get(j)
                    .cloned()
                    .unwrap_or_else(|| format!("x{j}"))
            ));
        }
    }
    for eq in 0..k {
        for lag in 1..=p_vecm {
            for src in 0..k {
                let col = 1 + (lag - 1) * k + src;
                params.push(result.gamma[(eq, col)]);
                ses.push(result.std_errors_gamma[(eq, (lag - 1) * k + src)]);
                names.push(format!(
                    "gamma_L{lag}_{}_{}",
                    result.variable_names[src], result.variable_names[eq]
                ));
            }
        }
    }
    (names, params, ses)
}

fn matrix_table_auto(matrix: &Array2<f64>, prefix: &str) -> Result<PluginTable, PluginError> {
    let names: Vec<String> = (0..matrix.ncols())
        .map(|col| format!("{prefix}{col}"))
        .collect();
    matrix_table(matrix, &names)
}

fn plugin_value_f64_vec(value: &PluginValue, name: &str) -> Result<Vec<f64>, PluginError> {
    match value {
        PluginValue::Array(array) => {
            if let Some(values) = array.as_any().downcast_ref::<Float64Array>() {
                Ok(values
                    .iter()
                    .map(|value| value.unwrap_or(f64::NAN))
                    .collect())
            } else if let Some(values) = array.as_any().downcast_ref::<Int64Array>() {
                Ok(values
                    .iter()
                    .map(|value| value.unwrap_or(0) as f64)
                    .collect())
            } else {
                Err(PluginError::new(format!("{name} must be numeric")))
            }
        }
        PluginValue::List(items) => items
            .iter()
            .map(|item| {
                item.as_f64()
                    .ok_or_else(|| PluginError::new(format!("{name} must be numeric")))
            })
            .collect(),
        _ => Err(PluginError::new(format!("{name} must be an array"))),
    }
}

fn build_table_design(
    table: &PluginTable,
    y_name: &str,
    x_arg: Option<&PluginValue>,
    options: &BTreeMap<String, PluginValue>,
    intercept: bool,
    intercept_name: &str,
    context: &str,
) -> Result<TableDesign, PluginError> {
    let intercept_only = parse_bool_option(options, "intercept_only", false)?;
    let terms_option = string_list(options.get("terms"))?;
    if table.column(y_name).is_none() {
        return Err(PluginError::new(format!(
            "{context}: DataFrame has no column '{y_name}'"
        )));
    }
    let y = Array1::from_vec(column_f64(table, y_name)?);
    let requested = string_list(x_arg)?.filter(|names| !names.is_empty());
    let mut regressors = Vec::new();
    let mut base_terms = Vec::new();
    if !intercept_only {
        if let Some(names) = requested {
            if let Some(provided) = terms_option.as_ref() {
                if provided.len() != names.len() {
                    return Err(PluginError::new(format!(
                        "{context}: terms has {} names but there are {} regressor terms",
                        provided.len(),
                        names.len()
                    )));
                }
            }
            for (index, name) in names.iter().enumerate() {
                let expanded = expand_regressor(table, name)?;
                let multiple = expanded.len() > 1;
                for (expanded_name, values) in expanded {
                    let term_name = if multiple {
                        expanded_name.clone()
                    } else if let Some(provided) = terms_option.as_ref() {
                        provided[index].clone()
                    } else {
                        expanded_name.clone()
                    };
                    regressors.push((expanded_name, values));
                    base_terms.push(term_name);
                }
            }
        } else {
            for (name, values) in numeric_columns(table)? {
                if name != y_name {
                    regressors.push((name.clone(), values));
                    base_terms.push(name);
                }
            }
        }
    }
    if regressors.is_empty() && !intercept {
        return Err(PluginError::new(format!(
            "{context}: no regressors and no intercept requested"
        )));
    }
    let x = if regressors.is_empty() {
        Array2::<f64>::ones((y.len(), 1))
    } else {
        build_design(intercept, &regressors).1
    };
    let display_terms = if intercept {
        std::iter::once(intercept_name.to_string())
            .chain(base_terms)
            .collect()
    } else {
        base_terms
    };
    Ok((y, x, display_terms))
}

fn entity_ids_i64(
    table: &PluginTable,
    column: &str,
    context: &str,
) -> Result<Vec<i64>, PluginError> {
    let array = table.column(column).ok_or_else(|| {
        PluginError::new(format!("{context}: DataFrame has no column '{column}'"))
    })?;
    if let Some(values) = array.as_any().downcast_ref::<Int64Array>() {
        return Ok(values.iter().map(|value| value.unwrap_or(0)).collect());
    }
    if let Some(values) = array.as_any().downcast_ref::<Float64Array>() {
        return Ok(values
            .iter()
            .map(|value| value.unwrap_or(f64::NAN) as i64)
            .collect());
    }
    Err(PluginError::new(format!(
        "{context}: column '{column}' must be integer"
    )))
}

fn plugin_table_to_dataframe(table: &PluginTable) -> Result<DataFrame, PluginError> {
    let mut columns: IndexMap<String, greeners::Column> = IndexMap::new();
    for (name, array) in &table.columns {
        let column = if let Some(values) = array.as_any().downcast_ref::<Float64Array>() {
            greeners::Column::Float(Array1::from(
                values
                    .iter()
                    .map(|v| v.unwrap_or(f64::NAN))
                    .collect::<Vec<_>>(),
            ))
        } else if let Some(values) = array.as_any().downcast_ref::<Int64Array>() {
            greeners::Column::Int(Array1::from(
                values.iter().map(|v| v.unwrap_or(0)).collect::<Vec<_>>(),
            ))
        } else if let Some(values) = array.as_any().downcast_ref::<BooleanArray>() {
            greeners::Column::Bool(Array1::from(
                values
                    .iter()
                    .map(|v| v.unwrap_or(false))
                    .collect::<Vec<_>>(),
            ))
        } else if let Some(values) = array.as_any().downcast_ref::<StringArray>() {
            greeners::Column::String(Array1::from(
                values
                    .iter()
                    .map(|v| v.unwrap_or("").to_string())
                    .collect::<Vec<_>>(),
            ))
        } else {
            return Err(PluginError::new(format!(
                "column '{name}' has unsupported Arrow type {:?}",
                array.data_type()
            )));
        };
        columns.insert(name.clone(), column);
    }
    DataFrame::from_columns(columns)
        .map_err(|error| PluginError::new(format!("DataFrame error: {error}")))
}

fn coef_table(
    names: &[String],
    params: &[f64],
    std_errors: &[f64],
    t_values: &[f64],
    p_values: &[f64],
) -> Result<PluginTable, PluginError> {
    let name_col: ArrayRef = Arc::new(StringArray::from(
        (0..params.len())
            .map(|index| {
                names
                    .get(index)
                    .cloned()
                    .unwrap_or_else(|| format!("x{index}"))
            })
            .collect::<Vec<_>>(),
    ));
    let float_col = |values: Vec<f64>| -> ArrayRef { Arc::new(Float64Array::from(values)) };
    PluginTable::try_new(vec![
        ("variable".to_string(), name_col),
        ("coef".to_string(), float_col(params.to_vec())),
        ("std_err".to_string(), float_col(std_errors.to_vec())),
        ("t".to_string(), float_col(t_values.to_vec())),
        ("p_value".to_string(), float_col(p_values.to_vec())),
    ])
}

fn coef_table_with_ci(
    names: &[String],
    params: &[f64],
    std_errors: &[f64],
    t_values: &[f64],
    p_values: &[f64],
    conf_lower: &[f64],
    conf_upper: &[f64],
) -> Result<PluginTable, PluginError> {
    let name_col: ArrayRef = Arc::new(StringArray::from(
        (0..params.len())
            .map(|index| {
                names
                    .get(index)
                    .cloned()
                    .unwrap_or_else(|| format!("x{index}"))
            })
            .collect::<Vec<_>>(),
    ));
    let float_col = |values: &[f64]| -> ArrayRef { Arc::new(Float64Array::from(values.to_vec())) };
    PluginTable::try_new(vec![
        ("variable".to_string(), name_col),
        ("coef".to_string(), float_col(params)),
        ("std_err".to_string(), float_col(std_errors)),
        ("t".to_string(), float_col(t_values)),
        ("p_value".to_string(), float_col(p_values)),
        ("conf_low".to_string(), float_col(conf_lower)),
        ("conf_high".to_string(), float_col(conf_upper)),
    ])
}

fn reject_unknown_options(
    options: &BTreeMap<String, PluginValue>,
    allowed: &[&str],
) -> Result<(), PluginError> {
    for key in options.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(PluginError::new(format!("unknown option '{key}'")));
        }
    }
    Ok(())
}
