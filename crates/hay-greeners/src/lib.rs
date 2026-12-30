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

mod peer_helpers;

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
            "ols" => handle_ols(args, options),
            "fmb" | "fama_macbeth" => handle_fmb(args, options),
            "iv" => handle_iv(args, options),
            "logit" => handle_binary("logit", args, options),
            "probit" => handle_binary("probit", args, options),
            "wls" => handle_wls(args, options),
            "qreg" => handle_qreg(args, options),
            "fe" => handle_fe(args, options),
            "re" => handle_re(args, options),
            "gee" => handle_gee("gee", args, options),
            "xtlogit" => handle_gee("xtlogit", args, options),
            "xtprobit" => handle_gee("xtprobit", args, options),
            "xtpoisson" => handle_gee("xtpoisson", args, options),
            "xtgee" => handle_gee("xtgee", args, options),
            "glm" => handle_glm(args, options),
            "gam" => handle_gam(args, options),
            "poisson" => handle_count("poisson", args, options),
            "nbreg" | "negbin" => handle_count("nbreg", args, options),
            "ologit" => handle_ordered("ologit", args, options),
            "oprobit" => handle_ordered("oprobit", args, options),
            "mlogit" => handle_mnlogit(args, options),
            "zip" => handle_zero_inflated("zip", args, options),
            "zinb" => handle_zero_inflated("zinb", args, options),
            "rlm" => handle_rlm(args, options),
            "betareg" => handle_betareg(args, options),
            "glsar" => handle_glsar(args, options),
            "tobit" => handle_tobit(args, options),
            "heckman" => handle_heckman(args, options),
            "mixed" => handle_mixed(args, options),
            "be" => handle_between(args, options),
            "ab" => handle_ab(args, options),
            "sysgmm" => handle_sysgmm(args, options),
            "feiv" => handle_feiv(args, options),
            "pcse" => handle_pcse(args, options),
            "xtgls" => handle_xtgls(args, options),
            "pthresh" => handle_pthresh(args, options),
            "clogit" => handle_conditional("clogit", args, options),
            "cpoisson" => handle_conditional("cpoisson", args, options),
            "cmnlogit" => handle_conditional("cmnlogit", args, options),
            "gmm" => handle_gmm(args, options),
            "autoreg" => handle_autoreg(args, options),
            "ardl" => handle_ardl(args, options),
            "ets" => handle_ets(args, options),
            "decompose" => handle_decompose("decompose", args, options),
            "stl" => handle_decompose("stl", args, options),
            "mstl" => handle_mstl(args, options),
            "ucm" => handle_ucm(args, options),
            "markov" => handle_markov(args, options),
            "msauto" => handle_msauto(args, options),
            "varma" => handle_varma(args, options),
            "locallevel" => handle_locallevel(args, options),
            "kmeans" => handle_kmeans(args, options),
            "dbscan" => handle_dbscan(args, options),
            "gmm_clust" => handle_gmm_clustering(args, options),
            "kde" => handle_kde(args, options),
            "isotonic" => handle_isotonic(args, options),
            "bart" => handle_bart(args, options),
            "gp" => handle_gp(args, options),
            "hclust" => handle_hclust(args, options),
            "spectral" => handle_spectral(args, options),
            "lowess" => handle_lowess(args, options),
            "mice" => handle_mice(args, options),
            "rd" => handle_rd(false, args, options),
            "fuzzy_rd" => handle_rd(true, args, options),
            "psm" => handle_psm(args, options),
            "synth" => handle_synth(args, options),
            "did" => handle_did(args, options),
            "km" => handle_km(args, options),
            "cox" => handle_cox(args, options),
            "panel_diag" => handle_panel_diag(args, options),
            "stats_helper" => peer_helpers::handle_stats_helper(args, options),
            "ts_diag" => peer_helpers::handle_ts_diag(args, options),
            "micro_diag" => peer_helpers::handle_micro_diag(args, options),
            "margins_peer" => peer_helpers::handle_margins_peer(args, options),
            "state_space" => peer_helpers::handle_state_space(args, options),
            "transform" => handle_transform(args),
            "sur" => handle_sur(args, options),
            "threesl" => handle_threesl(args, options),
            "dfm" => handle_dfm(args, options),
            "mice_chained" => handle_mice_chained(args, options),
            "reg_path" => handle_reg_path(args, options),
            "qrf_inf" => handle_qrf_inf(args, options),
            "tsne" => handle_tsne(args, options),
            "umap" => handle_umap(args, options),
            "biplot" => handle_biplot(args, options),
            "pca" => handle_pca(args, options),
            "factor" => handle_factor(args, options),
            "lstm" => handle_lstm(args, options),
            "causalforest" => handle_causalforest(args, options),
            "grf" => handle_grf(args, options),
            "conformal" => handle_conformal(args, options),
            "transformer" => handle_transformer(args, options),
            "dr_learner" => handle_dr_learner(args, options),
            "tmle" => handle_tmle(args, options),
            "orf" => handle_orf(args, options),
            "rf" => handle_rf(args, options),
            "gbm" => handle_gbm(args, options),
            "mlp" => handle_mlp(args, options),
            "qrf" => handle_qrf(args, options),
            "xgboost" => handle_xgboost(args, options),
            "adf" => handle_adf(args, options),
            "kpss" => handle_kpss(args, options),
            "pp" => handle_pp(args, options),
            "za" => handle_za(args, options),
            "granger" => handle_granger(args, options),
            "engle_granger" => handle_engle_granger(args, options),
            "johansen" => handle_johansen(args, options),
            "cancorr" => handle_cancorr(args, options),
            "summarize_w" => handle_summarize_w(args, options),
            "hpfilter" => handle_hpfilter(args, options),
            "bkfilter" => handle_bkfilter(args, options),
            "cffilter" => handle_cffilter(args, options),
            "nls_exp" => handle_nls("nls_exp", args, options),
            "nls_power" => handle_nls("nls_power", args, options),
            "nls_logistic" => handle_nls("nls_logistic", args, options),
            "nls_cobb_douglas" => handle_nls("nls_cobb_douglas", args, options),
            "nls_ces" => handle_nls("nls_ces", args, options),
            "eventstudy" => handle_eventstudy(args, options),
            "double_ml" => handle_double_ml(args, options),
            "synthdid" => handle_synthdid(args, options),
            "cuped" => handle_cuped(args, options),
            "dml_crossfit" => handle_dml_crossfit(args, options),
            "bsc" => handle_bsc(args, options),
            "causal_impact" => handle_causal_impact(args, options),
            "sfa_production" => handle_sfa("production", args, options),
            "sfa_cost" => handle_sfa("cost", args, options),
            "bayes_sfa_production" => handle_bayes_sfa("production", args, options),
            "bayes_sfa_cost" => handle_bayes_sfa("cost", args, options),
            "bayes_lm" => handle_bayes_lm(args, options),
            "msvar" => handle_msvar(args, options),
            "favar" => handle_favar(args, options),
            "johansen_break" => handle_johansen_break(args, options),
            "tvp_var" => handle_tvp_var(args, options),
            "qvar" => handle_qvar(args, options),
            "tvar" => handle_tvar(args, options),
            "bvar" => handle_bvar(args, options),
            "tvcopula" => handle_tvcopula(args, options),
            "midas" => handle_midas(args, options),
            "tvp" => handle_tvp(args, options),
            "setar" => handle_setar(args, options),
            "modwt" => handle_modwt(args, options),
            "copula" => handle_copula(args, options),
            "nardl" => handle_nardl(args, options),
            "dcc_garch" => handle_dcc_garch(args, options),
            "sv" => handle_sv(args, options),
            "hawkes" => handle_hawkes(args, options),
            "spatial_panel_sar" => handle_spatial_panel("sar", args, options),
            "spatial_panel_sem" => handle_spatial_panel("sem", args, options),
            "spatial_durbin" => handle_spatial_durbin(args, options),
            "spatial_durbin_error" => handle_spatial_durbin_error(args, options),
            "spatial_sar" => handle_spatial("sar", args, options),
            "spatial_sem" => handle_spatial("sem", args, options),
            "fmols" => handle_fmols(args, options),
            "fcoef" => handle_fcoef(args, options),
            "mfvar" => handle_mfvar(args, options),
            "fapanel" => handle_fapanel(args, options),
            "panel_tobit" => handle_panel_tobit(args, options),
            "panel_heckman" => handle_panel_heckman(args, options),
            "panel_qreg" => handle_panel_qreg(args, options),
            "pstr" => handle_pstr(args, options),
            "pvar" => handle_pvar(args, options),
            "var" => handle_var(args, options),
            "var_irf" => handle_var_tensor("IRF", args, options, false, false),
            "var_fevd" => handle_var_tensor("FEVD", args, options, false, true),
            "vecm" => handle_vecm(args, options),
            "svar" => handle_svar(args, options),
            "svar_irf" => handle_var_tensor("sirf", args, options, true, false),
            "svar_fevd" => handle_var_tensor("sfevd", args, options, true, true),
            "arima" => handle_arima("arima", args, options),
            "sarima" => handle_arima("sarima", args, options),
            "arima_forecast" => handle_arima_forecast(args, options),
            "garch" => handle_garch("garch", args, options),
            "egarch" => handle_garch("egarch", args, options),
            "gjrgarch" => handle_garch("gjrgarch", args, options),
            "garch_forecast" => handle_garch_forecast(args, options),
            "lpdid" => handle_lpdid(args, options),
            "rolling" => handle_rolling(args, options),
            "recursive" => handle_recursive(args, options),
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

fn handle_ols(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &[
            "cov",
            "cov_type",
            "intercept",
            "terms",
            "intercept_only",
            "cluster",
            "cluster2",
            "nw",
            "nw_lags",
        ],
    )?;
    let intercept = parse_bool_option(options, "intercept", true)?;
    let intercept_only = parse_bool_option(options, "intercept_only", false)?;
    let terms_option = string_list(options.get("terms"))?;
    let cov_option = options.get("cov").or_else(|| options.get("cov_type"));
    let cluster_option = option_string(options, "cluster")?;
    let cluster2_option = option_string(options, "cluster2")?;
    if cluster2_option.is_some() && cluster_option.is_none() {
        return Err(PluginError::new("ols: cluster2 requires cluster"));
    }
    let nw_option = options.get("nw").or_else(|| options.get("nw_lags"));

    let (y_values, regressors, base_terms, table_ref, positional_cov) = match arg(args, 0, "data")?
    {
        PluginValue::Table(table) => {
            let y_name = arg(args, 1, "y")?
                .as_str()
                .ok_or_else(|| PluginError::new("ols: y column must be a string"))?;
            let y_values = column_f64(table, y_name)?;
            let requested = string_list(args.get(2))?;
            let requested = requested.filter(|names| !names.is_empty());
            let mut regressors = Vec::new();
            let mut terms = Vec::new();
            if !intercept_only {
                if let Some(names) = requested {
                    if let Some(provided) = terms_option.as_ref() {
                        if provided.len() != names.len() {
                            return Err(PluginError::new(format!(
                                "ols: terms has {} names but there are {} regressor terms",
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
                            terms.push(term_name);
                        }
                    }
                } else {
                    for (name, values) in numeric_columns(table)? {
                        if name != y_name {
                            regressors.push((name.clone(), values));
                            terms.push(name);
                        }
                    }
                    if let Some(provided) = terms_option.as_ref() {
                        if provided.len() != terms.len() {
                            return Err(PluginError::new(format!(
                                "ols: terms has {} names but there are {} numeric regressors",
                                provided.len(),
                                terms.len()
                            )));
                        }
                        terms = provided.clone();
                    }
                }
            }
            (y_values, regressors, terms, Some(table), args.get(3))
        }
        PluginValue::Array(_) | PluginValue::List(_) => {
            let y_values = args
                .first()
                .ok_or_else(|| PluginError::new("ols: missing y"))?
                .to_f64_vec()
                .map_err(|error| PluginError::new(format!("ols: y: {error}")))?;
            let matrix_value = arg(args, 1, "x")?;
            let regressors = match matrix_value {
                PluginValue::Table(table) => numeric_columns(table)?,
                PluginValue::List(items) => {
                    let mut cols = Vec::new();
                    for (index, item) in items.iter().enumerate() {
                        let values = item
                            .to_f64_vec()
                            .map_err(|error| PluginError::new(format!("ols: x: {error}")))?;
                        cols.push((format!("x{}", index + 1), values));
                    }
                    cols
                }
                _ => {
                    return Err(PluginError::new(
                        "ols: x must be a numeric table or list of numeric columns",
                    ))
                }
            };
            let terms = match terms_option.as_ref() {
                Some(provided) => {
                    if provided.len() != regressors.len() {
                        return Err(PluginError::new(format!(
                            "ols: terms has {} names but there are {} regressors",
                            provided.len(),
                            regressors.len()
                        )));
                    }
                    provided.clone()
                }
                None => regressors.iter().map(|(name, _)| name.clone()).collect(),
            };
            (y_values, regressors, terms, None, args.get(2))
        }
        _ => {
            return Err(PluginError::new(
                "ols expects (DataFrame, y_col [, x_cols [, cov_type]]) or (y, x [, cov_type])",
            ))
        }
    };
    if regressors.is_empty() && !intercept {
        return Err(PluginError::new(
            "ols: no regressors and no intercept requested",
        ));
    }

    let cov_type = if let Some(cluster) = cluster_option {
        let table = table_ref.ok_or_else(|| {
            PluginError::new("ols: cluster covariance requires a DataFrame/table input")
        })?;
        let ids = cluster_ids(table, &cluster)?;
        if let Some(cluster2) = cluster2_option {
            let ids2 = cluster_ids(table, &cluster2)?;
            CovarianceType::ClusteredTwoWay(ids, ids2)
        } else {
            CovarianceType::Clustered(ids)
        }
    } else if let Some(nw_value) = nw_option {
        let rows = table_ref
            .map(|table| table.num_rows())
            .or_else(|| regressors.first().map(|(_, values)| values.len()))
            .unwrap_or(0);
        CovarianceType::NeweyWest(parse_nw_lags(nw_value, rows)?)
    } else {
        parse_cov_type(cov_option.or(positional_cov))?
    };

    let x = if regressors.is_empty() {
        Array2::<f64>::ones((y_values.len(), 1))
    } else {
        build_design(intercept, &regressors).1
    };
    let display_terms: Vec<String> = if intercept {
        std::iter::once("_cons".to_string())
            .chain(base_terms)
            .collect()
    } else {
        base_terms
    };
    let y = Array1::from_vec(y_values);
    if x.nrows() != y.len() || x.ncols() == 0 {
        return Err(PluginError::new(format!(
            "ols: y has {} observations but design matrix is {}x{}",
            y.len(),
            x.nrows(),
            x.ncols()
        )));
    }
    let result = OLS::fit_with_names(&y, &x, cov_type, Some(display_terms.clone()))
        .map_err(|error| PluginError::new(format!("OLS failed: {error}")))?;
    let x_used = result.x_clean.clone().unwrap_or_else(|| x.clone());
    let fitted = x_used.dot(&result.params);
    let residuals: Vec<f64> = y
        .iter()
        .zip(fitted.iter())
        .map(|(&yi, &fi)| yi - fi)
        .collect();
    ols_model_from_result(result, x_used, residuals, display_terms)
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

fn handle_ordered(
    kind: &str,
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["terms"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(format!(
                "{kind}: first argument must be a DataFrame/table"
            )))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new(format!("{kind}: y column must be a string")))?;
    let (y, x, display_terms) =
        build_table_design(table, y_name, args.get(2), options, false, "", kind)?;
    let result = if kind == "ologit" {
        OrderedLogit::fit_with_names(&y, &x, Some(display_terms.clone()))
    } else {
        OrderedProbit::fit_with_names(&y, &x, Some(display_terms.clone()))
    }
    .map_err(|error| PluginError::new(format!("{kind} failed: {error}")))?;
    let display = result.to_string();
    let summary = format!(
        "{}(k={}, n={}), pseudo-R2={:.4}",
        result.model_name,
        result.params.len(),
        result.n_obs,
        result.pseudo_r2
    );
    let slope_names = result
        .variable_names
        .clone()
        .unwrap_or_else(|| display_terms.clone());
    let mut terms = slope_names.clone();
    for index in 0..result.thresholds.len() {
        terms.push(format!("_cut{}", index + 1));
    }
    let mut params = result.params.to_vec();
    params.extend(result.thresholds.iter().copied());
    let mut std_errors = result.std_errors.to_vec();
    std_errors.extend(result.threshold_std_errors.iter().copied());
    let mut test_values = result.z_values.to_vec();
    test_values.resize(params.len(), f64::NAN);
    let mut p_values = result.p_values.to_vec();
    p_values.resize(params.len(), f64::NAN);
    let design_names: Vec<String> = if slope_names.len() == x.ncols() {
        slope_names.clone()
    } else {
        (0..x.ncols()).map(|i| format!("x{i}")).collect()
    };
    let mut model = PluginModel::new("OrderedResult", summary)
        .with_coefficients(terms, params, std_errors, test_values, p_values)
        .with_display(display)
        .with_design_matrix(design_table(&x, &design_names)?);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);
    model.fit.insert("aic".into(), result.aic);
    model.fit.insert("bic".into(), result.bic);
    model.fit.insert("pseudo_r2".into(), result.pseudo_r2);
    model
        .fit
        .insert("n_categories".into(), result.n_categories as f64);
    model.extras.insert(
        "model_name".into(),
        PluginValue::Text(result.model_name.clone()),
    );
    model.extras.insert(
        "n_categories".into(),
        PluginValue::Int(result.n_categories as i64),
    );
    model.extras.insert(
        "slope_names".into(),
        PluginValue::List(slope_names.into_iter().map(PluginValue::Text).collect()),
    );
    model.extras.insert(
        "thresholds".into(),
        PluginValue::float_array(result.thresholds.clone()),
    );
    Ok(PluginValue::Model(model))
}

fn handle_mnlogit(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["intercept", "terms", "intercept_only"])?;
    let intercept = parse_bool_option(options, "intercept", true)?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "mlogit: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("mlogit: y column must be a string"))?;
    let (y, x, display_terms) = build_table_design(
        table,
        y_name,
        args.get(2),
        options,
        intercept,
        "_cons",
        "mlogit",
    )?;
    let result = MNLogit::fit_with_names(&y, &x, Some(display_terms.clone()))
        .map_err(|error| PluginError::new(format!("mlogit failed: {error}")))?;
    let display = result.to_string();
    let summary = format!(
        "MNLogit(k={}, n={}), pseudo-R2={:.4}",
        result.params.nrows(),
        result.n_obs,
        result.pseudo_r2
    );
    let slope_names = result
        .variable_names
        .clone()
        .unwrap_or_else(|| display_terms.clone());
    let outcomes: Vec<String> = (0..result.params.ncols())
        .map(|col| {
            result
                .category_labels
                .get(col)
                .map(|value| format!("{value:.0}"))
                .unwrap_or_else(|| format!("cat{col}"))
        })
        .collect();
    let mut terms = Vec::with_capacity(result.params.len());
    let mut params = Vec::with_capacity(result.params.len());
    let mut std_errors = Vec::with_capacity(result.params.len());
    let mut test_values = Vec::with_capacity(result.params.len());
    let mut p_values = Vec::with_capacity(result.params.len());
    let mut outcome_tables = Vec::new();
    for (col, outcome) in outcomes.iter().enumerate() {
        let cat_params = result.params.column(col).to_vec();
        let cat_se = result.std_errors.column(col).to_vec();
        let cat_z = result.z_values.column(col).to_vec();
        let cat_p = result.p_values.column(col).to_vec();
        for row in 0..result.params.nrows() {
            let term = slope_names
                .get(row)
                .cloned()
                .unwrap_or_else(|| format!("x{row}"));
            terms.push(format!("{term}:{outcome}"));
            params.push(cat_params[row]);
            std_errors.push(cat_se[row]);
            test_values.push(cat_z[row]);
            p_values.push(cat_p[row]);
        }
        outcome_tables.push((
            format!("category_{outcome}"),
            coef_table(&slope_names, &cat_params, &cat_se, &cat_z, &cat_p)?,
        ));
    }
    let design_names: Vec<String> = if slope_names.len() == x.ncols() {
        slope_names.clone()
    } else {
        (0..x.ncols()).map(|i| format!("x{i}")).collect()
    };
    let mut model = PluginModel::new("MNLogitResult", summary)
        .with_coefficients(terms, params, std_errors, test_values, p_values)
        .with_display(display)
        .with_design_matrix(design_table(&x, &design_names)?);
    model.fit.insert("log_lik".into(), result.log_likelihood);
    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);
    model.fit.insert("pseudo_r2".into(), result.pseudo_r2);
    model.fit.insert("aic".into(), result.aic);
    model.fit.insert("bic".into(), result.bic);
    model.fit.insert("n".into(), result.n_obs as f64);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model
        .fit
        .insert("n_categories".into(), result.n_categories as f64);
    model.extras.insert(
        "slope_names".into(),
        PluginValue::List(slope_names.into_iter().map(PluginValue::Text).collect()),
    );
    model.extras.insert(
        "outcome_labels".into(),
        PluginValue::List(outcomes.into_iter().map(PluginValue::Text).collect()),
    );
    for (name, table) in outcome_tables {
        model.extras.insert(name, PluginValue::Table(table));
    }
    Ok(PluginValue::Model(model))
}

fn handle_zero_inflated(
    kind: &str,
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &["inflate", "intercept", "terms", "intercept_only"],
    )?;
    let intercept = parse_bool_option(options, "intercept", true)?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(format!(
                "{kind}: first argument must be a DataFrame/table"
            )))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new(format!("{kind}: y column must be a string")))?;
    let (y, x_count, count_terms) = build_table_design(
        table,
        y_name,
        args.get(2),
        options,
        intercept,
        "_cons",
        kind,
    )?;
    let inflate_requested = match options.get("inflate") {
        Some(PluginValue::List(items)) => Some(
            items
                .iter()
                .map(|item| {
                    item.as_str().map(str::to_string).ok_or_else(|| {
                        PluginError::new(format!("{kind}: inflate must be a list of column names"))
                    })
                })
                .collect::<Result<Vec<_>, _>>()?,
        ),
        Some(PluginValue::Nil) | None => None,
        Some(_) => {
            return Err(PluginError::new(format!(
                "{kind}: inflate must be a list of column names"
            )))
        }
    };
    let (x_inflate, inflate_terms) = match inflate_requested {
        Some(names) => {
            let mut regressors = Vec::with_capacity(names.len());
            for name in &names {
                regressors.push((name.clone(), column_f64(table, name)?));
            }
            let x = if regressors.is_empty() {
                Array2::<f64>::ones((y.len(), 1))
            } else {
                build_design(true, &regressors).1
            };
            let terms = std::iter::once("_cons".to_string())
                .chain(names)
                .collect::<Vec<_>>();
            (x, terms)
        }
        None => (x_count.clone(), count_terms.clone()),
    };
    let result = if kind == "zinb" {
        ZINB::fit_with_names(
            &y,
            &x_count,
            Some(&x_inflate),
            Some(count_terms.clone()),
            Some(inflate_terms.clone()),
        )
    } else {
        ZIP::fit_with_names(
            &y,
            &x_count,
            Some(&x_inflate),
            Some(count_terms.clone()),
            Some(inflate_terms.clone()),
        )
    }
    .map_err(|error| PluginError::new(format!("{kind} failed: {error}")))?;
    let display = result.to_string();
    let summary = format!(
        "{}(count={}, inflate={}, n={}), logLik={:.4}",
        result.model_name,
        result.count_params.len(),
        result.inflate_params.len(),
        result.n_obs,
        result.log_likelihood
    );
    let mut terms = Vec::new();
    for name in count_terms.iter() {
        terms.push(format!("count_{name}"));
    }
    for name in inflate_terms.iter() {
        terms.push(format!("inflate_{name}"));
    }
    let mut params = result.count_params.to_vec();
    params.extend(result.inflate_params.iter().copied());
    let mut std_errors = result.count_std_errors.to_vec();
    std_errors.extend(result.inflate_std_errors.iter().copied());
    let mut test_values = result.count_z_values.to_vec();
    test_values.extend(result.inflate_z_values.iter().copied());
    let mut p_values = result.count_p_values.to_vec();
    p_values.extend(result.inflate_p_values.iter().copied());
    let count_table = coef_table(
        &count_terms,
        result.count_params.as_slice().unwrap_or(&[]),
        result.count_std_errors.as_slice().unwrap_or(&[]),
        result.count_z_values.as_slice().unwrap_or(&[]),
        result.count_p_values.as_slice().unwrap_or(&[]),
    )?;
    let inflate_table = coef_table(
        &inflate_terms,
        result.inflate_params.as_slice().unwrap_or(&[]),
        result.inflate_std_errors.as_slice().unwrap_or(&[]),
        result.inflate_z_values.as_slice().unwrap_or(&[]),
        result.inflate_p_values.as_slice().unwrap_or(&[]),
    )?;
    let design_names: Vec<String> = if count_terms.len() == x_count.ncols() {
        count_terms.clone()
    } else {
        (0..x_count.ncols()).map(|i| format!("x{i}")).collect()
    };
    let mut model = PluginModel::new("ZeroInflatedResult", summary)
        .with_coefficients(terms, params, std_errors, test_values, p_values)
        .with_display(display)
        .with_design_matrix(design_table(&x_count, &design_names)?);
    model.fit.insert("log_lik".into(), result.log_likelihood);
    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);
    model.fit.insert("aic".into(), result.aic);
    model.fit.insert("bic".into(), result.bic);
    model.fit.insert("n".into(), result.n_obs as f64);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    if let Some(alpha) = result.alpha {
        model.fit.insert("alpha".into(), alpha);
    }
    model.extras.insert(
        "model_name".into(),
        PluginValue::Text(result.model_name.clone()),
    );
    model.extras.insert(
        "count_names".into(),
        PluginValue::List(count_terms.into_iter().map(PluginValue::Text).collect()),
    );
    model.extras.insert(
        "inflate_names".into(),
        PluginValue::List(inflate_terms.into_iter().map(PluginValue::Text).collect()),
    );
    model.extras.insert(
        "count_params".into(),
        PluginValue::float_array(result.count_params.to_vec()),
    );
    model.extras.insert(
        "inflate_params".into(),
        PluginValue::float_array(result.inflate_params.to_vec()),
    );
    model
        .extras
        .insert("count_coefficients".into(), PluginValue::Table(count_table));
    model.extras.insert(
        "inflate_coefficients".into(),
        PluginValue::Table(inflate_table),
    );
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

fn handle_rlm(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &[
            "norm",
            "cov",
            "cov_type",
            "cluster",
            "cluster2",
            "nw",
            "nw_lags",
            "intercept",
            "terms",
            "intercept_only",
        ],
    )?;
    let intercept = parse_bool_option(options, "intercept", true)?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "rlm: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("rlm: y column must be a string"))?;
    let (y, x, display_terms) = build_table_design(
        table,
        y_name,
        args.get(2),
        options,
        intercept,
        "_cons",
        "rlm",
    )?;
    let norm_name = option_string(options, "norm")?.unwrap_or_else(|| "huber".to_string());
    let norm = match norm_name.as_str() {
        "huber" => RobustNorm::Huber(1.345),
        "tukey" | "bisquare" => RobustNorm::Tukey(4.685),
        "andrews" | "wave" => RobustNorm::AndrewWave(std::f64::consts::PI),
        "hampel" => RobustNorm::Hampel(2.0, 4.0, 8.0),
        "ols" | "leastsq" => RobustNorm::LeastSquares,
        other => {
            return Err(PluginError::new(format!(
                "norm='{other}' unknown — use: huber, tukey, andrews, hampel, ols"
            )))
        }
    };
    let cov_type = table_cov_type(table, options)?;
    let result = RLM::fit_with_names(&y, &x, &norm, cov_type, Some(display_terms.clone()))
        .map_err(|error| PluginError::new(format!("rlm failed: {error}")))?;
    let display = result.to_string();
    let summary = format!(
        "Robust Linear Model(k={}, n={})",
        result.params.len(),
        result.n_obs
    );
    let terms = result
        .variable_names
        .clone()
        .unwrap_or_else(|| display_terms.clone());
    let design_names: Vec<String> = if terms.len() == x.ncols() {
        terms.clone()
    } else {
        (0..x.ncols()).map(|i| format!("x{i}")).collect()
    };
    let fitted = result.fitted_values(&x);
    let mut model = PluginModel::new("RlmResult", summary)
        .with_coefficients(
            terms,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display)
        .with_design_matrix(design_table(&x, &design_names)?);
    model.conf_lower = Some(result.conf_lower.to_vec());
    model.conf_upper = Some(result.conf_upper.to_vec());
    model.fitted_values = Some(fitted.to_vec());
    model.residuals = Some(y.iter().zip(fitted.iter()).map(|(a, b)| a - b).collect());
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model.fit.insert("n".into(), result.n_obs as f64);
    model.fit.insert("scale".into(), result.scale);
    model.fit.insert("iterations".into(), result.n_iter as f64);
    model
        .fit
        .insert("converged".into(), if result.converged { 1.0 } else { 0.0 });
    model
        .extras
        .insert("converged".into(), PluginValue::Bool(result.converged));
    model
        .extras
        .insert("converged_flag".into(), PluginValue::Bool(result.converged));
    model
        .extras
        .insert("norm".into(), PluginValue::Text(norm_name));
    Ok(PluginValue::Model(model))
}

fn handle_betareg(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["link", "intercept", "terms", "intercept_only"])?;
    let intercept = parse_bool_option(options, "intercept", true)?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "betareg: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("betareg: y column must be a string"))?;
    let (y, x, display_terms) = build_table_design(
        table,
        y_name,
        args.get(2),
        options,
        intercept,
        "_cons",
        "betareg",
    )?;
    let link_name = option_string(options, "link")?.unwrap_or_else(|| "logit".to_string());
    let (link, link_label) = match link_name.as_str() {
        "logit" => (BetaLink::Logit, "logit"),
        "probit" => (BetaLink::Probit, "probit"),
        "cloglog" => (BetaLink::CLogLog, "cloglog"),
        other => {
            return Err(PluginError::new(format!(
                "betareg: link='{other}' unknown — use: logit, probit, cloglog"
            )))
        }
    };
    let result = BetaModel::fit_with_names(&y, &x, &link, Some(display_terms.clone()))
        .map_err(|error| PluginError::new(format!("betareg failed: {error}")))?;
    let display = result.to_string();
    let summary = format!(
        "Beta Regression(k={}, n={}), pseudo-R2={:.4}",
        result.params.len(),
        result.n_obs,
        result.pseudo_r2
    );
    let terms = result
        .variable_names
        .clone()
        .unwrap_or_else(|| display_terms.clone());
    let design_names: Vec<String> = if terms.len() == x.ncols() {
        terms.clone()
    } else {
        (0..x.ncols()).map(|i| format!("x{i}")).collect()
    };
    let fitted = result.predict(&x, &link);
    let mut model = PluginModel::new("BetaResult", summary)
        .with_coefficients(
            terms,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.z_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display)
        .with_design_matrix(design_table(&x, &design_names)?);
    model.fitted_values = Some(fitted.to_vec());
    model.fit.insert("log_lik".into(), result.log_likelihood);
    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);
    model.fit.insert("aic".into(), result.aic);
    model.fit.insert("bic".into(), result.bic);
    model.fit.insert("pseudo_r2".into(), result.pseudo_r2);
    model.fit.insert("precision".into(), result.precision_param);
    model
        .fit
        .insert("precision_param".into(), result.precision_param);
    model.fit.insert("n".into(), result.n_obs as f64);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model.fit.insert("iterations".into(), result.n_iter as f64);
    model
        .fit
        .insert("converged".into(), if result.converged { 1.0 } else { 0.0 });
    model
        .extras
        .insert("link".into(), PluginValue::Text(link_label.to_string()));
    model
        .extras
        .insert("converged".into(), PluginValue::Bool(result.converged));
    Ok(PluginValue::Model(model))
}

fn handle_glsar(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &["ar", "lags", "iter", "intercept", "terms", "intercept_only"],
    )?;
    let intercept = parse_bool_option(options, "intercept", true)?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "glsar: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("glsar: y column must be a string"))?;
    let (y, x, display_terms) = build_table_design(
        table,
        y_name,
        args.get(2),
        options,
        intercept,
        "_cons",
        "glsar",
    )?;
    let ar_order = match options.get("ar").or_else(|| options.get("lags")) {
        Some(PluginValue::Int(value)) if *value >= 0 => *value as usize,
        Some(PluginValue::Float(value)) if *value >= 0.0 => *value as usize,
        Some(PluginValue::Nil) | None => 1,
        Some(_) => return Err(PluginError::new("glsar: ar must be a non-negative integer")),
    };
    let max_iter = match options.get("iter") {
        Some(PluginValue::Int(value)) if *value > 0 => *value as usize,
        Some(PluginValue::Float(value)) if *value > 0.0 => *value as usize,
        Some(PluginValue::Nil) | None => 50,
        Some(_) => return Err(PluginError::new("glsar: iter must be a positive integer")),
    };
    let result = GLSAR::fit_with_names(&y, &x, ar_order, max_iter, Some(display_terms.clone()))
        .map_err(|error| PluginError::new(format!("glsar failed: {error}")))?;
    let display = result.to_string();
    let summary = format!(
        "GLS-AR(rho_len={}, n={}), R2={:.4}",
        result.rho.len(),
        result.n_obs,
        result.r_squared
    );
    let terms = result
        .variable_names
        .clone()
        .unwrap_or_else(|| display_terms.clone());
    let design_names: Vec<String> = if terms.len() == x.ncols() {
        terms.clone()
    } else {
        (0..x.ncols()).map(|i| format!("x{i}")).collect()
    };
    let fitted = result.fitted_values(&x);
    let mut model = PluginModel::new("GlsarResult", summary)
        .with_coefficients(
            terms,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display)
        .with_design_matrix(design_table(&x, &design_names)?);
    model.fitted_values = Some(fitted.to_vec());
    model.residuals = Some(result.residuals(&y, &x).to_vec());
    model.fit.insert("r2".into(), result.r_squared);
    model.fit.insert("r_squared".into(), result.r_squared);
    model.fit.insert("n".into(), result.n_obs as f64);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model.fit.insert("df_resid".into(), result.df_resid as f64);
    model.fit.insert("iterations".into(), result.n_iter as f64);
    model
        .fit
        .insert("converged".into(), if result.converged { 1.0 } else { 0.0 });
    model
        .extras
        .insert("rho".into(), PluginValue::float_array(result.rho.to_vec()));
    model
        .extras
        .insert("converged".into(), PluginValue::Bool(result.converged));
    Ok(PluginValue::Model(model))
}

fn handle_tobit(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["ll", "intercept", "terms", "intercept_only"])?;
    let intercept = parse_bool_option(options, "intercept", true)?;
    let ll = match options.get("ll") {
        None | Some(PluginValue::Nil) => 0.0,
        Some(PluginValue::Float(value)) => *value,
        Some(PluginValue::Int(value)) => *value as f64,
        Some(_) => return Err(PluginError::new("tobit: ll must be numeric")),
    };
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "tobit: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("tobit: y column must be a string"))?;
    let (y, x, display_terms) = build_table_design(
        table,
        y_name,
        args.get(2),
        options,
        intercept,
        "_cons",
        "tobit",
    )?;
    let result = greeners::tobit::Tobit::fit(&y, &x, ll, Some(display_terms.clone()))
        .map_err(|error| PluginError::new(format!("tobit failed: {error}")))?;
    let display = result.to_string();
    let summary = format!(
        "Tobit(k={}, n={}), sigma={:.4}",
        result.params.len(),
        result.n_obs,
        result.sigma
    );
    let terms = result
        .variable_names
        .clone()
        .unwrap_or_else(|| display_terms.clone());
    let design_names: Vec<String> = if terms.len() == x.ncols() {
        terms.clone()
    } else {
        (0..x.ncols()).map(|i| format!("x{i}")).collect()
    };
    let mut model = PluginModel::new("TobitResult", summary)
        .with_coefficients(
            terms,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display)
        .with_design_matrix(design_table(&x, &design_names)?);
    model.fit.insert("sigma".into(), result.sigma);
    model.fit.insert("log_lik".into(), result.log_likelihood);
    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);
    model.fit.insert("n".into(), result.n_obs as f64);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model
        .fit
        .insert("n_censored".into(), result.n_censored as f64);
    model.fit.insert("df_resid".into(), result.df_resid as f64);
    model
        .fit
        .insert("iterations".into(), result.iterations as f64);
    model.fit.insert("ll".into(), result.ll);
    model
        .extras
        .insert("sigma".into(), PluginValue::Float(result.sigma));
    model.extras.insert(
        "n_censored".into(),
        PluginValue::Int(result.n_censored as i64),
    );
    Ok(PluginValue::Model(model))
}

fn handle_heckman(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &[
            "intercept_out",
            "intercept_sel",
            "intercept_only_out",
            "intercept_only_sel",
            "terms_out",
            "terms_sel",
        ],
    )?;
    let intercept_out = parse_bool_option(options, "intercept_out", true)?;
    let intercept_sel = parse_bool_option(options, "intercept_sel", true)?;
    let out_table = match arg(args, 0, "outcome data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "heckman: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("heckman: outcome column must be a string"))?;
    let sel_table = match arg(args, 3, "selection data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "heckman: selection data must be a DataFrame/table",
            ))
        }
    };
    let z_name = arg(args, 4, "selection")?
        .as_str()
        .ok_or_else(|| PluginError::new("heckman: selection column must be a string"))?;

    let mut out_opts = BTreeMap::new();
    out_opts.insert("intercept".into(), PluginValue::Bool(intercept_out));
    if let Some(value) = options.get("intercept_only_out") {
        out_opts.insert("intercept_only".into(), value.clone());
    }
    if let Some(value) = options.get("terms_out") {
        out_opts.insert("terms".into(), value.clone());
    }
    let (mut y, mut x_out, out_terms) = build_table_design(
        out_table,
        y_name,
        args.get(2),
        &out_opts,
        intercept_out,
        "_cons",
        "heckman",
    )?;

    let mut sel_opts = BTreeMap::new();
    sel_opts.insert("intercept".into(), PluginValue::Bool(intercept_sel));
    if let Some(value) = options.get("intercept_only_sel") {
        sel_opts.insert("intercept_only".into(), value.clone());
    }
    if let Some(value) = options.get("terms_sel") {
        sel_opts.insert("terms".into(), value.clone());
    }
    let (z, x_sel, sel_terms) = build_table_design(
        sel_table,
        z_name,
        args.get(5),
        &sel_opts,
        intercept_sel,
        "_cons",
        "heckman",
    )?;
    if y.len() != z.len() {
        return Err(PluginError::new(
            "heckman: outcome and selection data must have the same number of rows",
        ));
    }
    y.mapv_inplace(|value| if value.is_finite() { value } else { 0.0 });
    x_out.mapv_inplace(|value| if value.is_finite() { value } else { 0.0 });
    let result = greeners::heckman::Heckman::fit(
        &y,
        &x_out,
        &z,
        &x_sel,
        Some(out_terms.clone()),
        Some(sel_terms.clone()),
    )
    .map_err(|error| PluginError::new(format!("heckman failed: {error}")))?;
    let display = result.to_string();
    let summary = format!(
        "Heckman(n={}, selected={}), rho={:.4}",
        result.n_obs, result.n_selected, result.rho
    );
    let outcome_terms = result
        .variable_names
        .clone()
        .unwrap_or_else(|| out_terms.clone());
    let selection_terms = result
        .select_names
        .clone()
        .unwrap_or_else(|| sel_terms.clone());
    let outcome_table = coef_table(
        &outcome_terms,
        result.params.as_slice().unwrap_or(&[]),
        result.std_errors.as_slice().unwrap_or(&[]),
        result.t_values.as_slice().unwrap_or(&[]),
        result.p_values.as_slice().unwrap_or(&[]),
    )?;
    let select_zeros = vec![0.0; result.select_params.len()];
    let selection_table = coef_table(
        &selection_terms,
        result.select_params.as_slice().unwrap_or(&[]),
        result.select_se.as_slice().unwrap_or(&[]),
        &select_zeros,
        &select_zeros,
    )?;
    let design_names: Vec<String> = if outcome_terms.len() == x_out.ncols() {
        outcome_terms.clone()
    } else {
        (0..x_out.ncols()).map(|i| format!("x{i}")).collect()
    };
    let mut model = PluginModel::new("HeckmanResult", summary)
        .with_coefficients(
            outcome_terms,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display)
        .with_design_matrix(design_table(&x_out, &design_names)?);
    model.fit.insert("rho".into(), result.rho);
    model.fit.insert("delta".into(), result.delta);
    model.fit.insert("delta_se".into(), result.delta_se);
    model.fit.insert("sigma".into(), result.sigma);
    model.fit.insert("n".into(), result.n_obs as f64);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model
        .fit
        .insert("n_selected".into(), result.n_selected as f64);
    model
        .extras
        .insert("delta".into(), PluginValue::Float(result.delta));
    model
        .extras
        .insert("delta_se".into(), PluginValue::Float(result.delta_se));
    model
        .extras
        .insert("rho".into(), PluginValue::Float(result.rho));
    model
        .extras
        .insert("sigma".into(), PluginValue::Float(result.sigma));
    model.extras.insert(
        "n_selected".into(),
        PluginValue::Int(result.n_selected as i64),
    );
    model.extras.insert(
        "outcome_coefficients".into(),
        PluginValue::Table(outcome_table),
    );
    model.extras.insert(
        "selection_coefficients".into(),
        PluginValue::Table(selection_table),
    );
    Ok(PluginValue::Model(model))
}

fn handle_mixed(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &["id", "re", "intercept", "terms", "intercept_only"],
    )?;
    let intercept = parse_bool_option(options, "intercept", true)?;
    let id_col = option_string(options, "id")?
        .ok_or_else(|| PluginError::new("mixed: id option is required"))?;
    let re_vars = string_list(options.get("re"))?.unwrap_or_default();
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "mixed: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("mixed: y column must be a string"))?;
    let (y, x_fixed, display_terms) = build_table_design(
        table,
        y_name,
        args.get(2),
        options,
        intercept,
        "_cons",
        "mixed",
    )?;
    let id_values = column_f64(table, &id_col)?;
    if id_values.len() != y.len() {
        return Err(PluginError::new(
            "mixed: id column length does not match data",
        ));
    }
    let mut id_map = std::collections::HashMap::new();
    let mut next_id = 0usize;
    let groups: Array1<usize> = id_values
        .iter()
        .map(|&value| {
            let key = value as i64;
            *id_map.entry(key).or_insert_with(|| {
                let id = next_id;
                next_id += 1;
                id
            })
        })
        .collect();
    let n = y.len();
    let q = re_vars.len() + 1;
    let mut x_random = Array2::<f64>::ones((n, q));
    for (j, name) in re_vars.iter().enumerate() {
        let values = column_f64(table, name)?;
        if values.len() != n {
            return Err(PluginError::new(format!(
                "mixed: random-effect column '{name}' length mismatch"
            )));
        }
        x_random.column_mut(j + 1).assign(&Array1::from(values));
    }
    let result = greeners::MixedLM::fit_with_names(
        &y,
        &x_fixed,
        &groups,
        &x_random,
        Some(display_terms.clone()),
    )
    .map_err(|error| PluginError::new(format!("mixed failed: {error}")))?;
    let display = result.to_string();
    let summary = format!(
        "Mixed LM(k={}, n={}, groups={})",
        result.fixed_effects.len(),
        result.n_obs,
        result.n_groups
    );
    let terms = result
        .variable_names
        .clone()
        .unwrap_or_else(|| display_terms.clone());
    let design_names: Vec<String> = if terms.len() == x_fixed.ncols() {
        terms.clone()
    } else {
        (0..x_fixed.ncols()).map(|i| format!("x{i}")).collect()
    };
    let mut model = PluginModel::new("MixedResult", summary)
        .with_coefficients(
            terms,
            result.fixed_effects.to_vec(),
            result.fixed_se.to_vec(),
            result.z_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display)
        .with_design_matrix(design_table(&x_fixed, &design_names)?);
    let fitted = x_fixed.dot(&result.fixed_effects);
    model.fitted_values = Some(fitted.to_vec());
    model.fit.insert("log_lik".into(), result.log_likelihood);
    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);
    model.fit.insert("aic".into(), result.aic);
    model.fit.insert("bic".into(), result.bic);
    model.fit.insert("n".into(), result.n_obs as f64);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model.fit.insert("n_groups".into(), result.n_groups as f64);
    model.fit.insert("var_resid".into(), result.var_resid);
    model.fit.insert("iterations".into(), result.n_iter as f64);
    model
        .fit
        .insert("converged".into(), if result.converged { 1.0 } else { 0.0 });
    let mut re_columns = Vec::new();
    for (group, values) in &result.random_effects {
        let array: ArrayRef = Arc::new(Float64Array::from(values.to_vec()));
        re_columns.push((format!("group_{group}"), array));
    }
    if !re_columns.is_empty() {
        let re_table = PluginTable::try_new(re_columns)?;
        model
            .extras
            .insert("random_effects".into(), PluginValue::Table(re_table));
    }
    model
        .extras
        .insert("converged".into(), PluginValue::Bool(result.converged));
    Ok(PluginValue::Model(model))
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

fn handle_between(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["id", "intercept", "terms", "intercept_only"])?;
    let id_col = option_string(options, "id")?
        .ok_or_else(|| PluginError::new("be: id option is required"))?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "be: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("be: y column must be a string"))?;
    let (y, x, display_terms) = panel_terms_and_design(table, y_name, args.get(2), options, "be")?;
    let ids = entity_ids_i64(table, &id_col, "be")?;
    let entity_ids = Array1::from(ids);
    let result = greeners::BetweenEstimator::fit(&y, &x, &entity_ids)
        .map_err(|error| PluginError::new(format!("be failed: {error}")))?;
    let display = result.to_string();
    let summary = format!(
        "Between(k={}, entities={}), R2={:.4}",
        result.params.len(),
        result.n_entities,
        result.r_squared
    );
    let design_names = design_names_for(&display_terms, x.ncols());
    let mut model = PluginModel::new("BetweenResult", summary)
        .with_coefficients(
            display_terms,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display)
        .with_design_matrix(design_table(&x, &design_names)?);
    model.fit.insert("r2".into(), result.r_squared);
    model.fit.insert("r_squared".into(), result.r_squared);
    model
        .fit
        .insert("n_entities".into(), result.n_entities as f64);
    model.fit.insert("n_obs".into(), y.len() as f64);
    model.fit.insert("n".into(), y.len() as f64);
    model.extras.insert(
        "inference".into(),
        PluginValue::Text(format!("{:?}", result.inference_type)),
    );
    Ok(PluginValue::Model(model))
}

fn design_names_for(terms: &[String], cols: usize) -> Vec<String> {
    if terms.len() == cols {
        terms.to_vec()
    } else {
        (0..cols).map(|i| format!("x{i}")).collect()
    }
}

fn handle_ab(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &[
            "id",
            "time",
            "lags",
            "step",
            "intercept",
            "terms",
            "intercept_only",
        ],
    )?;
    let id_col = option_string(options, "id")?
        .ok_or_else(|| PluginError::new("ab: id option is required"))?;
    let time_col = option_string(options, "time")?
        .ok_or_else(|| PluginError::new("ab: time option is required"))?;
    let max_lags = match options.get("lags") {
        Some(PluginValue::Int(v)) => (*v).max(1) as usize,
        Some(PluginValue::Float(v)) => (*v as i64).max(1) as usize,
        Some(PluginValue::Nil) | None => 2,
        Some(_) => return Err(PluginError::new("ab: lags must be positive integer")),
    };
    let two_step = match options.get("step") {
        Some(PluginValue::Int(2)) => true,
        Some(PluginValue::Float(v)) if *v as i64 == 2 => true,
        Some(PluginValue::Int(_)) | Some(PluginValue::Float(_)) | Some(PluginValue::Nil) | None => {
            false
        }
        Some(_) => return Err(PluginError::new("ab: step must be 1 or 2")),
    };
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "ab: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("ab: y column must be a string"))?;
    let (y, x, terms) = panel_terms_and_design(table, y_name, args.get(2), options, "ab")?;
    let entity_ids = entity_ids_i64(table, &id_col, "ab")?;
    let time_ids = entity_ids_i64(table, &time_col, "ab")?;
    let result = greeners::ArellanoBond::fit(
        &y,
        &x,
        &entity_ids,
        &time_ids,
        max_lags,
        two_step,
        Some(terms.clone()),
    )
    .map_err(|error| PluginError::new(format!("ab failed: {error}")))?;
    let display = result.to_string();
    let summary = format!(
        "Arellano-Bond(k={}, n={}, entities={})",
        result.params.len(),
        result.n_obs,
        result.n_entities
    );
    let names = result
        .variable_names
        .clone()
        .unwrap_or_else(|| terms.clone());
    let design_names = design_names_for(&names, x.ncols());
    let mut model = PluginModel::new("AbResult", summary)
        .with_coefficients(
            names,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display)
        .with_design_matrix(design_table(&x, &design_names)?);
    for (key, value) in [
        ("n_obs", result.n_obs as f64),
        ("n", result.n_obs as f64),
        ("n_entities", result.n_entities as f64),
        ("sargan_stat", result.sargan_stat),
        ("sargan_pvalue", result.sargan_pvalue),
        ("sargan_df", result.sargan_df as f64),
        ("t_bar", result.t_bar),
        ("n_instruments", result.n_instruments as f64),
        ("max_lags", result.max_lags as f64),
        ("step", result.step as f64),
        ("m1_stat", result.m1_stat),
        ("m1_pval", result.m1_pval),
        ("m2_stat", result.m2_stat),
        ("m2_pval", result.m2_pval),
    ] {
        model.fit.insert(key.into(), value);
    }
    Ok(PluginValue::Model(model))
}

fn handle_sysgmm(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &[
            "id",
            "time",
            "lags",
            "step",
            "intercept",
            "terms",
            "intercept_only",
        ],
    )?;
    let id_col = option_string(options, "id")?
        .ok_or_else(|| PluginError::new("sysgmm: id option is required"))?;
    let time_col = option_string(options, "time")?
        .ok_or_else(|| PluginError::new("sysgmm: time option is required"))?;
    let max_lags = match options.get("lags") {
        Some(PluginValue::Int(v)) => (*v).max(1) as usize,
        Some(PluginValue::Float(v)) => (*v as i64).max(1) as usize,
        Some(PluginValue::Nil) | None => 2,
        Some(_) => return Err(PluginError::new("sysgmm: lags must be positive integer")),
    };
    let two_step = match options.get("step") {
        Some(PluginValue::Int(2)) => true,
        Some(PluginValue::Float(v)) if *v as i64 == 2 => true,
        Some(PluginValue::Int(_)) | Some(PluginValue::Float(_)) | Some(PluginValue::Nil) | None => {
            false
        }
        Some(_) => return Err(PluginError::new("sysgmm: step must be 1 or 2")),
    };
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "sysgmm: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("sysgmm: y column must be a string"))?;
    let (y, x, terms) = panel_terms_and_design(table, y_name, args.get(2), options, "sysgmm")?;
    let entity_ids = entity_ids_i64(table, &id_col, "sysgmm")?;
    let time_ids = entity_ids_i64(table, &time_col, "sysgmm")?;
    let result = greeners::dynamic_panel::SystemGmm::fit(
        &y,
        &x,
        &entity_ids,
        &time_ids,
        max_lags,
        two_step,
        Some(terms.clone()),
    )
    .map_err(|error| PluginError::new(format!("sysgmm failed: {error}")))?;
    let display = result.to_string();
    let summary = format!(
        "System GMM(k={}, n_fd={}, n_lev={})",
        result.params.len(),
        result.n_obs_fd,
        result.n_obs_lev
    );
    let names = result
        .variable_names
        .clone()
        .unwrap_or_else(|| terms.clone());
    let design_names = design_names_for(&names, x.ncols());
    let mut model = PluginModel::new("SysGmmResult", summary)
        .with_coefficients(
            names,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display)
        .with_design_matrix(design_table(&x, &design_names)?);
    for (key, value) in [
        ("n_obs", (result.n_obs_fd + result.n_obs_lev) as f64),
        ("n", (result.n_obs_fd + result.n_obs_lev) as f64),
        ("n_obs_fd", result.n_obs_fd as f64),
        ("n_obs_lev", result.n_obs_lev as f64),
        ("n_entities", result.n_entities as f64),
        ("sargan_stat", result.sargan_stat),
        ("sargan_pvalue", result.sargan_pvalue),
        ("sargan_df", result.sargan_df as f64),
        ("n_instruments", result.n_instruments as f64),
        ("max_lags", result.max_lags as f64),
        ("step", result.step as f64),
        ("m1_stat", result.m1_stat),
        ("m1_pval", result.m1_pval),
        ("m2_stat", result.m2_stat),
        ("m2_pval", result.m2_pval),
    ] {
        model.fit.insert(key.into(), value);
    }
    Ok(PluginValue::Model(model))
}

fn handle_feiv(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["id", "terms"])?;
    let id_col = option_string(options, "id")?
        .ok_or_else(|| PluginError::new("feiv: id option is required"))?;
    let table = match arg(args, 0, "outcome data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "feiv: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("feiv: y column must be a string"))?;
    let instr_table = match arg(args, 3, "instrument data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "feiv: instrument data must be a DataFrame/table",
            ))
        }
    };
    let mut out_opts = BTreeMap::new();
    out_opts.insert("intercept".into(), PluginValue::Bool(false));
    if let Some(value) = options.get("terms") {
        out_opts.insert("terms".into(), value.clone());
    }
    let (y, x, terms) =
        build_table_design(table, y_name, args.get(2), &out_opts, false, "", "feiv")?;
    let instr_names = string_list(args.get(4))?.unwrap_or_default();
    if instr_names.is_empty() {
        return Err(PluginError::new(
            "feiv: instrument formula must have at least one instrument",
        ));
    }
    let n = y.len();
    let mut z = Array2::<f64>::zeros((n, instr_names.len()));
    for (j, name) in instr_names.iter().enumerate() {
        let values = column_f64(instr_table, name)?;
        if values.len() != n {
            return Err(PluginError::new(format!(
                "feiv: instrument '{name}' length mismatch"
            )));
        }
        z.column_mut(j).assign(&Array1::from(values));
    }
    let entity_ids = entity_ids_i64(table, &id_col, "feiv")?;
    let result = greeners::panel::FE2SLS::fit(&y, &x, &z, &entity_ids, Some(terms.clone()))
        .map_err(|error| PluginError::new(format!("feiv failed: {error}")))?;
    let display = result.to_string();
    let summary = format!(
        "FE2SLS(k={}, n={}), R2={:.4}",
        result.params.len(),
        result.n_obs,
        result.r_squared
    );
    let names = result
        .variable_names
        .clone()
        .unwrap_or_else(|| terms.clone());
    let design_names = design_names_for(&names, x.ncols());
    let mut model = PluginModel::new("FE2SLSResult", summary)
        .with_coefficients(
            names,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display)
        .with_design_matrix(design_table(&x, &design_names)?);
    for (key, value) in [
        ("r2", result.r_squared),
        ("r_squared", result.r_squared),
        ("n_obs", result.n_obs as f64),
        ("n", result.n_obs as f64),
        ("n_entities", result.n_entities as f64),
        ("df_resid", result.df_resid as f64),
        ("sigma", result.sigma),
    ] {
        model.fit.insert(key.into(), value);
    }
    model.extras.insert(
        "inference".into(),
        PluginValue::Text(format!("{:?}", result.inference_type)),
    );
    Ok(PluginValue::Model(model))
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

fn handle_pcse(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &["id", "time", "intercept", "terms", "intercept_only"],
    )?;
    let (id_col, time_col) = resolve_panel_columns(options, "pcse")?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "pcse: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("pcse: y column must be a string"))?;
    let (y, x, terms) = panel_terms_and_design(table, y_name, args.get(2), options, "pcse")?;
    let entity_ids = entity_ids_i64(table, &id_col, "pcse")?;
    let time_ids = entity_ids_i64(table, &time_col, "pcse")?;
    let result = greeners::panel::PCSE::fit(&y, &x, &entity_ids, &time_ids, Some(terms.clone()))
        .map_err(|error| PluginError::new(format!("pcse failed: {error}")))?;
    let display = result.to_string();
    let summary = format!(
        "PCSE(k={}, n={}, entities={}), R2={:.4}",
        result.params.len(),
        result.n_obs,
        result.n_entities,
        result.r_squared
    );
    let names = result
        .variable_names
        .clone()
        .unwrap_or_else(|| terms.clone());
    let design_names = design_names_for(&names, x.ncols());
    let mut model = PluginModel::new("PcseResult", summary)
        .with_coefficients(
            names,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display)
        .with_design_matrix(design_table(&x, &design_names)?);
    for (key, value) in [
        ("r2", result.r_squared),
        ("r_squared", result.r_squared),
        ("n_obs", result.n_obs as f64),
        ("n", result.n_obs as f64),
        ("n_entities", result.n_entities as f64),
        ("t_periods", result.t_periods as f64),
        ("df_resid", result.df_resid as f64),
        ("sigma", result.sigma),
    ] {
        model.fit.insert(key.into(), value);
    }
    Ok(PluginValue::Model(model))
}

fn handle_xtgls(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &[
            "id",
            "time",
            "panels",
            "intercept",
            "terms",
            "intercept_only",
        ],
    )?;
    let (id_col, time_col) = resolve_panel_columns(options, "xtgls")?;
    let panels_name = option_string(options, "panels")?.unwrap_or_else(|| "hetero".to_string());
    let panels = match panels_name.as_str() {
        "corr" => greeners::panel::GlsPanels::Correlated,
        "hetero" | "heteroscedastic" => greeners::panel::GlsPanels::Hetero,
        _ => {
            return Err(PluginError::new(
                "xtgls: panels must be \"hetero\" or \"corr\"",
            ))
        }
    };
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "xtgls: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("xtgls: y column must be a string"))?;
    let (y, x, terms) = panel_terms_and_design(table, y_name, args.get(2), options, "xtgls")?;
    let entity_ids = entity_ids_i64(table, &id_col, "xtgls")?;
    let time_ids = entity_ids_i64(table, &time_col, "xtgls")?;
    let result =
        greeners::panel::PanelGLS::fit(&y, &x, &entity_ids, &time_ids, panels, Some(terms.clone()))
            .map_err(|error| PluginError::new(format!("xtgls failed: {error}")))?;
    let display = result.to_string();
    let summary = format!(
        "Panel GLS(k={}, n={}, entities={}), R2={:.4}",
        result.params.len(),
        result.n_obs,
        result.n_entities,
        result.r_squared
    );
    let names = result
        .variable_names
        .clone()
        .unwrap_or_else(|| terms.clone());
    let design_names = design_names_for(&names, x.ncols());
    let mut model = PluginModel::new("PanelGlsResult", summary)
        .with_coefficients(
            names,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display)
        .with_design_matrix(design_table(&x, &design_names)?);
    for (key, value) in [
        ("r2", result.r_squared),
        ("r_squared", result.r_squared),
        ("n_obs", result.n_obs as f64),
        ("n", result.n_obs as f64),
        ("n_entities", result.n_entities as f64),
        ("t_periods", result.t_periods as f64),
        ("df_resid", result.df_resid as f64),
        ("sigma", result.sigma),
    ] {
        model.fit.insert(key.into(), value);
    }
    model.extras.insert(
        "panels".into(),
        PluginValue::Text(format!("{:?}", result.panels)),
    );
    Ok(PluginValue::Model(model))
}

fn handle_pthresh(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &["q", "id", "intercept", "terms", "intercept_only"],
    )?;
    let q_name = option_string(options, "q")?
        .ok_or_else(|| PluginError::new("pthresh requires q=threshold_variable"))?;
    let id_name = option_string(options, "id")?
        .ok_or_else(|| PluginError::new("pthresh requires id=entity_column"))?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "pthresh: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("pthresh: y column must be a string"))?;
    let (y, x, terms) = panel_terms_and_design(table, y_name, args.get(2), options, "pthresh")?;
    let q = Array1::from(column_f64(table, &q_name)?);
    let ids = entity_ids_i64(table, &id_name, "pthresh")?;
    let entity_ids = Array1::from(ids);
    let result = greeners::PanelThreshold::fit(&y, &x, &q, &entity_ids)
        .map_err(|error| PluginError::new(format!("pthresh failed: {error}")))?;
    let display = result.to_string();
    let summary = format!(
        "Threshold(gamma={:.4}, n_search={}), R2={:.4}",
        result.threshold_gamma, result.n_search, result.r_squared
    );
    let mut names: Vec<String> = (0..result.params_regime1.len())
        .map(|i| format!("regime1_x{i}"))
        .collect();
    names.extend((0..result.params_regime2.len()).map(|i| format!("regime2_x{i}")));
    names.push("threshold".into());
    let mut params = result.params_regime1.to_vec();
    params.extend(result.params_regime2.iter().copied());
    params.push(result.threshold_gamma);
    let n = params.len();
    let zeros = vec![0.0; n];
    let mut model = PluginModel::new("ThresholdResult", summary)
        .with_coefficients(names, params, zeros, vec![0.0; n], vec![1.0; n])
        .with_display(display);
    model.fit.insert("threshold".into(), result.threshold_gamma);
    model
        .fit
        .insert("threshold_gamma".into(), result.threshold_gamma);
    model.fit.insert("r2".into(), result.r_squared);
    model.fit.insert("r_squared".into(), result.r_squared);
    model.fit.insert("ssr_min".into(), result.ssr_min);
    model.fit.insert("n_search".into(), result.n_search as f64);
    let r1_table = coef_table(
        &(0..result.params_regime1.len())
            .map(|i| format!("x{i}"))
            .collect::<Vec<_>>(),
        result.params_regime1.as_slice().unwrap_or(&[]),
        &vec![0.0; result.params_regime1.len()],
        &vec![0.0; result.params_regime1.len()],
        &vec![0.0; result.params_regime1.len()],
    )?;
    let r2_table = coef_table(
        &(0..result.params_regime2.len())
            .map(|i| format!("x{i}"))
            .collect::<Vec<_>>(),
        result.params_regime2.as_slice().unwrap_or(&[]),
        &vec![0.0; result.params_regime2.len()],
        &vec![0.0; result.params_regime2.len()],
        &vec![0.0; result.params_regime2.len()],
    )?;
    model
        .extras
        .insert("regime1".into(), PluginValue::Table(r1_table));
    model
        .extras
        .insert("regime2".into(), PluginValue::Table(r2_table));
    let _ = terms;
    Ok(PluginValue::Model(model))
}

fn handle_conditional(
    kind: &str,
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["group", "alts", "terms", "intercept"])?;
    let intercept = parse_bool_option(options, "intercept", false)?;
    let group_col = option_string(options, "group")?
        .ok_or_else(|| PluginError::new(format!("{kind}: group option is required")))?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(format!(
                "{kind}: first argument must be a DataFrame/table"
            )))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new(format!("{kind}: y column must be a string")))?;
    let mut design_opts = BTreeMap::new();
    design_opts.insert("intercept".into(), PluginValue::Bool(intercept));
    if let Some(terms) = options.get("terms") {
        design_opts.insert("terms".into(), terms.clone());
    }
    let (y, x, terms) = build_table_design(
        table,
        y_name,
        args.get(2),
        &design_opts,
        intercept,
        "_cons",
        kind,
    )?;
    let group_values = column_f64(table, &group_col)?;
    if group_values.len() != y.len() {
        return Err(PluginError::new(format!(
            "{kind}: group column length does not match data"
        )));
    }
    let mut gmap = std::collections::HashMap::new();
    let mut next = 0usize;
    let groups: Vec<usize> = group_values
        .iter()
        .map(|&value| {
            let key = value as i64;
            *gmap.entry(key).or_insert_with(|| {
                let id = next;
                next += 1;
                id
            })
        })
        .collect();
    let result = match kind {
        "clogit" => {
            greeners::ConditionalLogit::fit_with_names(&y, &x, &groups, Some(terms.clone()))
        }
        "cpoisson" => {
            greeners::ConditionalPoisson::fit_with_names(&y, &x, &groups, Some(terms.clone()))
        }
        _ => {
            let n_alts = match options.get("alts") {
                Some(PluginValue::Int(value)) if *value > 0 => *value as usize,
                Some(PluginValue::Float(value)) if *value > 0.0 => *value as usize,
                _ => {
                    return Err(PluginError::new(
                        "cmnlogit: alts option is required and must be positive",
                    ))
                }
            };
            greeners::ConditionalMNLogit::fit_with_names(
                &y,
                &x,
                &groups,
                n_alts,
                Some(terms.clone()),
            )
        }
    }
    .map_err(|error| PluginError::new(format!("{kind} failed: {error}")))?;
    let display = result.to_string();
    let summary = format!(
        "{}(k={}, n={}, groups={})",
        result.model_name,
        result.params.len(),
        result.n_obs,
        result.n_groups
    );
    let names = result
        .variable_names
        .clone()
        .unwrap_or_else(|| terms.clone());
    let design_names = design_names_for(&names, x.ncols());
    let mut model = PluginModel::new("ConditionalResult", summary)
        .with_coefficients(
            names,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.z_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display)
        .with_design_matrix(design_table(&x, &design_names)?);
    for (key, value) in [
        ("log_lik", result.log_likelihood),
        ("log_likelihood", result.log_likelihood),
        ("aic", result.aic),
        ("bic", result.bic),
        ("n", result.n_obs as f64),
        ("n_obs", result.n_obs as f64),
        ("n_groups", result.n_groups as f64),
        ("iterations", result.iterations as f64),
        ("converged", if result.converged { 1.0 } else { 0.0 }),
    ] {
        model.fit.insert(key.into(), value);
    }
    model.extras.insert(
        "model_name".into(),
        PluginValue::Text(result.model_name.clone()),
    );
    model
        .extras
        .insert("converged".into(), PluginValue::Bool(result.converged));
    model.extras.insert(
        "inference".into(),
        PluginValue::Text(format!("{:?}", result.inference_type)),
    );
    Ok(PluginValue::Model(model))
}

fn handle_gmm(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &[
            "intercept_out",
            "intercept_z",
            "terms_out",
            "intercept_only_out",
        ],
    )?;
    let intercept_out = parse_bool_option(options, "intercept_out", true)?;
    let intercept_z = parse_bool_option(options, "intercept_z", true)?;
    let table = match arg(args, 0, "outcome data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "gmm: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("gmm: y column must be a string"))?;
    let instr_table = match arg(args, 3, "instrument data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "gmm: instrument data must be a DataFrame/table",
            ))
        }
    };
    let mut out_opts = BTreeMap::new();
    out_opts.insert("intercept".into(), PluginValue::Bool(intercept_out));
    if let Some(value) = options.get("intercept_only_out") {
        out_opts.insert("intercept_only".into(), value.clone());
    }
    if let Some(value) = options.get("terms_out") {
        out_opts.insert("terms".into(), value.clone());
    }
    let (y, x, terms) = build_table_design(
        table,
        y_name,
        args.get(2),
        &out_opts,
        intercept_out,
        "_cons",
        "gmm",
    )?;
    let z_names = string_list(args.get(4))?.unwrap_or_default();
    let n = y.len();
    let n_cols = z_names.len() + usize::from(intercept_z);
    let mut z = Array2::<f64>::zeros((n, n_cols));
    let mut col_idx = 0usize;
    if intercept_z {
        for i in 0..n {
            z[[i, 0]] = 1.0;
        }
        col_idx = 1;
    }
    for (j, name) in z_names.iter().enumerate() {
        let values = column_f64(instr_table, name)?;
        if values.len() != n {
            return Err(PluginError::new(format!(
                "gmm: instrument '{name}' length mismatch"
            )));
        }
        z.column_mut(col_idx + j).assign(&Array1::from(values));
    }
    let result = greeners::GMM::fit(&y, &x, &z)
        .map_err(|error| PluginError::new(format!("gmm failed: {error}")))?;
    let display = result.to_string();
    let summary = format!(
        "GMM(k={}, n={}), J={:.4}",
        result.params.len(),
        result.n_obs,
        result.j_stat
    );
    let design_names = design_names_for(&terms, x.ncols());
    let mut model = PluginModel::new("GmmResult", summary)
        .with_coefficients(
            terms,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display)
        .with_design_matrix(design_table(&x, &design_names)?);
    for (key, value) in [
        ("j_stat", result.j_stat),
        ("j_p_value", result.j_p_value),
        ("n_obs", result.n_obs as f64),
        ("n", result.n_obs as f64),
        ("df_model", result.df_model as f64),
        ("df_overid", result.df_overid as f64),
    ] {
        model.fit.insert(key.into(), value);
    }
    Ok(PluginValue::Model(model))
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

fn handle_autoreg(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["lags", "trend"])?;
    let lags = match options.get("lags") {
        Some(PluginValue::Int(v)) if *v >= 0 => *v as usize,
        Some(PluginValue::Float(v)) if *v >= 0.0 => *v as usize,
        Some(PluginValue::Nil) | None => 1,
        Some(_) => {
            return Err(PluginError::new(
                "autoreg: lags must be non-negative integer",
            ))
        }
    };
    let trend = option_string(options, "trend")?.unwrap_or_else(|| "c".to_string());
    let (y, _) = series_arg(args, 1, "autoreg")?;
    let result = greeners::AutoReg::fit(&y, lags, None, &trend)
        .map_err(|error| PluginError::new(format!("autoreg failed: {error}")))?;
    let display = result.to_string();
    let summary = format!(
        "AR(lags={}, n={}), R2={:.4}",
        result.lags, result.n_obs, result.r_squared
    );
    let mut model = PluginModel::new("AutoRegResult", summary)
        .with_coefficients(
            result.param_names.clone(),
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display);
    model.residuals = Some(result.residuals.to_vec());
    model.fitted_values = Some(result.fitted_values.to_vec());
    for (key, value) in [
        ("n_obs", result.n_obs as f64),
        ("n", result.n_obs as f64),
        ("r2", result.r_squared),
        ("r_squared", result.r_squared),
        ("adj_r2", result.adj_r_squared),
        ("aic", result.aic),
        ("bic", result.bic),
        ("lags", result.lags as f64),
    ] {
        model.fit.insert(key.into(), value);
    }
    model
        .extras
        .insert("trend".into(), PluginValue::Text(result.trend.clone()));
    Ok(PluginValue::Model(model))
}

fn handle_ardl(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["lags", "xlags", "terms"])?;
    let y_lags = match options.get("lags") {
        Some(PluginValue::Int(v)) if *v >= 0 => *v as usize,
        Some(PluginValue::Float(v)) if *v >= 0.0 => *v as usize,
        Some(PluginValue::Nil) | None => 1,
        Some(_) => return Err(PluginError::new("ardl: lags must be non-negative integer")),
    };
    let x_lags = match options.get("xlags") {
        Some(PluginValue::Int(v)) if *v >= 0 => *v as usize,
        Some(PluginValue::Float(v)) if *v >= 0.0 => *v as usize,
        Some(PluginValue::Nil) | None => 1,
        Some(_) => return Err(PluginError::new("ardl: xlags must be non-negative integer")),
    };
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "ardl: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("ardl: y column must be a string"))?;
    let mut design_opts = BTreeMap::new();
    design_opts.insert("intercept".into(), PluginValue::Bool(false));
    if let Some(terms) = options.get("terms") {
        design_opts.insert("terms".into(), terms.clone());
    }
    let (y, x, _terms) =
        build_table_design(table, y_name, args.get(2), &design_opts, false, "", "ardl")?;
    if x.ncols() == 0 {
        return Err(PluginError::new(
            "ardl: formula must have at least one regressor besides intercept",
        ));
    }
    let result = greeners::ARDL::fit(&y, &x, y_lags, x_lags)
        .map_err(|error| PluginError::new(format!("ardl failed: {error}")))?;
    let display = result.to_string();
    let summary = format!(
        "ARDL(y_lags={}, x_lags={}, n={}), R2={:.4}",
        result.y_lags, result.x_lags, result.n_obs, result.r_squared
    );
    let mut model = PluginModel::new("ArdlResult", summary)
        .with_coefficients(
            result.param_names.clone(),
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display);
    model.residuals = Some(result.residuals.to_vec());
    model.fitted_values = Some(result.fitted_values.to_vec());
    for (key, value) in [
        ("n_obs", result.n_obs as f64),
        ("n", result.n_obs as f64),
        ("r2", result.r_squared),
        ("r_squared", result.r_squared),
        ("adj_r2", result.adj_r_squared),
        ("aic", result.aic),
        ("bic", result.bic),
        ("y_lags", result.y_lags as f64),
        ("x_lags", result.x_lags as f64),
    ] {
        model.fit.insert(key.into(), value);
    }
    Ok(PluginValue::Model(model))
}

fn handle_ets(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["trend", "seasonal", "period", "damped"])?;
    let trend_str = option_string(options, "trend")?.unwrap_or_else(|| "add".to_string());
    let seas_str = option_string(options, "seasonal")?.unwrap_or_else(|| "add".to_string());
    let period = match options.get("period") {
        Some(PluginValue::Int(v)) if *v >= 0 => *v as usize,
        Some(PluginValue::Float(v)) if *v >= 0.0 => *v as usize,
        Some(PluginValue::Nil) | None => 12,
        Some(_) => return Err(PluginError::new("ets: period must be non-negative integer")),
    };
    let damped = match options.get("damped") {
        Some(PluginValue::Bool(b)) => *b,
        Some(PluginValue::Text(s)) => s == "true" || s == "yes",
        Some(PluginValue::Nil) | None => false,
        Some(_) => return Err(PluginError::new("ets: damped must be boolean")),
    };
    let trend_opt = if trend_str == "none" {
        None
    } else {
        Some(trend_str.as_str())
    };
    let seas_opt = if seas_str == "none" {
        None
    } else {
        Some(seas_str.as_str())
    };
    let seas_period = if seas_opt.is_some() { period } else { 0 };
    let (y, _) = series_arg(args, 1, "ets")?;
    let result = greeners::ExponentialSmoothing::fit(&y, trend_opt, seas_opt, seas_period, damped)
        .map_err(|error| PluginError::new(format!("ets failed: {error}")))?;
    let display = result.to_string();
    let summary = format!(
        "ETS({}, trend={}, n={})",
        result.seasonal_type, result.trend_type, result.n_obs
    );
    let mut model = PluginModel::new("EtsResult", summary)
        .with_coefficients(
            vec!["comp0".into(), "comp1".into(), "comp2".into()],
            vec![0.0; 3],
            vec![0.0; 3],
            vec![0.0; 3],
            vec![1.0; 3],
        )
        .with_display(display);
    model.residuals = Some(result.residuals.to_vec());
    model.fitted_values = Some(result.fitted_values.to_vec());
    for (key, value) in [
        ("n_obs", result.n_obs as f64),
        ("n", result.n_obs as f64),
        ("sse", result.sse),
        ("aic", result.aic),
        ("bic", result.bic),
        ("alpha", result.alpha),
        ("phi", result.phi.unwrap_or(f64::NAN)),
        ("seasonal_periods", result.seasonal_periods as f64),
        ("damped", result.damped as u8 as f64),
        ("last_level", result.last_level),
        ("last_trend", result.last_trend),
    ] {
        model.fit.insert(key.into(), value);
    }
    if let Some(beta) = result.beta {
        model.fit.insert("beta".into(), beta);
    }
    if let Some(gamma) = result.gamma {
        model.fit.insert("gamma".into(), gamma);
    }
    model.extras.insert(
        "trend_type".into(),
        PluginValue::Text(result.trend_type.clone()),
    );
    model.extras.insert(
        "seasonal_type".into(),
        PluginValue::Text(result.seasonal_type.clone()),
    );
    model.extras.insert(
        "level".into(),
        PluginValue::float_array(result.level.to_vec()),
    );
    model.extras.insert(
        "trend".into(),
        PluginValue::float_array(result.trend.to_vec()),
    );
    model.extras.insert(
        "seasonal".into(),
        PluginValue::float_array(result.seasonal.to_vec()),
    );
    Ok(PluginValue::Model(model))
}

fn handle_decompose(
    kind: &str,
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    let period = match options.get("period") {
        Some(PluginValue::Int(v)) if *v >= 0 => *v as usize,
        Some(PluginValue::Float(v)) if *v >= 0.0 => *v as usize,
        Some(PluginValue::Nil) | None => 12,
        Some(_) => return Err(PluginError::new(format!("{kind}: period must be integer"))),
    };
    let result = if kind == "stl" {
        reject_unknown_options(options, &["period", "sw", "tw"])?;
        let sw = match options.get("sw") {
            Some(PluginValue::Int(v)) if *v >= 0 => *v as usize,
            Some(PluginValue::Float(v)) if *v >= 0.0 => *v as usize,
            Some(PluginValue::Nil) | None => 7,
            Some(_) => return Err(PluginError::new("stl: sw must be integer")),
        };
        let tw = match options.get("tw") {
            Some(PluginValue::Int(v)) if *v >= 0 => *v as usize,
            Some(PluginValue::Float(v)) if *v >= 0.0 => *v as usize,
            Some(PluginValue::Nil) | None => 0,
            Some(_) => return Err(PluginError::new("stl: tw must be integer")),
        };
        let (y, _) = series_arg(args, 1, "stl")?;
        greeners::Decomposition::stl(&y, period, sw, tw)
    } else {
        reject_unknown_options(options, &["period", "model"])?;
        let model_str = option_string(options, "model")?.unwrap_or_else(|| "additive".to_string());
        let (y, _) = series_arg(args, 1, "decompose")?;
        greeners::Decomposition::seasonal_decompose(&y, period, &model_str)
    }
    .map_err(|error| PluginError::new(format!("{kind} failed: {error}")))?;
    let display = result.to_string();
    let summary = format!(
        "Decomposition(n={}, model={})",
        result.observed.len(),
        result.model
    );
    let mut model = PluginModel::new("DecompResult", summary).with_display(display);
    let n = result.observed.len();
    model.fit.insert("n".into(), n as f64);
    model.fit.insert("n_obs".into(), n as f64);
    model
        .extras
        .insert("model".into(), PluginValue::Text(result.model.clone()));
    model.extras.insert(
        "observed".into(),
        PluginValue::float_array(result.observed.to_vec()),
    );
    model.extras.insert(
        "trend".into(),
        PluginValue::float_array(result.trend.to_vec()),
    );
    model.extras.insert(
        "seasonal".into(),
        PluginValue::float_array(result.seasonal.to_vec()),
    );
    model.extras.insert(
        "residual".into(),
        PluginValue::float_array(result.residual.to_vec()),
    );
    model.residuals = Some(result.residual.to_vec());
    model.fitted_values = Some(result.observed.to_vec());
    Ok(PluginValue::Model(model))
}

fn handle_mstl(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["periods"])?;
    let periods: Vec<usize> = match options.get("periods") {
        None | Some(PluginValue::Nil) => vec![7, 365],
        Some(PluginValue::Int(i)) if *i >= 0 => vec![*i as usize],
        Some(PluginValue::Float(f)) if *f >= 0.0 => vec![*f as usize],
        Some(PluginValue::List(items)) => items
            .iter()
            .map(|item| match item {
                PluginValue::Int(i) if *i >= 0 => Ok(*i as usize),
                PluginValue::Float(f) if *f >= 0.0 => Ok(*f as usize),
                _ => Err(PluginError::new("mstl: periods must be a list of integers")),
            })
            .collect::<Result<_, _>>()?,
        Some(PluginValue::Array(array)) => {
            if let Some(values) = array.as_any().downcast_ref::<Int64Array>() {
                values
                    .iter()
                    .map(|value| {
                        let value = value.unwrap_or(-1);
                        if value < 0 {
                            Err(PluginError::new("mstl: periods must be non-negative"))
                        } else {
                            Ok(value as usize)
                        }
                    })
                    .collect::<Result<_, _>>()?
            } else if let Some(values) = array.as_any().downcast_ref::<Float64Array>() {
                values
                    .iter()
                    .map(|value| {
                        let value = value.unwrap_or(-1.0);
                        if value < 0.0 {
                            Err(PluginError::new("mstl: periods must be non-negative"))
                        } else {
                            Ok(value as usize)
                        }
                    })
                    .collect::<Result<_, _>>()?
            } else {
                return Err(PluginError::new("mstl: periods must be a list of integers"));
            }
        }
        Some(_) => return Err(PluginError::new("mstl: periods must be integer or list")),
    };
    let (y, _) = series_arg(args, 1, "mstl")?;
    let result = greeners::mstl::MSTL::fit(&y, &periods)
        .map_err(|error| PluginError::new(format!("mstl failed: {error}")))?;
    let display = result.to_string();
    let summary = format!("MSTL(periods={:?}), n={}", result.periods, result.n_obs);
    let mut model = PluginModel::new("MstlResult", summary).with_display(display);
    model.fit.insert("n".into(), result.n_obs as f64);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model
        .fit
        .insert("n_periods".into(), result.periods.len() as f64);
    model.extras.insert(
        "trend".into(),
        PluginValue::float_array(result.trend.to_vec()),
    );
    model.extras.insert(
        "resid".into(),
        PluginValue::float_array(result.resid.to_vec()),
    );
    model.extras.insert(
        "observed".into(),
        PluginValue::float_array(result.observed().to_vec()),
    );
    for (index, seasonal) in result.seasonal.iter().enumerate() {
        model.extras.insert(
            format!("seasonal_idx_{index}"),
            PluginValue::float_array(seasonal.to_vec()),
        );
        if let Some(period) = result.periods.get(index) {
            model.extras.insert(
                format!("seasonal_{period}"),
                PluginValue::float_array(seasonal.to_vec()),
            );
        }
    }
    model.residuals = Some(result.resid.to_vec());
    Ok(PluginValue::Model(model))
}

fn handle_ucm(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["level", "seasonal", "period"])?;
    let level_str = option_string(options, "level")?.unwrap_or_else(|| "local_linear".to_string());
    let level = match level_str.to_lowercase().as_str() {
        "local_level" | "ll" => greeners::unobserved_components::UCLevel::LocalLevel,
        "local_linear" | "local_linear_trend" | "llt" => {
            greeners::unobserved_components::UCLevel::LocalLinearTrend
        }
        "smooth_trend" | "st" => greeners::unobserved_components::UCLevel::SmoothTrend,
        "random_walk" | "rw" => greeners::unobserved_components::UCLevel::RandomWalk,
        other => {
            return Err(PluginError::new(format!(
                "ucm: level='{other}' unknown — use: local_level, local_linear, smooth_trend, random_walk"
            )))
        }
    };
    let period = match options.get("period") {
        Some(PluginValue::Int(v)) if *v >= 0 => *v as usize,
        Some(PluginValue::Float(v)) if *v >= 0.0 => *v as usize,
        Some(PluginValue::Nil) | None => 12,
        Some(_) => return Err(PluginError::new("ucm: period must be integer")),
    };
    let seasonal_str = option_string(options, "seasonal")?.unwrap_or_else(|| "none".to_string());
    let seasonal = match seasonal_str.to_lowercase().as_str() {
        "none" => greeners::unobserved_components::UCSeasonal::None,
        "deterministic" => greeners::unobserved_components::UCSeasonal::Deterministic(period),
        "stochastic" => greeners::unobserved_components::UCSeasonal::Stochastic(period),
        other => {
            return Err(PluginError::new(format!(
                "ucm: seasonal='{other}' unknown — use: none, deterministic, stochastic"
            )))
        }
    };
    let (y, _) = series_arg(args, 1, "ucm")?;
    let result = greeners::unobserved_components::UnobservedComponents::fit(&y, level, seasonal)
        .map_err(|error| PluginError::new(format!("ucm failed: {error}")))?;
    let display = result.to_string();
    let summary = format!(
        "UC(level={:?}, seasonal={:?}), n={}, logLik={:.4}",
        result.level_type, result.seasonal_type, result.n_obs, result.log_likelihood
    );
    let mut model = PluginModel::new("UCResult", summary).with_display(display);
    model.residuals = Some(result.residuals.to_vec());
    for (key, value) in [
        ("log_lik", result.log_likelihood),
        ("log_likelihood", result.log_likelihood),
        ("aic", result.aic),
        ("bic", result.bic),
        ("n", result.n_obs as f64),
        ("n_obs", result.n_obs as f64),
    ] {
        model.fit.insert(key.into(), value);
    }
    model.extras.insert(
        "level_type".into(),
        PluginValue::Text(format!("{:?}", result.level_type)),
    );
    model.extras.insert(
        "seasonal_type".into(),
        PluginValue::Text(format!("{:?}", result.seasonal_type)),
    );
    model.extras.insert(
        "level".into(),
        PluginValue::float_array(result.level.to_vec()),
    );
    if let Some(trend) = &result.trend {
        model
            .extras
            .insert("trend".into(), PluginValue::float_array(trend.to_vec()));
    }
    if let Some(seasonal) = &result.seasonal {
        model.extras.insert(
            "seasonal".into(),
            PluginValue::float_array(seasonal.to_vec()),
        );
    }
    let variance_table = coef_table(
        &result.param_names,
        &result.params,
        &vec![0.0; result.params.len()],
        &vec![0.0; result.params.len()],
        &vec![1.0; result.params.len()],
    )?;
    model.extras.insert(
        "variance_coefficients".into(),
        PluginValue::Table(variance_table),
    );
    Ok(PluginValue::Model(model))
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

fn handle_markov(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["k", "p"])?;
    let k = match options.get("k") {
        Some(PluginValue::Int(v)) => (*v as usize).max(2),
        Some(PluginValue::Float(v)) => (*v as usize).max(2),
        Some(PluginValue::Nil) | None => 2,
        Some(_) => return Err(PluginError::new("markov: k must be integer")),
    };
    let p = match options.get("p") {
        Some(PluginValue::Int(v)) if *v >= 0 => *v as usize,
        Some(PluginValue::Float(v)) if *v >= 0.0 => *v as usize,
        Some(PluginValue::Nil) | None => 1,
        Some(_) => return Err(PluginError::new("markov: p must be integer")),
    };
    let (y, _) = series_arg(args, 1, "markov")?;
    let result = greeners::MarkovSwitching::fit(&y, k, p)
        .map_err(|error| PluginError::new(format!("markov failed: {error}")))?;
    let display = result.to_string();
    let summary = format!(
        "Markov Switching(regimes={}, ar={}, n={})",
        result.n_regimes, result.ar_order, result.n_obs
    );
    let mut params = Vec::new();
    let mut names = Vec::new();
    for (i, rp) in result.regime_params.iter().enumerate() {
        for (j, &v) in rp.iter().enumerate() {
            params.push(v);
            names.push(format!("regime{}_x{}", i + 1, j));
        }
    }
    let n = params.len();
    let mut model = PluginModel::new("MarkovSwitchingResult", summary)
        .with_coefficients(names, params, vec![0.0; n], vec![0.0; n], vec![1.0; n])
        .with_display(display);
    for (key, value) in [
        ("log_lik", result.log_likelihood),
        ("log_likelihood", result.log_likelihood),
        ("aic", result.aic),
        ("bic", result.bic),
        ("n", result.n_obs as f64),
        ("n_obs", result.n_obs as f64),
        ("n_regimes", result.n_regimes as f64),
        ("ar_order", result.ar_order as f64),
    ] {
        model.fit.insert(key.into(), value);
    }
    let regime_names: Vec<String> = (0..result.n_regimes)
        .map(|i| format!("regime_{i}"))
        .collect();
    for (j, regime_params) in result.regime_params.iter().enumerate() {
        let ar_names: Vec<String> = (0..result.ar_order)
            .map(|l| format!("AR.L{}", l + 1))
            .collect();
        let coef = coef_table(
            &ar_names,
            regime_params.as_slice().unwrap_or(&[]),
            &vec![0.0; regime_params.len()],
            &vec![0.0; regime_params.len()],
            &vec![0.0; regime_params.len()],
        )?;
        let mut map = BTreeMap::new();
        map.insert("coefficients".into(), PluginValue::Table(coef));
        map.insert(
            "variance".into(),
            PluginValue::Float(result.regime_variances[j]),
        );
        model
            .extras
            .insert(format!("regime_{j}"), PluginValue::Dict(map));
    }
    model.extras.insert(
        "transition_matrix".into(),
        PluginValue::Table(matrix_table(&result.transition_matrix, &regime_names)?),
    );
    model.extras.insert(
        "smoothed_probs".into(),
        PluginValue::Table(matrix_table(&result.smoothed_probs, &regime_names)?),
    );
    model.extras.insert(
        "filtered_probs".into(),
        PluginValue::Table(matrix_table(&result.filtered_probs, &regime_names)?),
    );
    for (j, name) in regime_names.iter().enumerate() {
        model.extras.insert(
            format!("smoothed_{name}"),
            PluginValue::float_array(result.smoothed_probs.column(j).to_vec()),
        );
    }
    model.extras.insert(
        "n_regimes".into(),
        PluginValue::Int(result.n_regimes as i64),
    );
    Ok(PluginValue::Model(model))
}

fn handle_msauto(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["k", "p"])?;
    let k = match options.get("k") {
        Some(PluginValue::Int(v)) if *v >= 2 => *v as usize,
        Some(PluginValue::Float(v)) if *v >= 2.0 => *v as usize,
        Some(PluginValue::Nil) | None => 2,
        Some(_) => return Err(PluginError::new("msauto: k must be integer >= 2")),
    };
    let p = match options.get("p") {
        Some(PluginValue::Int(v)) if *v >= 0 => *v as usize,
        Some(PluginValue::Float(v)) if *v >= 0.0 => *v as usize,
        Some(PluginValue::Nil) | None => 1,
        Some(_) => return Err(PluginError::new("msauto: p must be integer")),
    };
    let (y, _) = series_arg(args, 1, "msauto")?;
    let result = greeners::markov_autoreg::MarkovAutoregression::fit(&y, k, p)
        .map_err(|error| PluginError::new(format!("msauto failed: {error}")))?;
    let display = result.to_string();
    let summary = format!(
        "MSAR(regimes={}, ar={}, n={})",
        result.k_regimes, result.ar_order, result.n_obs
    );
    let mut params = Vec::new();
    let mut names = Vec::new();
    for i in 0..result.k_regimes {
        params.push(result.regime_means[i]);
        names.push(format!("regime{}_intercept", i + 1));
        for p_idx in 0..result.ar_order {
            params.push(result.ar_params[[i, p_idx]]);
            names.push(format!("regime{}_ar{}", i + 1, p_idx + 1));
        }
        params.push(result.regime_sigmas[i]);
        names.push(format!("regime{}_sigma", i + 1));
    }
    let n = params.len();
    let mut model = PluginModel::new("MSARResult", summary)
        .with_coefficients(names, params, vec![0.0; n], vec![0.0; n], vec![1.0; n])
        .with_display(display);
    for (key, value) in [
        ("log_lik", result.log_likelihood),
        ("log_likelihood", result.log_likelihood),
        ("aic", result.aic),
        ("bic", result.bic),
        ("n", result.n_obs as f64),
        ("n_obs", result.n_obs as f64),
        ("k_regimes", result.k_regimes as f64),
        ("n_regimes", result.k_regimes as f64),
        ("ar_order", result.ar_order as f64),
    ] {
        model.fit.insert(key.into(), value);
    }
    let regime_names: Vec<String> = (0..result.k_regimes)
        .map(|i| format!("regime_{i}"))
        .collect();
    for j in 0..result.k_regimes {
        let ar_names: Vec<String> = (0..result.ar_order)
            .map(|l| format!("AR.L{}", l + 1))
            .collect();
        let ar_values = result.ar_params.row(j).to_vec();
        let coef = coef_table(
            &ar_names,
            &ar_values,
            &vec![0.0; ar_values.len()],
            &vec![0.0; ar_values.len()],
            &vec![0.0; ar_values.len()],
        )?;
        let mut map = BTreeMap::new();
        map.insert("mean".into(), PluginValue::Float(result.regime_means[j]));
        map.insert("sigma".into(), PluginValue::Float(result.regime_sigmas[j]));
        map.insert("ar_coefficients".into(), PluginValue::Table(coef));
        model
            .extras
            .insert(format!("regime_{j}"), PluginValue::Dict(map));
    }
    model.extras.insert(
        "transition_matrix".into(),
        PluginValue::Table(matrix_table(&result.transition_matrix, &regime_names)?),
    );
    model.extras.insert(
        "smoothed_probs".into(),
        PluginValue::Table(matrix_table(&result.smoothed_probs, &regime_names)?),
    );
    model.extras.insert(
        "filtered_probs".into(),
        PluginValue::Table(matrix_table(&result.filtered_probs, &regime_names)?),
    );
    for (j, name) in regime_names.iter().enumerate() {
        model.extras.insert(
            format!("smoothed_{name}"),
            PluginValue::float_array(result.smoothed_probs.column(j).to_vec()),
        );
    }
    model.extras.insert(
        "k_regimes".into(),
        PluginValue::Int(result.k_regimes as i64),
    );
    Ok(PluginValue::Model(model))
}

fn handle_varma(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["p", "q"])?;
    let p = match options.get("p") {
        Some(PluginValue::Int(v)) if *v >= 0 => *v as usize,
        Some(PluginValue::Float(v)) if *v >= 0.0 => *v as usize,
        Some(PluginValue::Nil) | None => 1,
        Some(_) => return Err(PluginError::new("varma: p must be integer")),
    };
    let q = match options.get("q") {
        Some(PluginValue::Int(v)) if *v >= 0 => *v as usize,
        Some(PluginValue::Float(v)) if *v >= 0.0 => *v as usize,
        Some(PluginValue::Nil) | None => 1,
        Some(_) => return Err(PluginError::new("varma: q must be integer")),
    };
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "varma: first argument must be a DataFrame/table",
            ))
        }
    };
    let var_names = string_list(args.get(1))?.unwrap_or_default();
    if var_names.is_empty() {
        return Err(PluginError::new("varma: at least one series is required"));
    }
    let n = table.num_rows();
    let k = var_names.len();
    let mut data = Array2::<f64>::zeros((n, k));
    for (j, name) in var_names.iter().enumerate() {
        let values = column_f64(table, name)?;
        if values.len() != n {
            return Err(PluginError::new(format!(
                "varma: column '{name}' length mismatch"
            )));
        }
        data.column_mut(j).assign(&Array1::from(values));
    }
    let result = greeners::VARMA::fit(&data, p, q)
        .map_err(|error| PluginError::new(format!("varma failed: {error}")))?;
    let display = result.to_string();
    let summary = format!(
        "VARMA(vars={}, p={}, q={}, n={})",
        result.n_vars, result.p_lags, result.q_lags, result.n_obs
    );
    let n_ar = result.ar_params.len();
    let n_ma = result.ma_params.len();
    let n_exog = result.exog_params.as_ref().map(|x| x.len()).unwrap_or(0);
    let mut names = Vec::with_capacity(n_ar + n_ma + n_exog);
    names.extend((0..n_ar).map(|i| format!("ar{i}")));
    names.extend((0..n_ma).map(|i| format!("ma{i}")));
    names.extend((0..n_exog).map(|i| format!("exog{i}")));
    let mut params = Vec::with_capacity(n_ar + n_ma + n_exog);
    params.extend(result.ar_params.iter());
    params.extend(result.ma_params.iter());
    if let Some(ex) = result.exog_params.as_ref() {
        params.extend(ex.iter());
    }
    let n_params = params.len();
    let mut model = PluginModel::new("VarmaResult", summary)
        .with_coefficients(
            names,
            params,
            vec![0.0; n_params],
            vec![0.0; n_params],
            vec![1.0; n_params],
        )
        .with_display(display);
    for (key, value) in [
        ("aic", result.aic),
        ("bic", result.bic),
        ("p_lags", result.p_lags as f64),
        ("q_lags", result.q_lags as f64),
        ("n_vars", result.n_vars as f64),
        ("n_exog", result.n_exog as f64),
        ("n", result.n_obs as f64),
        ("n_obs", result.n_obs as f64),
    ] {
        model.fit.insert(key.into(), value);
    }
    let col_names: Vec<String> = (0..result.n_vars).map(|i| format!("var{i}")).collect();
    let ar_names: Vec<String> = (0..result.ar_params.ncols())
        .map(|i| format!("col{i}"))
        .collect();
    let ma_names: Vec<String> = (0..result.ma_params.ncols())
        .map(|i| format!("col{i}"))
        .collect();
    model.extras.insert(
        "ar_params".into(),
        PluginValue::Table(matrix_table(&result.ar_params, &ar_names)?),
    );
    model.extras.insert(
        "ma_params".into(),
        PluginValue::Table(matrix_table(&result.ma_params, &ma_names)?),
    );
    if let Some(exog) = &result.exog_params {
        let exog_names: Vec<String> = (0..exog.ncols()).map(|i| format!("x{i}")).collect();
        model.extras.insert(
            "exog_params".into(),
            PluginValue::Table(matrix_table(exog, &exog_names)?),
        );
    }
    model.extras.insert(
        "sigma_u".into(),
        PluginValue::Table(matrix_table(&result.sigma_u, &col_names)?),
    );
    Ok(PluginValue::Model(model))
}

fn handle_locallevel(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &[])?;
    let (y, _) = series_arg(args, 1, "locallevel")?;
    let result = greeners::statespace::LocalLevel::fit(y.as_slice().unwrap_or(&[]))
        .map_err(|error| PluginError::new(format!("locallevel failed: {error}")))?;
    let display = result.to_string();
    let summary = format!(
        "LocalLevel(n={}, sigma_obs={:.4}, sigma_state={:.4})",
        result.n_obs, result.sigma_obs, result.sigma_state
    );
    let mut model = PluginModel::new("LocalLevelResult", summary).with_display(display);
    for (key, value) in [
        ("sigma_obs", result.sigma_obs),
        ("sigma_state", result.sigma_state),
        ("log_lik", result.log_likelihood),
        ("log_likelihood", result.log_likelihood),
        ("n", result.n_obs as f64),
        ("n_obs", result.n_obs as f64),
    ] {
        model.fit.insert(key.into(), value);
    }
    let filtered: Vec<f64> = result
        .filtered_states
        .iter()
        .map(|state| state.first().copied().unwrap_or(f64::NAN))
        .collect();
    let smoothed: Vec<f64> = result
        .smoothed_states
        .iter()
        .map(|state| state.first().copied().unwrap_or(f64::NAN))
        .collect();
    model
        .extras
        .insert("filtered".into(), PluginValue::float_array(filtered));
    model
        .extras
        .insert("smoothed".into(), PluginValue::float_array(smoothed));
    Ok(PluginValue::Model(model))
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

fn handle_kmeans(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["x", "k", "iter", "tol"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "kmeans: first argument must be a DataFrame/table",
            ))
        }
    };
    let (x, feature_names) = x_option_matrix(table, options, "kmeans")?;
    let k = match options.get("k") {
        Some(PluginValue::Int(v)) if *v > 0 => *v as usize,
        Some(PluginValue::Float(v)) if *v > 0.0 => *v as usize,
        _ => return Err(PluginError::new("kmeans: k option is required")),
    };
    let result = greeners::kmeans::KMeans::fit(&x, k, None, None)
        .map_err(|error| PluginError::new(format!("kmeans failed: {error}")))?;
    let display = result.to_string();
    let pct = if result.total_ss > 1e-15 {
        result.between_ss / result.total_ss * 100.0
    } else {
        0.0
    };
    let summary = format!(
        "KMeans(n={}, k={}), inertia={:.4}",
        result.n_obs, result.n_clusters, result.inertia
    );
    let mut model = PluginModel::new("KmeansResult", summary).with_display(display);
    for (key, value) in [
        ("n_obs", result.n_obs as f64),
        ("n", result.n_obs as f64),
        ("n_features", result.n_features as f64),
        ("n_clusters", result.n_clusters as f64),
        ("n_iter", result.n_iter as f64),
        ("inertia", result.inertia),
        ("between_ss", result.between_ss),
        ("total_ss", result.total_ss),
        ("pct_explained", pct),
    ] {
        model.fit.insert(key.into(), value);
    }
    model.extras.insert(
        "labels".into(),
        PluginValue::int_array(result.labels.iter().map(|&l| l as i64).collect()),
    );
    let centroid_names: Vec<String> = feature_names
        .iter()
        .enumerate()
        .map(|(i, name)| {
            if name.is_empty() {
                format!("x{i}")
            } else {
                name.clone()
            }
        })
        .collect();
    model.extras.insert(
        "centroids".into(),
        PluginValue::Table(matrix_table(&result.centroids, &centroid_names)?),
    );
    model.extras.insert(
        "cluster_sizes".into(),
        PluginValue::int_array(result.cluster_sizes.iter().map(|&s| s as i64).collect()),
    );
    Ok(PluginValue::Model(model))
}

fn handle_dbscan(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["x", "eps", "minpts"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "dbscan: first argument must be a DataFrame/table",
            ))
        }
    };
    let (x, _) = x_option_matrix(table, options, "dbscan")?;
    let eps = match options.get("eps") {
        Some(PluginValue::Float(v)) => *v,
        Some(PluginValue::Int(v)) => *v as f64,
        _ => return Err(PluginError::new("dbscan: eps option is required")),
    };
    let min_pts = match options.get("minpts") {
        Some(PluginValue::Int(v)) if *v > 0 => *v as usize,
        Some(PluginValue::Float(v)) if *v > 0.0 => *v as usize,
        _ => return Err(PluginError::new("dbscan: minpts option is required")),
    };
    let result = greeners::dbscan::DBSCAN::fit(&x, eps, min_pts)
        .map_err(|error| PluginError::new(format!("dbscan failed: {error}")))?;
    let display = result.to_string();
    let summary = format!(
        "DBSCAN(n={}, clusters={}, noise={})",
        result.n_obs, result.n_clusters, result.n_noise
    );
    let mut model = PluginModel::new("DbscanResult", summary).with_display(display);
    for (key, value) in [
        ("n_obs", result.n_obs as f64),
        ("n", result.n_obs as f64),
        ("n_features", result.n_features as f64),
        ("n_clusters", result.n_clusters as f64),
        ("n_noise", result.n_noise as f64),
        ("n_core", result.n_core as f64),
        ("eps", result.eps),
        ("min_pts", result.min_pts as f64),
    ] {
        model.fit.insert(key.into(), value);
    }
    model.extras.insert(
        "labels".into(),
        PluginValue::int_array(result.labels.to_vec()),
    );
    model.extras.insert(
        "cluster_sizes".into(),
        PluginValue::int_array(result.cluster_sizes.iter().map(|&s| s as i64).collect()),
    );
    Ok(PluginValue::Model(model))
}

fn handle_gmm_clustering(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["x", "k", "iter", "tol"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "gmm_clust: first argument must be a DataFrame/table",
            ))
        }
    };
    let (x, feature_names) = x_option_matrix(table, options, "gmm_clust")?;
    let k = match options.get("k") {
        Some(PluginValue::Int(v)) if *v > 0 => *v as usize,
        Some(PluginValue::Float(v)) if *v > 0.0 => *v as usize,
        _ => return Err(PluginError::new("gmm_clust: k option is required")),
    };
    let max_iter = match options.get("iter") {
        Some(PluginValue::Int(v)) if *v > 0 => Some(*v as usize),
        Some(PluginValue::Float(v)) if *v > 0.0 => Some(*v as usize),
        Some(PluginValue::Nil) | None => None,
        Some(_) => return Err(PluginError::new("gmm_clust: iter must be integer")),
    };
    let tol = match options.get("tol") {
        Some(PluginValue::Float(v)) => Some(*v),
        Some(PluginValue::Int(v)) => Some(*v as f64),
        Some(PluginValue::Nil) | None => None,
        Some(_) => return Err(PluginError::new("gmm_clust: tol must be numeric")),
    };
    let result = greeners::gmm_clustering::GmmClustering::fit(&x, k, max_iter, tol)
        .map_err(|error| PluginError::new(format!("gmm_clust failed: {error}")))?;
    let display = result.to_string();
    let summary = format!(
        "GaussianMixture(n={}, k={}), BIC={:.4}",
        result.n_obs, result.n_clusters, result.bic
    );
    let mut model = PluginModel::new("GmmClusteringResult", summary).with_display(display);
    for (key, value) in [
        ("n_obs", result.n_obs as f64),
        ("n", result.n_obs as f64),
        ("n_features", result.n_features as f64),
        ("n_clusters", result.n_clusters as f64),
        ("n_iter", result.n_iter as f64),
        ("converged", if result.converged { 1.0 } else { 0.0 }),
        ("log_likelihood", result.log_likelihood),
        ("log_lik", result.log_likelihood),
        ("aic", result.aic),
        ("bic", result.bic),
    ] {
        model.fit.insert(key.into(), value);
    }
    model
        .extras
        .insert("converged".into(), PluginValue::Bool(result.converged));
    model.extras.insert(
        "labels".into(),
        PluginValue::int_array(result.labels.iter().map(|&l| l as i64).collect()),
    );
    let feature_cols: Vec<String> = (0..result.means.ncols())
        .map(|i| {
            feature_names
                .get(i)
                .cloned()
                .unwrap_or_else(|| format!("x{i}"))
        })
        .collect();
    model.extras.insert(
        "means".into(),
        PluginValue::Table(matrix_table(&result.means, &feature_cols)?),
    );
    let mut covariance_tables = Vec::new();
    for matrix in &result.covariances {
        covariance_tables.push(PluginValue::Table(matrix_table(matrix, &feature_cols)?));
    }
    model
        .extras
        .insert("covariances".into(), PluginValue::List(covariance_tables));
    model.extras.insert(
        "weights".into(),
        PluginValue::float_array(result.weights.to_vec()),
    );
    let cluster_names: Vec<String> = (0..result.responsibilities.ncols())
        .map(|i| format!("cluster_{i}"))
        .collect();
    model.extras.insert(
        "responsibilities".into(),
        PluginValue::Table(matrix_table(&result.responsibilities, &cluster_names)?),
    );
    Ok(PluginValue::Model(model))
}

fn handle_kde(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["bw", "kernel"])?;
    let (data, _) = series_arg(args, 1, "kde")?;
    let bw_opt = match options.get("bw") {
        Some(PluginValue::Float(v)) => Some(*v),
        Some(PluginValue::Int(v)) => Some(*v as f64),
        Some(PluginValue::Nil) | None => None,
        Some(_) => return Err(PluginError::new("kde: bw must be numeric")),
    };
    let kernel_name = option_string(options, "kernel")?.unwrap_or_else(|| "gaussian".to_string());
    let kernel = match kernel_name.as_str() {
        "gaussian" | "normal" => greeners::Kernel::Gaussian,
        "epanechnikov" => greeners::Kernel::Epanechnikov,
        "triangular" => greeners::Kernel::Triangular,
        "uniform" => greeners::Kernel::Uniform,
        other => {
            return Err(PluginError::new(format!(
                "kde: kernel='{other}' unknown — use: gaussian, epanechnikov, triangular, uniform"
            )))
        }
    };
    let result = greeners::KDEUnivariate::fit(&data, bw_opt, kernel)
        .map_err(|error| PluginError::new(format!("kde failed: {error}")))?;
    let display = result.to_string();
    let support_min = result.support.iter().cloned().fold(f64::INFINITY, f64::min);
    let support_max = result
        .support
        .iter()
        .cloned()
        .fold(f64::NEG_INFINITY, f64::max);
    let (peak_idx, peak_density) = result
        .density
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, &v)| (i, v))
        .unwrap_or((0, 0.0));
    let peak_x = result.support.get(peak_idx).copied().unwrap_or(0.0);
    let summary = format!(
        "KDE(n={}, bw={:.4}), peak={:.4}",
        result.n_obs, result.bandwidth, peak_density
    );
    let mut model = PluginModel::new("KdeResult", summary).with_display(display);
    for (key, value) in [
        ("n_obs", result.n_obs as f64),
        ("n", result.n_obs as f64),
        ("bandwidth", result.bandwidth),
        ("n_points", result.support.len() as f64),
        ("support_min", support_min),
        ("support_max", support_max),
        ("peak_density", peak_density),
        ("peak_x", peak_x),
    ] {
        model.fit.insert(key.into(), value);
    }
    model.extras.insert(
        "support".into(),
        PluginValue::float_array(result.support.to_vec()),
    );
    model.extras.insert(
        "density".into(),
        PluginValue::float_array(result.density.to_vec()),
    );
    Ok(PluginValue::Model(model))
}

fn handle_isotonic(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["decreasing"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "isotonic: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("isotonic: y column must be a string"))?;
    let x_name = arg(args, 2, "x")?
        .as_str()
        .ok_or_else(|| PluginError::new("isotonic: x column must be a string"))?;
    let decreasing = parse_bool_option(options, "decreasing", false)?;
    let y = Array1::from(column_f64(table, y_name)?);
    let x = Array1::from(column_f64(table, x_name)?);
    let result = greeners::isotonic::IsotonicRegression::fit(&x, &y, !decreasing, None)
        .map_err(|error| PluginError::new(format!("isotonic failed: {error}")))?;
    let display = result.to_string();
    let summary = format!(
        "Isotonic(n={}, blocks={}), R2={:.4}",
        result.n_obs, result.n_blocks, result.r_squared
    );
    let mut model = PluginModel::new("IsotonicResult", summary).with_display(display);
    for (key, value) in [
        ("n_obs", result.n_obs as f64),
        ("n", result.n_obs as f64),
        ("n_blocks", result.n_blocks as f64),
        ("increasing", if result.increasing { 1.0 } else { 0.0 }),
        ("r_squared", result.r_squared),
        ("mse", result.mse),
    ] {
        model.fit.insert(key.into(), value);
    }
    model
        .extras
        .insert("increasing".into(), PluginValue::Bool(result.increasing));
    for (key, values) in [
        ("x", result.x.to_vec()),
        ("y", result.y.to_vec()),
        ("weights", result.weights.to_vec()),
        ("fitted", result.fitted.to_vec()),
        ("x_steps", result.x_steps.clone()),
        ("y_steps", result.y_steps.clone()),
    ] {
        model
            .extras
            .insert(key.into(), PluginValue::float_array(values));
    }
    model.fitted_values = Some(result.fitted.to_vec());
    Ok(PluginValue::Model(model))
}

fn handle_bart(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &[
            "trees",
            "depth",
            "iter",
            "burnin",
            "intercept",
            "terms",
            "intercept_only",
        ],
    )?;
    let intercept = parse_bool_option(options, "intercept", true)?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "bart: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("bart: y column must be a string"))?;
    let (y, x, _) = build_table_design(
        table,
        y_name,
        args.get(2),
        options,
        intercept,
        "_cons",
        "bart",
    )?;
    let n_trees = match options.get("trees") {
        Some(PluginValue::Int(v)) => Some(*v as usize),
        Some(PluginValue::Float(v)) => Some(*v as usize),
        Some(PluginValue::Nil) | None => None,
        Some(_) => return Err(PluginError::new("bart: trees must be integer")),
    };
    let max_depth = match options.get("depth") {
        Some(PluginValue::Int(v)) => Some(*v as usize),
        Some(PluginValue::Float(v)) => Some(*v as usize),
        Some(PluginValue::Nil) | None => None,
        Some(_) => return Err(PluginError::new("bart: depth must be integer")),
    };
    let n_iter = match options.get("iter") {
        Some(PluginValue::Int(v)) => Some(*v as usize),
        Some(PluginValue::Float(v)) => Some(*v as usize),
        Some(PluginValue::Nil) | None => None,
        Some(_) => return Err(PluginError::new("bart: iter must be integer")),
    };
    let burn_in = match options.get("burnin") {
        Some(PluginValue::Int(v)) => Some(*v as usize),
        Some(PluginValue::Float(v)) => Some(*v as usize),
        Some(PluginValue::Nil) | None => None,
        Some(_) => return Err(PluginError::new("bart: burnin must be integer")),
    };
    let var_names = string_list(args.get(2))?.unwrap_or_default();
    let result =
        greeners::bart::BART::fit(&y, &x, n_trees, max_depth, n_iter, burn_in, Some(var_names))
            .map_err(|error| PluginError::new(format!("bart failed: {error}")))?;
    let display = result.to_string();
    let summary = format!(
        "BART(n={}, trees={}), R2={:.4}",
        result.n_obs, result.n_trees, result.r_squared
    );
    let mut model = PluginModel::new("BartResult", summary).with_display(display);
    model.fitted_values = Some(result.fitted.to_vec());
    for (key, value) in [
        ("n_obs", result.n_obs as f64),
        ("n", result.n_obs as f64),
        ("n_features", result.n_features as f64),
        ("n_trees", result.n_trees as f64),
        ("max_depth", result.max_depth as f64),
        ("n_iter", result.n_iter as f64),
        ("burn_in", result.burn_in as f64),
        ("sigma2", result.sigma2),
        ("r_squared", result.r_squared),
        ("mse", result.mse),
    ] {
        model.fit.insert(key.into(), value);
    }
    let names: Vec<String> = (0..result.variable_inclusion.len())
        .map(|i| {
            result
                .variable_names
                .get(i)
                .cloned()
                .unwrap_or_else(|| format!("x{i}"))
        })
        .collect();
    let var_col: ArrayRef = Arc::new(StringArray::from(names));
    let incl_col: ArrayRef = Arc::new(Float64Array::from(result.variable_inclusion.to_vec()));
    let inclusion_table = PluginTable::try_new(vec![
        ("variable".to_string(), var_col),
        ("inclusion".to_string(), incl_col),
    ])?;
    model.extras.insert(
        "fitted".into(),
        PluginValue::float_array(result.fitted.to_vec()),
    );
    model.extras.insert(
        "variable_inclusion".into(),
        PluginValue::Table(inclusion_table),
    );
    model.extras.insert(
        "sigma2_samples".into(),
        PluginValue::float_array(result.sigma2_samples.clone()),
    );
    Ok(PluginValue::Model(model))
}

fn handle_gp(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["intercept", "terms", "intercept_only"])?;
    let intercept = parse_bool_option(options, "intercept", true)?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "gp: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("gp: y column must be a string"))?;
    let (y, x, _) = build_table_design(
        table,
        y_name,
        args.get(2),
        options,
        intercept,
        "_cons",
        "gp",
    )?;
    let var_names = string_list(args.get(2))?.unwrap_or_default();
    let result = greeners::gp::GaussianProcess::fit(&y, &x, Some(var_names))
        .map_err(|error| PluginError::new(format!("gp failed: {error}")))?;
    let display = result.to_string();
    let summary = format!("GP(n={}), R2={:.4}", result.n_obs, result.r_squared);
    let mut model = PluginModel::new("GpResult", summary).with_display(display);
    model.fitted_values = Some(result.fitted.to_vec());
    for (key, value) in [
        ("n_obs", result.n_obs as f64),
        ("n", result.n_obs as f64),
        ("n_features", result.n_features as f64),
        ("length_scale", result.length_scale),
        ("signal_variance", result.signal_variance),
        ("noise_variance", result.noise_variance),
        ("log_marginal", result.log_marginal),
        ("r_squared", result.r_squared),
        ("mse", result.mse),
    ] {
        model.fit.insert(key.into(), value);
    }
    model.extras.insert(
        "fitted".into(),
        PluginValue::float_array(result.fitted.to_vec()),
    );
    model.extras.insert(
        "fitted_sd".into(),
        PluginValue::float_array(result.fitted_sd.to_vec()),
    );
    Ok(PluginValue::Model(model))
}

fn handle_hclust(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["x", "linkage", "cut"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "hclust: first argument must be a DataFrame/table",
            ))
        }
    };
    let (x, _) = x_option_matrix(table, options, "hclust")?;
    let linkage_name = option_string(options, "linkage")?.unwrap_or_else(|| "ward".to_string());
    let linkage = match linkage_name.as_str() {
        "ward" => greeners::hierarchical::Linkage::Ward,
        "single" => greeners::hierarchical::Linkage::Single,
        "complete" => greeners::hierarchical::Linkage::Complete,
        "average" => greeners::hierarchical::Linkage::Average,
        _ => greeners::hierarchical::Linkage::Ward,
    };
    let cut_height = match options.get("cut") {
        Some(PluginValue::Float(v)) => Some(*v),
        Some(PluginValue::Int(v)) => Some(*v as f64),
        Some(PluginValue::Nil) | None => None,
        Some(_) => return Err(PluginError::new("hclust: cut must be numeric")),
    };
    let result = greeners::hierarchical::HierarchicalClustering::fit(&x, linkage, cut_height)
        .map_err(|error| PluginError::new(format!("hclust failed: {error}")))?;
    let display = result.to_string();
    let summary = format!(
        "Hierarchical(n={}, clusters={}), cut={:.4}",
        result.n_obs, result.n_clusters, result.cut_height
    );
    let mut model = PluginModel::new("HierarchicalResult", summary).with_display(display);
    for (key, value) in [
        ("n_obs", result.n_obs as f64),
        ("n", result.n_obs as f64),
        ("n_features", result.n_features as f64),
        ("n_clusters", result.n_clusters as f64),
        ("cut_height", result.cut_height),
        ("cophenetic_corr", result.cophenetic_corr),
    ] {
        model.fit.insert(key.into(), value);
    }
    model.extras.insert(
        "linkage".into(),
        PluginValue::Text(format!("{:?}", result.linkage)),
    );
    let cluster_a: ArrayRef = Arc::new(Int64Array::from(
        result
            .merges
            .iter()
            .map(|m| m.cluster_a as i64)
            .collect::<Vec<_>>(),
    ));
    let cluster_b: ArrayRef = Arc::new(Int64Array::from(
        result
            .merges
            .iter()
            .map(|m| m.cluster_b as i64)
            .collect::<Vec<_>>(),
    ));
    let distance: ArrayRef = Arc::new(Float64Array::from(
        result.merges.iter().map(|m| m.distance).collect::<Vec<_>>(),
    ));
    let size: ArrayRef = Arc::new(Int64Array::from(
        result
            .merges
            .iter()
            .map(|m| m.size as i64)
            .collect::<Vec<_>>(),
    ));
    let merges_table = PluginTable::try_new(vec![
        ("cluster_a".to_string(), cluster_a),
        ("cluster_b".to_string(), cluster_b),
        ("distance".to_string(), distance),
        ("size".to_string(), size),
    ])?;
    model
        .extras
        .insert("merges".into(), PluginValue::Table(merges_table));
    model.extras.insert(
        "labels".into(),
        PluginValue::int_array(result.labels.iter().map(|&l| l as i64).collect()),
    );
    model.extras.insert(
        "cluster_sizes".into(),
        PluginValue::int_array(result.cluster_sizes.iter().map(|&s| s as i64).collect()),
    );
    Ok(PluginValue::Model(model))
}

fn handle_spectral(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["x", "k", "sigma"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "spectral: first argument must be a DataFrame/table",
            ))
        }
    };
    let (x, _) = x_option_matrix(table, options, "spectral")?;
    let k = match options.get("k") {
        Some(PluginValue::Int(v)) if *v > 0 => *v as usize,
        Some(PluginValue::Float(v)) if *v > 0.0 => *v as usize,
        _ => return Err(PluginError::new("spectral: k option is required")),
    };
    let sigma = match options.get("sigma") {
        Some(PluginValue::Float(v)) => Some(*v),
        Some(PluginValue::Int(v)) => Some(*v as f64),
        Some(PluginValue::Nil) | None => None,
        Some(_) => return Err(PluginError::new("spectral: sigma must be numeric")),
    };
    let result = greeners::spectral::SpectralClustering::fit(&x, k, sigma, None)
        .map_err(|error| PluginError::new(format!("spectral failed: {error}")))?;
    let display = result.to_string();
    let summary = format!(
        "Spectral(n={}, clusters={}), inertia={:.4}",
        result.n_obs, result.n_clusters, result.inertia
    );
    let mut model = PluginModel::new("SpectralResult", summary).with_display(display);
    for (key, value) in [
        ("n_obs", result.n_obs as f64),
        ("n", result.n_obs as f64),
        ("n_features", result.n_features as f64),
        ("n_clusters", result.n_clusters as f64),
        ("sigma", result.sigma),
        ("inertia", result.inertia),
    ] {
        model.fit.insert(key.into(), value);
    }
    model.extras.insert(
        "labels".into(),
        PluginValue::int_array(result.labels.iter().map(|&l| l as i64).collect()),
    );
    let names_n: Vec<String> = (0..result.affinity.ncols())
        .map(|i| format!("x{i}"))
        .collect();
    let names_k: Vec<String> = (0..result.eigenvectors.ncols())
        .map(|i| format!("x{i}"))
        .collect();
    let names_c: Vec<String> = (0..result.centroids.ncols())
        .map(|i| format!("x{i}"))
        .collect();
    model.extras.insert(
        "affinity".into(),
        PluginValue::Table(matrix_table(&result.affinity, &names_n)?),
    );
    model.extras.insert(
        "eigenvalues".into(),
        PluginValue::float_array(result.eigenvalues.to_vec()),
    );
    model.extras.insert(
        "eigenvectors".into(),
        PluginValue::Table(matrix_table(&result.eigenvectors, &names_k)?),
    );
    model.extras.insert(
        "centroids".into(),
        PluginValue::Table(matrix_table(&result.centroids, &names_c)?),
    );
    Ok(PluginValue::Model(model))
}

fn handle_lowess(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["frac", "it"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "lowess: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("lowess: y column must be a string"))?;
    let x_name = arg(args, 2, "x")?
        .as_str()
        .ok_or_else(|| PluginError::new("lowess: x column must be a string"))?;
    let frac = match options.get("frac") {
        Some(PluginValue::Float(v)) => *v,
        Some(PluginValue::Int(v)) => *v as f64,
        Some(PluginValue::Nil) | None => 0.6667,
        Some(_) => return Err(PluginError::new("lowess: frac must be numeric")),
    };
    let it = match options.get("it") {
        Some(PluginValue::Int(v)) if *v >= 0 => *v as usize,
        Some(PluginValue::Float(v)) if *v >= 0.0 => *v as usize,
        Some(PluginValue::Nil) | None => 3,
        Some(_) => return Err(PluginError::new("lowess: it must be integer")),
    };
    let y = Array1::from(column_f64(table, y_name)?);
    let x = Array1::from(column_f64(table, x_name)?);
    let result = greeners::Lowess::fit(&y, &x, frac, it)
        .map_err(|error| PluginError::new(format!("lowess failed: {error}")))?;
    let display = result.to_string();
    let summary = format!("LOWESS(n={}, frac={:.4})", result.n_obs, result.frac);
    let mut model = PluginModel::new("LowessResult", summary).with_display(display);
    model.residuals = Some(result.residuals.to_vec());
    model.fitted_values = Some(result.smoothed.to_vec());
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model.fit.insert("n".into(), result.n_obs as f64);
    model.fit.insert("frac".into(), result.frac);
    model.extras.insert(
        "smoothed".into(),
        PluginValue::float_array(result.smoothed.to_vec()),
    );
    Ok(PluginValue::Model(model))
}

fn handle_mice(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["m", "iter"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "mice: first argument must be a DataFrame/table",
            ))
        }
    };
    let var_names = string_list(args.get(1))?.unwrap_or_default();
    if var_names.is_empty() {
        return Err(PluginError::new("mice: at least one variable is required"));
    }
    let m = match options.get("m") {
        Some(PluginValue::Int(v)) if *v > 0 => *v as usize,
        Some(PluginValue::Float(v)) if *v > 0.0 => *v as usize,
        Some(PluginValue::Nil) | None => 5,
        Some(_) => return Err(PluginError::new("mice: m must be positive integer")),
    };
    let iter = match options.get("iter") {
        Some(PluginValue::Int(v)) if *v >= 0 => *v as usize,
        Some(PluginValue::Float(v)) if *v >= 0.0 => *v as usize,
        Some(PluginValue::Nil) | None => 10,
        Some(_) => return Err(PluginError::new("mice: iter must be non-negative integer")),
    };
    let mut data: IndexMap<String, Array1<f64>> = IndexMap::new();
    for name in &var_names {
        data.insert(name.clone(), Array1::from(column_f64(table, name)?));
    }
    let result = greeners::MICE::impute(&data, m, iter)
        .map_err(|error| PluginError::new(format!("mice failed: {error}")))?;
    let display = result.to_string();
    let summary = format!(
        "MICE(n={}, vars={}, m={})",
        result.n_obs, result.n_vars, result.n_imputations
    );
    let mut model = PluginModel::new("MiceResult", summary).with_display(display);
    for (key, value) in [
        ("n_imputations", result.n_imputations as f64),
        ("n_iter", result.n_iter as f64),
        ("n_obs", result.n_obs as f64),
        ("n", result.n_obs as f64),
        ("n_vars", result.n_vars as f64),
    ] {
        model.fit.insert(key.into(), value);
    }
    let mut imputations = BTreeMap::new();
    for (i, dataset) in result.datasets.iter().enumerate() {
        let mut columns = Vec::with_capacity(dataset.len());
        for (name, values) in dataset {
            let array: ArrayRef = Arc::new(Float64Array::from(values.to_vec()));
            columns.push((name.clone(), array));
        }
        imputations.insert(
            format!("imputation_{i}"),
            PluginValue::Table(PluginTable::try_new(columns)?),
        );
    }
    model
        .extras
        .insert("imputations".into(), PluginValue::Dict(imputations));
    Ok(PluginValue::Model(model))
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

fn handle_rd(
    fuzzy: bool,
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    let kind = if fuzzy { "fuzzy_rd" } else { "rd" };
    reject_unknown_options(options, &["bw", "poly", "kernel"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(format!(
                "{kind}: first argument must be a DataFrame/table"
            )))
        }
    };
    let outcome_name = arg(args, 1, "outcome")?
        .as_str()
        .ok_or_else(|| PluginError::new(format!("{kind}: outcome column must be a string")))?;
    let running_name = arg(args, 2, "running")?
        .as_str()
        .ok_or_else(|| PluginError::new(format!("{kind}: running column must be a string")))?;
    let (treatment_name, cutoff_arg_index) = if fuzzy {
        let treatment = arg(args, 3, "treatment")?
            .as_str()
            .ok_or_else(|| PluginError::new("fuzzy_rd: treatment column must be a string"))?
            .to_string();
        (Some(treatment), 4usize)
    } else {
        (None, 3usize)
    };
    let cutoff = match arg(args, cutoff_arg_index, "cutoff")? {
        PluginValue::Float(v) => *v,
        PluginValue::Int(v) => *v as f64,
        _ => return Err(PluginError::new(format!("{kind}: cutoff must be numeric"))),
    };
    let y = Array1::from(column_f64(table, outcome_name)?);
    let x = Array1::from(column_f64(table, running_name)?);
    let bw = match options.get("bw") {
        Some(PluginValue::Float(v)) => Some(*v),
        Some(PluginValue::Int(v)) => Some(*v as f64),
        Some(PluginValue::Nil) | None => None,
        Some(_) => return Err(PluginError::new(format!("{kind}: bw must be numeric"))),
    };
    let poly = match options.get("poly") {
        Some(PluginValue::Int(v)) if *v >= 0 => *v as usize,
        Some(PluginValue::Float(v)) if *v >= 0.0 => *v as usize,
        Some(PluginValue::Nil) | None => 1,
        Some(_) => return Err(PluginError::new(format!("{kind}: poly must be integer"))),
    };
    let kernel_name = option_string(options, "kernel")?.unwrap_or_else(|| "triangular".to_string());
    let kernel = match kernel_name.as_str() {
        "triangular" | "tri" => greeners::rd::RdKernel::Triangular,
        "uniform" | "uni" => greeners::rd::RdKernel::Uniform,
        "epanechnikov" | "epa" => greeners::rd::RdKernel::Epanechnikov,
        other => {
            return Err(PluginError::new(format!(
                "kernel '{other}' unknown (triangular|uniform|epanechnikov)"
            )))
        }
    };
    let result = if let Some(treatment_name) = &treatment_name {
        let d = Array1::from(column_f64(table, treatment_name)?);
        greeners::rd::RD::fit_fuzzy(
            &y,
            &d,
            &x,
            cutoff,
            bw,
            poly,
            kernel,
            Some((
                outcome_name.to_string(),
                running_name.to_string(),
                treatment_name.clone(),
            )),
        )
    } else {
        greeners::rd::RD::fit(
            &y,
            &x,
            cutoff,
            bw,
            poly,
            kernel,
            Some((outcome_name.to_string(), running_name.to_string())),
        )
    }
    .map_err(|error| PluginError::new(format!("{kind} failed: {error}")))?;
    let display = result.to_string();
    let summary = format!(
        "RD(tau={:.4}, n={}), bw={:.4}",
        result.tau, result.n_total, result.bandwidth
    );
    let mut names = vec!["tau".to_string()];
    let mut params = vec![result.tau];
    let mut ses = vec![result.se];
    let mut zs = vec![result.z];
    let mut ps = vec![result.p_value];
    let mut cls = vec![result.ci_lower];
    let mut cus = vec![result.ci_upper];
    if result.is_fuzzy {
        if let Some(tau) = result.first_stage_tau {
            names.push("first_stage_tau".into());
            params.push(tau);
            ses.push(result.first_stage_se.unwrap_or(f64::NAN));
            zs.push(f64::NAN);
            ps.push(f64::NAN);
            cls.push(f64::NAN);
            cus.push(f64::NAN);
        }
    }
    let mut model = PluginModel::new("RdResult", summary)
        .with_coefficients(names, params, ses, zs, ps)
        .with_display(display);
    model.conf_lower = Some(cls);
    model.conf_upper = Some(cus);
    for (key, value) in [
        ("tau", result.tau),
        ("se", result.se),
        ("z", result.z),
        ("p_value", result.p_value),
        ("ci_lower", result.ci_lower),
        ("ci_upper", result.ci_upper),
        ("bandwidth", result.bandwidth),
        ("poly_order", result.poly_order as f64),
        ("cutoff", result.cutoff),
        ("n_left", result.n_left as f64),
        ("n_right", result.n_right as f64),
        ("n_total", result.n_total as f64),
        ("n", result.n_total as f64),
        ("is_fuzzy", if result.is_fuzzy { 1.0 } else { 0.0 }),
    ] {
        model.fit.insert(key.into(), value);
    }
    model
        .extras
        .insert("is_fuzzy".into(), PluginValue::Bool(result.is_fuzzy));
    if let Some(tau) = result.first_stage_tau {
        model
            .extras
            .insert("first_stage_tau".into(), PluginValue::Float(tau));
    }
    if let Some(se) = result.first_stage_se {
        model
            .extras
            .insert("first_stage_se".into(), PluginValue::Float(se));
    }
    Ok(PluginValue::Model(model))
}

fn handle_psm(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["k", "caliper", "replace", "boot"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "psm: first argument must be a DataFrame/table",
            ))
        }
    };
    let outcome_name = arg(args, 1, "outcome")?
        .as_str()
        .ok_or_else(|| PluginError::new("psm: outcome column must be a string"))?
        .to_string();
    let treatment_name = arg(args, 2, "treatment")?
        .as_str()
        .ok_or_else(|| PluginError::new("psm: treatment column must be a string"))?
        .to_string();
    let cov_names = string_list(args.get(3))?.unwrap_or_default();
    if cov_names.is_empty() {
        return Err(PluginError::new(
            "psm: provide at least one covariate: outcome ~ treatment + cov1 + ...",
        ));
    }
    let y = Array1::from(column_f64(table, &outcome_name)?);
    let d = Array1::from(column_f64(table, &treatment_name)?);
    let n = y.len();
    let mut x = Array2::<f64>::zeros((n, cov_names.len()));
    for (j, name) in cov_names.iter().enumerate() {
        x.column_mut(j)
            .assign(&Array1::from(column_f64(table, name)?));
    }
    let k = match options.get("k") {
        Some(PluginValue::Int(v)) if *v > 0 => *v as usize,
        Some(PluginValue::Float(v)) if *v > 0.0 => *v as usize,
        Some(PluginValue::Nil) | None => 1,
        Some(_) => return Err(PluginError::new("psm: k must be integer")),
    };
    let caliper = match options.get("caliper") {
        Some(PluginValue::Float(v)) => Some(*v),
        Some(PluginValue::Int(v)) => Some(*v as f64),
        Some(PluginValue::Nil) | None => None,
        Some(_) => return Err(PluginError::new("psm: caliper must be numeric")),
    };
    let with_replacement = parse_bool_option(options, "replace", false)?;
    let n_boot = match options.get("boot") {
        Some(PluginValue::Int(v)) if *v >= 0 => *v as usize,
        Some(PluginValue::Float(v)) if *v >= 0.0 => *v as usize,
        Some(PluginValue::Nil) | None => 200,
        Some(_) => return Err(PluginError::new("psm: boot must be integer")),
    };
    let result = greeners::psm::PSM::fit(
        &y,
        &d,
        &x,
        k,
        caliper,
        with_replacement,
        n_boot,
        Some((outcome_name, treatment_name, cov_names)),
    )
    .map_err(|error| PluginError::new(format!("psm failed: {error}")))?;
    let display = result.to_string();
    let summary = format!(
        "PSM(ATT={:.4}, n_treat={}, n_matched={})",
        result.att, result.n_treated, result.n_matched_treated
    );
    let mut model = PluginModel::new("PsmResult", summary).with_display(display);
    for (key, value) in [
        ("att", result.att),
        ("se", result.se),
        ("z", result.z),
        ("p_value", result.p_value),
        ("ci_lower", result.ci_lower),
        ("ci_upper", result.ci_upper),
        ("n_treated", result.n_treated as f64),
        ("n_control", result.n_control as f64),
        ("n_matched_treated", result.n_matched_treated as f64),
        ("k", result.k as f64),
        ("n_boot", result.n_boot as f64),
    ] {
        model.fit.insert(key.into(), value);
    }
    if let Some(caliper) = result.caliper {
        model.fit.insert("caliper".into(), caliper);
        model
            .extras
            .insert("caliper".into(), PluginValue::Float(caliper));
    }
    model.extras.insert(
        "propensity_scores".into(),
        PluginValue::float_array(result.propensity_scores.to_vec()),
    );
    let cov_col: ArrayRef = Arc::new(StringArray::from(
        result
            .balance
            .iter()
            .map(|b| Some(b.covariate.clone()))
            .collect::<Vec<_>>(),
    ));
    let float_col = |values: Vec<f64>| -> ArrayRef { Arc::new(Float64Array::from(values)) };
    let balance_table = PluginTable::try_new(vec![
        ("covariate".to_string(), cov_col),
        (
            "mean_treated".to_string(),
            float_col(result.balance.iter().map(|b| b.mean_treated).collect()),
        ),
        (
            "mean_control_raw".to_string(),
            float_col(result.balance.iter().map(|b| b.mean_control_raw).collect()),
        ),
        (
            "mean_control_matched".to_string(),
            float_col(
                result
                    .balance
                    .iter()
                    .map(|b| b.mean_control_matched)
                    .collect(),
            ),
        ),
        (
            "smd_before".to_string(),
            float_col(result.balance.iter().map(|b| b.smd_before).collect()),
        ),
        (
            "smd_after".to_string(),
            float_col(result.balance.iter().map(|b| b.smd_after).collect()),
        ),
    ])?;
    model
        .extras
        .insert("balance".into(), PluginValue::Table(balance_table));
    Ok(PluginValue::Model(model))
}

fn handle_synth(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["id", "time", "covs"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "synth: first argument must be a DataFrame/table",
            ))
        }
    };
    let outcome_col = arg(args, 1, "outcome")?
        .as_str()
        .ok_or_else(|| PluginError::new("synth: outcome column must be a string"))?;
    let treated_unit = arg(args, 2, "treated unit")?
        .as_str()
        .ok_or_else(|| PluginError::new("synth: treated unit must be a string"))?;
    let t0 = match arg(args, 3, "t0")? {
        PluginValue::Float(v) => *v,
        PluginValue::Int(v) => *v as f64,
        _ => return Err(PluginError::new("synth: t0 must be numeric")),
    };
    let id_col = option_string(options, "id")?
        .ok_or_else(|| PluginError::new("synth: id option is required"))?;
    let time_col = option_string(options, "time")?
        .ok_or_else(|| PluginError::new("synth: time option is required"))?;
    let cov_cols = string_list(options.get("covs"))?;
    let gdf = plugin_table_to_greeners_df(table)?;
    let result = greeners::synth::SyntheticControl::fit(
        outcome_col,
        treated_unit,
        t0,
        &gdf,
        &id_col,
        &time_col,
        cov_cols.as_deref(),
    )
    .map_err(|error| PluginError::new(format!("synth failed: {error}")))?;
    let display = result.to_string();
    let summary = format!(
        "Synth(unit={}, donors={}), T_pre={}, T_post={}",
        result.treated_unit, result.n_donors, result.t_pre, result.t_post
    );
    let mut params = Vec::new();
    let mut names = Vec::new();
    let mut weights_map = BTreeMap::new();
    for (unit, weight) in &result.weights {
        params.push(*weight);
        names.push(unit.clone());
        weights_map.insert(unit.clone(), PluginValue::Float(*weight));
    }
    let n = params.len();
    let mut model = PluginModel::new("SynthResult", summary)
        .with_coefficients(
            names,
            params,
            vec![f64::NAN; n],
            vec![f64::NAN; n],
            vec![f64::NAN; n],
        )
        .with_display(display);
    for (key, value) in [
        ("t0", result.t0),
        ("rmspe_pre", result.rmspe_pre),
        ("n_donors", result.n_donors as f64),
        ("t_pre", result.t_pre as f64),
        ("t_post", result.t_post as f64),
    ] {
        model.fit.insert(key.into(), value);
    }
    if let Some(rp) = result.rmspe_post {
        model.fit.insert("rmspe_post".into(), rp);
        model
            .extras
            .insert("rmspe_post".into(), PluginValue::Float(rp));
    }
    model.extras.insert(
        "treated_unit".into(),
        PluginValue::Text(result.treated_unit.clone()),
    );
    model.extras.insert(
        "outcome_name".into(),
        PluginValue::Text(result.outcome_name.clone()),
    );
    model
        .extras
        .insert("weights".into(), PluginValue::Dict(weights_map));
    model.extras.insert(
        "synthetic_series".into(),
        PluginValue::float_array(result.synthetic_series.clone()),
    );
    model.extras.insert(
        "actual_series".into(),
        PluginValue::float_array(result.actual_series.clone()),
    );
    model.extras.insert(
        "time_index".into(),
        PluginValue::float_array(result.time_index.clone()),
    );
    Ok(PluginValue::Model(model))
}

fn handle_did(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &["cov", "cov_type", "cluster", "cluster2", "nw", "nw_lags"],
    )?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "did: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("did: outcome column must be a string"))?;
    let treated_name = arg(args, 2, "treated")?
        .as_str()
        .ok_or_else(|| PluginError::new("did: treated column must be a string"))?;
    let post_name = arg(args, 3, "post")?
        .as_str()
        .ok_or_else(|| PluginError::new("did: post column must be a string"))?;
    let y = Array1::from(column_f64(table, y_name)?);
    let treated = Array1::from(column_f64(table, treated_name)?);
    let post = Array1::from(column_f64(table, post_name)?);
    let cov = table_cov_type(table, options)?;
    let result = greeners::DiffInDiff::fit(&y, &treated, &post, cov)
        .map_err(|error| PluginError::new(format!("did failed: {error}")))?;
    let display = result.to_string();
    let summary = format!("DiD(ATT={:.4}, n={})", result.att, result.n_obs);
    let mut model = PluginModel::new("DidResult", summary)
        .with_coefficients(
            result.variable_names.clone(),
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display);
    for (key, value) in [
        ("att", result.att),
        ("std_error", result.std_error),
        ("t_stat", result.t_stat),
        ("p_value", result.p_value),
        ("r2", result.r_squared),
        ("r_squared", result.r_squared),
        ("n_obs", result.n_obs as f64),
        ("n", result.n_obs as f64),
        ("control_pre_mean", result.control_pre_mean),
        ("control_post_mean", result.control_post_mean),
        ("treated_pre_mean", result.treated_pre_mean),
        ("treated_post_mean", result.treated_post_mean),
    ] {
        model.fit.insert(key.into(), value);
    }
    model.extras.insert(
        "cov_type".into(),
        PluginValue::Text(format!("{:?}", result.cov_type)),
    );
    Ok(PluginValue::Model(model))
}

fn handle_km(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &[])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "km: first argument must be a DataFrame/table",
            ))
        }
    };
    let time_name = arg(args, 1, "time")?
        .as_str()
        .ok_or_else(|| PluginError::new("km: time column must be a string"))?;
    let event_name = arg(args, 2, "event")?
        .as_str()
        .ok_or_else(|| PluginError::new("km: event column must be a string"))?;
    let times = Array1::from(column_f64(table, time_name)?);
    let events = Array1::from(
        column_f64(table, event_name)?
            .iter()
            .map(|&v| v as u8)
            .collect::<Vec<_>>(),
    );
    let result = greeners::KaplanMeier::fit(&times, &events)
        .map_err(|error| PluginError::new(format!("km failed: {error}")))?;
    let display = result.to_string();
    let summary = format!(
        "KM(n={}, events={}), median={:.4}",
        result.n_obs, result.n_events, result.median_survival
    );
    let mut model = PluginModel::new("KMResult", summary).with_display(display);
    for (key, value) in [
        ("median_survival", result.median_survival),
        ("n_obs", result.n_obs as f64),
        ("n", result.n_obs as f64),
        ("n_events", result.n_events as f64),
    ] {
        model.fit.insert(key.into(), value);
    }
    model.extras.insert(
        "times".into(),
        PluginValue::float_array(result.times.to_vec()),
    );
    model.extras.insert(
        "survival_probs".into(),
        PluginValue::float_array(result.survival_probs.to_vec()),
    );
    model.extras.insert(
        "std_errors".into(),
        PluginValue::float_array(result.std_errors.to_vec()),
    );
    model.extras.insert(
        "conf_lower".into(),
        PluginValue::float_array(result.conf_lower.to_vec()),
    );
    model.extras.insert(
        "conf_upper".into(),
        PluginValue::float_array(result.conf_upper.to_vec()),
    );
    Ok(PluginValue::Model(model))
}

fn handle_cox(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &[])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "cox: first argument must be a DataFrame/table",
            ))
        }
    };
    let time_name = arg(args, 1, "time")?
        .as_str()
        .ok_or_else(|| PluginError::new("cox: time column must be a string"))?;
    let event_name = arg(args, 2, "event")?
        .as_str()
        .ok_or_else(|| PluginError::new("cox: event column must be a string"))?;
    let cov_names = string_list(args.get(3))?.unwrap_or_default();
    if cov_names.is_empty() {
        return Err(PluginError::new(
            "cox: formula needs at least one covariate on RHS",
        ));
    }
    let times = Array1::from(column_f64(table, time_name)?);
    let events = Array1::from(
        column_f64(table, event_name)?
            .iter()
            .map(|&v| v as u8)
            .collect::<Vec<_>>(),
    );
    let n = times.len();
    let mut x = Array2::<f64>::zeros((n, cov_names.len()));
    for (j, name) in cov_names.iter().enumerate() {
        x.column_mut(j)
            .assign(&Array1::from(column_f64(table, name)?));
    }
    let result = greeners::CoxPH::fit_with_names(&times, &events, &x, Some(cov_names.clone()))
        .map_err(|error| PluginError::new(format!("cox failed: {error}")))?;
    let display = result.to_string();
    let summary = format!(
        "Cox PH(k={}, n={}, events={}), C={:.4}",
        result.params.len(),
        result.n_obs,
        result.n_events,
        result.concordance
    );
    let terms = result
        .variable_names
        .clone()
        .unwrap_or_else(|| cov_names.clone());
    let design_names = design_names_for(&terms, x.ncols());
    let mut model = PluginModel::new("CoxResult", summary)
        .with_coefficients(
            terms,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.z_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display)
        .with_design_matrix(design_table(&x, &design_names)?);
    for (key, value) in [
        ("log_lik", result.log_likelihood),
        ("log_likelihood", result.log_likelihood),
        ("concordance", result.concordance),
        ("n_obs", result.n_obs as f64),
        ("n", result.n_obs as f64),
        ("n_events", result.n_events as f64),
        ("n_iter", result.n_iter as f64),
        ("converged", if result.converged { 1.0 } else { 0.0 }),
    ] {
        model.fit.insert(key.into(), value);
    }
    model.extras.insert(
        "hazard_ratios".into(),
        PluginValue::float_array(result.hazard_ratios.to_vec()),
    );
    model
        .extras
        .insert("converged".into(), PluginValue::Bool(result.converged));
    Ok(PluginValue::Model(model))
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

fn handle_transform(args: &[PluginValue]) -> Result<PluginValue, PluginError> {
    let op = arg(args, 0, "op")?
        .as_str()
        .ok_or_else(|| PluginError::new("transform: op must be a string"))?;
    match op {
        "row_mean" | "row_sum" | "row_min" | "row_max" | "row_total" | "row_miss" => {
            let columns = match arg(args, 1, "columns")? {
                PluginValue::List(items) => items
                    .iter()
                    .map(|item| plugin_value_f64_vec(item, "column"))
                    .collect::<Result<Vec<_>, _>>()?,
                _ => return Err(PluginError::new("transform: columns must be a list")),
            };
            let result = match op {
                "row_mean" => greeners::transforms::Transforms::row_mean(&columns),
                "row_sum" => greeners::transforms::Transforms::row_sum(&columns),
                "row_min" => greeners::transforms::Transforms::row_min(&columns),
                "row_max" => greeners::transforms::Transforms::row_max(&columns),
                "row_total" => greeners::transforms::Transforms::row_total(&columns),
                "row_miss" => greeners::transforms::Transforms::row_miss(&columns),
                _ => unreachable!(),
            };
            Ok(PluginValue::float_array(result))
        }
        "rank" | "cumsum" | "standardize" | "iqr" => {
            let vals = plugin_value_f64_vec(arg(args, 1, "values")?, "values")?;
            match op {
                "rank" => Ok(PluginValue::float_array(
                    greeners::transforms::Transforms::rank(&vals),
                )),
                "cumsum" => Ok(PluginValue::float_array(
                    greeners::transforms::Transforms::cumsum(&vals),
                )),
                "standardize" => Ok(PluginValue::float_array(
                    greeners::transforms::Transforms::standardize(&vals),
                )),
                "iqr" => Ok(PluginValue::Float(greeners::transforms::Transforms::iqr(
                    &vals,
                ))),
                _ => unreachable!(),
            }
        }
        "group" => {
            let strings = plugin_value_string_vec(arg(args, 1, "values")?, "values")?;
            Ok(PluginValue::float_array(
                greeners::transforms::Transforms::group(&strings),
            ))
        }
        "apply" | "apply2" | "apply3" => {
            let func = arg(args, 1, "func")?
                .as_str()
                .ok_or_else(|| PluginError::new("transform: func must be a string"))?;
            let a = plugin_value_f64_vec(arg(args, 2, "a")?, "a")?;
            let result = if op == "apply" {
                greeners::transforms::Transforms::apply(&a, func)
            } else {
                let b = plugin_value_f64_vec(arg(args, 3, "b")?, "b")?;
                if op == "apply2" {
                    greeners::transforms::Transforms::apply2(&a, &b, func)
                } else {
                    let c = plugin_value_f64_vec(arg(args, 4, "c")?, "c")?;
                    greeners::transforms::Transforms::apply3(&a, &b, &c, func)
                }
            }
            .map_err(|error| PluginError::new(format!("transform: {error}")))?;
            Ok(PluginValue::float_array(result))
        }
        "regexm" | "regexr" | "regexra" | "regexs" => {
            let s = arg(args, 1, "s")?
                .as_str()
                .ok_or_else(|| PluginError::new("transform: string must be text"))?;
            let pattern = arg(args, 2, "pattern")?
                .as_str()
                .ok_or_else(|| PluginError::new("transform: pattern must be text"))?;
            match op {
                "regexm" => Ok(PluginValue::Bool(greeners::transforms::Transforms::regexm(
                    s, pattern,
                ))),
                "regexs" => Ok(PluginValue::Text(
                    greeners::transforms::Transforms::regexs(s, pattern).unwrap_or_default(),
                )),
                _ => {
                    let replacement = arg(args, 3, "replacement")?
                        .as_str()
                        .ok_or_else(|| PluginError::new("transform: replacement must be text"))?;
                    if op == "regexr" {
                        Ok(PluginValue::Text(greeners::transforms::Transforms::regexr(
                            s,
                            pattern,
                            replacement,
                        )))
                    } else {
                        Ok(PluginValue::Text(
                            greeners::transforms::Transforms::regexra(s, pattern, replacement),
                        ))
                    }
                }
            }
        }
        "regexm_vec" | "regexr_vec" | "regexra_vec" | "regexs_vec" => {
            let strings = plugin_value_string_vec(arg(args, 1, "strings")?, "strings")?;
            let pattern = arg(args, 2, "pattern")?
                .as_str()
                .ok_or_else(|| PluginError::new("transform: pattern must be text"))?;
            let replacement = if op == "regexr_vec" || op == "regexra_vec" {
                arg(args, 3, "replacement")?
                    .as_str()
                    .ok_or_else(|| PluginError::new("transform: replacement must be text"))?
            } else {
                ""
            };
            match op {
                "regexm_vec" => Ok(PluginValue::float_array(
                    greeners::transforms::Transforms::regexm_vec(&strings, pattern),
                )),
                "regexs_vec" => Ok(PluginValue::string_array(
                    greeners::transforms::Transforms::regexs_vec(&strings, pattern),
                )),
                "regexr_vec" => Ok(PluginValue::string_array(
                    greeners::transforms::Transforms::regexr_vec(&strings, pattern, replacement),
                )),
                "regexra_vec" => Ok(PluginValue::string_array(
                    strings
                        .iter()
                        .map(|s| greeners::transforms::Transforms::regexra(s, pattern, replacement))
                        .collect(),
                )),
                _ => unreachable!(),
            }
        }
        other => Err(PluginError::new(format!("transform: unknown op '{other}'"))),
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

fn handle_panel_diag(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    let op = option_string(options, "op")?
        .ok_or_else(|| PluginError::new("panel_diag: op option is required"))?;
    let dict = |entries: Vec<(&str, PluginValue)>| PluginValue::dict(entries);
    match op.as_str() {
        "bootstrap_stats" => {
            let table = match arg(args, 0, "boot")? {
                PluginValue::Table(table) => table,
                _ => {
                    return Err(PluginError::new(
                        "bootstrap_stats: first argument must be a table",
                    ))
                }
            };
            let alpha = match options.get("alpha") {
                Some(PluginValue::Float(value)) => *value,
                Some(PluginValue::Int(value)) => *value as f64,
                None | Some(PluginValue::Nil) => 0.05,
                _ => return Err(PluginError::new("bootstrap_stats: alpha must be numeric")),
            };
            let boot_coefs = table_all_f64_matrix(table, "bootstrap_stats")?;
            let se = greeners::Bootstrap::bootstrap_se(&boot_coefs);
            let (ci_low, ci_high) = greeners::Bootstrap::percentile_ci(&boot_coefs, alpha);
            Ok(dict(vec![
                ("se", PluginValue::float_array(se.to_vec())),
                ("ci_low", PluginValue::float_array(ci_low.to_vec())),
                ("ci_high", PluginValue::float_array(ci_high.to_vec())),
            ]))
        }
        "bootstrap_pairs" => {
            let y = Array1::from(plugin_value_f64_vec(arg(args, 0, "y")?, "y")?);
            let table = match arg(args, 1, "x")? {
                PluginValue::Table(table) => table,
                _ => {
                    return Err(PluginError::new(
                        "bootstrap_pairs: second argument must be a table",
                    ))
                }
            };
            let x = table_all_f64_matrix(table, "bootstrap_pairs")?;
            let n_boot = parse_nonneg_option(options, "n_boot", 1000, "bootstrap_pairs")?;
            let alpha = match options.get("alpha") {
                Some(PluginValue::Float(value)) => *value,
                Some(PluginValue::Int(value)) => *value as f64,
                None | Some(PluginValue::Nil) => 0.05,
                _ => return Err(PluginError::new("bootstrap_pairs: alpha must be numeric")),
            };
            let boot_coefs = greeners::Bootstrap::pairs_bootstrap(&y, &x, n_boot)
                .map_err(|error| PluginError::new(error.to_string()))?;
            let se = greeners::Bootstrap::bootstrap_se(&boot_coefs);
            let (ci_low, ci_high) = greeners::Bootstrap::percentile_ci(&boot_coefs, alpha);
            let replicates = PluginValue::List(
                boot_coefs
                    .columns()
                    .into_iter()
                    .map(|column| PluginValue::float_array(column.to_vec()))
                    .collect(),
            );
            Ok(dict(vec![
                ("se", PluginValue::float_array(se.to_vec())),
                ("ci_low", PluginValue::float_array(ci_low.to_vec())),
                ("ci_high", PluginValue::float_array(ci_high.to_vec())),
                ("replicates", replicates),
            ]))
        }
        "pooled_ols" => {
            let y = Array1::from(plugin_value_f64_vec(arg(args, 0, "y")?, "y")?);
            let table = match arg(args, 1, "x")? {
                PluginValue::Table(table) => table,
                _ => {
                    return Err(PluginError::new(
                        "pooled_ols: second argument must be a table",
                    ))
                }
            };
            let x = table_all_f64_matrix(table, "pooled_ols")?;
            let ols = greeners::OLS::fit(&y, &x, greeners::CovarianceType::NonRobust)
                .map_err(|error| PluginError::new(error.to_string()))?;
            let residuals = &y - &x.dot(&ols.params);
            Ok(dict(vec![
                ("params", PluginValue::float_array(ols.params.to_vec())),
                ("residuals", PluginValue::float_array(residuals.to_vec())),
                ("sigma", PluginValue::Float(ols.sigma)),
                ("df_resid", PluginValue::Int(ols.df_resid as i64)),
            ]))
        }
        "goldfeld_quandt" => {
            let residuals = Array1::from(plugin_value_f64_vec(
                arg(args, 0, "residuals")?,
                "residuals",
            )?);
            let split = match options.get("split") {
                Some(PluginValue::Float(value)) => *value,
                Some(PluginValue::Int(value)) => *value as f64,
                None | Some(PluginValue::Nil) => 0.2,
                _ => return Err(PluginError::new("goldfeld_quandt: split must be numeric")),
            };
            let (f, p, df1, df2) =
                greeners::SpecificationTests::goldfeld_quandt_test(&residuals, split)
                    .map_err(|error| PluginError::new(error.to_string()))?;
            Ok(dict(vec![
                ("f_stat", PluginValue::Float(f)),
                ("p_value", PluginValue::Float(p)),
                ("df1", PluginValue::Int(df1 as i64)),
                ("df2", PluginValue::Int(df2 as i64)),
            ]))
        }
        "breusch_pagan" => {
            let residuals = Array1::from(plugin_value_f64_vec(
                arg(args, 0, "residuals")?,
                "residuals",
            )?);
            let table = match arg(args, 1, "x")? {
                PluginValue::Table(table) => table,
                _ => {
                    return Err(PluginError::new(
                        "breusch_pagan: second argument must be a table",
                    ))
                }
            };
            let x = table_all_f64_matrix(table, "breusch_pagan")?;
            let (lm, p) = greeners::Diagnostics::breusch_pagan(&residuals, &x)
                .map_err(|error| PluginError::new(error.to_string()))?;
            Ok(dict(vec![
                ("lm_stat", PluginValue::Float(lm)),
                ("p_value", PluginValue::Float(p)),
            ]))
        }
        "bplm" => {
            let residuals = Array1::from(plugin_value_f64_vec(
                arg(args, 0, "residuals")?,
                "residuals",
            )?);
            let ids = plugin_value_i64_vec(arg(args, 1, "ids")?, "ids")?;
            let mut mapping = BTreeMap::new();
            let mut next = 0usize;
            let entity_ids: Vec<usize> = ids
                .into_iter()
                .map(|id| {
                    *mapping.entry(id).or_insert_with(|| {
                        let value = next;
                        next += 1;
                        value
                    })
                })
                .collect();
            let (lm, p) = greeners::PanelDiagnostics::breusch_pagan_lm(&residuals, &entity_ids)
                .map_err(|error| PluginError::new(error.to_string()))?;
            Ok(dict(vec![
                ("lm_stat", PluginValue::Float(lm)),
                ("p_value", PluginValue::Float(p)),
            ]))
        }
        "pesaran_cd" => {
            let residuals = Array1::from(plugin_value_f64_vec(
                arg(args, 0, "residuals")?,
                "residuals",
            )?);
            let ids = plugin_value_i64_vec(arg(args, 1, "ids")?, "ids")?;
            let mut mapping = BTreeMap::new();
            let mut next = 0usize;
            let entity_ids: Vec<usize> = ids
                .into_iter()
                .map(|id| {
                    *mapping.entry(id).or_insert_with(|| {
                        let value = next;
                        next += 1;
                        value
                    })
                })
                .collect();
            let (cd, p) = greeners::PanelDiagnostics::pesaran_cd(&residuals, &entity_ids)
                .map_err(|error| PluginError::new(error.to_string()))?;
            Ok(dict(vec![
                ("cd_stat", PluginValue::Float(cd)),
                ("p_value", PluginValue::Float(p)),
            ]))
        }
        "f_test_fe" => {
            let y = Array1::from(plugin_value_f64_vec(arg(args, 0, "y")?, "y")?);
            let table = match arg(args, 1, "x")? {
                PluginValue::Table(table) => table,
                _ => {
                    return Err(PluginError::new(
                        "f_test_fe: second argument must be a table",
                    ))
                }
            };
            let x = table_all_f64_matrix(table, "f_test_fe")?;
            let ssr_fe = arg(args, 2, "ssr_fe")?
                .as_f64()
                .ok_or_else(|| PluginError::new("f_test_fe: ssr_fe must be numeric"))?;
            let n = arg(args, 3, "n")?
                .as_i64()
                .ok_or_else(|| PluginError::new("f_test_fe: n must be integer"))?
                as usize;
            let n_entities = arg(args, 4, "n_entities")?
                .as_i64()
                .ok_or_else(|| PluginError::new("f_test_fe: n_entities must be integer"))?
                as usize;
            let k = arg(args, 5, "k")?
                .as_i64()
                .ok_or_else(|| PluginError::new("f_test_fe: k must be integer"))?
                as usize;
            let ols = greeners::OLS::fit(&y, &x, greeners::CovarianceType::NonRobust)
                .map_err(|error| PluginError::new(error.to_string()))?;
            let ssr_pooled = ols.sigma.powi(2) * ols.df_resid as f64;
            let (f, p) = greeners::PanelDiagnostics::f_test_fixed_effects(
                ssr_pooled, ssr_fe, n, n_entities, k,
            )
            .map_err(|error| PluginError::new(error.to_string()))?;
            Ok(dict(vec![
                ("f_stat", PluginValue::Float(f)),
                ("p_value", PluginValue::Float(p)),
                ("ssr_pooled", PluginValue::Float(ssr_pooled)),
            ]))
        }
        "chamberlain" => {
            let y = Array1::from(plugin_value_f64_vec(arg(args, 0, "y")?, "y")?);
            let table = match arg(args, 1, "x")? {
                PluginValue::Table(table) => table,
                _ => {
                    return Err(PluginError::new(
                        "chamberlain: second argument must be a table",
                    ))
                }
            };
            let x = table_all_f64_matrix(table, "chamberlain")?;
            let ids = plugin_value_i64_vec(arg(args, 2, "ids")?, "ids")?;
            let time = plugin_value_f64_vec(arg(args, 3, "time")?, "time")?;
            let (f_stat, p, k_active, df_denom, n_entities, t_count) =
                greeners::PanelDiagnostics::chamberlain(&y, &x, &ids, &time)
                    .map_err(|error| PluginError::new(error.to_string()))?;
            Ok(dict(vec![
                ("f_stat", PluginValue::Float(f_stat)),
                ("p_value", PluginValue::Float(p)),
                ("k_active", PluginValue::Int(k_active as i64)),
                ("df_denom", PluginValue::Int(df_denom as i64)),
                ("n_entities", PluginValue::Int(n_entities as i64)),
                ("t_count", PluginValue::Int(t_count as i64)),
            ]))
        }
        "ab_test" => {
            let y = Array1::from(plugin_value_f64_vec(arg(args, 0, "y")?, "y")?);
            let table = match arg(args, 1, "x")? {
                PluginValue::Table(table) => table,
                _ => return Err(PluginError::new("ab_test: second argument must be a table")),
            };
            let x = table_all_f64_matrix(table, "ab_test")?;
            let ids = plugin_value_i64_vec(arg(args, 2, "ids")?, "ids")?;
            let time = plugin_value_f64_vec(arg(args, 3, "time")?, "time")?;
            let (m1, p1, m2, p2) =
                greeners::PanelDiagnostics::arellano_bond_test(&y, &x, &ids, &time)
                    .map_err(|error| PluginError::new(error.to_string()))?;
            Ok(dict(vec![
                ("m1", PluginValue::Float(m1)),
                ("p1", PluginValue::Float(p1)),
                ("m2", PluginValue::Float(m2)),
                ("p2", PluginValue::Float(p2)),
            ]))
        }
        "mundlak" => {
            let y = Array1::from(plugin_value_f64_vec(arg(args, 0, "y")?, "y")?);
            let table = match arg(args, 1, "x")? {
                PluginValue::Table(table) => table,
                _ => return Err(PluginError::new("mundlak: second argument must be a table")),
            };
            let x = table_all_f64_matrix(table, "mundlak")?;
            let ids = plugin_value_i64_vec(arg(args, 2, "ids")?, "ids")?;
            let (f_stat, p, k, gamma, gamma_se) = greeners::PanelDiagnostics::mundlak(&y, &x, &ids)
                .map_err(|error| PluginError::new(error.to_string()))?;
            Ok(dict(vec![
                ("f_stat", PluginValue::Float(f_stat)),
                ("p_value", PluginValue::Float(p)),
                ("k", PluginValue::Int(k as i64)),
                ("gamma", PluginValue::float_array(gamma.to_vec())),
                ("gamma_se", PluginValue::float_array(gamma_se.to_vec())),
            ]))
        }
        "wooldridge" => {
            let y = Array1::from(plugin_value_f64_vec(arg(args, 0, "y")?, "y")?);
            let table = match arg(args, 1, "x")? {
                PluginValue::Table(table) => table,
                _ => {
                    return Err(PluginError::new(
                        "wooldridge: second argument must be a table",
                    ))
                }
            };
            let x = table_all_f64_matrix(table, "wooldridge")?;
            let ids = plugin_value_i64_vec(arg(args, 2, "ids")?, "ids")?;
            let time = plugin_value_f64_vec(arg(args, 3, "time")?, "time")?;
            let (rho, t_stat, p, n_pairs) =
                greeners::PanelDiagnostics::wooldridge_serial(&y, &x, &ids, &time)
                    .map_err(|error| PluginError::new(error.to_string()))?;
            Ok(dict(vec![
                ("rho", PluginValue::Float(rho)),
                ("t_stat", PluginValue::Float(t_stat)),
                ("p_value", PluginValue::Float(p)),
                ("n_pairs", PluginValue::Int(n_pairs as i64)),
            ]))
        }
        "lr_test" => {
            let ll_r = arg(args, 0, "ll_r")?
                .as_f64()
                .ok_or_else(|| PluginError::new("lr_test: ll_r must be numeric"))?;
            let ll_u = arg(args, 1, "ll_u")?
                .as_f64()
                .ok_or_else(|| PluginError::new("lr_test: ll_u must be numeric"))?;
            let k_r = arg(args, 2, "k_r")?
                .as_i64()
                .ok_or_else(|| PluginError::new("lr_test: k_r must be integer"))?
                as usize;
            let k_u = arg(args, 3, "k_u")?
                .as_i64()
                .ok_or_else(|| PluginError::new("lr_test: k_u must be integer"))?
                as usize;
            let result = greeners::ModelSelection::lr_test(ll_r, ll_u, k_r, k_u)
                .map_err(|error| PluginError::new(error.to_string()))?;
            Ok(dict(vec![
                ("display", PluginValue::Text(result.to_string())),
                ("lr_stat", PluginValue::Float(result.lr_stat)),
                ("df", PluginValue::Int(result.df as i64)),
                ("p_value", PluginValue::Float(result.p_value)),
                ("ll_restricted", PluginValue::Float(result.ll_restricted)),
                (
                    "ll_unrestricted",
                    PluginValue::Float(result.ll_unrestricted),
                ),
            ]))
        }
        "akaike_weights" => {
            let aics = plugin_value_f64_vec(arg(args, 0, "aics")?, "aics")?;
            let (deltas, weights) = greeners::ModelSelection::akaike_weights(&aics);
            Ok(dict(vec![
                ("deltas", PluginValue::float_array(deltas)),
                ("weights", PluginValue::float_array(weights)),
            ]))
        }
        "robust_hausman" => {
            let fe_beta = Array1::from(plugin_value_f64_vec(arg(args, 0, "fe_beta")?, "fe_beta")?);
            let re_beta = Array1::from(plugin_value_f64_vec(arg(args, 1, "re_beta")?, "re_beta")?);
            let fe_vcov = match arg(args, 2, "fe_vcov")? {
                PluginValue::Table(table) => table_all_f64_matrix(table, "robust_hausman")?,
                _ => return Err(PluginError::new("robust_hausman: fe_vcov must be a table")),
            };
            let re_vcov = match arg(args, 3, "re_vcov")? {
                PluginValue::Table(table) => table_all_f64_matrix(table, "robust_hausman")?,
                _ => return Err(PluginError::new("robust_hausman: re_vcov must be a table")),
            };
            let result = greeners::panel_robust::RobustHausman::compare_arrays(
                &fe_beta, &re_beta, &fe_vcov, &re_vcov, None,
            )
            .map_err(|error| PluginError::new(error.to_string()))?;
            Ok(dict(vec![(
                "display",
                PluginValue::Text(result.to_string()),
            )]))
        }
        "robust_ftest" => {
            let beta = Array1::from(plugin_value_f64_vec(arg(args, 0, "beta")?, "beta")?);
            let vcov = match arg(args, 1, "vcov")? {
                PluginValue::Table(table) => table_all_f64_matrix(table, "robust_ftest")?,
                _ => return Err(PluginError::new("robust_ftest: vcov must be a table")),
            };
            let indices = plugin_value_i64_vec(arg(args, 2, "indices")?, "indices")?
                .into_iter()
                .map(|value| value as usize)
                .collect::<Vec<_>>();
            let names = string_list(args.get(3))?;
            let n = arg(args, 4, "n")?
                .as_i64()
                .ok_or_else(|| PluginError::new("robust_ftest: n must be integer"))?
                as usize;
            let result = greeners::panel_robust::RobustFTest::test(
                &beta,
                &vcov,
                &indices,
                names.as_deref(),
                n,
            )
            .map_err(|error| PluginError::new(error.to_string()))?;
            Ok(dict(vec![(
                "display",
                PluginValue::Text(result.to_string()),
            )]))
        }
        other => Err(PluginError::new(format!(
            "panel_diag: unknown op '{other}'"
        ))),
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

fn handle_sur(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &[])?;
    let tables = match arg(args, 0, "equations")? {
        PluginValue::List(items) => items
            .iter()
            .map(|item| match item {
                PluginValue::Table(table) => Ok(table),
                _ => Err(PluginError::new("sur: equations must be tables")),
            })
            .collect::<Result<Vec<_>, _>>()?,
        _ => {
            return Err(PluginError::new(
                "sur: first argument must be equation tables",
            ))
        }
    };
    let names = string_list(args.get(1))?.unwrap_or_default();
    let eq_var_names = plugin_nested_string_lists(args.get(2))?;
    let mut equations = Vec::with_capacity(tables.len());
    for (index, table) in tables.iter().enumerate() {
        let (y, x) = equation_table_yx(table, "sur")?;
        let name = names
            .get(index)
            .cloned()
            .unwrap_or_else(|| format!("eq{index}"));
        equations.push(greeners::SurEquation { y, x, name });
    }
    let result =
        greeners::SUR::fit(&equations).map_err(|error| PluginError::new(error.to_string()))?;
    let thick = "═".repeat(78);
    let thin = "─".repeat(78);
    let mut display = String::new();
    display.push_str(&format!("\n{thick}\n"));
    display.push_str(&format!(
        "{:^78}\n",
        " Seemingly Unrelated Regressions (SUR) "
    ));
    display.push_str(&format!("{:^78}\n", "Zellner's Efficient Estimator"));
    display.push_str(&format!("{thin}\n"));
    display.push_str(" Cross-Equation Error Correlation (Σ):\n");
    for row in result.sigma_cross.rows() {
        display.push_str("  [");
        for v in row {
            display.push_str(&format!(" {:>8.4}", v));
        }
        display.push_str(" ]\n");
    }
    for (eq_index, eq) in result.equations.iter().enumerate() {
        display.push_str(&format!("\n{:-^78}\n", format!(" Equation: {} ", eq.name)));
        display.push_str(&format!(
            "{:<20} {:>10} {:>10} {:>8} {:>8}\n",
            "Variable", "Coef", "Std Err", "t", "P>|t|"
        ));
        display.push_str(&format!("{thin}\n"));
        let vnames = eq_var_names.get(eq_index);
        for i in 0..eq.params.len() {
            let vname = vnames
                .and_then(|names| names.get(i))
                .map(|s| s.as_str())
                .unwrap_or("?");
            display.push_str(&format!(
                "{:<20} {:>10.4} {:>10.4} {:>8.3} {:>8.3}\n",
                vname, eq.params[i], eq.std_errors[i], eq.t_values[i], eq.p_values[i]
            ));
        }
        display.push_str(&format!(" R² = {:.4}\n", eq.r_squared));
    }
    display.push_str(&format!("{thick}\n"));
    let n_eq = result.equations.len();
    let n_obs_approx = result
        .equations
        .first()
        .map(|eq| eq.params.len())
        .unwrap_or(0);
    let summary = format!(
        "SUR(equations={}, n≈{}), system-R2={:.4}",
        n_eq, n_obs_approx, result.system_r2
    );
    let mut flat_names = Vec::new();
    let mut params = Vec::new();
    let mut std_errors = Vec::new();
    let mut t_values = Vec::new();
    let mut p_values = Vec::new();
    for eq in &result.equations {
        for i in 0..eq.params.len() {
            flat_names.push(if i == 0 {
                format!("{}:_cons", eq.name)
            } else {
                format!("{}:x{i}", eq.name)
            });
            params.push(eq.params[i]);
            std_errors.push(eq.std_errors[i]);
            t_values.push(eq.t_values[i]);
            p_values.push(eq.p_values[i]);
        }
    }
    let coefficients = coef_table(&flat_names, &params, &std_errors, &t_values, &p_values)?;
    let mut model = PluginModel::new("SurResult", summary)
        .with_coefficients(flat_names, params, std_errors, t_values, p_values)
        .with_display(display);
    model.fit.insert("n_equations".into(), n_eq as f64);
    model.fit.insert("system_r2".into(), result.system_r2);
    model.extras.insert(
        "eq_var_names".into(),
        PluginValue::List(
            eq_var_names
                .into_iter()
                .map(|names| PluginValue::List(names.into_iter().map(PluginValue::Text).collect()))
                .collect(),
        ),
    );
    model
        .extras
        .insert("coefficients".into(), PluginValue::Table(coefficients));
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("n_equations", PluginValue::Int(n_eq as i64)),
            ("system_r2", PluginValue::Float(result.system_r2)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_threesl(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &[])?;
    let z_table = match arg(args, 0, "instruments")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "threesl: first argument must be instruments table",
            ))
        }
    };
    let z = table_all_f64_matrix(z_table, "threesl")?;
    let tables = match arg(args, 1, "equations")? {
        PluginValue::List(items) => items
            .iter()
            .map(|item| match item {
                PluginValue::Table(table) => Ok(table),
                _ => Err(PluginError::new("threesl: equations must be tables")),
            })
            .collect::<Result<Vec<_>, _>>()?,
        _ => {
            return Err(PluginError::new(
                "threesl: second argument must be equation tables",
            ))
        }
    };
    let names = string_list(args.get(2))?.unwrap_or_default();
    let eq_var_names = plugin_nested_string_lists(args.get(3))?;
    let mut equations = Vec::with_capacity(tables.len());
    for (index, table) in tables.iter().enumerate() {
        let (y, x) = equation_table_yx(table, "threesl")?;
        let name = names
            .get(index)
            .cloned()
            .unwrap_or_else(|| format!("eq{index}"));
        let var_names = eq_var_names.get(index).cloned().unwrap_or_default();
        equations.push(greeners::Equation {
            y,
            x,
            name,
            var_names,
        });
    }
    let result = greeners::ThreeSLS::fit(&equations, &z)
        .map_err(|error| PluginError::new(format!("threesl: {error}")))?;
    let n_eq = result.equations.len();
    let n_obs_approx = result
        .equations
        .first()
        .map(|eq| eq.params.len())
        .unwrap_or(0);
    let summary = format!(
        "3SLS(equations={}, n≈{}), system-R2={:.4}",
        n_eq, n_obs_approx, result.system_r2
    );
    let display = result.to_string();
    let mut flat_names = Vec::new();
    let mut params = Vec::new();
    let mut std_errors = Vec::new();
    let mut t_values = Vec::new();
    let mut p_values = Vec::new();
    for eq in &result.equations {
        for i in 0..eq.params.len() {
            let base = eq
                .var_names
                .get(i)
                .cloned()
                .unwrap_or_else(|| format!("x{i}"));
            flat_names.push(format!("{}:{}", eq.name, base));
            params.push(eq.params[i]);
            std_errors.push(eq.std_errors[i]);
            t_values.push(eq.t_values[i]);
            p_values.push(eq.p_values[i]);
        }
    }
    let coefficients = coef_table(&flat_names, &params, &std_errors, &t_values, &p_values)?;
    let mut model = PluginModel::new("ThreeSLSResult", summary)
        .with_coefficients(flat_names, params, std_errors, t_values, p_values)
        .with_display(display);
    model.fit.insert("n_equations".into(), n_eq as f64);
    model.fit.insert("system_r2".into(), result.system_r2);
    model.extras.insert(
        "eq_var_names".into(),
        PluginValue::List(
            eq_var_names
                .into_iter()
                .map(|names| PluginValue::List(names.into_iter().map(PluginValue::Text).collect()))
                .collect(),
        ),
    );
    model
        .extras
        .insert("coefficients".into(), PluginValue::Table(coefficients));
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("n_equations", PluginValue::Int(n_eq as i64)),
            ("system_r2", PluginValue::Float(result.system_r2)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_dfm(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["factors", "order"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "dfm: first argument must be a DataFrame/table",
            ))
        }
    };
    let var_names = string_list(args.get(1))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("dfm: variable list is empty"))?;
    let n_factors = parse_nonneg_option(options, "factors", 2, "dfm")?;
    let factor_order = parse_nonneg_option(options, "order", 1, "dfm")?;
    let data = table_column_matrix(table, &var_names, "dfm")?;
    let result = greeners::dynamic_factor::DynamicFactor::fit(&data, n_factors, factor_order)
        .map_err(|error| PluginError::new(format!("dfm: {error}")))?;
    let summary = format!(
        "Dynamic Factor Model(factors={}, n={})",
        result.n_factors, result.n_obs
    );
    let display = result.to_string();
    let n = result.n_vars;
    let params = result.sigma_obs.mapv(|x| 1.0 - x);
    let std_errors = Array1::from_elem(n, f64::NAN);
    let test_values = Array1::zeros(n);
    let p_values = Array1::ones(n);
    let mut model = PluginModel::new("DFMResult", summary)
        .with_coefficients(
            var_names.clone(),
            params.to_vec(),
            std_errors.to_vec(),
            test_values.to_vec(),
            p_values.to_vec(),
        )
        .with_display(display);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model
        .fit
        .insert("n_factors".into(), result.n_factors as f64);
    model.fit.insert("n_vars".into(), result.n_vars as f64);
    model.extras.insert(
        "var_names".into(),
        PluginValue::List(var_names.iter().cloned().map(PluginValue::Text).collect()),
    );
    model.extras.insert(
        "factors".into(),
        PluginValue::List(
            result
                .factors
                .columns()
                .into_iter()
                .map(|column| PluginValue::float_array(column.to_vec()))
                .collect(),
        ),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_factors", PluginValue::Int(result.n_factors as i64)),
            ("n_vars", PluginValue::Int(result.n_vars as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_mice_chained(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["m", "iter"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "mice_chained: first argument must be a DataFrame/table",
            ))
        }
    };
    let var_names = string_list(args.get(1))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("mice_chained: vars list is empty"))?;
    let m = optional_usize_option(options, "m", "mice_chained")?;
    let max_iter = optional_usize_option(options, "iter", "mice_chained")?;
    let data_mat = table_column_matrix(table, &var_names, "mice_chained")?;
    let result = greeners::mice::MiceChained::fit(&data_mat, m, max_iter, Some(var_names))
        .map_err(|error| PluginError::new(error.to_string()))?;
    let summary = format!(
        "MICE(m={}, iter={}), n={}, missing={}",
        result.n_imputations, result.n_iterations, result.n_obs, result.n_missing
    );
    let display = result.to_string();
    let mut model = PluginModel::new("MiceResult", summary).with_display(display);
    model
        .fit
        .insert("n_imputations".into(), result.n_imputations as f64);
    model
        .fit
        .insert("n_iterations".into(), result.n_iterations as f64);
    model
        .fit
        .insert("n_missing".into(), result.n_missing as f64);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model.fit.insert("n_vars".into(), result.n_vars as f64);
    model.extras.insert(
        "imputed_data".into(),
        PluginValue::Table(matrix_table(&result.imputed_data, &result.variable_names)?),
    );
    model.extras.insert(
        "missing_per_var".into(),
        PluginValue::int_array(
            result
                .missing_per_var
                .iter()
                .map(|value| *value as i64)
                .collect(),
        ),
    );
    model.extras.insert(
        "pooled_mean".into(),
        PluginValue::float_array(result.pooled_mean.to_vec()),
    );
    model.extras.insert(
        "pooled_variance".into(),
        PluginValue::float_array(result.pooled_variance.to_vec()),
    );
    model.extras.insert(
        "within_variance".into(),
        PluginValue::float_array(result.within_variance.to_vec()),
    );
    model.extras.insert(
        "between_variance".into(),
        PluginValue::float_array(result.between_variance.to_vec()),
    );
    model.extras.insert(
        "missing_info_rate".into(),
        PluginValue::float_array(result.missing_info_rate.to_vec()),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            (
                "n_imputations",
                PluginValue::Int(result.n_imputations as i64),
            ),
            ("n_iterations", PluginValue::Int(result.n_iterations as i64)),
            ("n_missing", PluginValue::Int(result.n_missing as i64)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_vars", PluginValue::Int(result.n_vars as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_reg_path(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["type", "alpha", "nlambda", "terms"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "reg_path: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("reg_path: y column must be a string"))?;
    let x_names = string_list(args.get(2))?.unwrap_or_default();
    let mut design_options = BTreeMap::new();
    if let Some(terms) = options.get("terms") {
        design_options.insert("terms".to_string(), terms.clone());
    }
    let x_value = PluginValue::List(x_names.iter().cloned().map(PluginValue::Text).collect());
    let (y, x, _display_terms) = build_table_design(
        table,
        y_name,
        Some(&x_value),
        &design_options,
        true,
        "const",
        "reg_path",
    )?;
    let reg_type = option_string(options, "type")?.unwrap_or_else(|| "lasso".to_string());
    let alpha = optional_f64_option(options, "alpha", "reg_path")?;
    let n_lam = optional_usize_option(options, "nlambda", "reg_path")?;
    let result = greeners::reg_path::RegPath::fit(&y, &x, &reg_type, alpha, n_lam, Some(x_names))
        .map_err(|error| PluginError::new(error.to_string()))?;
    let summary = format!(
        "RegPath({}), alpha={:.2}, n={}",
        result.reg_type, result.alpha, result.n_obs
    );
    let display = result.to_string();
    let mut model = PluginModel::new("RegPathResult", summary).with_display(display);
    model
        .fit
        .insert("optimal_lambda".into(), result.optimal_lambda);
    model
        .fit
        .insert("optimal_intercept".into(), result.optimal_intercept);
    model.fit.insert("alpha".into(), result.alpha);
    model
        .fit
        .insert("n_lambdas".into(), result.n_lambdas as f64);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model.fit.insert("n_pred".into(), result.n_pred as f64);
    model.extras.insert(
        "lambdas".into(),
        PluginValue::float_array(result.lambdas.to_vec()),
    );
    model.extras.insert(
        "intercept_path".into(),
        PluginValue::float_array(result.intercept_path.to_vec()),
    );
    model.extras.insert(
        "bic_path".into(),
        PluginValue::float_array(result.bic_path.to_vec()),
    );
    model.extras.insert(
        "coef_path".into(),
        PluginValue::Table(matrix_table(&result.coef_path, &result.variable_names)?),
    );
    model.extras.insert(
        "optimal_coefs".into(),
        PluginValue::Table(coefficients_table_plugin(
            &result.variable_names,
            result.optimal_coefs.as_slice().unwrap_or(&[]),
        )?),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("optimal_lambda", PluginValue::Float(result.optimal_lambda)),
            (
                "optimal_intercept",
                PluginValue::Float(result.optimal_intercept),
            ),
            ("reg_type", PluginValue::Text(result.reg_type.clone())),
            ("alpha", PluginValue::Float(result.alpha)),
            ("n_lambdas", PluginValue::Int(result.n_lambdas as i64)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_pred", PluginValue::Int(result.n_pred as i64)),
            (
                "selected_vars",
                PluginValue::List(
                    result
                        .selected_vars
                        .iter()
                        .cloned()
                        .map(PluginValue::Text)
                        .collect(),
                ),
            ),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_qrf_inf(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["q", "boot", "trees", "depth", "conf", "terms"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "qrf_inf: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("qrf_inf: y column must be a string"))?;
    let x_names = string_list(args.get(2))?.unwrap_or_default();
    let mut design_options = BTreeMap::new();
    if let Some(terms) = options.get("terms") {
        design_options.insert("terms".to_string(), terms.clone());
    }
    let x_value = PluginValue::List(x_names.iter().cloned().map(PluginValue::Text).collect());
    let (y, x, _display_terms) = build_table_design(
        table,
        y_name,
        Some(&x_value),
        &design_options,
        true,
        "const",
        "qrf_inf",
    )?;
    let q_str = option_string(options, "q")?.unwrap_or_else(|| "0.1,0.5,0.9".to_string());
    let quantiles: Vec<f64> = q_str
        .split(',')
        .map(|s| s.trim().parse::<f64>().unwrap_or(0.5))
        .collect();
    let n_boot = optional_usize_option(options, "boot", "qrf_inf")?;
    let n_trees = optional_usize_option(options, "trees", "qrf_inf")?;
    let max_depth = optional_usize_option(options, "depth", "qrf_inf")?;
    let conf = optional_f64_option(options, "conf", "qrf_inf")?;
    let result = greeners::qrf_inference::QrfInference::fit(
        &y,
        &x,
        quantiles,
        n_boot,
        n_trees,
        max_depth,
        conf,
        Some(x_names),
    )
    .map_err(|error| PluginError::new(error.to_string()))?;
    let quantile_names: Vec<String> = result.quantiles.iter().map(|&q| format!("q_{q}")).collect();
    let summary = format!(
        "QRFInference(n={}, cov={:.4}, conf={:.4}), boot={}",
        result.n_obs, result.coverage, result.confidence, result.n_bootstrap
    );
    let display = result.to_string();
    let mut model = PluginModel::new("QrfInferenceResult", summary).with_display(display);
    model.fit.insert("coverage".into(), result.coverage);
    model.fit.insert("confidence".into(), result.confidence);
    model
        .fit
        .insert("n_bootstrap".into(), result.n_bootstrap as f64);
    model.fit.insert("n_trees".into(), result.n_trees as f64);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model
        .fit
        .insert("n_features".into(), result.n_features as f64);
    model
        .fit
        .insert("oob_r_squared".into(), result.oob_r_squared);
    model.extras.insert(
        "point_estimates".into(),
        PluginValue::Table(matrix_table(&result.point_estimates, &quantile_names)?),
    );
    model.extras.insert(
        "lower".into(),
        PluginValue::Table(matrix_table(&result.lower, &quantile_names)?),
    );
    model.extras.insert(
        "upper".into(),
        PluginValue::Table(matrix_table(&result.upper, &quantile_names)?),
    );
    model.extras.insert(
        "feature_importance".into(),
        PluginValue::Table(feature_importance_table(
            &result.variable_names,
            result.feature_importance.as_slice().unwrap_or(&[]),
        )?),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            (
                "quantiles",
                PluginValue::List(
                    result
                        .quantiles
                        .iter()
                        .map(|&q| PluginValue::Float(q))
                        .collect(),
                ),
            ),
            ("coverage", PluginValue::Float(result.coverage)),
            ("confidence", PluginValue::Float(result.confidence)),
            ("n_bootstrap", PluginValue::Int(result.n_bootstrap as i64)),
            ("n_trees", PluginValue::Int(result.n_trees as i64)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_features", PluginValue::Int(result.n_features as i64)),
            ("oob_r_squared", PluginValue::Float(result.oob_r_squared)),
        ]),
    );
    Ok(PluginValue::Model(model))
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

fn handle_tsne(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["x", "perplexity", "iter", "lr"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "tsne: first argument must be a DataFrame/table",
            ))
        }
    };
    let x_vars = split_feature_list(options, "x", "tsne")?;
    let x_mat = table_column_matrix(table, &x_vars, "tsne")?;
    let perplexity = optional_f64_option(options, "perplexity", "tsne")?;
    let max_iter = optional_usize_option(options, "iter", "tsne")?;
    let lr = optional_f64_option(options, "lr", "tsne")?;
    let result = greeners::tsne::TSNE::fit(&x_mat, perplexity, None, max_iter, lr)
        .map_err(|error| PluginError::new(error.to_string()))?;
    let dim_names = vec!["dim0".to_string(), "dim1".to_string()];
    let summary = format!(
        "t-SNE(kl={:.4}, iter={}), n={}",
        result.kl_divergence, result.n_iter, result.n_obs
    );
    let display = result.to_string();
    let mut model = PluginModel::new("TsneResult", summary).with_display(display);
    model
        .fit
        .insert("kl_divergence".into(), result.kl_divergence);
    model.fit.insert("n_iter".into(), result.n_iter as f64);
    model.fit.insert("perplexity".into(), result.perplexity);
    model
        .fit
        .insert("learning_rate".into(), result.learning_rate);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model
        .fit
        .insert("n_features".into(), result.n_features as f64);
    model
        .fit
        .insert("n_components".into(), result.n_components as f64);
    model.extras.insert(
        "embedding".into(),
        PluginValue::Table(matrix_table(&result.embedding, &dim_names)?),
    );
    model.extras.insert(
        "costs".into(),
        PluginValue::float_array(result.costs.clone()),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("kl_divergence", PluginValue::Float(result.kl_divergence)),
            ("n_iter", PluginValue::Int(result.n_iter as i64)),
            ("perplexity", PluginValue::Float(result.perplexity)),
            ("learning_rate", PluginValue::Float(result.learning_rate)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_features", PluginValue::Int(result.n_features as i64)),
            ("n_components", PluginValue::Int(result.n_components as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_umap(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["x", "neighbors", "iter"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "umap: first argument must be a DataFrame/table",
            ))
        }
    };
    let x_vars = split_feature_list(options, "x", "umap")?;
    let x_mat = table_column_matrix(table, &x_vars, "umap")?;
    let n_neighbors = optional_usize_option(options, "neighbors", "umap")?;
    let max_iter = optional_usize_option(options, "iter", "umap")?;
    let result = greeners::umap::UMAP::fit(&x_mat, n_neighbors, None, None, max_iter)
        .map_err(|error| PluginError::new(error.to_string()))?;
    let dim_names = vec!["dim0".to_string(), "dim1".to_string()];
    let summary = format!(
        "UMAP(loss={:.4}, iter={}), n={}",
        result.loss, result.n_iter, result.n_obs
    );
    let display = result.to_string();
    let mut model = PluginModel::new("UmapResult", summary).with_display(display);
    model.fit.insert("loss".into(), result.loss);
    model.fit.insert("n_iter".into(), result.n_iter as f64);
    model
        .fit
        .insert("n_neighbors".into(), result.n_neighbors as f64);
    model.fit.insert("min_dist".into(), result.min_dist);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model
        .fit
        .insert("n_features".into(), result.n_features as f64);
    model
        .fit
        .insert("n_components".into(), result.n_components as f64);
    model.extras.insert(
        "embedding".into(),
        PluginValue::Table(matrix_table(&result.embedding, &dim_names)?),
    );
    model.extras.insert(
        "losses".into(),
        PluginValue::float_array(result.losses.clone()),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("loss", PluginValue::Float(result.loss)),
            ("n_iter", PluginValue::Int(result.n_iter as i64)),
            ("n_neighbors", PluginValue::Int(result.n_neighbors as i64)),
            ("min_dist", PluginValue::Float(result.min_dist)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_features", PluginValue::Int(result.n_features as i64)),
            ("n_components", PluginValue::Int(result.n_components as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_biplot(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["x", "type"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "biplot: first argument must be a DataFrame/table",
            ))
        }
    };
    let x_vars = split_feature_list(options, "x", "biplot")?;
    let bp_type = match option_string(options, "type")?.as_deref() {
        Some("form") => greeners::biplot::BiplotType::Form,
        Some("covariance") => greeners::biplot::BiplotType::Covariance,
        _ => greeners::biplot::BiplotType::Symmetric,
    };
    let x_mat = table_column_matrix(table, &x_vars, "biplot")?;
    let result = greeners::biplot::Biplot::fit(&x_mat, bp_type, Some(x_vars))
        .map_err(|error| PluginError::new(error.to_string()))?;
    let dim_names = vec!["dim0".to_string(), "dim1".to_string()];
    let summary = format!(
        "Biplot(type={:?}), n={}, vars={}",
        result.biplot_type, result.n_obs, result.n_vars
    );
    let display = result.to_string();
    let mut model = PluginModel::new("BiplotResult", summary).with_display(display);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model.fit.insert("n_vars".into(), result.n_vars as f64);
    model.extras.insert(
        "scores".into(),
        PluginValue::Table(matrix_table(&result.scores, &dim_names)?),
    );
    model.extras.insert(
        "loadings".into(),
        PluginValue::Table(matrix_table(&result.loadings, &result.variable_names)?),
    );
    model.extras.insert(
        "explained_variance_ratio".into(),
        PluginValue::float_array(result.explained_variance_ratio.to_vec()),
    );
    model.extras.insert(
        "cumulative_variance".into(),
        PluginValue::float_array(result.cumulative_variance.to_vec()),
    );
    model.extras.insert(
        "ascii_biplot".into(),
        PluginValue::Text(result.ascii_biplot.clone()),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            (
                "biplot_type",
                PluginValue::Text(format!("{:?}", result.biplot_type)),
            ),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_vars", PluginValue::Int(result.n_vars as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_pca(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["n"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "pca: first argument must be a DataFrame/table",
            ))
        }
    };
    let var_names = string_list(args.get(1))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("pca: variable list is empty"))?;
    let n = table.num_rows();
    let k = var_names.len();
    let requested = optional_usize_option(options, "n", "pca")?;
    let n_components = match requested {
        Some(value) => value.min(k).min(n - 1),
        None => k.min(n - 1),
    };
    let data = table_column_matrix(table, &var_names, "pca")?;
    let result = greeners::PCA::fit(&data, n_components)
        .map_err(|error| PluginError::new(error.to_string()))?;
    let pc_names: Vec<String> = (0..result.n_components)
        .map(|i| format!("PC{}", i + 1))
        .collect();
    let thick = "═".repeat(62);
    let thin = "─".repeat(62);
    let mut display = String::new();
    display.push_str(&format!("\n{thick}\n"));
    display.push_str(&format!("{:^62}\n", " Principal Component Analysis "));
    display.push_str(&format!("{thin}\n"));
    display.push_str(&format!(" {:>20}  {:>10}\n", "Observations:", result.n_obs));
    display.push_str(&format!(
        " {:>20}  {:>10}\n",
        "Components:", result.n_components
    ));
    display.push_str(&format!(" {:>20}  {:>10}\n", "Variables:", var_names.len()));
    display.push_str(&format!(
        "\n{:^12} {:>12} {:>12} {:>10}\n",
        "Component", "Var Expl.", "% Cum.", "Eigenvalue"
    ));
    display.push_str(&format!("{thin}\n"));
    let mut cum = 0.0;
    for i in 0..result.n_components {
        cum += result.explained_variance_ratio[i];
        display.push_str(&format!(
            " PC{:<9} {:>12.4} {:>12.4} {:>10.4}\n",
            i + 1,
            result.explained_variance_ratio[i],
            cum,
            result.explained_variance[i]
        ));
    }
    display.push_str(&format!("\n{:^62}\n", " Loadings "));
    display.push_str(&format!("{thin}\n"));
    let hdr: String = (0..result.n_components)
        .map(|i| format!(" {:>8}", format!("PC{}", i + 1)))
        .collect();
    display.push_str(&format!("{:<18}{hdr}\n", "Variable"));
    for (j, vname) in var_names.iter().enumerate() {
        let row: String = (0..result.n_components)
            .map(|i| format!(" {:>8.4}", result.loadings[[j, i]]))
            .collect();
        display.push_str(&format!("{:<18}{row}\n", vname));
    }
    display.push_str(&format!("{thick}\n"));
    let summary = format!(
        "PCA(components={}, variables={}, n={})",
        result.n_components,
        var_names.len(),
        result.n_obs
    );
    let mut model = PluginModel::new("PcaResult", summary)
        .with_coefficients(
            pc_names.clone(),
            vec![0.0; result.n_components],
            vec![0.0; result.n_components],
            vec![0.0; result.n_components],
            vec![1.0; result.n_components],
        )
        .with_display(display);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model
        .fit
        .insert("n_components".into(), result.n_components as f64);
    model.extras.insert(
        "var_names".into(),
        PluginValue::List(var_names.iter().cloned().map(PluginValue::Text).collect()),
    );
    model.extras.insert(
        "explained_variance".into(),
        PluginValue::float_array(result.explained_variance.to_vec()),
    );
    model.extras.insert(
        "explained_variance_ratio".into(),
        PluginValue::float_array(result.explained_variance_ratio.to_vec()),
    );
    model.extras.insert(
        "loadings".into(),
        PluginValue::Table(matrix_table(&result.loadings, &pc_names)?),
    );
    model.extras.insert(
        "scores".into(),
        PluginValue::List(
            result
                .scores
                .columns()
                .into_iter()
                .map(|column| PluginValue::float_array(column.to_vec()))
                .collect(),
        ),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_components", PluginValue::Int(result.n_components as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_factor(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["n", "rotation"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "factor: first argument must be a DataFrame/table",
            ))
        }
    };
    let var_names = string_list(args.get(1))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("factor: variable list is empty"))?;
    let k = var_names.len();
    let requested = optional_usize_option(options, "n", "factor")?;
    let n_factors = match requested {
        Some(value) => value.min(k),
        None => k.min(2),
    };
    let rotation = match option_string(options, "rotation")?.as_deref() {
        None | Some("none") => greeners::Rotation::None,
        Some("varimax") => greeners::Rotation::Varimax,
        Some(other) => {
            return Err(PluginError::new(format!(
                "factor: rotation='{other}' unknown — use: none, varimax"
            )))
        }
    };
    let data = table_column_matrix(table, &var_names, "factor")?;
    let result = greeners::FactorAnalysis::fit(&data, n_factors, rotation)
        .map_err(|error| PluginError::new(error.to_string()))?;
    let factor_names: Vec<String> = (0..result.n_factors)
        .map(|i| format!("F{}", i + 1))
        .collect();
    let thick = "═".repeat(62);
    let thin = "─".repeat(62);
    let mut display = String::new();
    display.push_str(&format!("\n{thick}\n"));
    display.push_str(&format!("{:^62}\n", " Factor Analysis (Principal Axis) "));
    display.push_str(&format!("{thin}\n"));
    display.push_str(&format!(" {:>20}  {:>10}\n", "Observations:", result.n_obs));
    display.push_str(&format!(" {:>20}  {:>10}\n", "Factors:", result.n_factors));
    display.push_str(&format!("\n{:^62}\n", " Factor Loadings "));
    display.push_str(&format!("{thin}\n"));
    let hdr: String = (0..result.n_factors)
        .map(|i| format!(" {:>8}", format!("F{}", i + 1)))
        .collect();
    display.push_str(&format!("{:<18}{hdr}  {:>10}\n", "Variable", "Communality"));
    for (j, vname) in var_names.iter().enumerate() {
        let row: String = (0..result.n_factors)
            .map(|i| format!(" {:>8.4}", result.loadings[[j, i]]))
            .collect();
        display.push_str(&format!(
            "{:<18}{row}  {:>10.4}\n",
            vname, result.communalities[j]
        ));
    }
    display.push_str(&format!("\n{:<12} {:>10}\n", "Eigenvalues:", ""));
    for (i, &ev) in result.eigenvalues.iter().enumerate() {
        display.push_str(&format!("  F{:<10} {:>10.4}\n", i + 1, ev));
    }
    display.push_str(&format!("{thick}\n"));
    let summary = format!(
        "Factor Analysis(factors={}, variables={}, n={})",
        result.n_factors,
        var_names.len(),
        result.n_obs
    );
    let mut model = PluginModel::new("FactorResult", summary)
        .with_coefficients(
            factor_names.clone(),
            vec![0.0; result.n_factors],
            vec![0.0; result.n_factors],
            vec![0.0; result.n_factors],
            vec![1.0; result.n_factors],
        )
        .with_display(display);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model
        .fit
        .insert("n_factors".into(), result.n_factors as f64);
    model.extras.insert(
        "var_names".into(),
        PluginValue::List(var_names.iter().cloned().map(PluginValue::Text).collect()),
    );
    model.extras.insert(
        "eigenvalues".into(),
        PluginValue::float_array(result.eigenvalues.to_vec()),
    );
    model.extras.insert(
        "loadings".into(),
        PluginValue::Table(matrix_table(&result.loadings, &factor_names)?),
    );
    model.extras.insert(
        "communalities".into(),
        PluginValue::float_array(result.communalities.to_vec()),
    );
    model.extras.insert(
        "uniquenesses".into(),
        PluginValue::float_array(result.uniquenesses.to_vec()),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_factors", PluginValue::Int(result.n_factors as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_lstm(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["hidden", "seqlen", "lr", "epochs", "forecast"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "lstm: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "var")?
        .as_str()
        .ok_or_else(|| PluginError::new("lstm: variable name must be a string"))?;
    let n_hidden = optional_usize_option(options, "hidden", "lstm")?;
    let seq_len = optional_usize_option(options, "seqlen", "lstm")?;
    let lr = optional_f64_option(options, "lr", "lstm")?;
    let n_epochs = optional_usize_option(options, "epochs", "lstm")?;
    let n_forecast = optional_usize_option(options, "forecast", "lstm")?;
    let y = Array1::from(column_f64(table, y_name)?);
    let result = greeners::lstm::LSTM::fit(&y, n_hidden, seq_len, lr, n_epochs, n_forecast)
        .map_err(|error| PluginError::new(error.to_string()))?;
    let summary = format!(
        "LSTM(hidden={}, seqlen={}, epochs={}), n={}, R2={:.4}",
        result.n_hidden, result.seq_len, result.n_epochs, result.n_obs, result.r_squared
    );
    let display = result.to_string();
    let mut model = PluginModel::new("LstmResult", summary).with_display(display);
    model.fit.insert("final_hidden".into(), result.final_hidden);
    model.fit.insert("final_cell".into(), result.final_cell);
    model.fit.insert("n_hidden".into(), result.n_hidden as f64);
    model.fit.insert("seq_len".into(), result.seq_len as f64);
    model
        .fit
        .insert("learning_rate".into(), result.learning_rate);
    model.fit.insert("n_epochs".into(), result.n_epochs as f64);
    model.fit.insert("mse".into(), result.mse);
    model.fit.insert("r_squared".into(), result.r_squared);
    model
        .fit
        .insert("n_samples".into(), result.n_samples as f64);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model.extras.insert(
        "fitted".into(),
        PluginValue::float_array(result.fitted.to_vec()),
    );
    model.extras.insert(
        "forecast".into(),
        PluginValue::float_array(result.forecast.to_vec()),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("final_hidden", PluginValue::Float(result.final_hidden)),
            ("final_cell", PluginValue::Float(result.final_cell)),
            ("n_hidden", PluginValue::Int(result.n_hidden as i64)),
            ("seq_len", PluginValue::Int(result.seq_len as i64)),
            ("learning_rate", PluginValue::Float(result.learning_rate)),
            ("n_epochs", PluginValue::Int(result.n_epochs as i64)),
            ("mse", PluginValue::Float(result.mse)),
            ("r_squared", PluginValue::Float(result.r_squared)),
            ("n_samples", PluginValue::Int(result.n_samples as i64)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_causalforest(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["trees", "depth"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "causalforest: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("causalforest: y column must be a string"))?;
    let t_name = arg(args, 2, "treatment")?
        .as_str()
        .ok_or_else(|| PluginError::new("causalforest: treatment column must be a string"))?;
    let x_names = string_list(args.get(3))?.unwrap_or_default();
    let n_trees = optional_usize_option(options, "trees", "causalforest")?;
    let max_depth = optional_usize_option(options, "depth", "causalforest")?;
    let y = Array1::from(column_f64(table, y_name)?);
    let t = column_bool_like(table, t_name, "causalforest")?;
    let x = table_column_matrix(table, &x_names, "causalforest")?;
    let result =
        greeners::causal_forest::CausalForest::fit(&y, &t, &x, n_trees, max_depth, Some(x_names))
            .map_err(|error| PluginError::new(error.to_string()))?;
    let summary = format!(
        "CausalForest(ate={:.4}, se={:.4}), n={}",
        result.ate, result.ate_se, result.n_obs
    );
    let display = result.to_string();
    let mut model = PluginModel::new("CausalForestResult", summary).with_display(display);
    model.fit.insert("ate".into(), result.ate);
    model.fit.insert("ate_se".into(), result.ate_se);
    model
        .fit
        .insert("heterogeneity".into(), result.heterogeneity);
    model.fit.insert("n_trees".into(), result.n_trees as f64);
    model
        .fit
        .insert("max_depth".into(), result.max_depth as f64);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model
        .fit
        .insert("n_features".into(), result.n_features as f64);
    model.extras.insert(
        "treatment_effects".into(),
        PluginValue::float_array(result.treatment_effects.to_vec()),
    );
    model.extras.insert(
        "feature_importance".into(),
        PluginValue::Table(feature_importance_table(
            &result.variable_names,
            result.feature_importance.as_slice().unwrap_or(&[]),
        )?),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("ate", PluginValue::Float(result.ate)),
            ("ate_se", PluginValue::Float(result.ate_se)),
            (
                "ate_ci",
                PluginValue::List(vec![
                    PluginValue::Float(result.ate_ci[0]),
                    PluginValue::Float(result.ate_ci[1]),
                ]),
            ),
            ("heterogeneity", PluginValue::Float(result.heterogeneity)),
            ("n_trees", PluginValue::Int(result.n_trees as i64)),
            ("max_depth", PluginValue::Int(result.max_depth as i64)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_features", PluginValue::Int(result.n_features as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_grf(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["trees", "depth"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "grf: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("grf: y column must be a string"))?;
    let t_name = arg(args, 2, "treatment")?
        .as_str()
        .ok_or_else(|| PluginError::new("grf: treatment column must be a string"))?;
    let x_names = string_list(args.get(3))?.unwrap_or_default();
    let n_trees = optional_usize_option(options, "trees", "grf")?;
    let max_depth = optional_usize_option(options, "depth", "grf")?;
    let y = Array1::from(column_f64(table, y_name)?);
    let t = column_bool_like(table, t_name, "grf")?;
    let x = table_column_matrix(table, &x_names, "grf")?;
    let result = greeners::grf::GRF::fit(&y, &t, &x, n_trees, max_depth, Some(x_names))
        .map_err(|error| PluginError::new(error.to_string()))?;
    let summary = format!(
        "GRF(ate={:.4}, se={:.4}), n={}",
        result.ate, result.ate_se, result.n_obs
    );
    let display = result.to_string();
    let mut model = PluginModel::new("GrfResult", summary).with_display(display);
    model.fit.insert("ate".into(), result.ate);
    model.fit.insert("ate_se".into(), result.ate_se);
    model
        .fit
        .insert("heterogeneity".into(), result.heterogeneity);
    model.fit.insert("n_trees".into(), result.n_trees as f64);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model
        .fit
        .insert("n_features".into(), result.n_features as f64);
    model.extras.insert(
        "cate".into(),
        PluginValue::float_array(result.cate.to_vec()),
    );
    model.extras.insert(
        "propensity".into(),
        PluginValue::float_array(result.propensity.to_vec()),
    );
    model.extras.insert(
        "outcome_reg".into(),
        PluginValue::float_array(result.outcome_reg.to_vec()),
    );
    model.extras.insert(
        "feature_importance".into(),
        PluginValue::Table(feature_importance_table(
            &result.variable_names,
            result.feature_importance.as_slice().unwrap_or(&[]),
        )?),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("ate", PluginValue::Float(result.ate)),
            ("ate_se", PluginValue::Float(result.ate_se)),
            (
                "ate_ci",
                PluginValue::List(vec![
                    PluginValue::Float(result.ate_ci[0]),
                    PluginValue::Float(result.ate_ci[1]),
                ]),
            ),
            ("heterogeneity", PluginValue::Float(result.heterogeneity)),
            ("n_trees", PluginValue::Int(result.n_trees as i64)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_features", PluginValue::Int(result.n_features as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_conformal(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["alpha", "calib", "terms"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "conformal: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("conformal: y column must be a string"))?;
    let x_names = string_list(args.get(2))?.unwrap_or_default();
    let mut design_options = BTreeMap::new();
    if let Some(terms) = options.get("terms") {
        design_options.insert("terms".to_string(), terms.clone());
    }
    let x_value = PluginValue::List(x_names.iter().cloned().map(PluginValue::Text).collect());
    let (y, x, _display_terms) = build_table_design(
        table,
        y_name,
        Some(&x_value),
        &design_options,
        true,
        "const",
        "conformal",
    )?;
    let alpha = optional_f64_option(options, "alpha", "conformal")?;
    let calib_frac = optional_f64_option(options, "calib", "conformal")?;
    let result =
        greeners::conformal::ConformalPrediction::fit(&y, &x, &x, alpha, calib_frac, Some(x_names))
            .map_err(|error| PluginError::new(error.to_string()))?;
    let summary = format!(
        "Conformal(alpha={:.4}, coverage={:.4}), n={}",
        result.alpha, result.coverage, result.n_test
    );
    let display = result.to_string();
    let mut model = PluginModel::new("ConformalResult", summary).with_display(display);
    model.fit.insert("quantile".into(), result.quantile);
    model.fit.insert("alpha".into(), result.alpha);
    model.fit.insert("coverage".into(), result.coverage);
    model.fit.insert("n_train".into(), result.n_train as f64);
    model.fit.insert("n_calib".into(), result.n_calib as f64);
    model.fit.insert("n_test".into(), result.n_test as f64);
    model
        .fit
        .insert("empirical_coverage".into(), result.empirical_coverage);
    model.extras.insert(
        "predictions".into(),
        PluginValue::float_array(result.predictions.to_vec()),
    );
    model.extras.insert(
        "lower".into(),
        PluginValue::float_array(result.lower.to_vec()),
    );
    model.extras.insert(
        "upper".into(),
        PluginValue::float_array(result.upper.to_vec()),
    );
    model.extras.insert(
        "scores".into(),
        PluginValue::float_array(result.scores.clone()),
    );
    model.extras.insert(
        "coefficients".into(),
        PluginValue::Table(coefficients_table_plugin(
            &result.variable_names,
            result.coefficients.as_slice().unwrap_or(&[]),
        )?),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("quantile", PluginValue::Float(result.quantile)),
            ("alpha", PluginValue::Float(result.alpha)),
            ("coverage", PluginValue::Float(result.coverage)),
            ("n_train", PluginValue::Int(result.n_train as i64)),
            ("n_calib", PluginValue::Int(result.n_calib as i64)),
            ("n_test", PluginValue::Int(result.n_test as i64)),
            (
                "empirical_coverage",
                PluginValue::Float(result.empirical_coverage),
            ),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_transformer(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["d_model", "seqlen", "lr", "epochs", "forecast"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "transformer: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "var")?
        .as_str()
        .ok_or_else(|| PluginError::new("transformer: variable name must be a string"))?;
    let d_model = optional_usize_option(options, "d_model", "transformer")?;
    let seq_len = optional_usize_option(options, "seqlen", "transformer")?;
    let lr = optional_f64_option(options, "lr", "transformer")?;
    let n_epochs = optional_usize_option(options, "epochs", "transformer")?;
    let n_forecast = optional_usize_option(options, "forecast", "transformer")?;
    let y = Array1::from(column_f64(table, y_name)?);
    let result =
        greeners::transformer::Transformer::fit(&y, d_model, seq_len, lr, n_epochs, n_forecast)
            .map_err(|error| PluginError::new(error.to_string()))?;
    let summary = format!(
        "Transformer(d_model={}, seqlen={}, epochs={}), n={}, R2={:.4}",
        result.d_model, result.seq_len, result.n_epochs, result.n_obs, result.r_squared
    );
    let display = result.to_string();
    let mut model = PluginModel::new("TransformerResult", summary).with_display(display);
    model.fit.insert("n_heads".into(), result.n_heads as f64);
    model.fit.insert("d_model".into(), result.d_model as f64);
    model.fit.insert("seq_len".into(), result.seq_len as f64);
    model
        .fit
        .insert("learning_rate".into(), result.learning_rate);
    model.fit.insert("n_epochs".into(), result.n_epochs as f64);
    model.fit.insert("mse".into(), result.mse);
    model.fit.insert("r_squared".into(), result.r_squared);
    model
        .fit
        .insert("n_samples".into(), result.n_samples as f64);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model.extras.insert(
        "fitted".into(),
        PluginValue::float_array(result.fitted.to_vec()),
    );
    model.extras.insert(
        "forecast".into(),
        PluginValue::float_array(result.forecast.to_vec()),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("n_heads", PluginValue::Int(result.n_heads as i64)),
            ("d_model", PluginValue::Int(result.d_model as i64)),
            ("seq_len", PluginValue::Int(result.seq_len as i64)),
            ("learning_rate", PluginValue::Float(result.learning_rate)),
            ("n_epochs", PluginValue::Int(result.n_epochs as i64)),
            ("mse", PluginValue::Float(result.mse)),
            ("r_squared", PluginValue::Float(result.r_squared)),
            ("n_samples", PluginValue::Int(result.n_samples as i64)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_dr_learner(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["folds"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "dr_learner: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("dr_learner: y column must be a string"))?;
    let t_name = arg(args, 2, "treatment")?
        .as_str()
        .ok_or_else(|| PluginError::new("dr_learner: treatment column must be a string"))?;
    let x_names = string_list(args.get(3))?.unwrap_or_default();
    let n_folds = optional_usize_option(options, "folds", "dr_learner")?;
    let y = Array1::from(column_f64(table, y_name)?);
    let t = column_bool_like(table, t_name, "dr_learner")?;
    let x = table_column_matrix(table, &x_names, "dr_learner")?;
    let result = greeners::dr_learner::DRLearner::fit(&y, &t, &x, n_folds, Some(x_names))
        .map_err(|error| PluginError::new(error.to_string()))?;
    let summary = format!(
        "DRLearner(ate={:.4}, se={:.4}), n={}",
        result.ate, result.ate_se, result.n_obs
    );
    let display = result.to_string();
    let mut model = PluginModel::new("DrLearnerResult", summary).with_display(display);
    model.fit.insert("ate".into(), result.ate);
    model.fit.insert("ate_se".into(), result.ate_se);
    model.fit.insert("n_folds".into(), result.n_folds as f64);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model
        .fit
        .insert("n_features".into(), result.n_features as f64);
    model.extras.insert(
        "cate".into(),
        PluginValue::float_array(result.cate.to_vec()),
    );
    model.extras.insert(
        "propensity".into(),
        PluginValue::float_array(result.propensity.to_vec()),
    );
    model.extras.insert(
        "outcome_reg".into(),
        PluginValue::float_array(result.outcome_reg.to_vec()),
    );
    model.extras.insert(
        "cate_coefficients".into(),
        PluginValue::Table(coefficients_table_plugin(
            &result.variable_names,
            result.cate_coefficients.as_slice().unwrap_or(&[]),
        )?),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("ate", PluginValue::Float(result.ate)),
            ("ate_se", PluginValue::Float(result.ate_se)),
            (
                "ate_ci",
                PluginValue::List(vec![
                    PluginValue::Float(result.ate_ci[0]),
                    PluginValue::Float(result.ate_ci[1]),
                ]),
            ),
            ("n_folds", PluginValue::Int(result.n_folds as i64)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_features", PluginValue::Int(result.n_features as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_tmle(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &[])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "tmle: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("tmle: y column must be a string"))?;
    let t_name = arg(args, 2, "treatment")?
        .as_str()
        .ok_or_else(|| PluginError::new("tmle: treatment column must be a string"))?;
    let w_names = string_list(args.get(3))?.unwrap_or_default();
    let y = Array1::from(column_f64(table, y_name)?);
    let t = column_bool_like(table, t_name, "tmle")?;
    let w = table_column_matrix(table, &w_names, "tmle")?;
    let result = greeners::tmle::TMLE::fit(&y, &t, &w)
        .map_err(|error| PluginError::new(error.to_string()))?;
    let summary = format!(
        "TMLE(ate={:.4}, se={:.4}, p={:.4}), n={}",
        result.ate, result.se, result.p_value, result.n_obs
    );
    let display = result.to_string();
    let mut model = PluginModel::new("TmleResult", summary).with_display(display);
    model.fit.insert("ate".into(), result.ate);
    model.fit.insert("se".into(), result.se);
    model.fit.insert("t_stat".into(), result.t_stat);
    model.fit.insert("p_value".into(), result.p_value);
    model.fit.insert("epsilon".into(), result.epsilon);
    model.fit.insert("initial_ate".into(), result.initial_ate);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model
        .fit
        .insert("n_confounders".into(), result.n_confounders as f64);
    model.extras.insert(
        "propensity".into(),
        PluginValue::float_array(result.propensity.to_vec()),
    );
    model.extras.insert(
        "initial_q".into(),
        PluginValue::float_array(result.initial_q.to_vec()),
    );
    model.extras.insert(
        "targeted_q".into(),
        PluginValue::float_array(result.targeted_q.to_vec()),
    );
    model.extras.insert(
        "clever_covariate".into(),
        PluginValue::float_array(result.clever_covariate.to_vec()),
    );
    model
        .extras
        .insert("eif".into(), PluginValue::float_array(result.eif.to_vec()));
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("ate", PluginValue::Float(result.ate)),
            ("se", PluginValue::Float(result.se)),
            ("t_stat", PluginValue::Float(result.t_stat)),
            ("p_value", PluginValue::Float(result.p_value)),
            (
                "ci",
                PluginValue::List(vec![
                    PluginValue::Float(result.ci[0]),
                    PluginValue::Float(result.ci[1]),
                ]),
            ),
            ("epsilon", PluginValue::Float(result.epsilon)),
            ("initial_ate", PluginValue::Float(result.initial_ate)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            (
                "n_confounders",
                PluginValue::Int(result.n_confounders as i64),
            ),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_orf(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["trees", "depth"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "orf: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("orf: y column must be a string"))?;
    let t_name = arg(args, 2, "treatment")?
        .as_str()
        .ok_or_else(|| PluginError::new("orf: treatment column must be a string"))?;
    let x_names = string_list(args.get(3))?.unwrap_or_default();
    let w_names = string_list(args.get(4))?.unwrap_or_default();
    let n_trees = optional_usize_option(options, "trees", "orf")?;
    let max_depth = optional_usize_option(options, "depth", "orf")?;
    let y = Array1::from(column_f64(table, y_name)?);
    let t = column_bool_like(table, t_name, "orf")?;
    let x = table_column_matrix(table, &x_names, "orf")?;
    let w = table_column_matrix(table, &w_names, "orf")?;
    let result = greeners::orthogonal_forest::OrthogonalForest::fit(
        &y,
        &t,
        &x,
        &w,
        n_trees,
        max_depth,
        Some(x_names),
    )
    .map_err(|error| PluginError::new(error.to_string()))?;
    let summary = format!(
        "ORF(ate={:.4}, se={:.4}), n={}",
        result.ate, result.ate_se, result.n_obs
    );
    let display = result.to_string();
    let mut model = PluginModel::new("OrfResult", summary).with_display(display);
    model.fit.insert("ate".into(), result.ate);
    model.fit.insert("ate_se".into(), result.ate_se);
    model.fit.insert("n_trees".into(), result.n_trees as f64);
    model
        .fit
        .insert("max_depth".into(), result.max_depth as f64);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model
        .fit
        .insert("n_features".into(), result.n_features as f64);
    model.extras.insert(
        "cate".into(),
        PluginValue::float_array(result.cate.to_vec()),
    );
    model.extras.insert(
        "feature_importance".into(),
        PluginValue::Table(feature_importance_table(
            &result.feature_names,
            result.feature_importance.as_slice().unwrap_or(&[]),
        )?),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("ate", PluginValue::Float(result.ate)),
            ("ate_se", PluginValue::Float(result.ate_se)),
            (
                "ate_ci",
                PluginValue::List(vec![
                    PluginValue::Float(result.ate_ci[0]),
                    PluginValue::Float(result.ate_ci[1]),
                ]),
            ),
            ("n_trees", PluginValue::Int(result.n_trees as i64)),
            ("max_depth", PluginValue::Int(result.max_depth as i64)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_features", PluginValue::Int(result.n_features as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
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

fn handle_rf(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["trees", "depth", "terms"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "rf: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("rf: y column must be a string"))?;
    let x_names = string_list(args.get(2))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("rf: regressor list is empty"))?;
    let n_trees = parse_nonneg_option(options, "trees", 100, "rf")?;
    let max_depth = parse_nonneg_option(options, "depth", 10, "rf")?;
    let mut design_options = BTreeMap::new();
    if let Some(terms) = options.get("terms") {
        design_options.insert("terms".to_string(), terms.clone());
    }
    let x_value = PluginValue::List(x_names.iter().cloned().map(PluginValue::Text).collect());
    let (y, x, _display_terms) = build_table_design(
        table,
        y_name,
        Some(&x_value),
        &design_options,
        false,
        "",
        "rf",
    )?;
    let result =
        greeners::random_forest::RandomForest::fit(&y, &x, n_trees, max_depth, Some(x_names))
            .map_err(|error| PluginError::new(error.to_string()))?;
    let summary = format!(
        "RandomForest(trees={}, depth={}), n={}, R2={:.4}",
        result.n_trees, result.max_depth, result.n_obs, result.r_squared
    );
    let display = result.to_string();
    let mut model = PluginModel::new("RandomForestResult", summary).with_display(display);
    model
        .fit
        .insert("oob_r_squared".into(), result.oob_r_squared);
    model.fit.insert("r_squared".into(), result.r_squared);
    model.fit.insert("mse".into(), result.mse);
    model.fit.insert("n_trees".into(), result.n_trees as f64);
    model
        .fit
        .insert("max_depth".into(), result.max_depth as f64);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model
        .fit
        .insert("n_features".into(), result.n_features as f64);
    model.extras.insert(
        "fitted".into(),
        PluginValue::float_array(result.fitted.to_vec()),
    );
    model.extras.insert(
        "oob_predictions".into(),
        PluginValue::float_array(result.oob_predictions.to_vec()),
    );
    model.extras.insert(
        "feature_importance".into(),
        PluginValue::Table(feature_importance_table(
            &result.variable_names,
            result.feature_importance.as_slice().unwrap_or(&[]),
        )?),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("oob_r_squared", PluginValue::Float(result.oob_r_squared)),
            ("r_squared", PluginValue::Float(result.r_squared)),
            ("mse", PluginValue::Float(result.mse)),
            ("n_trees", PluginValue::Int(result.n_trees as i64)),
            ("max_depth", PluginValue::Int(result.max_depth as i64)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_features", PluginValue::Int(result.n_features as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_gbm(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["trees", "lr", "depth", "subsample", "terms"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "gbm: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("gbm: y column must be a string"))?;
    let x_names = string_list(args.get(2))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("gbm: regressor list is empty"))?;
    let n_trees = parse_nonneg_option(options, "trees", 100, "gbm")?;
    let lr = optional_f64_option(options, "lr", "gbm")?;
    let max_depth = optional_usize_option(options, "depth", "gbm")?;
    let subsample = optional_f64_option(options, "subsample", "gbm")?;
    let mut design_options = BTreeMap::new();
    if let Some(terms) = options.get("terms") {
        design_options.insert("terms".to_string(), terms.clone());
    }
    let x_value = PluginValue::List(x_names.iter().cloned().map(PluginValue::Text).collect());
    let (y, x, _display_terms) = build_table_design(
        table,
        y_name,
        Some(&x_value),
        &design_options,
        true,
        "const",
        "gbm",
    )?;
    let result = greeners::gradient_boosting::GradientBoosting::fit(
        &y,
        &x,
        n_trees,
        lr,
        max_depth,
        subsample,
        Some(x_names),
    )
    .map_err(|error| PluginError::new(error.to_string()))?;
    let summary = format!(
        "GradientBoosting(trees={}, depth={}), n={}, R2={:.4}",
        result.n_trees, result.max_depth, result.n_obs, result.r_squared
    );
    let display = result.to_string();
    let mut model = PluginModel::new("GradientBoostingResult", summary).with_display(display);
    model.fit.insert("init_value".into(), result.init_value);
    model
        .fit
        .insert("learning_rate".into(), result.learning_rate);
    model.fit.insert("r_squared".into(), result.r_squared);
    model.fit.insert("mse".into(), result.mse);
    model.fit.insert("n_trees".into(), result.n_trees as f64);
    model
        .fit
        .insert("max_depth".into(), result.max_depth as f64);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model
        .fit
        .insert("n_features".into(), result.n_features as f64);
    model.extras.insert(
        "fitted".into(),
        PluginValue::float_array(result.fitted.to_vec()),
    );
    model.extras.insert(
        "feature_importance".into(),
        PluginValue::Table(feature_importance_table(
            &result.variable_names,
            result.feature_importance.as_slice().unwrap_or(&[]),
        )?),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("init_value", PluginValue::Float(result.init_value)),
            ("learning_rate", PluginValue::Float(result.learning_rate)),
            ("r_squared", PluginValue::Float(result.r_squared)),
            ("mse", PluginValue::Float(result.mse)),
            ("n_trees", PluginValue::Int(result.n_trees as i64)),
            ("max_depth", PluginValue::Int(result.max_depth as i64)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_features", PluginValue::Int(result.n_features as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_mlp(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["hidden", "lr", "epochs", "terms"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "mlp: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("mlp: y column must be a string"))?;
    let x_names = string_list(args.get(2))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("mlp: regressor list is empty"))?;
    let n_hidden = parse_nonneg_option(options, "hidden", 10, "mlp")?;
    let lr = optional_f64_option(options, "lr", "mlp")?;
    let n_epochs = optional_usize_option(options, "epochs", "mlp")?;
    let mut design_options = BTreeMap::new();
    if let Some(terms) = options.get("terms") {
        design_options.insert("terms".to_string(), terms.clone());
    }
    let x_value = PluginValue::List(x_names.iter().cloned().map(PluginValue::Text).collect());
    let (y, x, _display_terms) = build_table_design(
        table,
        y_name,
        Some(&x_value),
        &design_options,
        true,
        "const",
        "mlp",
    )?;
    let result = greeners::mlp::MLP::fit(&y, &x, n_hidden, lr, n_epochs, Some(x_names))
        .map_err(|error| PluginError::new(error.to_string()))?;
    let summary = format!(
        "MLP(hidden={}, epochs={}), n={}, R2={:.4}",
        result.n_hidden, result.n_epochs, result.n_obs, result.r_squared
    );
    let display = result.to_string();
    let mut model = PluginModel::new("MlpResult", summary).with_display(display);
    model.fit.insert("b2".into(), result.b2);
    model.fit.insert("n_hidden".into(), result.n_hidden as f64);
    model
        .fit
        .insert("learning_rate".into(), result.learning_rate);
    model.fit.insert("n_epochs".into(), result.n_epochs as f64);
    model.fit.insert("final_mse".into(), result.final_mse);
    model.fit.insert("r_squared".into(), result.r_squared);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model
        .fit
        .insert("n_features".into(), result.n_features as f64);
    model.extras.insert(
        "fitted".into(),
        PluginValue::float_array(result.fitted.to_vec()),
    );
    model.extras.insert(
        "w1".into(),
        PluginValue::Table(matrix_table_auto(&result.w1, "col")?),
    );
    model
        .extras
        .insert("b1".into(), PluginValue::float_array(result.b1.to_vec()));
    model.extras.insert(
        "w2".into(),
        PluginValue::Table(matrix_table_auto(&result.w2, "col")?),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("b2", PluginValue::Float(result.b2)),
            ("n_hidden", PluginValue::Int(result.n_hidden as i64)),
            ("learning_rate", PluginValue::Float(result.learning_rate)),
            ("n_epochs", PluginValue::Int(result.n_epochs as i64)),
            ("final_mse", PluginValue::Float(result.final_mse)),
            ("r_squared", PluginValue::Float(result.r_squared)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_features", PluginValue::Int(result.n_features as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_qrf(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["quantiles", "trees", "depth", "terms"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "qrf: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("qrf: y column must be a string"))?;
    let x_names = string_list(args.get(2))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("qrf: regressor list is empty"))?;
    let quantiles_str =
        option_string(options, "quantiles")?.unwrap_or_else(|| "0.1,0.5,0.9".to_string());
    let quantiles: Vec<f64> = quantiles_str
        .split(',')
        .filter_map(|s| s.trim().parse::<f64>().ok())
        .filter(|q| *q > 0.0 && *q < 1.0)
        .collect();
    if quantiles.is_empty() {
        return Err(PluginError::new(
            "qrf: quantiles must be comma-separated values in (0,1)",
        ));
    }
    let n_trees = parse_nonneg_option(options, "trees", 100, "qrf")?;
    let max_depth = parse_nonneg_option(options, "depth", 10, "qrf")?;
    let mut design_options = BTreeMap::new();
    if let Some(terms) = options.get("terms") {
        design_options.insert("terms".to_string(), terms.clone());
    }
    let x_value = PluginValue::List(x_names.iter().cloned().map(PluginValue::Text).collect());
    let (y, x, _display_terms) = build_table_design(
        table,
        y_name,
        Some(&x_value),
        &design_options,
        true,
        "const",
        "qrf",
    )?;
    let result = greeners::qrf::QRF::fit(&y, &x, quantiles, n_trees, max_depth, Some(x_names))
        .map_err(|error| PluginError::new(error.to_string()))?;
    let quantile_names: Vec<String> = result.quantiles.iter().map(|&q| format!("q_{q}")).collect();
    let summary = format!(
        "QRF(trees={}, depth={}), n={}, oob_R2={:.4}",
        result.n_trees, result.max_depth, result.n_obs, result.oob_r_squared
    );
    let display = result.to_string();
    let mut model = PluginModel::new("QrfResult", summary).with_display(display);
    model
        .fit
        .insert("oob_r_squared".into(), result.oob_r_squared);
    model.fit.insert("n_trees".into(), result.n_trees as f64);
    model
        .fit
        .insert("max_depth".into(), result.max_depth as f64);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model
        .fit
        .insert("n_features".into(), result.n_features as f64);
    model.extras.insert(
        "quantile_predictions".into(),
        PluginValue::Table(matrix_table(&result.quantile_predictions, &quantile_names)?),
    );
    model.extras.insert(
        "feature_importance".into(),
        PluginValue::Table(feature_importance_table(
            &result.variable_names,
            result.feature_importance.as_slice().unwrap_or(&[]),
        )?),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            (
                "quantiles",
                PluginValue::List(
                    result
                        .quantiles
                        .iter()
                        .map(|&q| PluginValue::Float(q))
                        .collect(),
                ),
            ),
            ("oob_r_squared", PluginValue::Float(result.oob_r_squared)),
            ("n_trees", PluginValue::Int(result.n_trees as i64)),
            ("max_depth", PluginValue::Int(result.max_depth as i64)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_features", PluginValue::Int(result.n_features as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_xgboost(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &[
            "trees",
            "lr",
            "depth",
            "lambda",
            "alpha",
            "gamma",
            "subsample",
            "colsample",
            "terms",
        ],
    )?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "xgboost: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("xgboost: y column must be a string"))?;
    let x_names = string_list(args.get(2))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("xgboost: regressor list is empty"))?;
    let n_trees = parse_nonneg_option(options, "trees", 100, "xgboost")?;
    let lr = optional_f64_option(options, "lr", "xgboost")?;
    let max_depth = optional_usize_option(options, "depth", "xgboost")?;
    let lambda = optional_f64_option(options, "lambda", "xgboost")?;
    let alpha = optional_f64_option(options, "alpha", "xgboost")?;
    let gamma = optional_f64_option(options, "gamma", "xgboost")?;
    let subsample = optional_f64_option(options, "subsample", "xgboost")?;
    let colsample = optional_f64_option(options, "colsample", "xgboost")?;
    let mut design_options = BTreeMap::new();
    if let Some(terms) = options.get("terms") {
        design_options.insert("terms".to_string(), terms.clone());
    }
    let x_value = PluginValue::List(x_names.iter().cloned().map(PluginValue::Text).collect());
    let (y, x, _display_terms) = build_table_design(
        table,
        y_name,
        Some(&x_value),
        &design_options,
        true,
        "const",
        "xgboost",
    )?;
    let result = greeners::xgboost::XGBoost::fit(
        &y,
        &x,
        n_trees,
        lr,
        max_depth,
        lambda,
        alpha,
        gamma,
        subsample,
        colsample,
        Some(x_names),
    )
    .map_err(|error| PluginError::new(error.to_string()))?;
    let summary = format!(
        "XGBoost(trees={}, depth={}), n={}, R2={:.4}",
        result.n_trees, result.max_depth, result.n_obs, result.r_squared
    );
    let display = result.to_string();
    let mut model = PluginModel::new("XgboostResult", summary).with_display(display);
    model.fit.insert("init_value".into(), result.init_value);
    model
        .fit
        .insert("learning_rate".into(), result.learning_rate);
    model.fit.insert("lambda".into(), result.lambda);
    model.fit.insert("alpha".into(), result.alpha);
    model.fit.insert("gamma".into(), result.gamma);
    model.fit.insert("r_squared".into(), result.r_squared);
    model.fit.insert("mse".into(), result.mse);
    model.fit.insert("n_trees".into(), result.n_trees as f64);
    model
        .fit
        .insert("max_depth".into(), result.max_depth as f64);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model
        .fit
        .insert("n_features".into(), result.n_features as f64);
    model.extras.insert(
        "fitted".into(),
        PluginValue::float_array(result.fitted.to_vec()),
    );
    model.extras.insert(
        "feature_importance".into(),
        PluginValue::Table(feature_importance_table(
            &result.variable_names,
            result.feature_importance.as_slice().unwrap_or(&[]),
        )?),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("init_value", PluginValue::Float(result.init_value)),
            ("learning_rate", PluginValue::Float(result.learning_rate)),
            ("lambda", PluginValue::Float(result.lambda)),
            ("alpha", PluginValue::Float(result.alpha)),
            ("gamma", PluginValue::Float(result.gamma)),
            ("r_squared", PluginValue::Float(result.r_squared)),
            ("mse", PluginValue::Float(result.mse)),
            ("n_trees", PluginValue::Int(result.n_trees as i64)),
            ("max_depth", PluginValue::Int(result.max_depth as i64)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_features", PluginValue::Int(result.n_features as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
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

fn handle_adf(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["lags"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "adf: first argument must be a DataFrame/table",
            ))
        }
    };
    let var_name = arg(args, 1, "var")?
        .as_str()
        .ok_or_else(|| PluginError::new("adf: variable name must be a string"))?;
    let max_lags = optional_lags(options, "adf")?;
    let series = Array1::from(column_f64(table, var_name)?);
    let r = greeners::TimeSeries::adf(&series, max_lags)
        .map_err(|error| PluginError::new(error.to_string()))?;
    let mut display = String::new();
    display.push_str(&format!("\n{:=^60}\n", " Augmented Dickey-Fuller Test "));
    display.push_str(&format!(
        "  Variable: {var_name}   Lags used: {}\n",
        r.lags_used
    ));
    display.push_str("  H₀: series has a unit root (non-stationary)\n");
    display.push_str(&format!("  Test statistic:  {:>10.4}\n", r.test_statistic));
    if let Some(p) = r.p_value {
        display.push_str(&format!("  p-value:         {:>10.4}\n", p));
    }
    let (cv1, cv5, cv10) = r.critical_values;
    display.push_str(&format!(
        "  Critical values:  1%={cv1:.3}  5%={cv5:.3}  10%={cv10:.3}\n"
    ));
    display.push_str(&format!(
        "  Conclusion: {}\n",
        if r.is_stationary {
            "REJECT H₀ — stationary"
        } else {
            "Does not reject H₀ — unit root present"
        }
    ));
    let summary = format!(
        "ADF test: stat={:.4}, lags={}, stationary={}",
        r.test_statistic, r.lags_used, r.is_stationary
    );
    let mut model = PluginModel::new("ADFTestResult", summary).with_display(display);
    model.fit.insert("statistic".into(), r.test_statistic);
    if let Some(p) = r.p_value {
        model.fit.insert("p_value".into(), p);
    }
    model.fit.insert("cv_1pct".into(), cv1);
    model.fit.insert("cv_5pct".into(), cv5);
    model.fit.insert("cv_10pct".into(), cv10);
    model.fit.insert("lags_used".into(), r.lags_used as f64);
    model.fit.insert("n_obs".into(), r.n_obs as f64);
    model
        .extras
        .insert("variable".into(), PluginValue::Text(var_name.to_string()));
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("statistic", PluginValue::Float(r.test_statistic)),
            (
                "p_value",
                match r.p_value {
                    Some(p) => PluginValue::Float(p),
                    None => PluginValue::Nil,
                },
            ),
            ("cv_1pct", PluginValue::Float(cv1)),
            ("cv_5pct", PluginValue::Float(cv5)),
            ("cv_10pct", PluginValue::Float(cv10)),
            ("is_stationary", PluginValue::Bool(r.is_stationary)),
            ("lags_used", PluginValue::Int(r.lags_used as i64)),
            ("n_obs", PluginValue::Int(r.n_obs as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_kpss(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["lags", "regression"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "kpss: first argument must be a DataFrame/table",
            ))
        }
    };
    let var_name = arg(args, 1, "var")?
        .as_str()
        .ok_or_else(|| PluginError::new("kpss: variable name must be a string"))?;
    let regression = option_string(options, "regression")?.unwrap_or_else(|| "c".to_string());
    let max_lags = optional_lags(options, "kpss")?;
    let series = Array1::from(column_f64(table, var_name)?);
    let r = greeners::TimeSeries::kpss(&series, &regression, max_lags)
        .map_err(|error| PluginError::new(error.to_string()))?;
    let mut display = String::new();
    display.push_str(&format!("\n{:=^60}\n", " KPSS Test "));
    display.push_str(&format!(
        "  Variable: {var_name}   Regression: {}   Lags: {}\n",
        r.regression, r.lags_used
    ));
    display.push_str("  H₀: series is stationary\n");
    display.push_str(&format!("  Test statistic:  {:>10.4}\n", r.test_statistic));
    let (cv10, cv5, cv25, cv1) = r.critical_values;
    display.push_str(&format!(
        "  Critical values:  10%={cv10:.3}  5%={cv5:.3}  2.5%={cv25:.3}  1%={cv1:.3}\n"
    ));
    display.push_str(&format!(
        "  Conclusion: {}\n",
        if r.is_stationary {
            "Does not reject H₀ — stationary"
        } else {
            "REJECT H₀ — non-stationary"
        }
    ));
    let summary = format!(
        "KPSS test: stat={:.4}, regression={}, lags={}, stationary={}",
        r.test_statistic, r.regression, r.lags_used, r.is_stationary
    );
    let mut model = PluginModel::new("KPSSTestResult", summary).with_display(display);
    model.fit.insert("statistic".into(), r.test_statistic);
    model.fit.insert("cv_10pct".into(), cv10);
    model.fit.insert("cv_5pct".into(), cv5);
    model.fit.insert("cv_2_5pct".into(), cv25);
    model.fit.insert("cv_1pct".into(), cv1);
    model.fit.insert("lags_used".into(), r.lags_used as f64);
    model.fit.insert("n_obs".into(), r.n_obs as f64);
    model
        .extras
        .insert("variable".into(), PluginValue::Text(var_name.to_string()));
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("statistic", PluginValue::Float(r.test_statistic)),
            ("cv_10pct", PluginValue::Float(cv10)),
            ("cv_5pct", PluginValue::Float(cv5)),
            ("cv_2_5pct", PluginValue::Float(cv25)),
            ("cv_1pct", PluginValue::Float(cv1)),
            ("is_stationary", PluginValue::Bool(r.is_stationary)),
            ("lags_used", PluginValue::Int(r.lags_used as i64)),
            ("regression", PluginValue::Text(r.regression.clone())),
            ("n_obs", PluginValue::Int(r.n_obs as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_pp(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["lags"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "pp: first argument must be a DataFrame/table",
            ))
        }
    };
    let var_name = arg(args, 1, "var")?
        .as_str()
        .ok_or_else(|| PluginError::new("pp: variable name must be a string"))?;
    let max_lags = optional_lags(options, "pp")?;
    let series = Array1::from(column_f64(table, var_name)?);
    let r = greeners::TimeSeries::phillips_perron(&series, max_lags)
        .map_err(|error| PluginError::new(error.to_string()))?;
    let mut display = String::new();
    display.push_str(&format!("\n{:=^60}\n", " Phillips-Perron Test "));
    display.push_str(&format!(
        "  Variable: {var_name}   Lags used: {}\n",
        r.lags_used
    ));
    display.push_str("  H₀: series has a unit root (non-stationary)\n");
    display.push_str(&format!("  Zα statistic:    {:>10.4}\n", r.z_alpha));
    display.push_str(&format!("  Zt statistic:    {:>10.4}\n", r.z_t));
    let (cv1, cv5, cv10) = r.critical_values;
    display.push_str(&format!(
        "  Critical values:  1%={cv1:.3}  5%={cv5:.3}  10%={cv10:.3}\n"
    ));
    display.push_str(&format!(
        "  Conclusion: {}\n",
        if r.is_stationary {
            "REJECT H₀ — stationary"
        } else {
            "Does not reject H₀ — unit root present"
        }
    ));
    let summary = format!(
        "Phillips-Perron: Zα={:.4}, Zt={:.4}, stationary={}",
        r.z_alpha, r.z_t, r.is_stationary
    );
    let mut model = PluginModel::new("PhillipsPerronResult", summary).with_display(display);
    model.fit.insert("statistic".into(), r.z_t);
    model.fit.insert("z_alpha".into(), r.z_alpha);
    model.fit.insert("z_t".into(), r.z_t);
    model.fit.insert("cv_1pct".into(), cv1);
    model.fit.insert("cv_5pct".into(), cv5);
    model.fit.insert("cv_10pct".into(), cv10);
    model.fit.insert("lags_used".into(), r.lags_used as f64);
    model.fit.insert("n_obs".into(), r.n_obs as f64);
    model
        .extras
        .insert("variable".into(), PluginValue::Text(var_name.to_string()));
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("statistic", PluginValue::Float(r.z_t)),
            ("z_alpha", PluginValue::Float(r.z_alpha)),
            ("z_t", PluginValue::Float(r.z_t)),
            ("cv_1pct", PluginValue::Float(cv1)),
            ("cv_5pct", PluginValue::Float(cv5)),
            ("cv_10pct", PluginValue::Float(cv10)),
            ("is_stationary", PluginValue::Bool(r.is_stationary)),
            ("lags_used", PluginValue::Int(r.lags_used as i64)),
            ("n_obs", PluginValue::Int(r.n_obs as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_za(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["trim"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "za: first argument must be a DataFrame/table",
            ))
        }
    };
    let var_name = arg(args, 1, "var")?
        .as_str()
        .ok_or_else(|| PluginError::new("za: variable name must be a string"))?;
    let trim = match options.get("trim") {
        Some(PluginValue::Float(value)) => *value,
        Some(PluginValue::Int(value)) => *value as f64,
        None | Some(PluginValue::Nil) => 0.15,
        _ => return Err(PluginError::new("za: trim must be numeric")),
    };
    let series = Array1::from(column_f64(table, var_name)?);
    let r = greeners::TimeSeries::zivot_andrews(&series, trim)
        .map_err(|error| PluginError::new(error.to_string()))?;
    let mut display = String::new();
    display.push_str(&format!("\n{:=^60}\n", " Zivot-Andrews Test "));
    display.push_str(&format!("  Variable: {var_name}\n"));
    display.push_str("  H₀: unit root (sem quebra estrutural)\n");
    display.push_str(&format!("  Test statistic:  {:>10.4}\n", r.statistic));
    display.push_str(&format!("  Break point:     obs {}\n", r.break_point));
    let (cv1, cv5, cv10) = r.critical_values;
    display.push_str(&format!(
        "  Critical values:  1%={cv1:.3}  5%={cv5:.3}  10%={cv10:.3}\n"
    ));
    display.push_str(&format!(
        "  Conclusion: {}\n",
        if r.is_stationary {
            "REJECT H₀ — stationary with break"
        } else {
            "Does not reject H₀ — unit root"
        }
    ));
    let summary = format!(
        "Zivot-Andrews: stat={:.4}, break={}, stationary={}",
        r.statistic, r.break_point, r.is_stationary
    );
    let mut model = PluginModel::new("ZivotAndrewsResult", summary).with_display(display);
    model.fit.insert("statistic".into(), r.statistic);
    model.fit.insert("break_point".into(), r.break_point as f64);
    model.fit.insert("cv_1pct".into(), cv1);
    model.fit.insert("cv_5pct".into(), cv5);
    model.fit.insert("cv_10pct".into(), cv10);
    model.fit.insert("n_obs".into(), r.n_obs as f64);
    model
        .extras
        .insert("variable".into(), PluginValue::Text(var_name.to_string()));
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("statistic", PluginValue::Float(r.statistic)),
            ("break_point", PluginValue::Int(r.break_point as i64)),
            ("cv_1pct", PluginValue::Float(cv1)),
            ("cv_5pct", PluginValue::Float(cv5)),
            ("cv_10pct", PluginValue::Float(cv10)),
            ("is_stationary", PluginValue::Bool(r.is_stationary)),
            ("n_obs", PluginValue::Int(r.n_obs as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_granger(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["lags"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "granger: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("granger: y name must be a string"))?;
    let x_name = arg(args, 2, "x")?
        .as_str()
        .ok_or_else(|| PluginError::new("granger: x name must be a string"))?;
    let lags = parse_nonneg_option(options, "lags", 4, "granger")?;
    let y = Array1::from(column_f64(table, y_name)?);
    let x = Array1::from(column_f64(table, x_name)?);
    let r = greeners::TimeSeries::granger_causality(&y, &x, lags)
        .map_err(|error| PluginError::new(error.to_string()))?;
    let mut display = String::new();
    display.push_str(&format!("\n{:=^60}\n", " Granger Causality Test "));
    display.push_str(&format!(
        "  H₀: {x_name} does not Granger-cause {y_name}   (lags={lags})\n"
    ));
    display.push_str(&format!(
        "  F({}, {}) = {:.4}   p = {:.4}\n",
        r.df_num, r.df_denom, r.f_statistic, r.p_value
    ));
    display.push_str(&format!(
        "  Conclusion: {}\n",
        if r.p_value < 0.05 {
            format!("REJECT H₀ — {x_name} Granger-causes {y_name}")
        } else {
            "Does not reject H₀".to_string()
        }
    ));
    let summary = format!(
        "Granger causality: F={:.4}, p={:.4}, lags={}",
        r.f_statistic, r.p_value, r.lags
    );
    let mut model = PluginModel::new("GrangerCausalityResult", summary).with_display(display);
    model.fit.insert("statistic".into(), r.f_statistic);
    model.fit.insert("p_value".into(), r.p_value);
    model.fit.insert("df_num".into(), r.df_num as f64);
    model.fit.insert("df_denom".into(), r.df_denom as f64);
    model.fit.insert("lags".into(), r.lags as f64);
    model
        .extras
        .insert("y".into(), PluginValue::Text(y_name.to_string()));
    model
        .extras
        .insert("x".into(), PluginValue::Text(x_name.to_string()));
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("statistic", PluginValue::Float(r.f_statistic)),
            ("p_value", PluginValue::Float(r.p_value)),
            ("df_num", PluginValue::Int(r.df_num as i64)),
            ("df_denom", PluginValue::Int(r.df_denom as i64)),
            ("lags", PluginValue::Int(r.lags as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_engle_granger(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &[])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "engle_granger: first argument must be a DataFrame/table",
            ))
        }
    };
    let y1_name = arg(args, 1, "y1")?
        .as_str()
        .ok_or_else(|| PluginError::new("engle_granger: y1 must be a string"))?;
    let y2_name = arg(args, 2, "y2")?
        .as_str()
        .ok_or_else(|| PluginError::new("engle_granger: y2 must be a string"))?;
    let y1 = Array1::from(column_f64(table, y1_name)?);
    let y2 = Array1::from(column_f64(table, y2_name)?);
    let r = greeners::TimeSeries::engle_granger(&y1, &y2)
        .map_err(|error| PluginError::new(error.to_string()))?;
    let mut display = String::new();
    display.push_str(&format!(
        "\n{:=^60}\n",
        " Engle-Granger Cointegration Test "
    ));
    display.push_str(&format!("  Variables: {y1_name}, {y2_name}\n"));
    display.push_str("  H₀: no cointegration\n");
    display.push_str(&format!("  ADF statistic: {:>10.4}\n", r.adf_statistic));
    let (cv1, cv5, cv10) = r.critical_values;
    display.push_str(&format!(
        "  Critical values:  1%={cv1:.3}  5%={cv5:.3}  10%={cv10:.3}\n"
    ));
    let coef = &r.cointegrating_vector;
    if coef.len() >= 2 {
        display.push_str(&format!(
            "  Vetor cointegrante: [{:.4}, {:.4}]\n",
            coef[0], coef[1]
        ));
    }
    display.push_str(&format!(
        "  Conclusion: {}\n",
        if r.is_cointegrated {
            "REJECT H₀ — cointegrated series"
        } else {
            "Does not reject H₀ — no cointegration"
        }
    ));
    let summary = format!(
        "Engle-Granger: ADF={:.4}, cointegrated={}",
        r.adf_statistic, r.is_cointegrated
    );
    let mut model = PluginModel::new("EngleGrangerResult", summary).with_display(display);
    model.fit.insert("statistic".into(), r.adf_statistic);
    model.fit.insert("cv_1pct".into(), cv1);
    model.fit.insert("cv_5pct".into(), cv5);
    model.fit.insert("cv_10pct".into(), cv10);
    model
        .extras
        .insert("y1".into(), PluginValue::Text(y1_name.to_string()));
    model
        .extras
        .insert("y2".into(), PluginValue::Text(y2_name.to_string()));
    model.extras.insert(
        "cointegrating_vector".into(),
        PluginValue::float_array(r.cointegrating_vector.to_vec()),
    );
    model.extras.insert(
        "residuals".into(),
        PluginValue::float_array(r.residuals.to_vec()),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("statistic", PluginValue::Float(r.adf_statistic)),
            ("cv_1pct", PluginValue::Float(cv1)),
            ("cv_5pct", PluginValue::Float(cv5)),
            ("cv_10pct", PluginValue::Float(cv10)),
            ("is_cointegrated", PluginValue::Bool(r.is_cointegrated)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_johansen(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["lags", "det"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "johansen: first argument must be a DataFrame/table",
            ))
        }
    };
    let var_names = string_list(args.get(1))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("johansen: variable list is empty"))?;
    let lags = parse_nonneg_option(options, "lags", 2, "johansen")?;
    let det = match options.get("det") {
        Some(PluginValue::Int(value)) => *value as i32,
        Some(PluginValue::Float(value)) => *value as i32,
        None | Some(PluginValue::Nil) => 0,
        _ => return Err(PluginError::new("johansen: det must be an integer")),
    };
    let data = table_column_matrix(table, &var_names, "johansen")?;
    let r = greeners::TimeSeries::johansen(&data, lags, det)
        .map_err(|error| PluginError::new(error.to_string()))?;
    let mut display = String::new();
    display.push_str(&format!("\n{:=^60}\n", " Johansen Cointegration Test "));
    display.push_str(&format!(
        "  Variables: {}   Lags: {lags}   Det order: {det}\n",
        var_names.join(", ")
    ));
    display.push_str(&format!("  Cointegrating rank: {}\n", r.cointegrating_rank));
    display.push_str("\n  Trace Test:\n");
    display.push_str(&format!(
        "  {:>4}  {:>12}  {:>10}  {:>10}  {:>10}\n",
        "Rank", "Trace stat", "10%", "5%", "1%"
    ));
    let mut trace_rank = Vec::new();
    let mut trace_stat = Vec::new();
    let mut trace_cv10 = Vec::new();
    let mut trace_cv5 = Vec::new();
    let mut trace_cv1 = Vec::new();
    for i in 0..r.n_vars {
        let stat = r.trace_stats[i];
        let cv = r.trace_critical_values.row(i);
        display.push_str(&format!(
            "  {:>4}  {:>12.4}  {:>10.4}  {:>10.4}  {:>10.4}\n",
            i, stat, cv[0], cv[1], cv[2]
        ));
        trace_rank.push(i as i64);
        trace_stat.push(stat);
        trace_cv10.push(cv[0]);
        trace_cv5.push(cv[1]);
        trace_cv1.push(cv[2]);
    }
    let trace_table = PluginTable::try_new(vec![
        (
            "rank".to_string(),
            Arc::new(Int64Array::from(trace_rank)) as ArrayRef,
        ),
        (
            "trace_stat".to_string(),
            Arc::new(Float64Array::from(trace_stat)) as ArrayRef,
        ),
        (
            "cv_10pct".to_string(),
            Arc::new(Float64Array::from(trace_cv10)) as ArrayRef,
        ),
        (
            "cv_5pct".to_string(),
            Arc::new(Float64Array::from(trace_cv5)) as ArrayRef,
        ),
        (
            "cv_1pct".to_string(),
            Arc::new(Float64Array::from(trace_cv1)) as ArrayRef,
        ),
    ])?;
    display.push_str("\n  Max-Eigenvalue Test:\n");
    display.push_str(&format!(
        "  {:>4}  {:>12}  {:>10}  {:>10}  {:>10}\n",
        "Rank", "Max-eig", "10%", "5%", "1%"
    ));
    let mut me_rank = Vec::new();
    let mut me_stat = Vec::new();
    let mut me_cv10 = Vec::new();
    let mut me_cv5 = Vec::new();
    let mut me_cv1 = Vec::new();
    for i in 0..r.n_vars {
        let stat = r.max_eigen_stats[i];
        let cv = r.max_eigen_critical_values.row(i);
        display.push_str(&format!(
            "  {:>4}  {:>12.4}  {:>10.4}  {:>10.4}  {:>10.4}\n",
            i, stat, cv[0], cv[1], cv[2]
        ));
        me_rank.push(i as i64);
        me_stat.push(stat);
        me_cv10.push(cv[0]);
        me_cv5.push(cv[1]);
        me_cv1.push(cv[2]);
    }
    let max_eigen_table = PluginTable::try_new(vec![
        (
            "rank".to_string(),
            Arc::new(Int64Array::from(me_rank)) as ArrayRef,
        ),
        (
            "max_eigen_stat".to_string(),
            Arc::new(Float64Array::from(me_stat)) as ArrayRef,
        ),
        (
            "cv_10pct".to_string(),
            Arc::new(Float64Array::from(me_cv10)) as ArrayRef,
        ),
        (
            "cv_5pct".to_string(),
            Arc::new(Float64Array::from(me_cv5)) as ArrayRef,
        ),
        (
            "cv_1pct".to_string(),
            Arc::new(Float64Array::from(me_cv1)) as ArrayRef,
        ),
    ])?;
    let summary = format!(
        "Johansen: rank={}, n_vars={}, lags={}",
        r.cointegrating_rank, r.n_vars, lags
    );
    let mut model = PluginModel::new("JohansenResult", summary).with_display(display);
    model
        .fit
        .insert("cointegrating_rank".into(), r.cointegrating_rank as f64);
    model.fit.insert("n_vars".into(), r.n_vars as f64);
    model.fit.insert("lags".into(), lags as f64);
    model.fit.insert("det".into(), det as f64);
    model.extras.insert(
        "variables".into(),
        PluginValue::List(var_names.iter().cloned().map(PluginValue::Text).collect()),
    );
    model
        .extras
        .insert("trace".into(), PluginValue::Table(trace_table));
    model
        .extras
        .insert("max_eigen".into(), PluginValue::Table(max_eigen_table));
    model.extras.insert(
        "eigenvalues".into(),
        PluginValue::float_array(r.eigenvalues.to_vec()),
    );
    model.extras.insert(
        "eigenvectors".into(),
        PluginValue::Table(matrix_table(&r.eigenvectors, &var_names)?),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            (
                "cointegrating_rank",
                PluginValue::Int(r.cointegrating_rank as i64),
            ),
            ("n_vars", PluginValue::Int(r.n_vars as i64)),
            ("lags", PluginValue::Int(lags as i64)),
            ("det", PluginValue::Int(det as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_cancorr(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["xvars", "yvars"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "cancorr: first argument must be a DataFrame/table",
            ))
        }
    };
    let x_names = match string_list(args.get(1))? {
        Some(names) => names,
        None => string_list(options.get("xvars"))?.unwrap_or_default(),
    };
    let y_names = match string_list(args.get(2))? {
        Some(names) => names,
        None => string_list(options.get("yvars"))?.unwrap_or_default(),
    };
    if x_names.is_empty() || y_names.is_empty() {
        return Err(PluginError::new("cancorr: xvars and yvars cannot be empty"));
    }
    let x_mat = table_column_matrix(table, &x_names, "cancorr")?;
    let y_mat = table_column_matrix(table, &y_names, "cancorr")?;
    let result = greeners::CanCorr::fit(&x_mat, &y_mat)
        .map_err(|error| PluginError::new(format!("cancorr: {error}")))?;
    let mut display = format!("{result}\n");
    display.push_str(&format!("  X vars: {}\n", x_names.join(", ")));
    display.push_str(&format!("  Y vars: {}\n", y_names.join(", ")));
    let summary = format!(
        "CanCorr(n={}), {} canonical correlations",
        result.n_obs,
        result.cancorr.len()
    );
    let weight_names =
        |cols: usize| -> Vec<String> { (0..cols).map(|i| format!("can{}", i + 1)).collect() };
    let mut model = PluginModel::new("CanCorrResult", summary).with_display(display);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model.fit.insert("wilks_lambda".into(), result.wilks_lambda);
    model.fit.insert("f_stat".into(), result.f_stat);
    model.fit.insert("p_value".into(), result.p_value);
    model.extras.insert(
        "cancorr".into(),
        PluginValue::float_array(result.cancorr.to_vec()),
    );
    model.extras.insert(
        "x_weights".into(),
        PluginValue::Table(matrix_table(
            &result.x_weights,
            &weight_names(result.x_weights.ncols()),
        )?),
    );
    model.extras.insert(
        "y_weights".into(),
        PluginValue::Table(matrix_table(
            &result.y_weights,
            &weight_names(result.y_weights.ncols()),
        )?),
    );
    model.extras.insert(
        "wilks_lambda".into(),
        PluginValue::Float(result.wilks_lambda),
    );
    model
        .extras
        .insert("f_stat".into(), PluginValue::Float(result.f_stat));
    model
        .extras
        .insert("p_value".into(), PluginValue::Float(result.p_value));
    model
        .extras
        .insert("n_obs".into(), PluginValue::Int(result.n_obs as i64));
    model.extras.insert(
        "x_vars".into(),
        PluginValue::List(x_names.into_iter().map(PluginValue::Text).collect()),
    );
    model.extras.insert(
        "y_vars".into(),
        PluginValue::List(y_names.into_iter().map(PluginValue::Text).collect()),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("wilks_lambda", PluginValue::Float(result.wilks_lambda)),
            ("f_stat", PluginValue::Float(result.f_stat)),
            ("p_value", PluginValue::Float(result.p_value)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_summarize_w(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["weight", "weights", "w", "mu0", "alpha"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "summarize_w: first argument must be a DataFrame/table",
            ))
        }
    };
    let var_name = arg(args, 1, "var")?
        .as_str()
        .ok_or_else(|| PluginError::new("summarize_w: variable name must be a string"))?;
    let data = Array1::from(column_f64(table, var_name)?);
    let weight_name = options
        .get("weight")
        .or_else(|| options.get("weights").or_else(|| options.get("w")));
    let weights: Option<Array1<f64>> = match weight_name {
        Some(PluginValue::Text(name)) => Some(Array1::from(column_f64(table, name)?)),
        _ => None,
    };
    let ds = greeners::DescrStatsW::new(&data, weights.as_ref())
        .map_err(|error| PluginError::new(format!("summarize_w: {error}")))?;
    let mu0 = match options.get("mu0") {
        Some(PluginValue::Float(value)) => *value,
        Some(PluginValue::Int(value)) => *value as f64,
        None | Some(PluginValue::Nil) => 0.0,
        _ => return Err(PluginError::new("summarize_w: mu0 must be numeric")),
    };
    let alpha = match options.get("alpha") {
        Some(PluginValue::Float(value)) => *value,
        Some(PluginValue::Int(value)) => *value as f64,
        None | Some(PluginValue::Nil) => 0.05,
        _ => return Err(PluginError::new("summarize_w: alpha must be numeric")),
    };
    let (t_stat, t_p) = ds
        .ttest_mean(mu0)
        .map_err(|error| PluginError::new(format!("summarize_w t-test: {error}")))?;
    let (ci_lo, ci_hi) = ds
        .conf_int_mean(alpha)
        .map_err(|error| PluginError::new(format!("summarize_w CI: {error}")))?;
    let label = if weights.is_some() {
        "(weighted)"
    } else {
        "(equal weights)"
    };
    let mut display = String::new();
    display.push_str(&format!(
        "\n{:=^60}\n",
        format!(" DescrStats {label} — {var_name} ")
    ));
    display.push_str(&format!(
        "{:<20} {:>12}   {:<20} {:>12}\n",
        "N",
        ds.nobs as usize,
        "Σ weights",
        format!("{:.2}", ds.sum_weights)
    ));
    display.push_str(&format!(
        "{:<20} {:>12.6}   {:<20} {:>12.6}\n",
        "Mean", ds.mean, "Std Dev", ds.std
    ));
    display.push_str(&format!(
        "{:<20} {:>12.6}   {:<20} {:>12.6}\n",
        "Min", ds.min, "Max", ds.max
    ));
    display.push_str(&format!(
        "{:<20} {:>12.6}   {:<20} {:>12.6}\n",
        "P25", ds.q25, "Median", ds.median
    ));
    display.push_str(&format!(
        "{:<20} {:>12.6}   {:<20} {:>12.6}\n",
        "P75", ds.q75, "Variance", ds.var
    ));
    display.push_str(&format!(
        "{:<20} {:>12.6}   {:<20} {:>12.6}\n",
        "Skewness", ds.skewness, "Kurtosis", ds.kurtosis
    ));
    display.push_str(&format!("{:-^60}\n", ""));
    display.push_str(&format!(
        "  t-test H₀: μ = {:.4}    t = {:.4}   p = {:.4}\n",
        mu0, t_stat, t_p
    ));
    display.push_str(&format!(
        "  CI {}%: [{:.6}, {:.6}]\n",
        ((1.0 - alpha) * 100.0) as usize,
        ci_lo,
        ci_hi
    ));
    display.push_str(&format!("{:=^60}\n", ""));
    let summary = format!(
        "DescrStatsW{label}, n={}, mean={:.4}, t={:.4}, p={:.4}",
        ds.nobs as usize, ds.mean, t_stat, t_p
    );
    let mut model = PluginModel::new("DescrStatsWResult", summary).with_display(display);
    model.fit.insert("n".into(), ds.nobs);
    model.fit.insert("sum_weights".into(), ds.sum_weights);
    model.fit.insert("mean".into(), ds.mean);
    model.fit.insert("std".into(), ds.std);
    model.fit.insert("min".into(), ds.min);
    model.fit.insert("max".into(), ds.max);
    model.fit.insert("p25".into(), ds.q25);
    model.fit.insert("median".into(), ds.median);
    model.fit.insert("p75".into(), ds.q75);
    model.fit.insert("variance".into(), ds.var);
    model.fit.insert("skewness".into(), ds.skewness);
    model.fit.insert("kurtosis".into(), ds.kurtosis);
    model.fit.insert("t_stat".into(), t_stat);
    model.fit.insert("t_pvalue".into(), t_p);
    model.fit.insert("ci_low".into(), ci_lo);
    model.fit.insert("ci_high".into(), ci_hi);
    model.fit.insert("mu0".into(), mu0);
    model.fit.insert("alpha".into(), alpha);
    model
        .extras
        .insert("variable".into(), PluginValue::Text(var_name.to_string()));
    model
        .extras
        .insert("weight".into(), PluginValue::Text(label.to_string()));
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("n", PluginValue::Int(ds.nobs as i64)),
            ("sum_weights", PluginValue::Float(ds.sum_weights)),
            ("mean", PluginValue::Float(ds.mean)),
            ("std", PluginValue::Float(ds.std)),
            ("min", PluginValue::Float(ds.min)),
            ("max", PluginValue::Float(ds.max)),
            ("p25", PluginValue::Float(ds.q25)),
            ("median", PluginValue::Float(ds.median)),
            ("p75", PluginValue::Float(ds.q75)),
            ("variance", PluginValue::Float(ds.var)),
            ("skewness", PluginValue::Float(ds.skewness)),
            ("kurtosis", PluginValue::Float(ds.kurtosis)),
            ("t_stat", PluginValue::Float(t_stat)),
            ("t_pvalue", PluginValue::Float(t_p)),
            ("ci_low", PluginValue::Float(ci_lo)),
            ("ci_high", PluginValue::Float(ci_hi)),
            ("mu0", PluginValue::Float(mu0)),
            ("alpha", PluginValue::Float(alpha)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_hpfilter(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["lambda", "df_name"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "hpfilter: first argument must be a DataFrame/table",
            ))
        }
    };
    let var_name = arg(args, 1, "var")?
        .as_str()
        .ok_or_else(|| PluginError::new("hpfilter: variable name must be a string"))?;
    let lambda = match options.get("lambda") {
        Some(PluginValue::Float(value)) => *value,
        Some(PluginValue::Int(value)) => *value as f64,
        None | Some(PluginValue::Nil) => 1600.0,
        _ => return Err(PluginError::new("hpfilter: lambda must be numeric")),
    };
    let df_name = option_string(options, "df_name")?.unwrap_or_default();
    let series = Array1::from(column_f64(table, var_name)?);
    let (trend, cycle) = greeners::TimeSeries::hp_filter(&series, lambda)
        .map_err(|error| PluginError::new(error.to_string()))?;
    let trend_name = format!("{var_name}_trend");
    let cycle_name = format!("{var_name}_cycle");
    let display =
        format!("hpfilter: λ={lambda}  →  {trend_name} and {cycle_name} added to {df_name}\n");
    let summary = format!("HPFilter λ={lambda}, {var_name} → {trend_name}/{cycle_name}");
    let mut model = PluginModel::new("HPFilterResult", summary).with_display(display);
    model.fit.insert("lambda".into(), lambda);
    model
        .extras
        .insert("trend".into(), PluginValue::float_array(trend.to_vec()));
    model
        .extras
        .insert("cycle".into(), PluginValue::float_array(cycle.to_vec()));
    model
        .extras
        .insert("trend_name".into(), PluginValue::Text(trend_name.clone()));
    model
        .extras
        .insert("cycle_name".into(), PluginValue::Text(cycle_name.clone()));
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("lambda", PluginValue::Float(lambda)),
            ("trend_name", PluginValue::Text(trend_name)),
            ("cycle_name", PluginValue::Text(cycle_name)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_bkfilter(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["low", "high", "k", "df_name"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "bkfilter: first argument must be a DataFrame/table",
            ))
        }
    };
    let var_name = arg(args, 1, "var")?
        .as_str()
        .ok_or_else(|| PluginError::new("bkfilter: variable name must be a string"))?;
    let low = parse_nonneg_option(options, "low", 6, "bkfilter")?;
    let high = parse_nonneg_option(options, "high", 32, "bkfilter")?;
    let k = parse_nonneg_option(options, "k", 12, "bkfilter")?;
    let df_name = option_string(options, "df_name")?.unwrap_or_default();
    let series = Array1::from(column_f64(table, var_name)?);
    let cycle = greeners::TimeSeries::bk_filter(&series, low, high, k)
        .map_err(|error| PluginError::new(error.to_string()))?;
    let cycle_name = format!("{var_name}_cycle");
    let display =
        format!("bkfilter: periods [{low},{high}] k={k}  →  {cycle_name} added to {df_name}\n");
    let summary = format!("BKFilter [{low},{high}] k={k}, {var_name} → {cycle_name}");
    let mut model = PluginModel::new("BKFilterResult", summary).with_display(display);
    model.fit.insert("low".into(), low as f64);
    model.fit.insert("high".into(), high as f64);
    model.fit.insert("k".into(), k as f64);
    model
        .extras
        .insert("cycle".into(), PluginValue::float_array(cycle.to_vec()));
    model
        .extras
        .insert("cycle_name".into(), PluginValue::Text(cycle_name.clone()));
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("low", PluginValue::Int(low as i64)),
            ("high", PluginValue::Int(high as i64)),
            ("k", PluginValue::Int(k as i64)),
            ("cycle_name", PluginValue::Text(cycle_name)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_cffilter(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["low", "high", "drift", "df_name"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "cffilter: first argument must be a DataFrame/table",
            ))
        }
    };
    let var_name = arg(args, 1, "var")?
        .as_str()
        .ok_or_else(|| PluginError::new("cffilter: variable name must be a string"))?;
    let low = parse_nonneg_option(options, "low", 6, "cffilter")?;
    let high = parse_nonneg_option(options, "high", 32, "cffilter")?;
    let drift = matches!(options.get("drift"), Some(PluginValue::Bool(true)));
    let df_name = option_string(options, "df_name")?.unwrap_or_default();
    let series = Array1::from(column_f64(table, var_name)?);
    let cycle = greeners::TimeSeries::cf_filter(&series, low, high, drift)
        .map_err(|error| PluginError::new(error.to_string()))?;
    let cycle_name = format!("{var_name}_cycle");
    let display = format!(
        "cffilter: periods [{low},{high}] drift={drift}  →  {cycle_name} added to {df_name}\n"
    );
    let summary = format!("CFFilter [{low},{high}] drift={drift}, {var_name} → {cycle_name}");
    let mut model = PluginModel::new("CFFilterResult", summary).with_display(display);
    model.fit.insert("low".into(), low as f64);
    model.fit.insert("high".into(), high as f64);
    model
        .extras
        .insert("drift".into(), PluginValue::Bool(drift));
    model
        .extras
        .insert("cycle".into(), PluginValue::float_array(cycle.to_vec()));
    model
        .extras
        .insert("cycle_name".into(), PluginValue::Text(cycle_name.clone()));
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("low", PluginValue::Int(low as i64)),
            ("high", PluginValue::Int(high as i64)),
            ("drift", PluginValue::Bool(drift)),
            ("cycle_name", PluginValue::Text(cycle_name)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_nls(
    kind: &str,
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["start", "max_iter", "tol"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(format!(
                "{kind}: first argument must be a DataFrame/table"
            )))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new(format!("{kind}: y column must be a string")))?;
    let x_names = string_list(args.get(2))?.unwrap_or_default();
    let n_x = x_names.len();
    let x = if x_names.is_empty() {
        Array2::zeros((table.num_rows(), 0))
    } else {
        table_column_matrix(table, &x_names, kind)?
    };
    let y = Array1::from(column_f64(table, y_name)?);
    let start: Vec<f64> = match options.get("start") {
        Some(PluginValue::List(items)) => items.iter().filter_map(|item| item.as_f64()).collect(),
        Some(PluginValue::Array(array)) => {
            if let Some(values) = array.as_any().downcast_ref::<Float64Array>() {
                values.iter().flatten().collect()
            } else if let Some(values) = array.as_any().downcast_ref::<Int64Array>() {
                values
                    .iter()
                    .filter_map(|value| value.map(|v| v as f64))
                    .collect()
            } else {
                Vec::new()
            }
        }
        _ => {
            return Err(PluginError::new(format!(
                "{kind}() requires start=[v1, v2, ...] option with starting values"
            )))
        }
    };
    let max_iter = parse_nonneg_option(options, "max_iter", 200, kind)?;
    let tol = match options.get("tol") {
        Some(PluginValue::Float(value)) => *value,
        Some(PluginValue::Int(value)) => *value as f64,
        None | Some(PluginValue::Nil) => 1e-8,
        _ => return Err(PluginError::new(format!("{kind}: tol must be numeric"))),
    };
    #[allow(clippy::type_complexity)]
    let (predict_fn, param_names): (&dyn Fn(&[f64], &[f64]) -> f64, Vec<String>) = match kind {
        "nls_exp" => (&greeners::nls::predict_exp, vec!["a".into(), "b".into()]),
        "nls_power" => (&greeners::nls::predict_power, vec!["a".into(), "b".into()]),
        "nls_logistic" => (
            &greeners::nls::predict_logistic,
            vec!["a".into(), "b".into(), "c".into()],
        ),
        "nls_cobb_douglas" => {
            let mut names = vec!["a".into()];
            for i in 0..n_x {
                names.push(format!("b{i}"));
            }
            (&greeners::nls::predict_cobb_douglas, names)
        }
        "nls_ces" => (
            &greeners::nls::predict_ces,
            vec!["a".into(), "b1".into(), "rho".into()],
        ),
        _ => return Err(PluginError::new(format!("unknown NLS variant '{kind}'"))),
    };
    if start.len() != param_names.len() {
        return Err(PluginError::new(format!(
            "{kind}() requires {} starting values, got {}",
            param_names.len(),
            start.len()
        )));
    }
    let result =
        greeners::nls::NLS::fit_with_names(&y, &x, predict_fn, &start, param_names, max_iter, tol)
            .map_err(|error| PluginError::new(error.to_string()))?;
    let summary = format!(
        "NLS(k={}, n={}), R2={:.4}, converged={}",
        result.n_params, result.n_obs, result.r_squared, result.converged
    );
    let display = result.to_string();
    let names = result.param_names.clone().unwrap_or_default();
    let coefficients = coef_table(
        &names,
        result.params.as_slice().unwrap_or(&[]),
        result.std_errors.as_slice().unwrap_or(&[]),
        result.t_values.as_slice().unwrap_or(&[]),
        result.p_values.as_slice().unwrap_or(&[]),
    )?;
    let mut model = PluginModel::new("NlsResult", summary)
        .with_coefficients(
            names,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display);
    model.residuals = Some(result.residuals.to_vec());
    model.fitted_values = Some(result.fitted.to_vec());
    model.fit.insert("rss".into(), result.rss);
    model.fit.insert("r_squared".into(), result.r_squared);
    model.fit.insert("r2".into(), result.r_squared);
    model
        .fit
        .insert("adj_r_squared".into(), result.adj_r_squared);
    model.fit.insert("sigma".into(), result.sigma);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model.fit.insert("df_resid".into(), result.df_resid as f64);
    model.fit.insert("n_params".into(), result.n_params as f64);
    model.fit.insert("n_iter".into(), result.n_iter as f64);
    model
        .extras
        .insert("converged".into(), PluginValue::Bool(result.converged));
    model
        .extras
        .insert("coefficients".into(), PluginValue::Table(coefficients));
    model.extras.insert(
        "residuals".into(),
        PluginValue::float_array(result.residuals.to_vec()),
    );
    model.extras.insert(
        "fitted".into(),
        PluginValue::float_array(result.fitted.to_vec()),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("rss", PluginValue::Float(result.rss)),
            ("r_squared", PluginValue::Float(result.r_squared)),
            ("adj_r_squared", PluginValue::Float(result.adj_r_squared)),
            ("sigma", PluginValue::Float(result.sigma)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("df_resid", PluginValue::Int(result.df_resid as i64)),
            ("n_params", PluginValue::Int(result.n_params as i64)),
            ("n_iter", PluginValue::Int(result.n_iter as i64)),
            ("converged", PluginValue::Bool(result.converged)),
        ]),
    );
    Ok(PluginValue::Model(model))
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

fn handle_eventstudy(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &[
            "ref", "min", "max", "cov", "cov_type", "cluster", "cluster2", "nw", "nw_lags",
        ],
    )?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "eventstudy: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("eventstudy: y column must be a string"))?;
    let event_col = arg(args, 2, "event")?
        .as_str()
        .ok_or_else(|| PluginError::new("eventstudy: event column must be a string"))?;
    let controls = string_list(args.get(3))?.unwrap_or_default();
    let y = Array1::from(column_f64(table, y_name)?);
    let event_time: Vec<i64> = column_f64(table, event_col)?
        .into_iter()
        .map(|value| value as i64)
        .collect();
    let n = y.len();
    let x_controls = if controls.is_empty() {
        Array2::zeros((n, 0))
    } else {
        table_column_matrix(table, &controls, "eventstudy")?
    };
    let int_option = |key: &str, default: i64| -> Result<i64, PluginError> {
        match options.get(key) {
            Some(PluginValue::Int(value)) => Ok(*value),
            Some(PluginValue::Float(value)) => Ok(*value as i64),
            None | Some(PluginValue::Nil) => Ok(default),
            _ => Err(PluginError::new(format!(
                "eventstudy: {key} must be an integer"
            ))),
        }
    };
    let reference = int_option("ref", -1)?;
    let min_t = int_option("min", -5)?;
    let max_t = int_option("max", 5)?;
    let cov = table_cov_type(table, options)?;
    let result = greeners::event_study::EventStudy::fit(
        &y,
        &event_time,
        &x_controls,
        reference,
        min_t,
        max_t,
        cov,
    )
    .map_err(|error| PluginError::new(error.to_string()))?;
    let event_names: Vec<String> = result
        .event_times
        .iter()
        .map(|&t| format!("t={t}"))
        .collect();
    let mut ols_names = vec!["const".to_string()];
    ols_names.extend(event_names.clone());
    ols_names.extend(controls.iter().cloned());
    let event_coef = coef_table(
        &event_names,
        result.event_coefs.as_slice().unwrap_or(&[]),
        result.event_se.as_slice().unwrap_or(&[]),
        result.event_t.as_slice().unwrap_or(&[]),
        result.event_p.as_slice().unwrap_or(&[]),
    )?;
    let full_ols_coef = coef_table(
        &ols_names,
        result.ols.params.as_slice().unwrap_or(&[]),
        result.ols.std_errors.as_slice().unwrap_or(&[]),
        result.ols.t_values.as_slice().unwrap_or(&[]),
        result.ols.p_values.as_slice().unwrap_or(&[]),
    )?;
    let summary = format!(
        "EventStudy(ref={}, k={}, n={})",
        result.reference,
        result.event_coefs.len(),
        result.ols.n_obs
    );
    let display = result.to_string();
    let mut model = PluginModel::new("EventStudyResult", summary).with_display(display);
    model.fit.insert("n_obs".into(), result.ols.n_obs as f64);
    model.fit.insert("r2".into(), result.ols.r_squared);
    model.fit.insert("r_squared".into(), result.ols.r_squared);
    model.fit.insert("adj_r2".into(), result.ols.adj_r_squared);
    model.fit.insert("sigma".into(), result.ols.sigma);
    model
        .fit
        .insert("df_resid".into(), result.ols.df_resid as f64);
    model
        .fit
        .insert("df_model".into(), result.ols.df_model as f64);
    model.fit.insert("f_stat".into(), result.ols.f_statistic);
    model
        .fit
        .insert("log_likelihood".into(), result.ols.log_likelihood);
    model
        .fit
        .insert("log_lik".into(), result.ols.log_likelihood);
    model.fit.insert("aic".into(), result.ols.aic);
    model.fit.insert("bic".into(), result.ols.bic);
    model
        .extras
        .insert("event_coefficients".into(), PluginValue::Table(event_coef));
    model.extras.insert(
        "full_coefficients".into(),
        PluginValue::Table(full_ols_coef),
    );
    model.extras.insert(
        "event_col_indices".into(),
        PluginValue::int_array(
            result
                .event_col_indices
                .iter()
                .map(|value| *value as i64)
                .collect(),
        ),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("reference", PluginValue::Int(result.reference)),
            ("n_obs", PluginValue::Int(result.ols.n_obs as i64)),
            ("r2", PluginValue::Float(result.ols.r_squared)),
            ("adj_r2", PluginValue::Float(result.ols.adj_r_squared)),
            ("sigma", PluginValue::Float(result.ols.sigma)),
            ("df_resid", PluginValue::Int(result.ols.df_resid as i64)),
            ("df_model", PluginValue::Int(result.ols.df_model as i64)),
            ("f_statistic", PluginValue::Float(result.ols.f_statistic)),
            (
                "log_likelihood",
                PluginValue::Float(result.ols.log_likelihood),
            ),
            ("aic", PluginValue::Float(result.ols.aic)),
            ("bic", PluginValue::Float(result.ols.bic)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_double_ml(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["folds", "poly"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "double_ml: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("double_ml: y column must be a string"))?;
    let d_name = arg(args, 2, "d")?
        .as_str()
        .ok_or_else(|| PluginError::new("double_ml: treatment column must be a string"))?;
    let x_names = string_list(args.get(3))?.unwrap_or_default();
    let y = Array1::from(column_f64(table, y_name)?);
    let d = Array1::from(column_f64(table, d_name)?);
    let x = table_column_matrix(table, &x_names, "double_ml")?;
    let n_folds = parse_nonneg_option(options, "folds", 5, "double_ml")?;
    let poly_degree = parse_nonneg_option(options, "poly", 2, "double_ml")?;
    let result = greeners::double_ml::DoubleML::fit_plr(&y, &d, &x, n_folds, poly_degree)
        .map_err(|error| PluginError::new(error.to_string()))?;
    let theta_names = vec!["theta".to_string()];
    let coefficients = coef_table(
        &theta_names,
        &[result.theta],
        &[result.std_error],
        &[result.t_value],
        &[result.p_value],
    )?;
    let summary = format!("DoubleML(theta={:.4}, n={})", result.theta, result.n_obs);
    let display = result.to_string();
    let mut model = PluginModel::new("DoubleMLResult", summary).with_display(display);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model.fit.insert("n_folds".into(), result.n_folds as f64);
    model.fit.insert("theta".into(), result.theta);
    model.fit.insert("std_error".into(), result.std_error);
    model.fit.insert("t_value".into(), result.t_value);
    model.fit.insert("p_value".into(), result.p_value);
    model.fit.insert("ci_low".into(), result.ci_low);
    model.fit.insert("ci_high".into(), result.ci_high);
    model
        .extras
        .insert("coefficients".into(), PluginValue::Table(coefficients));
    model.extras.insert(
        "y_tilde".into(),
        PluginValue::float_array(result.y_tilde.to_vec()),
    );
    model.extras.insert(
        "d_tilde".into(),
        PluginValue::float_array(result.d_tilde.to_vec()),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_folds", PluginValue::Int(result.n_folds as i64)),
            ("theta", PluginValue::Float(result.theta)),
            ("std_error", PluginValue::Float(result.std_error)),
            ("t_value", PluginValue::Float(result.t_value)),
            ("p_value", PluginValue::Float(result.p_value)),
            ("ci_low", PluginValue::Float(result.ci_low)),
            ("ci_high", PluginValue::Float(result.ci_high)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_synthdid(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["unit", "period"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "synthdid: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("synthdid: y_var must be a string"))?;
    let treated_name = arg(args, 2, "treated")?
        .as_str()
        .ok_or_else(|| PluginError::new("synthdid: treated_var must be a string"))?;
    let treatment_period = match arg(args, 3, "period")? {
        PluginValue::Int(value) if *value >= 0 => *value as usize,
        PluginValue::Float(value) if *value >= 0.0 => *value as usize,
        _ => {
            return Err(PluginError::new(
                "synthdid: treatment_period must be integer",
            ))
        }
    };
    let unit_col = option_string(options, "unit")?
        .ok_or_else(|| PluginError::new("synthdid() requires unit=\"column\" option"))?;
    let period_col = option_string(options, "period")?
        .ok_or_else(|| PluginError::new("synthdid() requires period=\"column\" option"))?;
    let units = entity_ids_i64(table, &unit_col, "synthdid")?;
    let periods = entity_ids_i64(table, &period_col, "synthdid")?;
    let y_vals = column_f64(table, y_name)?;
    let treated_vals = column_bool_like(table, treated_name, "synthdid")?;
    let unique_units: BTreeSet<i64> = units.iter().copied().collect();
    let unique_periods: BTreeSet<i64> = periods.iter().copied().collect();
    let unique_units: Vec<i64> = unique_units.into_iter().collect();
    let unique_periods: Vec<i64> = unique_periods.into_iter().collect();
    let n_units = unique_units.len();
    let n_periods = unique_periods.len();
    let unit_to_idx: BTreeMap<i64, usize> = unique_units
        .iter()
        .enumerate()
        .map(|(i, &value)| (value, i))
        .collect();
    let period_to_idx: BTreeMap<i64, usize> = unique_periods
        .iter()
        .enumerate()
        .map(|(i, &value)| (value, i))
        .collect();
    let mut y_mat = Array2::<f64>::zeros((n_units, n_periods));
    let mut treated_vec = vec![false; n_units];
    for row in 0..y_vals.len() {
        let ui = unit_to_idx[&units[row]];
        let pi = period_to_idx[&periods[row]];
        y_mat[(ui, pi)] = y_vals[row];
        if treated_vals[row] {
            treated_vec[ui] = true;
        }
    }
    let result = greeners::synth_did::SyntheticDiD::fit(&y_mat, &treated_vec, treatment_period)
        .map_err(|error| PluginError::new(error.to_string()))?;
    let att_names = vec!["ATT".to_string()];
    let coefficients = coef_table(
        &att_names,
        &[result.att],
        &[result.se],
        &[result.t_stat],
        &[result.p_value],
    )?;
    let gap: Vec<f64> = result
        .treated_avg
        .iter()
        .zip(result.synthetic_control.iter())
        .map(|(a, b)| a - b)
        .collect();
    let summary = format!(
        "SyntheticDiD(att={:.4}, n_pre={}, n_post={})",
        result.att, result.n_pre, result.n_post
    );
    let display = result.to_string();
    let mut model = PluginModel::new("SyntheticDidResult", summary).with_display(display);
    model.fit.insert("att".into(), result.att);
    model.fit.insert("se".into(), result.se);
    model.fit.insert("t_stat".into(), result.t_stat);
    model.fit.insert("p_value".into(), result.p_value);
    model
        .fit
        .insert("n_treated".into(), result.n_treated as f64);
    model
        .fit
        .insert("n_control".into(), result.n_control as f64);
    model.fit.insert("n_pre".into(), result.n_pre as f64);
    model.fit.insert("n_post".into(), result.n_post as f64);
    model
        .fit
        .insert("n_periods".into(), result.n_periods as f64);
    model
        .extras
        .insert("coefficients".into(), PluginValue::Table(coefficients));
    model.extras.insert(
        "unit_weights".into(),
        PluginValue::float_array(result.unit_weights.to_vec()),
    );
    model.extras.insert(
        "time_weights".into(),
        PluginValue::float_array(result.time_weights.to_vec()),
    );
    model.extras.insert(
        "treated_avg".into(),
        PluginValue::float_array(result.treated_avg.to_vec()),
    );
    model.extras.insert(
        "synthetic_control".into(),
        PluginValue::float_array(result.synthetic_control.to_vec()),
    );
    model
        .extras
        .insert("gap".into(), PluginValue::float_array(gap));
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("att", PluginValue::Float(result.att)),
            ("se", PluginValue::Float(result.se)),
            ("t_stat", PluginValue::Float(result.t_stat)),
            ("p_value", PluginValue::Float(result.p_value)),
            ("n_treated", PluginValue::Int(result.n_treated as i64)),
            ("n_control", PluginValue::Int(result.n_control as i64)),
            ("n_pre", PluginValue::Int(result.n_pre as i64)),
            ("n_post", PluginValue::Int(result.n_post as i64)),
            ("n_periods", PluginValue::Int(result.n_periods as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_cuped(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &[])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "cuped: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("cuped: y column must be a string"))?;
    let x_name = arg(args, 2, "x")?
        .as_str()
        .ok_or_else(|| PluginError::new("cuped: covariate column must be a string"))?;
    let treated_name = arg(args, 3, "treated")?
        .as_str()
        .ok_or_else(|| PluginError::new("cuped: treated column must be a string"))?;
    let y = Array1::from(column_f64(table, y_name)?);
    let x = Array1::from(column_f64(table, x_name)?);
    let treated = column_bool_like(table, treated_name, "cuped")?;
    let result = greeners::cuped::CUPED::fit(&y, &x, &treated)
        .map_err(|error| PluginError::new(error.to_string()))?;
    let effect_names = vec!["treatment".to_string()];
    let coefficients = coef_table(
        &effect_names,
        &[result.treatment_effect],
        &[result.se],
        &[result.t_stat],
        &[result.p_value],
    )?;
    let summary = format!(
        "CUPED(effect={:.4}, n={})",
        result.treatment_effect, result.n_obs
    );
    let display = result.to_string();
    let mut model = PluginModel::new("CupedResult", summary).with_display(display);
    model
        .fit
        .insert("treatment_effect".into(), result.treatment_effect);
    model.fit.insert("se".into(), result.se);
    model.fit.insert("t_stat".into(), result.t_stat);
    model.fit.insert("p_value".into(), result.p_value);
    model.fit.insert("ci_low".into(), result.ci[0]);
    model.fit.insert("ci_high".into(), result.ci[1]);
    model.fit.insert("theta".into(), result.theta);
    model
        .fit
        .insert("unadjusted_effect".into(), result.unadjusted_effect);
    model
        .fit
        .insert("unadjusted_se".into(), result.unadjusted_se);
    model
        .fit
        .insert("variance_reduction".into(), result.variance_reduction);
    model
        .fit
        .insert("adjusted_variance".into(), result.adjusted_variance);
    model
        .fit
        .insert("unadjusted_variance".into(), result.unadjusted_variance);
    model
        .fit
        .insert("n_treatment".into(), result.n_treatment as f64);
    model
        .fit
        .insert("n_control".into(), result.n_control as f64);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model
        .extras
        .insert("coefficients".into(), PluginValue::Table(coefficients));
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            (
                "treatment_effect",
                PluginValue::Float(result.treatment_effect),
            ),
            ("se", PluginValue::Float(result.se)),
            ("t_stat", PluginValue::Float(result.t_stat)),
            ("p_value", PluginValue::Float(result.p_value)),
            ("ci_low", PluginValue::Float(result.ci[0])),
            ("ci_high", PluginValue::Float(result.ci[1])),
            ("theta", PluginValue::Float(result.theta)),
            (
                "unadjusted_effect",
                PluginValue::Float(result.unadjusted_effect),
            ),
            ("unadjusted_se", PluginValue::Float(result.unadjusted_se)),
            (
                "variance_reduction",
                PluginValue::Float(result.variance_reduction),
            ),
            (
                "adjusted_variance",
                PluginValue::Float(result.adjusted_variance),
            ),
            (
                "unadjusted_variance",
                PluginValue::Float(result.unadjusted_variance),
            ),
            ("n_treatment", PluginValue::Int(result.n_treatment as i64)),
            ("n_control", PluginValue::Int(result.n_control as i64)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_dml_crossfit(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["folds"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "dml_crossfit: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("dml_crossfit: y column must be a string"))?;
    let d_name = arg(args, 2, "d")?
        .as_str()
        .ok_or_else(|| PluginError::new("dml_crossfit: treatment column must be a string"))?;
    let x_names = string_list(args.get(3))?.unwrap_or_default();
    let y = Array1::from(column_f64(table, y_name)?);
    let d = Array1::from(column_f64(table, d_name)?);
    let x = table_column_matrix(table, &x_names, "dml_crossfit")?;
    let n_folds = match options.get("folds") {
        Some(PluginValue::Int(value)) => Some(*value as usize),
        Some(PluginValue::Float(value)) => Some(*value as usize),
        None | Some(PluginValue::Nil) => None,
        _ => return Err(PluginError::new("dml_crossfit: folds must be an integer")),
    };
    let result = greeners::dml_crossfit::DML::fit(&y, &d, &x, n_folds)
        .map_err(|error| PluginError::new(error.to_string()))?;
    let theta_names = vec!["theta".to_string()];
    let coefficients = coef_table(
        &theta_names,
        &[result.theta],
        &[result.se],
        &[result.t_stat],
        &[result.p_value],
    )?;
    let summary = format!("DMLCrossfit(theta={:.4}, n={})", result.theta, result.n_obs);
    let display = result.to_string();
    let mut model = PluginModel::new("DmlResult", summary).with_display(display);
    model.fit.insert("theta".into(), result.theta);
    model.fit.insert("se".into(), result.se);
    model.fit.insert("t_stat".into(), result.t_stat);
    model.fit.insert("p_value".into(), result.p_value);
    model.fit.insert("ci_low".into(), result.ci[0]);
    model.fit.insert("ci_high".into(), result.ci[1]);
    model.fit.insert("n_folds".into(), result.n_folds as f64);
    model.fit.insert("g_mse".into(), result.g_mse);
    model.fit.insert("m_mse".into(), result.m_mse);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model
        .fit
        .insert("n_confounders".into(), result.n_confounders as f64);
    model
        .extras
        .insert("coefficients".into(), PluginValue::Table(coefficients));
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("theta", PluginValue::Float(result.theta)),
            ("se", PluginValue::Float(result.se)),
            ("t_stat", PluginValue::Float(result.t_stat)),
            ("p_value", PluginValue::Float(result.p_value)),
            ("ci_low", PluginValue::Float(result.ci[0])),
            ("ci_high", PluginValue::Float(result.ci[1])),
            ("n_folds", PluginValue::Int(result.n_folds as i64)),
            ("g_mse", PluginValue::Float(result.g_mse)),
            ("m_mse", PluginValue::Float(result.m_mse)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            (
                "n_confounders",
                PluginValue::Int(result.n_confounders as i64),
            ),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_bsc(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["prior"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "bsc: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("bsc: y_var must be a string"))?;
    let control_names = string_list(args.get(2))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("bsc: control_vars must be non-empty"))?;
    let treatment_period = match arg(args, 3, "period")? {
        PluginValue::Int(value) if *value >= 0 => *value as usize,
        PluginValue::Float(value) if *value >= 0.0 => *value as usize,
        _ => return Err(PluginError::new("bsc: treatment_period must be integer")),
    };
    let prior = match options.get("prior") {
        Some(PluginValue::Float(value)) => Some(*value),
        Some(PluginValue::Int(value)) => Some(*value as f64),
        None | Some(PluginValue::Nil) => None,
        _ => return Err(PluginError::new("bsc: prior must be numeric")),
    };
    let y = Array1::from(column_f64(table, y_name)?);
    let controls = table_column_matrix(table, &control_names, "bsc")?;
    let result = greeners::bayesian_sc::BayesianSC::fit(&y, &controls, treatment_period, prior)
        .map_err(|error| PluginError::new(error.to_string()))?;
    let tau_names = vec!["tau".to_string()];
    let coefficients = coef_table(
        &tau_names,
        &[result.tau],
        &[result.tau_sd],
        &[result.t_stat],
        &[result.p_value],
    )?;
    let effect: Vec<f64> = result
        .observed
        .iter()
        .zip(result.counterfactual.iter())
        .map(|(a, b)| a - b)
        .collect();
    let summary = format!(
        "BayesianSC(tau={:.4}, n_controls={}, n_pre={})",
        result.tau, result.n_controls, result.n_pre
    );
    let display = result.to_string();
    let mut model = PluginModel::new("BayesianScResult", summary).with_display(display);
    model.fit.insert("tau".into(), result.tau);
    model.fit.insert("tau_sd".into(), result.tau_sd);
    model.fit.insert("sigma2".into(), result.sigma2);
    model.fit.insert("p_value".into(), result.p_value);
    model.fit.insert("t_stat".into(), result.t_stat);
    model.fit.insert("log_marginal".into(), result.log_marginal);
    model
        .fit
        .insert("cumulative_effect".into(), result.cumulative_effect);
    model.fit.insert("tau_ci_low".into(), result.tau_ci[0]);
    model.fit.insert("tau_ci_high".into(), result.tau_ci[1]);
    model
        .fit
        .insert("n_controls".into(), result.n_controls as f64);
    model.fit.insert("n_pre".into(), result.n_pre as f64);
    model.fit.insert("n_post".into(), result.n_post as f64);
    model
        .fit
        .insert("prior_precision".into(), result.prior_precision);
    model
        .extras
        .insert("coefficients".into(), PluginValue::Table(coefficients));
    model.extras.insert(
        "weights".into(),
        PluginValue::float_array(result.weights.to_vec()),
    );
    model.extras.insert(
        "observed".into(),
        PluginValue::float_array(result.observed.to_vec()),
    );
    model.extras.insert(
        "counterfactual".into(),
        PluginValue::float_array(result.counterfactual.to_vec()),
    );
    model
        .extras
        .insert("effect".into(), PluginValue::float_array(effect));
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("tau", PluginValue::Float(result.tau)),
            ("tau_sd", PluginValue::Float(result.tau_sd)),
            ("sigma2", PluginValue::Float(result.sigma2)),
            ("p_value", PluginValue::Float(result.p_value)),
            ("t_stat", PluginValue::Float(result.t_stat)),
            ("log_marginal", PluginValue::Float(result.log_marginal)),
            (
                "cumulative_effect",
                PluginValue::Float(result.cumulative_effect),
            ),
            ("tau_ci_low", PluginValue::Float(result.tau_ci[0])),
            ("tau_ci_high", PluginValue::Float(result.tau_ci[1])),
            ("n_controls", PluginValue::Int(result.n_controls as i64)),
            ("n_pre", PluginValue::Int(result.n_pre as i64)),
            ("n_post", PluginValue::Int(result.n_post as i64)),
            (
                "prior_precision",
                PluginValue::Float(result.prior_precision),
            ),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_causal_impact(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["period"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "causal_impact: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("causal_impact: y column must be a string"))?;
    let control_names = string_list(args.get(2))?.unwrap_or_default();
    let treatment_period = match options.get("period") {
        Some(PluginValue::Int(value)) if *value >= 0 => *value as usize,
        Some(PluginValue::Float(value)) if *value >= 0.0 => *value as usize,
        _ => {
            return Err(PluginError::new(
                "causal_impact() requires period=N option (treatment start index)",
            ))
        }
    };
    let y = Array1::from(column_f64(table, y_name)?);
    let controls = table_column_matrix(table, &control_names, "causal_impact")?;
    let result = greeners::causal_impact::CausalImpact::fit(
        &y,
        &controls,
        treatment_period,
        Some(control_names),
    )
    .map_err(|error| PluginError::new(error.to_string()))?;
    let mut coef_names = vec!["const".to_string()];
    coef_names.extend(result.control_names.clone());
    let control_coef =
        coefficients_table_plugin(&coef_names, result.coefficients.as_slice().unwrap_or(&[]))?;
    let avg_names = vec!["avg_effect".to_string()];
    let avg_effect = posterior_coef_table(
        &avg_names,
        &[result.avg_effect],
        &[result.avg_effect_sd],
        &[result.avg_effect_ci[0]],
        &[result.avg_effect_ci[1]],
        &[result.p_effect_positive],
    )?;
    let summary = format!(
        "CausalImpact(avg_effect={:.4}, n_pre={}, n_post={})",
        result.avg_effect, result.n_pre, result.n_post
    );
    let display = result.to_string();
    let mut model = PluginModel::new("CausalImpactResult", summary).with_display(display);
    model.fit.insert("avg_effect".into(), result.avg_effect);
    model
        .fit
        .insert("avg_effect_sd".into(), result.avg_effect_sd);
    model
        .fit
        .insert("p_effect_positive".into(), result.p_effect_positive);
    model.fit.insert("total_effect".into(), result.total_effect);
    model
        .fit
        .insert("total_effect_sd".into(), result.total_effect_sd);
    model
        .fit
        .insert("total_effect_ci_low".into(), result.total_effect_ci[0]);
    model
        .fit
        .insert("total_effect_ci_high".into(), result.total_effect_ci[1]);
    model
        .fit
        .insert("pre_r_squared".into(), result.pre_r_squared);
    model.fit.insert("n_pre".into(), result.n_pre as f64);
    model.fit.insert("n_post".into(), result.n_post as f64);
    model.extras.insert(
        "control_coefficients".into(),
        PluginValue::Table(control_coef),
    );
    model
        .extras
        .insert("avg_effect".into(), PluginValue::Table(avg_effect));
    model
        .extras
        .insert("y".into(), PluginValue::float_array(result.y.to_vec()));
    model.extras.insert(
        "counterfactual".into(),
        PluginValue::float_array(result.counterfactual.to_vec()),
    );
    model.extras.insert(
        "counterfactual_sd".into(),
        PluginValue::float_array(result.counterfactual_sd.to_vec()),
    );
    model.extras.insert(
        "pointwise_effect".into(),
        PluginValue::float_array(result.pointwise_effect.to_vec()),
    );
    model.extras.insert(
        "cumulative_effect".into(),
        PluginValue::float_array(result.cumulative_effect.to_vec()),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("avg_effect", PluginValue::Float(result.avg_effect)),
            ("avg_effect_sd", PluginValue::Float(result.avg_effect_sd)),
            (
                "p_effect_positive",
                PluginValue::Float(result.p_effect_positive),
            ),
            ("total_effect", PluginValue::Float(result.total_effect)),
            (
                "total_effect_sd",
                PluginValue::Float(result.total_effect_sd),
            ),
            (
                "total_effect_ci_low",
                PluginValue::Float(result.total_effect_ci[0]),
            ),
            (
                "total_effect_ci_high",
                PluginValue::Float(result.total_effect_ci[1]),
            ),
            ("pre_r_squared", PluginValue::Float(result.pre_r_squared)),
            ("n_pre", PluginValue::Int(result.n_pre as i64)),
            ("n_post", PluginValue::Int(result.n_post as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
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

fn handle_sfa(
    kind: &str,
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["terms"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "sfa_production: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("sfa_production: y column must be a string"))?;
    let x_names = string_list(args.get(2))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("sfa_production: regressor list is empty"))?;
    let mut design_options = BTreeMap::new();
    if let Some(terms) = options.get("terms") {
        design_options.insert("terms".to_string(), terms.clone());
    }
    let x_value = PluginValue::List(x_names.iter().cloned().map(PluginValue::Text).collect());
    let (y, x, _display_terms) = build_table_design(
        table,
        y_name,
        Some(&x_value),
        &design_options,
        true,
        "const",
        "sfa_production",
    )?;
    let result = if kind == "production" {
        greeners::stochastic_frontier::StochasticFrontier::fit_production(&y, &x, Some(x_names))
    } else {
        greeners::stochastic_frontier::StochasticFrontier::fit_cost(&y, &x, Some(x_names))
    }
    .map_err(|error| PluginError::new(error.to_string()))?;
    let names: Vec<String> = std::iter::once("const".to_string())
        .chain(result.variable_names.clone().unwrap_or_default())
        .collect();
    let summary = format!(
        "SFA({}), n={}, lambda={:.4}, gamma={:.4}",
        result.model_type, result.n_obs, result.lambda, result.gamma
    );
    let display = result.to_string();
    let coefficients = coef_table(
        &names,
        result.beta.as_slice().unwrap_or(&[]),
        result.std_errors.as_slice().unwrap_or(&[]),
        result.t_values.as_slice().unwrap_or(&[]),
        result.p_values.as_slice().unwrap_or(&[]),
    )?;
    let mut model = PluginModel::new("SfaResult", summary)
        .with_coefficients(
            names,
            result.beta.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display);
    model.fit.insert("sigma_v".into(), result.sigma_v);
    model.fit.insert("sigma_u".into(), result.sigma_u);
    model.fit.insert("sigma".into(), result.sigma);
    model.fit.insert("lambda".into(), result.lambda);
    model.fit.insert("gamma".into(), result.gamma);
    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);
    model.fit.insert("log_lik".into(), result.log_likelihood);
    model
        .fit
        .insert("mean_efficiency".into(), result.mean_efficiency);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model
        .extras
        .insert("coefficients".into(), PluginValue::Table(coefficients));
    model.extras.insert(
        "efficiency".into(),
        PluginValue::float_array(result.efficiency.to_vec()),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("model_type", PluginValue::Text(result.model_type.clone())),
            ("sigma_v", PluginValue::Float(result.sigma_v)),
            ("sigma_u", PluginValue::Float(result.sigma_u)),
            ("sigma", PluginValue::Float(result.sigma)),
            ("lambda", PluginValue::Float(result.lambda)),
            ("gamma", PluginValue::Float(result.gamma)),
            ("log_likelihood", PluginValue::Float(result.log_likelihood)),
            (
                "mean_efficiency",
                PluginValue::Float(result.mean_efficiency),
            ),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_bayes_sfa(
    kind: &str,
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["burn", "draws", "terms"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "bayes_sfa_production: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("bayes_sfa_production: y column must be a string"))?;
    let x_names = string_list(args.get(2))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("bayes_sfa_production: regressor list is empty"))?;
    let mut design_options = BTreeMap::new();
    if let Some(terms) = options.get("terms") {
        design_options.insert("terms".to_string(), terms.clone());
    }
    let x_value = PluginValue::List(x_names.iter().cloned().map(PluginValue::Text).collect());
    let (y, x, _display_terms) = build_table_design(
        table,
        y_name,
        Some(&x_value),
        &design_options,
        true,
        "const",
        "bayes_sfa_production",
    )?;
    let n_burn = parse_nonneg_option(options, "burn", 1000, "bayes_sfa_production")?;
    let n_draws = parse_nonneg_option(options, "draws", 2000, "bayes_sfa_production")?;
    let result = if kind == "production" {
        greeners::bayesian_sfa::BayesianSFA::fit_production(&y, &x, Some(x_names), n_burn, n_draws)
    } else {
        greeners::bayesian_sfa::BayesianSFA::fit_cost(&y, &x, Some(x_names), n_burn, n_draws)
    }
    .map_err(|error| PluginError::new(error.to_string()))?;
    let names: Vec<String> = std::iter::once("const".to_string())
        .chain(result.variable_names.clone().unwrap_or_default())
        .collect();
    let summary = format!(
        "BayesSFA({}), n={}, mean_eff={:.4}",
        result.model_type, result.n_obs, result.mean_efficiency
    );
    let display = result.to_string();
    let coefficients = posterior_coef_table(
        &names,
        result.beta.as_slice().unwrap_or(&[]),
        result.beta_sd.as_slice().unwrap_or(&[]),
        result.beta_ci_low.as_slice().unwrap_or(&[]),
        result.beta_ci_high.as_slice().unwrap_or(&[]),
        result.beta.as_slice().unwrap_or(&[]),
    )?;
    let mut model = PluginModel::new("BayesianSfaResult", summary).with_display(display);
    model.fit.insert("sigma_v".into(), result.sigma_v);
    model.fit.insert("sigma_u".into(), result.sigma_u);
    model.fit.insert("lambda".into(), result.lambda);
    model.fit.insert("gamma".into(), result.gamma);
    model
        .fit
        .insert("mean_efficiency".into(), result.mean_efficiency);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model.fit.insert("n_draws".into(), result.n_draws as f64);
    model
        .extras
        .insert("coefficients".into(), PluginValue::Table(coefficients));
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("model_type", PluginValue::Text(result.model_type.clone())),
            ("sigma_v", PluginValue::Float(result.sigma_v)),
            ("sigma_u", PluginValue::Float(result.sigma_u)),
            ("lambda", PluginValue::Float(result.lambda)),
            ("gamma", PluginValue::Float(result.gamma)),
            (
                "mean_efficiency",
                PluginValue::Float(result.mean_efficiency),
            ),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_draws", PluginValue::Int(result.n_draws as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_bayes_lm(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["terms"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "bayes_lm: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("bayes_lm: y column must be a string"))?;
    let x_names = string_list(args.get(2))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("bayes_lm: regressor list is empty"))?;
    let mut design_options = BTreeMap::new();
    if let Some(terms) = options.get("terms") {
        design_options.insert("terms".to_string(), terms.clone());
    }
    let x_value = PluginValue::List(x_names.iter().cloned().map(PluginValue::Text).collect());
    let (y, x, _display_terms) = build_table_design(
        table,
        y_name,
        Some(&x_value),
        &design_options,
        true,
        "const",
        "bayes_lm",
    )?;
    let result = greeners::bayesian_linear::BayesianLinear::fit(&y, &x, Some(x_names))
        .map_err(|error| PluginError::new(error.to_string()))?;
    let names: Vec<String> = std::iter::once("const".to_string())
        .chain(result.variable_names.clone())
        .collect();
    let ci_low = result.beta_ci.column(0).to_owned();
    let ci_high = result.beta_ci.column(1).to_owned();
    let sd = result.beta_cov.diag().mapv(f64::sqrt);
    let summary = format!(
        "BayesLM(sigma2={:.4}, R2={:.4}), n={}, pred={}",
        result.sigma2, result.r_squared, result.n_obs, result.n_pred
    );
    let display = result.to_string();
    let coefficients = posterior_coef_table(
        &names,
        result.beta.as_slice().unwrap_or(&[]),
        sd.as_slice().unwrap_or(&[]),
        ci_low.as_slice().unwrap_or(&[]),
        ci_high.as_slice().unwrap_or(&[]),
        result.p_positive.as_slice().unwrap_or(&[]),
    )?;
    let beta_cov = matrix_table(&result.beta_cov, &names)?;
    let mut model = PluginModel::new("BayesianLinearResult", summary).with_display(display);
    model.fit.insert("sigma2".into(), result.sigma2);
    model.fit.insert("sigma2_shape".into(), result.sigma2_shape);
    model.fit.insert("sigma2_scale".into(), result.sigma2_scale);
    model.fit.insert("a_prior".into(), result.a_prior);
    model.fit.insert("b_prior".into(), result.b_prior);
    model.fit.insert("log_marginal".into(), result.log_marginal);
    model.fit.insert("r_squared".into(), result.r_squared);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model.fit.insert("n_pred".into(), result.n_pred as f64);
    model
        .extras
        .insert("coefficients".into(), PluginValue::Table(coefficients));
    model
        .extras
        .insert("beta_cov".into(), PluginValue::Table(beta_cov));
    model.extras.insert(
        "fitted".into(),
        PluginValue::float_array(result.fitted.to_vec()),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("sigma2", PluginValue::Float(result.sigma2)),
            ("sigma2_shape", PluginValue::Float(result.sigma2_shape)),
            ("sigma2_scale", PluginValue::Float(result.sigma2_scale)),
            ("a_prior", PluginValue::Float(result.a_prior)),
            ("b_prior", PluginValue::Float(result.b_prior)),
            ("log_marginal", PluginValue::Float(result.log_marginal)),
            ("r_squared", PluginValue::Float(result.r_squared)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_pred", PluginValue::Int(result.n_pred as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_msvar(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["regimes", "lags"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "msvar: first argument must be a DataFrame/table",
            ))
        }
    };
    let columns = string_list(args.get(1))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("msvar: column list is empty"))?;
    let n_regimes = parse_nonneg_option(options, "regimes", 2, "msvar")?;
    let lags = parse_nonneg_option(options, "lags", 1, "msvar")?;
    let y_mat = table_column_matrix(table, &columns, "msvar")?;
    let result = greeners::ms_var::MSVAR::fit(&y_mat, n_regimes, lags, Some(columns))
        .map_err(|error| PluginError::new(error.to_string()))?;
    let var_names = &result.var_names;
    let lag_names: Vec<String> = var_param_names_plugin(result.n_vars, result.lags, var_names)
        .into_iter()
        .skip(1)
        .collect();
    let regime_names: Vec<String> = (0..result.n_regimes)
        .map(|i| format!("Regime{i}"))
        .collect();
    let summary = format!(
        "MSVAR(regimes={}, lags={}), n={}, vars={}",
        result.n_regimes, result.lags, result.n_obs, result.n_vars
    );
    let display = result.to_string();
    let mut model = PluginModel::new("MsVarResult", summary).with_display(display);
    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);
    model.fit.insert("log_lik".into(), result.log_likelihood);
    model.fit.insert("aic".into(), result.aic);
    model.fit.insert("bic".into(), result.bic);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model.fit.insert("n_vars".into(), result.n_vars as f64);
    model
        .fit
        .insert("n_regimes".into(), result.n_regimes as f64);
    model.fit.insert("lags".into(), result.lags as f64);
    model.extras.insert(
        "regime_intercepts".into(),
        PluginValue::Table(matrix_table(&result.regime_intercepts, var_names)?),
    );
    model.extras.insert(
        "ar_coeffs".into(),
        PluginValue::Table(matrix_table(&result.ar_coeffs, &lag_names)?),
    );
    model.extras.insert(
        "regime_covariances".into(),
        array3_to_plugin_tables(&result.regime_covariances, var_names)?,
    );
    model.extras.insert(
        "transition_matrix".into(),
        PluginValue::Table(matrix_table(&result.transition_matrix, &regime_names)?),
    );
    model.extras.insert(
        "filtered_probs".into(),
        PluginValue::Table(matrix_table(&result.filtered_probs, &regime_names)?),
    );
    model.extras.insert(
        "smoothed_probs".into(),
        PluginValue::Table(matrix_table(&result.smoothed_probs, &regime_names)?),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("log_likelihood", PluginValue::Float(result.log_likelihood)),
            ("aic", PluginValue::Float(result.aic)),
            ("bic", PluginValue::Float(result.bic)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_vars", PluginValue::Int(result.n_vars as i64)),
            ("n_regimes", PluginValue::Int(result.n_regimes as i64)),
            ("lags", PluginValue::Int(result.lags as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_favar(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["factors", "lags", "irf", "observed"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "favar: first argument must be a DataFrame/table",
            ))
        }
    };
    let x_cols = string_list(args.get(1))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("favar: column list is empty"))?;
    let observed_col = option_string(options, "observed")?
        .ok_or_else(|| PluginError::new("favar() requires observed=\"column\" option"))?;
    let n_factors = parse_nonneg_option(options, "factors", 2, "favar")?;
    let lags = parse_nonneg_option(options, "lags", 1, "favar")?;
    let irf_steps = parse_nonneg_option(options, "irf", 0, "favar")?;
    let x_mat = table_column_matrix(table, &x_cols, "favar")?;
    let obs_vec = column_f64(table, &observed_col).map_err(|error| {
        PluginError::new(format!("favar: observed column '{observed_col}': {error}"))
    })?;
    let obs_mat = Array2::from_shape_vec((obs_vec.len(), 1), obs_vec)
        .map_err(|error| PluginError::new(error.to_string()))?;
    let result = greeners::favar::FAVAR::fit(
        &x_mat,
        &obs_mat,
        n_factors,
        lags,
        irf_steps,
        None,
        Some(vec![observed_col]),
    )
    .map_err(|error| PluginError::new(error.to_string()))?;
    let all_names: Vec<String> = result
        .factor_names
        .iter()
        .chain(result.observed_names.iter())
        .cloned()
        .collect();
    let k = all_names.len();
    let var_names = var_param_names_plugin(k, result.lags, &all_names);
    let summary = format!(
        "FAVAR(factors={}, observed={}, lags={}), n={}, R2={:.4}",
        result.n_factors,
        result.n_observed,
        result.lags,
        result.n_obs,
        result.total_variance_explained
    );
    let display = result.to_string();
    let mut model = PluginModel::new("FavarResult", summary).with_display(display);
    model.fit.insert(
        "total_variance_explained".into(),
        result.total_variance_explained,
    );
    model.fit.insert("aic".into(), result.aic);
    model.fit.insert("bic".into(), result.bic);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model.fit.insert("n_series".into(), result.n_series as f64);
    model
        .fit
        .insert("n_factors".into(), result.n_factors as f64);
    model
        .fit
        .insert("n_observed".into(), result.n_observed as f64);
    model.fit.insert("lags".into(), result.lags as f64);
    model.extras.insert(
        "factors".into(),
        PluginValue::Table(matrix_table(&result.factors, &result.factor_names)?),
    );
    model.extras.insert(
        "loadings".into(),
        PluginValue::Table(matrix_table(&result.loadings, &result.factor_names)?),
    );
    model.extras.insert(
        "var_coeffs".into(),
        PluginValue::Table(matrix_table(&result.var_coeffs, &var_names)?),
    );
    model.extras.insert(
        "var_sigma".into(),
        PluginValue::Table(matrix_table(&result.var_sigma, &all_names)?),
    );
    model.extras.insert(
        "irf".into(),
        if irf_steps > 0 {
            array3_to_plugin_tables(&result.irf, &all_names)?
        } else {
            PluginValue::List(Vec::new())
        },
    );
    model.extras.insert(
        "variance_explained".into(),
        PluginValue::float_array(result.variance_explained.to_vec()),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            (
                "total_variance_explained",
                PluginValue::Float(result.total_variance_explained),
            ),
            ("aic", PluginValue::Float(result.aic)),
            ("bic", PluginValue::Float(result.bic)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_series", PluginValue::Int(result.n_series as i64)),
            ("n_factors", PluginValue::Int(result.n_factors as i64)),
            ("n_observed", PluginValue::Int(result.n_observed as i64)),
            ("lags", PluginValue::Int(result.lags as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_johansen_break(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["lags", "breaks"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "johansen_break: first argument must be a DataFrame/table",
            ))
        }
    };
    let columns = string_list(args.get(1))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("johansen_break: column list is empty"))?;
    let lags = parse_nonneg_option(options, "lags", 1, "johansen_break")?;
    let break_points: Vec<usize> = match options.get("breaks") {
        Some(PluginValue::Array(array)) => {
            if let Some(values) = array.as_any().downcast_ref::<Int64Array>() {
                values
                    .iter()
                    .filter_map(|value| value.map(|v| v as usize))
                    .collect()
            } else if let Some(values) = array.as_any().downcast_ref::<Float64Array>() {
                values
                    .iter()
                    .filter_map(|value| value.map(|v| v as usize))
                    .collect()
            } else {
                Vec::new()
            }
        }
        Some(PluginValue::List(items)) => items
            .iter()
            .filter_map(|item| match item {
                PluginValue::Int(value) => Some(*value as usize),
                PluginValue::Float(value) => Some(*value as usize),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    };
    let y_mat = table_column_matrix(table, &columns, "johansen_break")?;
    let result = greeners::johansen_break::JohansenBreak::fit(&y_mat, lags, &break_points)
        .map_err(|error| PluginError::new(error.to_string()))?;
    let cv_names: Vec<String> = (0..result.cointegration_rank)
        .map(|i| format!("CV{}", i + 1))
        .collect();
    let summary = format!(
        "JohansenBreak(rank={}, breaks={}), n={}, vars={}",
        result.cointegration_rank, result.n_breaks, result.n_obs, result.n_vars
    );
    let display = result.to_string();
    let mut model = PluginModel::new("JohansenBreakResult", summary).with_display(display);
    model.fit.insert(
        "cointegration_rank".into(),
        result.cointegration_rank as f64,
    );
    model.fit.insert("n_vars".into(), result.n_vars as f64);
    model.fit.insert("lags".into(), result.lags as f64);
    model.fit.insert("n_breaks".into(), result.n_breaks as f64);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model.extras.insert(
        "trace_stats".into(),
        PluginValue::float_array(result.trace_stats.to_vec()),
    );
    model.extras.insert(
        "lambda_max_stats".into(),
        PluginValue::float_array(result.lambda_max_stats.to_vec()),
    );
    model.extras.insert(
        "trace_cv_5".into(),
        PluginValue::float_array(result.trace_cv_5.to_vec()),
    );
    model.extras.insert(
        "lambda_max_cv_5".into(),
        PluginValue::float_array(result.lambda_max_cv_5.to_vec()),
    );
    model.extras.insert(
        "eigenvalues".into(),
        PluginValue::float_array(result.eigenvalues.to_vec()),
    );
    model.extras.insert(
        "cointegrating_vectors".into(),
        PluginValue::Table(matrix_table(&result.cointegrating_vectors, &cv_names)?),
    );
    model.extras.insert(
        "break_points".into(),
        PluginValue::int_array(
            result
                .break_points
                .iter()
                .map(|value| *value as i64)
                .collect(),
        ),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            (
                "cointegration_rank",
                PluginValue::Int(result.cointegration_rank as i64),
            ),
            ("n_vars", PluginValue::Int(result.n_vars as i64)),
            ("lags", PluginValue::Int(result.lags as i64)),
            ("n_breaks", PluginValue::Int(result.n_breaks as i64)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_tvp_var(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["lags"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "tvp_var: first argument must be a DataFrame/table",
            ))
        }
    };
    let columns = string_list(args.get(1))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("tvp_var: column list is empty"))?;
    let lags = parse_nonneg_option(options, "lags", 1, "tvp_var")?;
    let y_mat = table_column_matrix(table, &columns, "tvp_var")?;
    let result = greeners::tvp_var::TvpVar::fit(&y_mat, lags, Some(columns))
        .map_err(|error| PluginError::new(error.to_string()))?;
    let var_names = &result.var_names;
    let summary = format!(
        "TVP-VAR(lags={}), n={}, vars={}",
        result.lags, result.n_obs, result.n_vars
    );
    let display = result.to_string();
    let mut model = PluginModel::new("TvpVarResult", summary).with_display(display);
    model.fit.insert("q_scale".into(), result.q_scale);
    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);
    model.fit.insert("log_lik".into(), result.log_likelihood);
    model.fit.insert("aic".into(), result.aic);
    model.fit.insert("bic".into(), result.bic);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model.fit.insert("n_vars".into(), result.n_vars as f64);
    model.fit.insert("lags".into(), result.lags as f64);
    model
        .fit
        .insert("n_regressors".into(), result.n_regressors as f64);
    model.extras.insert(
        "beta_smoothed".into(),
        array3_to_plugin_tables(&result.beta_smoothed, var_names)?,
    );
    model.extras.insert(
        "sigma".into(),
        PluginValue::Table(matrix_table(&result.sigma, var_names)?),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("q_scale", PluginValue::Float(result.q_scale)),
            ("log_likelihood", PluginValue::Float(result.log_likelihood)),
            ("aic", PluginValue::Float(result.aic)),
            ("bic", PluginValue::Float(result.bic)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_vars", PluginValue::Int(result.n_vars as i64)),
            ("lags", PluginValue::Int(result.lags as i64)),
            ("n_regressors", PluginValue::Int(result.n_regressors as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_qvar(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["lags", "tau", "boot"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "qvar: first argument must be a DataFrame/table",
            ))
        }
    };
    let columns = string_list(args.get(1))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("qvar: column list is empty"))?;
    let lags = parse_nonneg_option(options, "lags", 1, "qvar")?;
    let tau = match options.get("tau") {
        Some(PluginValue::Float(value)) => *value,
        Some(PluginValue::Int(value)) => *value as f64,
        None | Some(PluginValue::Nil) => 0.5,
        _ => return Err(PluginError::new("qvar: tau must be numeric")),
    };
    let n_boot = parse_nonneg_option(options, "boot", 100, "qvar")?;
    let y_mat = table_column_matrix(table, &columns, "qvar")?;
    let result = greeners::quantile_var::QuantileVAR::fit(&y_mat, lags, tau, n_boot, Some(columns))
        .map_err(|error| PluginError::new(error.to_string()))?;
    let var_names = &result.var_names;
    let param_names = var_param_names_plugin(result.n_vars, result.lags, var_names);
    let summary = format!(
        "QVAR(tau={:.2}, lags={}), n={}, vars={}",
        result.tau, result.lags, result.n_obs, result.n_vars
    );
    let display = result.to_string();
    let mut model = PluginModel::new("QuantileVarResult", summary).with_display(display);
    model.fit.insert("tau".into(), result.tau);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model.fit.insert("n_vars".into(), result.n_vars as f64);
    model.fit.insert("lags".into(), result.lags as f64);
    model.extras.insert(
        "coeffs".into(),
        PluginValue::Table(matrix_table(&result.coeffs, &param_names)?),
    );
    model.extras.insert(
        "std_errors".into(),
        PluginValue::Table(matrix_table(&result.std_errors, &param_names)?),
    );
    model.extras.insert(
        "t_values".into(),
        PluginValue::Table(matrix_table(&result.t_values, &param_names)?),
    );
    model.extras.insert(
        "p_values".into(),
        PluginValue::Table(matrix_table(&result.p_values, &param_names)?),
    );
    model.extras.insert(
        "pseudo_r2".into(),
        PluginValue::float_array(result.pseudo_r2.to_vec()),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("tau", PluginValue::Float(result.tau)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_vars", PluginValue::Int(result.n_vars as i64)),
            ("lags", PluginValue::Int(result.lags as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_tvar(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["lags", "delay", "q"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "tvar: first argument must be a DataFrame/table",
            ))
        }
    };
    let columns = string_list(args.get(1))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("tvar: column list is empty"))?;
    let lags = parse_nonneg_option(options, "lags", 1, "tvar")?;
    let max_delay = parse_nonneg_option(options, "delay", 1, "tvar")?;
    let q_col = option_string(options, "q")?
        .ok_or_else(|| PluginError::new("tvar() requires q=\"threshold_var\" option"))?;
    let y_mat = table_column_matrix(table, &columns, "tvar")?;
    let q = Array1::from(column_f64(table, &q_col).map_err(|error| {
        PluginError::new(format!("tvar: threshold variable '{q_col}': {error}"))
    })?);
    let result = greeners::tvar::TVAR::fit(&y_mat, &q, lags, max_delay, Some(columns))
        .map_err(|error| PluginError::new(error.to_string()))?;
    let var_names = &result.var_names;
    let lag_names: Vec<String> = var_param_names_plugin(result.n_vars, result.lags, var_names)
        .into_iter()
        .skip(1)
        .collect();
    let summary = format!(
        "TVAR(threshold={:.4}, delay={}), vars={}",
        result.threshold, result.delay, result.n_vars
    );
    let display = result.to_string();
    let mut model = PluginModel::new("TvarResult", summary).with_display(display);
    model.fit.insert("threshold".into(), result.threshold);
    model.fit.insert("delay".into(), result.delay as f64);
    model.fit.insert("n_low".into(), result.n_low as f64);
    model.fit.insert("n_high".into(), result.n_high as f64);
    model.fit.insert("rss".into(), result.rss);
    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);
    model.fit.insert("log_lik".into(), result.log_likelihood);
    model.fit.insert("aic".into(), result.aic);
    model.fit.insert("bic".into(), result.bic);
    model.fit.insert("n_vars".into(), result.n_vars as f64);
    model.fit.insert("lags".into(), result.lags as f64);
    model.extras.insert(
        "coeffs_low".into(),
        PluginValue::Table(matrix_table(&result.coeffs_low, &lag_names)?),
    );
    model.extras.insert(
        "coeffs_high".into(),
        PluginValue::Table(matrix_table(&result.coeffs_high, &lag_names)?),
    );
    model.extras.insert(
        "se_low".into(),
        PluginValue::Table(matrix_table(&result.se_low, &lag_names)?),
    );
    model.extras.insert(
        "se_high".into(),
        PluginValue::Table(matrix_table(&result.se_high, &lag_names)?),
    );
    model.extras.insert(
        "t_low".into(),
        PluginValue::Table(matrix_table(&result.t_low, &lag_names)?),
    );
    model.extras.insert(
        "t_high".into(),
        PluginValue::Table(matrix_table(&result.t_high, &lag_names)?),
    );
    model.extras.insert(
        "p_low".into(),
        PluginValue::Table(matrix_table(&result.p_low, &lag_names)?),
    );
    model.extras.insert(
        "p_high".into(),
        PluginValue::Table(matrix_table(&result.p_high, &lag_names)?),
    );
    model.extras.insert(
        "cov_low".into(),
        PluginValue::Table(matrix_table(&result.cov_low, var_names)?),
    );
    model.extras.insert(
        "cov_high".into(),
        PluginValue::Table(matrix_table(&result.cov_high, var_names)?),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("threshold", PluginValue::Float(result.threshold)),
            ("delay", PluginValue::Int(result.delay as i64)),
            ("n_low", PluginValue::Int(result.n_low as i64)),
            ("n_high", PluginValue::Int(result.n_high as i64)),
            ("rss", PluginValue::Float(result.rss)),
            ("log_likelihood", PluginValue::Float(result.log_likelihood)),
            ("aic", PluginValue::Float(result.aic)),
            ("bic", PluginValue::Float(result.bic)),
            ("n_vars", PluginValue::Int(result.n_vars as i64)),
            ("lags", PluginValue::Int(result.lags as i64)),
            (
                "threshold_var",
                PluginValue::Text(result.threshold_var.clone()),
            ),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_bvar(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["lags", "lambda1", "lambda2", "lambda3"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "bvar: first argument must be a DataFrame/table",
            ))
        }
    };
    let columns = string_list(args.get(1))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("bvar: column list is empty"))?;
    let lags = parse_nonneg_option(options, "lags", 1, "bvar")?;
    let lambda = |key: &str| -> Result<Option<f64>, PluginError> {
        match options.get(key) {
            Some(PluginValue::Float(value)) => Ok(Some(*value)),
            Some(PluginValue::Int(value)) => Ok(Some(*value as f64)),
            None | Some(PluginValue::Nil) => Ok(None),
            _ => Err(PluginError::new(format!("bvar: {key} must be numeric"))),
        }
    };
    let lambda1 = lambda("lambda1")?;
    let lambda2 = lambda("lambda2")?;
    let lambda3 = lambda("lambda3")?;
    let y_mat = table_column_matrix(table, &columns, "bvar")?;
    let result = greeners::bvar::BVAR::fit(&y_mat, lags, lambda1, lambda2, lambda3, Some(columns))
        .map_err(|error| PluginError::new(error.to_string()))?;
    let var_names = &result.var_names;
    let n_vars = result.n_vars;
    let lags = result.lags;
    let params: Vec<f64> = result.coeffs.iter().copied().collect();
    let std_errors: Vec<f64> = result.std_errors.iter().copied().collect();
    let t_values: Vec<f64> = result.t_values.iter().copied().collect();
    let p_values: Vec<f64> = result.p_values.iter().copied().collect();
    let mut variable_names = Vec::with_capacity(params.len());
    for eq in var_names.iter() {
        for lag in 1..=lags {
            for name in var_names.iter() {
                variable_names.push(format!("{eq}_L{lag}.{name}"));
            }
        }
    }
    let param_names = var_param_names_plugin(n_vars, lags, var_names);
    let table_names: Vec<String> = param_names.iter().skip(1).cloned().collect();
    let summary = format!(
        "BVAR(lags={}), n={}, vars={}",
        result.lags, result.n_obs, result.n_vars
    );
    let display = result.to_string();
    let mut model = PluginModel::new("BvarResult", summary)
        .with_coefficients(variable_names, params, std_errors, t_values, p_values)
        .with_display(display);
    let lambda1 = result.hyperparams.first().copied().unwrap_or(0.0);
    let lambda2 = result.hyperparams.get(1).copied().unwrap_or(0.0);
    let lambda3 = result.hyperparams.get(2).copied().unwrap_or(0.0);
    let mu = result.hyperparams.get(3).copied().unwrap_or(0.0);
    model.fit.insert("lambda1".into(), lambda1);
    model.fit.insert("lambda2".into(), lambda2);
    model.fit.insert("lambda3".into(), lambda3);
    model.fit.insert("mu".into(), mu);
    model.fit.insert("log_marginal".into(), result.log_marginal);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model.fit.insert("n_vars".into(), result.n_vars as f64);
    model.fit.insert("lags".into(), result.lags as f64);
    model.extras.insert(
        "coeffs".into(),
        PluginValue::Table(matrix_table(&result.coeffs, &table_names)?),
    );
    model.extras.insert(
        "std_errors".into(),
        PluginValue::Table(matrix_table(&result.std_errors, &table_names)?),
    );
    model.extras.insert(
        "t_values".into(),
        PluginValue::Table(matrix_table(&result.t_values, &table_names)?),
    );
    model.extras.insert(
        "p_values".into(),
        PluginValue::Table(matrix_table(&result.p_values, &table_names)?),
    );
    model.extras.insert(
        "resid_cov".into(),
        PluginValue::Table(matrix_table(&result.resid_cov, var_names)?),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("lambda1", PluginValue::Float(lambda1)),
            ("lambda2", PluginValue::Float(lambda2)),
            ("lambda3", PluginValue::Float(lambda3)),
            ("mu", PluginValue::Float(mu)),
            ("log_marginal", PluginValue::Float(result.log_marginal)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_vars", PluginValue::Int(result.n_vars as i64)),
            ("lags", PluginValue::Int(result.lags as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_tvcopula(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["type"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "tvcopula: first argument must be a DataFrame/table",
            ))
        }
    };
    let columns = string_list(args.get(1))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("tvcopula: column list is empty"))?;
    let copula_type = match option_string(options, "type")?.as_deref() {
        None | Some("gaussian") | Some("normal") => greeners::tv_copula::TvCopulaType::Gaussian,
        Some("clayton") => greeners::tv_copula::TvCopulaType::Clayton,
        Some("gumbel") => greeners::tv_copula::TvCopulaType::Gumbel,
        Some(_) => {
            return Err(PluginError::new(
                "tvcopula: type must be gaussian, clayton, or gumbel",
            ))
        }
    };
    let x_mat = table_column_matrix(table, &columns, "tvcopula")?;
    let result = greeners::tv_copula::TvCopula::fit(&x_mat, copula_type, Some(columns))
        .map_err(|error| PluginError::new(error.to_string()))?;
    let summary = format!(
        "TvCopula({:?}), n={}, vars={}",
        result.copula_type, result.n_obs, result.n_vars
    );
    let display = result.to_string();
    let mut model = PluginModel::new("TvCopulaResult", summary).with_display(display);
    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);
    model.fit.insert("log_lik".into(), result.log_likelihood);
    model.fit.insert("aic".into(), result.aic);
    model.fit.insert("bic".into(), result.bic);
    model.fit.insert("mean_theta".into(), result.mean_theta);
    model.fit.insert("std_theta".into(), result.std_theta);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model.fit.insert("n_vars".into(), result.n_vars as f64);
    model.extras.insert(
        "theta_path".into(),
        PluginValue::float_array(result.theta_path.to_vec()),
    );
    model.extras.insert(
        "kendall_tau_path".into(),
        PluginValue::float_array(result.kendall_tau_path.to_vec()),
    );
    model.extras.insert(
        "dynamics_params".into(),
        PluginValue::float_array(result.dynamics_params.to_vec()),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            (
                "copula_type",
                PluginValue::Text(format!("{:?}", result.copula_type)),
            ),
            ("log_likelihood", PluginValue::Float(result.log_likelihood)),
            ("aic", PluginValue::Float(result.aic)),
            ("bic", PluginValue::Float(result.bic)),
            ("mean_theta", PluginValue::Float(result.mean_theta)),
            ("std_theta", PluginValue::Float(result.std_theta)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_vars", PluginValue::Int(result.n_vars as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_midas(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["freq", "lags", "poly"])?;
    let y_table = match arg(args, 0, "y data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "midas: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_col = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("midas: y column must be a string"))?;
    let x_table = match arg(args, 2, "x data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "midas: third argument must be a DataFrame/table",
            ))
        }
    };
    let x_col = arg(args, 3, "x")?
        .as_str()
        .ok_or_else(|| PluginError::new("midas: x column must be a string"))?;
    let freq = parse_nonneg_option(options, "freq", 3, "midas")?;
    let n_lags = parse_nonneg_option(options, "lags", 12, "midas")?;
    let poly = parse_nonneg_option(options, "poly", 2, "midas")?;
    let y = Array1::from(column_f64(y_table, y_col)?);
    let x = Array1::from(column_f64(x_table, x_col)?);
    let result = greeners::midas::Midas::fit(&y, &x, freq, n_lags, poly)
        .map_err(|error| PluginError::new(error.to_string()))?;
    let summary = format!(
        "MIDAS(beta={:.4}, R2={:.4}), n={}, lags={}",
        result.beta, result.r_squared, result.n_obs, result.n_lags
    );
    let display = result.to_string();
    let mut model = PluginModel::new("MidasResult", summary).with_display(display);
    model.fit.insert("alpha".into(), result.alpha);
    model.fit.insert("beta".into(), result.beta);
    model.fit.insert("alpha_se".into(), result.alpha_se);
    model.fit.insert("beta_se".into(), result.beta_se);
    model.fit.insert("beta_t".into(), result.beta_t);
    model.fit.insert("beta_p".into(), result.beta_p);
    model.fit.insert("r_squared".into(), result.r_squared);
    model
        .fit
        .insert("adj_r_squared".into(), result.adj_r_squared);
    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);
    model.fit.insert("log_lik".into(), result.log_likelihood);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model.fit.insert("n_lags".into(), result.n_lags as f64);
    model
        .fit
        .insert("freq_ratio".into(), result.freq_ratio as f64);
    model
        .fit
        .insert("poly_degree".into(), result.poly_degree as f64);
    model.extras.insert(
        "weights".into(),
        PluginValue::float_array(result.weights.to_vec()),
    );
    model.extras.insert(
        "gamma".into(),
        PluginValue::float_array(result.gamma.to_vec()),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("alpha", PluginValue::Float(result.alpha)),
            ("beta", PluginValue::Float(result.beta)),
            ("alpha_se", PluginValue::Float(result.alpha_se)),
            ("beta_se", PluginValue::Float(result.beta_se)),
            ("beta_t", PluginValue::Float(result.beta_t)),
            ("beta_p", PluginValue::Float(result.beta_p)),
            ("r_squared", PluginValue::Float(result.r_squared)),
            ("adj_r_squared", PluginValue::Float(result.adj_r_squared)),
            ("log_likelihood", PluginValue::Float(result.log_likelihood)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_lags", PluginValue::Int(result.n_lags as i64)),
            ("freq_ratio", PluginValue::Int(result.freq_ratio as i64)),
            ("poly_degree", PluginValue::Int(result.poly_degree as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_tvp(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["terms"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "tvp: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("tvp: y column must be a string"))?;
    let x_names = string_list(args.get(2))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("tvp: regressor list is empty"))?;
    let mut design_options = BTreeMap::new();
    if let Some(terms) = options.get("terms") {
        design_options.insert("terms".to_string(), terms.clone());
    }
    let x_value = PluginValue::List(x_names.iter().cloned().map(PluginValue::Text).collect());
    let (y, x, _display_terms) = build_table_design(
        table,
        y_name,
        Some(&x_value),
        &design_options,
        true,
        "const",
        "tvp",
    )?;
    let result = greeners::tvp::TVP::fit(&y, &x, Some(x_names))
        .map_err(|error| PluginError::new(error.to_string()))?;
    let names = result.variable_names.clone().unwrap_or_default();
    let summary = format!(
        "TVP(sigma_eps={:.4}, sigma_eta={:.4}), n={}, k={}",
        result.sigma_epsilon,
        result.sigma_eta,
        result.n_obs,
        result.k()
    );
    let display = result.to_string();
    let mut model = PluginModel::new("TvpResult", summary).with_display(display);
    model
        .fit
        .insert("sigma_epsilon".into(), result.sigma_epsilon);
    model.fit.insert("sigma_eta".into(), result.sigma_eta);
    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);
    model.fit.insert("log_lik".into(), result.log_likelihood);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model.fit.insert("n_regressors".into(), result.k() as f64);
    model.extras.insert(
        "beta_smoothed".into(),
        PluginValue::Table(matrix_table(&result.beta_smoothed, &names)?),
    );
    model.extras.insert(
        "beta_se".into(),
        PluginValue::Table(matrix_table(&result.beta_se, &names)?),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("sigma_epsilon", PluginValue::Float(result.sigma_epsilon)),
            ("sigma_eta", PluginValue::Float(result.sigma_eta)),
            ("log_likelihood", PluginValue::Float(result.log_likelihood)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_regressors", PluginValue::Int(result.k() as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_setar(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["order", "delay"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "setar: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("setar: y column must be a string"))?;
    let ar_order = parse_nonneg_option(options, "order", 2, "setar")?;
    let delay = parse_nonneg_option(options, "delay", 1, "setar")?;
    let y = Array1::from(column_f64(table, y_name)?);
    let result = greeners::setar::SETAR::fit(&y, ar_order, delay)
        .map_err(|error| PluginError::new(error.to_string()))?;
    let mut names = vec!["const".to_string()];
    for i in 1..=result.ar_order {
        names.push(format!("AR.L{i}"));
    }
    let summary = format!(
        "SETAR(threshold={:.4}, delay={}), n={}, R2={:.4}",
        result.threshold, result.delay, result.n_obs, result.r_squared
    );
    let display = result.to_string();
    let low = coef_table(
        &names,
        result.beta_low.as_slice().unwrap_or(&[]),
        result.se_low.as_slice().unwrap_or(&[]),
        result.t_low.as_slice().unwrap_or(&[]),
        result.p_low.as_slice().unwrap_or(&[]),
    )?;
    let high = coef_table(
        &names,
        result.beta_high.as_slice().unwrap_or(&[]),
        result.se_high.as_slice().unwrap_or(&[]),
        result.t_high.as_slice().unwrap_or(&[]),
        result.p_high.as_slice().unwrap_or(&[]),
    )?;
    let mut model = PluginModel::new("SetarResult", summary).with_display(display);
    model.fit.insert("threshold".into(), result.threshold);
    model.fit.insert("delay".into(), result.delay as f64);
    model.fit.insert("ar_order".into(), result.ar_order as f64);
    model.fit.insert("n_low".into(), result.n_low as f64);
    model.fit.insert("n_high".into(), result.n_high as f64);
    model.fit.insert("r_squared".into(), result.r_squared);
    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);
    model.fit.insert("log_lik".into(), result.log_likelihood);
    model.fit.insert("sigma".into(), result.sigma);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model
        .extras
        .insert("regime_low".into(), PluginValue::Table(low));
    model
        .extras
        .insert("regime_high".into(), PluginValue::Table(high));
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("threshold", PluginValue::Float(result.threshold)),
            ("delay", PluginValue::Int(result.delay as i64)),
            ("ar_order", PluginValue::Int(result.ar_order as i64)),
            ("n_low", PluginValue::Int(result.n_low as i64)),
            ("n_high", PluginValue::Int(result.n_high as i64)),
            ("r_squared", PluginValue::Float(result.r_squared)),
            ("log_likelihood", PluginValue::Float(result.log_likelihood)),
            ("sigma", PluginValue::Float(result.sigma)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_modwt(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["scales"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "modwt: first argument must be a DataFrame/table",
            ))
        }
    };
    let var_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("modwt: variable must be a string"))?;
    let scales = parse_nonneg_option(options, "scales", 4, "modwt")?;
    let y = Array1::from(column_f64(table, var_name)?);
    let result = greeners::wavelet::MODWT::fit(&y, scales)
        .map_err(|error| PluginError::new(error.to_string()))?;
    let summary = format!(
        "MODWT({}), n={}, scales={}",
        result.wavelet, result.n_obs, result.n_scales
    );
    let display = result.to_string();
    let mut model = PluginModel::new("ModwtResult", summary).with_display(display);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model.fit.insert("n_scales".into(), result.n_scales as f64);
    model.extras.insert(
        "wavelet_coeffs".into(),
        PluginValue::List(
            result
                .wavelet_coeffs
                .iter()
                .map(|values| PluginValue::float_array(values.to_vec()))
                .collect(),
        ),
    );
    model.extras.insert(
        "details".into(),
        PluginValue::List(
            result
                .details
                .iter()
                .map(|values| PluginValue::float_array(values.to_vec()))
                .collect(),
        ),
    );
    model.extras.insert(
        "scaling_coeffs".into(),
        PluginValue::float_array(result.scaling_coeffs.to_vec()),
    );
    model.extras.insert(
        "smooth".into(),
        PluginValue::float_array(result.smooth.to_vec()),
    );
    model.extras.insert(
        "energy".into(),
        PluginValue::float_array(result.energy.clone()),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("wavelet", PluginValue::Text(result.wavelet.clone())),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_scales", PluginValue::Int(result.n_scales as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_copula(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["type"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "copula: first argument must be a DataFrame/table",
            ))
        }
    };
    let columns = string_list(args.get(1))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("copula: column list is empty"))?;
    let copula_type = match option_string(options, "type")?.as_deref() {
        None | Some("gaussian") | Some("normal") => greeners::copula::CopulaType::Gaussian,
        Some("clayton") => greeners::copula::CopulaType::Clayton,
        Some("gumbel") => greeners::copula::CopulaType::Gumbel,
        Some("frank") => greeners::copula::CopulaType::Frank,
        Some(_) => {
            return Err(PluginError::new(
                "copula: type must be gaussian, clayton, gumbel, or frank",
            ))
        }
    };
    let x = table_column_matrix(table, &columns, "copula")?;
    let result = greeners::copula::Copula::fit(&x, copula_type, Some(columns))
        .map_err(|error| PluginError::new(error.to_string()))?;
    let var_names = result.var_names.clone();
    let summary = format!(
        "Copula({}), theta={:.4}, n={}, vars={}",
        result.copula_type, result.theta, result.n_obs, result.n_vars
    );
    let display = result.to_string();
    let mut model = PluginModel::new("CopulaResult", summary).with_display(display);
    model.fit.insert("theta".into(), result.theta);
    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);
    model.fit.insert("log_lik".into(), result.log_likelihood);
    model.fit.insert("aic".into(), result.aic);
    model.fit.insert("bic".into(), result.bic);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model.fit.insert("n_vars".into(), result.n_vars as f64);
    model
        .extras
        .insert("theta".into(), PluginValue::Float(result.theta));
    model.extras.insert(
        "corr_matrix".into(),
        PluginValue::Table(matrix_table(&result.corr_matrix, &var_names)?),
    );
    model.extras.insert(
        "kendall_tau".into(),
        PluginValue::Table(matrix_table(&result.kendall_tau, &var_names)?),
    );
    model.extras.insert(
        "spearman_rho".into(),
        PluginValue::Table(matrix_table(&result.spearman_rho, &var_names)?),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            (
                "copula_type",
                PluginValue::Text(result.copula_type.to_string()),
            ),
            ("theta", PluginValue::Float(result.theta)),
            ("log_likelihood", PluginValue::Float(result.log_likelihood)),
            ("aic", PluginValue::Float(result.aic)),
            ("bic", PluginValue::Float(result.bic)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_vars", PluginValue::Int(result.n_vars as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_nardl(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["lags"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "nardl: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("nardl: y column must be a string"))?;
    let x_name = arg(args, 2, "x")?
        .as_str()
        .ok_or_else(|| PluginError::new("nardl: x column must be a string"))?;
    let lags = parse_nonneg_option(options, "lags", 1, "nardl")?;
    let y = Array1::from(column_f64(table, y_name)?);
    let x = Array1::from(column_f64(table, x_name)?);
    let result = greeners::nardl::NARDL::fit(&y, &x, lags)
        .map_err(|error| PluginError::new(error.to_string()))?;
    let summary = format!(
        "NARDL(beta_pos={:.4}, beta_neg={:.4}), n={}, lags={}",
        result.beta_pos, result.beta_neg, result.n_obs, result.lags
    );
    let display = result.to_string();
    let coefficients = coef_table(
        &result.coef_names,
        result.coefficients.as_slice().unwrap_or(&[]),
        result.std_errors.as_slice().unwrap_or(&[]),
        result.t_values.as_slice().unwrap_or(&[]),
        result.p_values.as_slice().unwrap_or(&[]),
    )?;
    let mut model = PluginModel::new("NardlResult", summary)
        .with_coefficients(
            result.coef_names.clone(),
            result.coefficients.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display);
    model.fit.insert("beta_pos".into(), result.beta_pos);
    model.fit.insert("beta_neg".into(), result.beta_neg);
    model.fit.insert("rho".into(), result.rho);
    model.fit.insert("r_squared".into(), result.r_squared);
    model.fit.insert("lr_asym_f".into(), result.lr_asym_f);
    model.fit.insert("lr_asym_p".into(), result.lr_asym_p);
    model.fit.insert("sr_asym_f".into(), result.sr_asym_f);
    model.fit.insert("sr_asym_p".into(), result.sr_asym_p);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model.fit.insert("lags".into(), result.lags as f64);
    model
        .extras
        .insert("coefficients".into(), PluginValue::Table(coefficients));
    model.extras.insert(
        "theta_pos".into(),
        PluginValue::float_array(result.theta_pos.to_vec()),
    );
    model.extras.insert(
        "theta_neg".into(),
        PluginValue::float_array(result.theta_neg.to_vec()),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("beta_pos", PluginValue::Float(result.beta_pos)),
            ("beta_neg", PluginValue::Float(result.beta_neg)),
            ("rho", PluginValue::Float(result.rho)),
            ("r_squared", PluginValue::Float(result.r_squared)),
            ("lr_asym_f", PluginValue::Float(result.lr_asym_f)),
            ("lr_asym_p", PluginValue::Float(result.lr_asym_p)),
            ("sr_asym_f", PluginValue::Float(result.sr_asym_f)),
            ("sr_asym_p", PluginValue::Float(result.sr_asym_p)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("lags", PluginValue::Int(result.lags as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_dcc_garch(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &[])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "dcc_garch: first argument must be a DataFrame/table",
            ))
        }
    };
    let columns = string_list(args.get(1))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("dcc_garch: column list is empty"))?;
    let r_mat = table_column_matrix(table, &columns, "dcc_garch")?;
    let result = greeners::dcc_garch::DCCGARCH::fit(&r_mat, Some(columns))
        .map_err(|error| PluginError::new(error.to_string()))?;
    let var_names = result.var_names.clone();
    let garch_names = vec!["omega".to_string(), "alpha".to_string(), "beta".to_string()];
    let summary = format!(
        "DCC-GARCH(alpha={:.4}, beta={:.4}), n={}, series={}",
        result.dcc_alpha, result.dcc_beta, result.n_obs, result.n_series
    );
    let display = result.to_string();
    let mut model = PluginModel::new("DccGarchResult", summary).with_display(display);
    model.fit.insert("dcc_alpha".into(), result.dcc_alpha);
    model.fit.insert("dcc_beta".into(), result.dcc_beta);
    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);
    model.fit.insert("log_lik".into(), result.log_likelihood);
    model.fit.insert("aic".into(), result.aic);
    model.fit.insert("bic".into(), result.bic);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model.fit.insert("n_series".into(), result.n_series as f64);
    model.extras.insert(
        "garch_params".into(),
        PluginValue::Table(matrix_table(&result.garch_params, &garch_names)?),
    );
    model.extras.insert(
        "conditional_vols".into(),
        PluginValue::Table(matrix_table(&result.conditional_vols, &var_names)?),
    );
    model.extras.insert(
        "dcc_correlations".into(),
        array3_to_plugin_tables(&result.dcc_correlations, &var_names)?,
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("dcc_alpha", PluginValue::Float(result.dcc_alpha)),
            ("dcc_beta", PluginValue::Float(result.dcc_beta)),
            ("log_likelihood", PluginValue::Float(result.log_likelihood)),
            ("aic", PluginValue::Float(result.aic)),
            ("bic", PluginValue::Float(result.bic)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_series", PluginValue::Int(result.n_series as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_sv(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["iter"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "sv: first argument must be a DataFrame/table",
            ))
        }
    };
    let var_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("sv: variable must be a string"))?;
    let n_iter = parse_nonneg_option(options, "iter", 100, "sv")?;
    let y = Array1::from(column_f64(table, var_name)?);
    let result = greeners::sv::SV::fit(&y, n_iter, Some(var_name.to_string()))
        .map_err(|error| PluginError::new(error.to_string()))?;
    let summary = format!(
        "SV(mu={:.4}, phi={:.4}, sigma_eta={:.4}), n={}",
        result.mu, result.phi, result.sigma_eta, result.n_obs
    );
    let display = result.to_string();
    let mut model = PluginModel::new("SvResult", summary).with_display(display);
    model.fit.insert("mu".into(), result.mu);
    model.fit.insert("phi".into(), result.phi);
    model.fit.insert("sigma_eta".into(), result.sigma_eta);
    model.fit.insert("mu_se".into(), result.mu_se);
    model.fit.insert("phi_se".into(), result.phi_se);
    model.fit.insert("sigma_eta_se".into(), result.sigma_eta_se);
    model.fit.insert("phi_t".into(), result.phi_t);
    model.fit.insert("phi_p".into(), result.phi_p);
    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);
    model.fit.insert("log_lik".into(), result.log_likelihood);
    model.fit.insert("aic".into(), result.aic);
    model.fit.insert("bic".into(), result.bic);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model.fit.insert("n_iter".into(), result.n_iter as f64);
    model.extras.insert(
        "log_vol".into(),
        PluginValue::float_array(result.log_vol.to_vec()),
    );
    model.extras.insert(
        "cond_vol".into(),
        PluginValue::float_array(result.cond_vol.to_vec()),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("mu", PluginValue::Float(result.mu)),
            ("phi", PluginValue::Float(result.phi)),
            ("sigma_eta", PluginValue::Float(result.sigma_eta)),
            ("mu_se", PluginValue::Float(result.mu_se)),
            ("phi_se", PluginValue::Float(result.phi_se)),
            ("sigma_eta_se", PluginValue::Float(result.sigma_eta_se)),
            ("phi_t", PluginValue::Float(result.phi_t)),
            ("phi_p", PluginValue::Float(result.phi_p)),
            ("log_likelihood", PluginValue::Float(result.log_likelihood)),
            ("aic", PluginValue::Float(result.aic)),
            ("bic", PluginValue::Float(result.bic)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_iter", PluginValue::Int(result.n_iter as i64)),
            ("var_name", PluginValue::Text(result.var_name.clone())),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_hawkes(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["T"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "hawkes: first argument must be a DataFrame/table",
            ))
        }
    };
    let var_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("hawkes: variable must be a string"))?;
    let t_window = match options.get("T") {
        Some(PluginValue::Float(value)) => Some(*value),
        Some(PluginValue::Int(value)) => Some(*value as f64),
        None | Some(PluginValue::Nil) => None,
        _ => return Err(PluginError::new("hawkes: T must be numeric")),
    };
    let event_times = column_f64(table, var_name)?;
    let result = greeners::hawkes::Hawkes::fit(&event_times, t_window)
        .map_err(|error| PluginError::new(error.to_string()))?;
    let summary = format!(
        "Hawkes(mu={:.4}, alpha={:.4}, beta={:.4}), n={}, eta={:.4}",
        result.mu, result.alpha, result.beta, result.n_events, result.branching_ratio
    );
    let display = result.to_string();
    let mut model = PluginModel::new("HawkesResult", summary).with_display(display);
    model.fit.insert("mu".into(), result.mu);
    model.fit.insert("alpha".into(), result.alpha);
    model.fit.insert("beta".into(), result.beta);
    model
        .fit
        .insert("branching_ratio".into(), result.branching_ratio);
    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);
    model.fit.insert("log_lik".into(), result.log_likelihood);
    model.fit.insert("aic".into(), result.aic);
    model.fit.insert("bic".into(), result.bic);
    model.fit.insert("n_events".into(), result.n_events as f64);
    model.fit.insert("time_window".into(), result.time_window);
    model.extras.insert(
        "intensity_at_events".into(),
        PluginValue::float_array(result.intensity_at_events.to_vec()),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("mu", PluginValue::Float(result.mu)),
            ("alpha", PluginValue::Float(result.alpha)),
            ("beta", PluginValue::Float(result.beta)),
            (
                "branching_ratio",
                PluginValue::Float(result.branching_ratio),
            ),
            ("log_likelihood", PluginValue::Float(result.log_likelihood)),
            ("aic", PluginValue::Float(result.aic)),
            ("bic", PluginValue::Float(result.bic)),
            ("n_events", PluginValue::Int(result.n_events as i64)),
            ("time_window", PluginValue::Float(result.time_window)),
        ]),
    );
    Ok(PluginValue::Model(model))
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

fn handle_spatial_panel(
    kind: &str,
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    let context = format!("spatial_panel_{kind}");
    reject_unknown_options(options, &["id", "w", "terms"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(format!(
                "{context}: first argument must be a DataFrame/table"
            )))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new(format!("{context}: y column must be a string")))?;
    let x_names = string_list(args.get(2))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new(format!("{context}: regressor list is empty")))?;
    let mut design_options = BTreeMap::new();
    if let Some(terms) = options.get("terms") {
        design_options.insert("terms".to_string(), terms.clone());
    }
    let x_value = PluginValue::List(x_names.iter().cloned().map(PluginValue::Text).collect());
    let (y, x, _display_terms) = build_table_design(
        table,
        y_name,
        Some(&x_value),
        &design_options,
        true,
        "const",
        &context,
    )?;
    let id_col = option_string(options, "id")?
        .ok_or_else(|| PluginError::new(format!("{context}() requires id=\"column\" option")))?;
    let entity_ids = entity_ids_i64(table, &id_col, &context)?;
    let w = plugin_weight_matrix(
        options.get("w").ok_or_else(|| {
            PluginError::new(format!(
                "{context}() requires w=W option with a spatial weights matrix (list of lists)"
            ))
        })?,
        &context,
    )?;
    let result = if kind == "sar" {
        greeners::spatial_panel::SpatialPanel::fit_sar(&y, &x, &w, &entity_ids, Some(x_names))
    } else {
        greeners::spatial_panel::SpatialPanel::fit_sem(&y, &x, &w, &entity_ids, Some(x_names))
    }
    .map_err(|error| PluginError::new(error.to_string()))?;
    let result_names = result.variable_names.clone().unwrap_or_default();
    let summary = format!(
        "SpatialPanel{}(k={}, n={}, N={}), R2={:.4}",
        if result.model_type == "sar" {
            "SAR"
        } else {
            "SEM"
        },
        result.beta.len(),
        result.n_obs,
        result.n_entities,
        result.r_squared
    );
    let display = result.to_string();
    let coefficients = coef_table(
        &result_names,
        result.beta.as_slice().unwrap_or(&[]),
        result.std_errors.as_slice().unwrap_or(&[]),
        result.t_values.as_slice().unwrap_or(&[]),
        result.p_values.as_slice().unwrap_or(&[]),
    )?;
    let mut model = PluginModel::new("SpatialPanelResult", summary)
        .with_coefficients(
            result_names,
            result.beta.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display);
    model
        .fit
        .insert("spatial_param".into(), result.spatial_param);
    model.fit.insert("spatial_se".into(), result.spatial_se);
    model.fit.insert("spatial_t".into(), result.spatial_t);
    model.fit.insert("spatial_p".into(), result.spatial_p);
    model.fit.insert("r_squared".into(), result.r_squared);
    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);
    model.fit.insert("sigma".into(), result.sigma);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model
        .fit
        .insert("n_entities".into(), result.n_entities as f64);
    model
        .fit
        .insert("n_periods".into(), result.n_periods as f64);
    model
        .extras
        .insert("coefficients".into(), PluginValue::Table(coefficients));
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("model_type", PluginValue::Text(result.model_type.clone())),
            ("spatial_param", PluginValue::Float(result.spatial_param)),
            ("spatial_se", PluginValue::Float(result.spatial_se)),
            ("spatial_t", PluginValue::Float(result.spatial_t)),
            ("spatial_p", PluginValue::Float(result.spatial_p)),
            ("r_squared", PluginValue::Float(result.r_squared)),
            ("log_likelihood", PluginValue::Float(result.log_likelihood)),
            ("sigma", PluginValue::Float(result.sigma)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_entities", PluginValue::Int(result.n_entities as i64)),
            ("n_periods", PluginValue::Int(result.n_periods as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_spatial_durbin(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["id", "w", "terms"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "spatial_durbin: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("spatial_durbin: y column must be a string"))?;
    let x_names = string_list(args.get(2))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("spatial_durbin: regressor list is empty"))?;
    let mut design_options = BTreeMap::new();
    if let Some(terms) = options.get("terms") {
        design_options.insert("terms".to_string(), terms.clone());
    }
    let x_value = PluginValue::List(x_names.iter().cloned().map(PluginValue::Text).collect());
    let (y, x, _display_terms) = build_table_design(
        table,
        y_name,
        Some(&x_value),
        &design_options,
        true,
        "const",
        "spatial_durbin",
    )?;
    let id_col = option_string(options, "id")?
        .ok_or_else(|| PluginError::new("spatial_durbin() requires id=\"column\" option"))?;
    let entity_ids = entity_ids_i64(table, &id_col, "spatial_durbin")?;
    let w = plugin_weight_matrix(
        options.get("w").ok_or_else(|| {
            PluginError::new(
                "spatial_durbin() requires w=W option with a spatial weights matrix (list of lists)",
            )
        })?,
        "spatial_durbin",
    )?;
    let result =
        greeners::spatial_durbin::SpatialDurbin::fit(&y, &x, &w, &entity_ids, Some(x_names))
            .map_err(|error| PluginError::new(error.to_string()))?;
    let result_names = result.variable_names.clone();
    let summary = format!(
        "SpatialDurbin(k={}, n={}, N={}), rho={:.4}",
        result.beta.len(),
        result.n_obs,
        result.n_entities,
        result.rho
    );
    let display = result.to_string();
    let direct = coef_table(
        &result_names,
        result.beta.as_slice().unwrap_or(&[]),
        result.beta_se.as_slice().unwrap_or(&[]),
        result.beta_t.as_slice().unwrap_or(&[]),
        result.beta_p.as_slice().unwrap_or(&[]),
    )?;
    let indirect = coef_table(
        &result_names,
        result.theta.as_slice().unwrap_or(&[]),
        result.theta_se.as_slice().unwrap_or(&[]),
        result.theta_t.as_slice().unwrap_or(&[]),
        result.theta_p.as_slice().unwrap_or(&[]),
    )?;
    let mut model = PluginModel::new("SpatialDurbinResult", summary)
        .with_coefficients(
            result_names,
            result.beta.to_vec(),
            result.beta_se.to_vec(),
            result.beta_t.to_vec(),
            result.beta_p.to_vec(),
        )
        .with_display(display);
    model.fit.insert("rho".into(), result.rho);
    model.fit.insert("r_squared".into(), result.r_squared);
    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model
        .fit
        .insert("n_entities".into(), result.n_entities as f64);
    model
        .fit
        .insert("n_regressors".into(), result.n_regressors as f64);
    model
        .extras
        .insert("direct_effects".into(), PluginValue::Table(direct));
    model
        .extras
        .insert("indirect_effects".into(), PluginValue::Table(indirect));
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("rho", PluginValue::Float(result.rho)),
            ("r_squared", PluginValue::Float(result.r_squared)),
            ("log_likelihood", PluginValue::Float(result.log_likelihood)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_entities", PluginValue::Int(result.n_entities as i64)),
            ("n_regressors", PluginValue::Int(result.n_regressors as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_spatial_durbin_error(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["id", "w", "terms"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "spatial_durbin_error: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("spatial_durbin_error: y column must be a string"))?;
    let x_names = string_list(args.get(2))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("spatial_durbin_error: regressor list is empty"))?;
    let mut design_options = BTreeMap::new();
    if let Some(terms) = options.get("terms") {
        design_options.insert("terms".to_string(), terms.clone());
    }
    let x_value = PluginValue::List(x_names.iter().cloned().map(PluginValue::Text).collect());
    let (y, x, _display_terms) = build_table_design(
        table,
        y_name,
        Some(&x_value),
        &design_options,
        true,
        "const",
        "spatial_durbin_error",
    )?;
    let id_col = option_string(options, "id")?
        .ok_or_else(|| PluginError::new("spatial_durbin_error() requires id=\"column\" option"))?;
    let entity_ids = entity_ids_i64(table, &id_col, "spatial_durbin_error")?;
    let w = plugin_weight_matrix(
        options.get("w").ok_or_else(|| {
            PluginError::new(
                "spatial_durbin_error() requires w=W option with a spatial weights matrix (list of lists)",
            )
        })?,
        "spatial_durbin_error",
    )?;
    let result = greeners::spatial_durbin_error::SpatialDurbinError::fit(
        &y,
        &x,
        &w,
        &entity_ids,
        Some(x_names),
    )
    .map_err(|error| PluginError::new(error.to_string()))?;
    let result_names = result.variable_names.clone();
    let summary = format!(
        "SpatialDurbinError(k={}, n={}, N={}), lambda={:.4}",
        result.beta.len(),
        result.n_obs,
        result.n_entities,
        result.lambda
    );
    let display = result.to_string();
    let direct = coef_table(
        &result_names,
        result.beta.as_slice().unwrap_or(&[]),
        result.beta_se.as_slice().unwrap_or(&[]),
        result.beta_t.as_slice().unwrap_or(&[]),
        result.beta_p.as_slice().unwrap_or(&[]),
    )?;
    let indirect = coef_table(
        &result_names,
        result.theta.as_slice().unwrap_or(&[]),
        result.theta_se.as_slice().unwrap_or(&[]),
        result.theta_t.as_slice().unwrap_or(&[]),
        result.theta_p.as_slice().unwrap_or(&[]),
    )?;
    let mut model = PluginModel::new("SpatialDurbinErrorResult", summary)
        .with_coefficients(
            result_names,
            result.beta.to_vec(),
            result.beta_se.to_vec(),
            result.beta_t.to_vec(),
            result.beta_p.to_vec(),
        )
        .with_display(display);
    model.fit.insert("lambda".into(), result.lambda);
    model.fit.insert("r_squared".into(), result.r_squared);
    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model
        .fit
        .insert("n_entities".into(), result.n_entities as f64);
    model
        .fit
        .insert("n_regressors".into(), result.n_regressors as f64);
    model
        .extras
        .insert("direct_effects".into(), PluginValue::Table(direct));
    model
        .extras
        .insert("indirect_effects".into(), PluginValue::Table(indirect));
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("lambda", PluginValue::Float(result.lambda)),
            ("r_squared", PluginValue::Float(result.r_squared)),
            ("log_likelihood", PluginValue::Float(result.log_likelihood)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_entities", PluginValue::Int(result.n_entities as i64)),
            ("n_regressors", PluginValue::Int(result.n_regressors as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_spatial(
    kind: &str,
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    let context = format!("spatial_{kind}");
    reject_unknown_options(options, &["w", "terms"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(format!(
                "{context}: first argument must be a DataFrame/table"
            )))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new(format!("{context}: y column must be a string")))?;
    let x_names = string_list(args.get(2))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new(format!("{context}: regressor list is empty")))?;
    let mut design_options = BTreeMap::new();
    if let Some(terms) = options.get("terms") {
        design_options.insert("terms".to_string(), terms.clone());
    }
    let x_value = PluginValue::List(x_names.iter().cloned().map(PluginValue::Text).collect());
    let (y, x, _display_terms) = build_table_design(
        table,
        y_name,
        Some(&x_value),
        &design_options,
        true,
        "const",
        &context,
    )?;
    let w = plugin_weight_matrix(
        options.get("w").ok_or_else(|| {
            PluginError::new(format!(
                "{context}() requires w=W option with a spatial weights matrix (list of lists)"
            ))
        })?,
        &context,
    )?;
    let mut var_names = x_names;
    var_names.insert(0, "_cons".into());
    let result = if kind == "sar" {
        greeners::spatial::Spatial::fit_sar(&y, &x, &w, Some(var_names))
    } else {
        greeners::spatial::Spatial::fit_sem(&y, &x, &w, Some(var_names))
    }
    .map_err(|error| PluginError::new(error.to_string()))?;
    let mut coef_names = vec![if result.model_type == "sar" {
        "rho".to_string()
    } else {
        "lambda".to_string()
    }];
    coef_names.extend(result.variable_names.clone().unwrap_or_default());
    let summary = format!(
        "Spatial{}(k={}, n={}), R2={:.4}",
        if result.model_type == "sar" {
            "SAR"
        } else {
            "SEM"
        },
        result.params.len(),
        result.n_obs,
        result.r_squared
    );
    let display = result.to_string();
    let coefficients = coef_table(
        &coef_names,
        result.params.as_slice().unwrap_or(&[]),
        result.std_errors.as_slice().unwrap_or(&[]),
        result.t_values.as_slice().unwrap_or(&[]),
        result.p_values.as_slice().unwrap_or(&[]),
    )?;
    let mut model = PluginModel::new("SpatialResult", summary)
        .with_coefficients(
            coef_names,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display);
    model
        .fit
        .insert("spatial_param".into(), result.spatial_param);
    model.fit.insert("spatial_se".into(), result.spatial_se);
    model.fit.insert("spatial_t".into(), result.spatial_t);
    model.fit.insert("spatial_p".into(), result.spatial_p);
    model.fit.insert("r_squared".into(), result.r_squared);
    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model
        .extras
        .insert("converged".into(), PluginValue::Bool(result.converged));
    model
        .extras
        .insert("coefficients".into(), PluginValue::Table(coefficients));
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("model_type", PluginValue::Text(result.model_type.clone())),
            ("spatial_param", PluginValue::Float(result.spatial_param)),
            ("spatial_se", PluginValue::Float(result.spatial_se)),
            ("spatial_t", PluginValue::Float(result.spatial_t)),
            ("spatial_p", PluginValue::Float(result.spatial_p)),
            ("r_squared", PluginValue::Float(result.r_squared)),
            ("log_likelihood", PluginValue::Float(result.log_likelihood)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("converged", PluginValue::Bool(result.converged)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_fmols(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["terms"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "fmols: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("fmols: y column must be a string"))?;
    let x_names = string_list(args.get(2))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("fmols: regressor list cannot be empty"))?;
    let mut design_options = BTreeMap::new();
    if let Some(terms) = options.get("terms") {
        design_options.insert("terms".to_string(), terms.clone());
    }
    let x_value = PluginValue::List(x_names.iter().cloned().map(PluginValue::Text).collect());
    let (y, x, _display_terms) = build_table_design(
        table,
        y_name,
        Some(&x_value),
        &design_options,
        true,
        "const",
        "fmols",
    )?;
    let result = greeners::fmols::FMOLS::fit(&y, &x, Some(x_names))
        .map_err(|error| PluginError::new(error.to_string()))?;
    let summary = format!(
        "FMOLS(k={}, n={}), R2={:.4}",
        result.n_regressors, result.n_obs, result.r_squared
    );
    let display = result.to_string();
    let coefficients = coef_table(
        &result.variable_names,
        result.beta.as_slice().unwrap_or(&[]),
        result.beta_se.as_slice().unwrap_or(&[]),
        result.beta_t.as_slice().unwrap_or(&[]),
        result.beta_p.as_slice().unwrap_or(&[]),
    )?;
    let omega = matrix_table_auto(&result.omega, "col")?;
    let mut model = PluginModel::new("FmolsResult", summary)
        .with_coefficients(
            result.variable_names.clone(),
            result.beta.to_vec(),
            result.beta_se.to_vec(),
            result.beta_t.to_vec(),
            result.beta_p.to_vec(),
        )
        .with_display(display);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model
        .fit
        .insert("n_regressors".into(), result.n_regressors as f64);
    model
        .fit
        .insert("bandwidth".into(), result.bandwidth as f64);
    model.fit.insert("r_squared".into(), result.r_squared);
    model.fit.insert("alpha".into(), result.alpha);
    model.fit.insert("alpha_se".into(), result.alpha_se);
    model
        .extras
        .insert("coefficients".into(), PluginValue::Table(coefficients));
    model
        .extras
        .insert("omega".into(), PluginValue::Table(omega));
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_regressors", PluginValue::Int(result.n_regressors as i64)),
            ("bandwidth", PluginValue::Int(result.bandwidth as i64)),
            ("r_squared", PluginValue::Float(result.r_squared)),
            ("alpha", PluginValue::Float(result.alpha)),
            ("alpha_se", PluginValue::Float(result.alpha_se)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_fcoef(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["z", "points", "terms"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "fcoef: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("fcoef: y column must be a string"))?;
    let x_names = string_list(args.get(2))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("fcoef: regressor list cannot be empty"))?;
    let mut design_options = BTreeMap::new();
    if let Some(terms) = options.get("terms") {
        design_options.insert("terms".to_string(), terms.clone());
    }
    let x_value = PluginValue::List(x_names.iter().cloned().map(PluginValue::Text).collect());
    let (y, x, _display_terms) = build_table_design(
        table,
        y_name,
        Some(&x_value),
        &design_options,
        true,
        "const",
        "fcoef",
    )?;
    let z_col = option_string(options, "z")?
        .ok_or_else(|| PluginError::new("fcoef() requires z=\"moderator\" option"))?;
    let n_points = match options.get("points") {
        Some(PluginValue::Int(value)) if *value >= 0 => *value as usize,
        Some(PluginValue::Float(value)) if *value >= 0.0 => *value as usize,
        None | Some(PluginValue::Nil) => 20,
        _ => {
            return Err(PluginError::new(
                "fcoef: points must be a non-negative integer",
            ))
        }
    };
    let z = Array1::from(
        column_f64(table, &z_col)
            .map_err(|error| PluginError::new(format!("fcoef: moderator '{z_col}': {error}")))?,
    );
    let result = greeners::functional_coef::FunctionalCoef::fit(
        &y,
        &x,
        &z,
        None,
        n_points,
        Some(x_names),
        Some(z_col),
    )
    .map_err(|error| PluginError::new(error.to_string()))?;
    let mut coef_col_names = vec!["const".to_string()];
    coef_col_names.extend(result.variable_names.iter().cloned());
    let summary = format!(
        "FunctionalCoef(n_points={}, k={}, n={}), R2={:.4}",
        result.n_points, result.n_regressors, result.n_obs, result.r_squared
    );
    let display = result.to_string();
    let coefficients = matrix_table(&result.coefficients, &coef_col_names)?;
    let std_errors = matrix_table(&result.std_errors, &coef_col_names)?;
    let mut model = PluginModel::new("FunctionalCoefResult", summary).with_display(display);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model.fit.insert("n_points".into(), result.n_points as f64);
    model
        .fit
        .insert("n_regressors".into(), result.n_regressors as f64);
    model.fit.insert("bandwidth".into(), result.bandwidth);
    model.fit.insert("r_squared".into(), result.r_squared);
    model
        .extras
        .insert("coefficients".into(), PluginValue::Table(coefficients));
    model
        .extras
        .insert("std_errors".into(), PluginValue::Table(std_errors));
    model.extras.insert(
        "z_points".into(),
        PluginValue::float_array(result.z_points.to_vec()),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_points", PluginValue::Int(result.n_points as i64)),
            ("n_regressors", PluginValue::Int(result.n_regressors as i64)),
            ("bandwidth", PluginValue::Float(result.bandwidth)),
            ("r_squared", PluginValue::Float(result.r_squared)),
            ("kernel", PluginValue::Text(format!("{:?}", result.kernel))),
            (
                "moderator_name",
                PluginValue::Text(result.moderator_name.clone()),
            ),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_mfvar(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["agg", "lags"])?;
    let low_table = match arg(args, 0, "low frequency data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "mfvar: first argument must be a DataFrame/table",
            ))
        }
    };
    let low_vars = string_list(args.get(1))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("mfvar: low frequency variable list is empty"))?;
    let high_table = match arg(args, 2, "high frequency data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "mfvar: third argument must be a DataFrame/table",
            ))
        }
    };
    let high_vars = string_list(args.get(3))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("mfvar: high frequency variable list is empty"))?;
    let agg_ratio = match options.get("agg") {
        Some(PluginValue::Int(value)) if *value >= 0 => *value as usize,
        Some(PluginValue::Float(value)) if *value >= 0.0 => *value as usize,
        None | Some(PluginValue::Nil) => 3,
        _ => {
            return Err(PluginError::new(
                "mfvar: agg must be a non-negative integer",
            ))
        }
    };
    let lags = match options.get("lags") {
        Some(PluginValue::Int(value)) if *value >= 0 => *value as usize,
        Some(PluginValue::Float(value)) if *value >= 0.0 => *value as usize,
        None | Some(PluginValue::Nil) => 1,
        _ => {
            return Err(PluginError::new(
                "mfvar: lags must be a non-negative integer",
            ))
        }
    };
    let y_low = table_column_matrix(low_table, &low_vars, "mfvar")?;
    let y_high = table_column_matrix(high_table, &high_vars, "mfvar")?;
    let result = greeners::mfvar::MFVAR::fit(
        &y_low,
        &y_high,
        agg_ratio,
        lags,
        Some(low_vars),
        Some(high_vars),
    )
    .map_err(|error| PluginError::new(error.to_string()))?;
    let lag_names: Vec<String> = (1..=result.lags)
        .flat_map(|lag| {
            result
                .var_names
                .iter()
                .map(move |name| format!("L{lag}.{name}"))
        })
        .collect();
    let summary = format!(
        "MfVar(k={}, n={}, lags={}), AIC={:.4}",
        result.n_vars, result.n_obs, result.lags, result.aic
    );
    let display = result.to_string();
    let coefficients = matrix_table(&result.coeffs, &lag_names)?;
    let std_errors = matrix_table(&result.std_errors, &lag_names)?;
    let t_values = matrix_table(&result.t_values, &lag_names)?;
    let p_values = matrix_table(&result.p_values, &lag_names)?;
    let aggregated = matrix_table_auto(&result.aggregated, "col")?;
    let resid_cov = matrix_table(&result.resid_cov, &result.var_names)?;
    let mut model = PluginModel::new("MfVarResult", summary).with_display(display);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model.fit.insert("n_vars".into(), result.n_vars as f64);
    model.fit.insert("lags".into(), result.lags as f64);
    model
        .fit
        .insert("agg_ratio".into(), result.agg_ratio as f64);
    model.fit.insert("aic".into(), result.aic);
    model.fit.insert("bic".into(), result.bic);
    model
        .extras
        .insert("coefficients".into(), PluginValue::Table(coefficients));
    model
        .extras
        .insert("std_errors".into(), PluginValue::Table(std_errors));
    model
        .extras
        .insert("t_values".into(), PluginValue::Table(t_values));
    model
        .extras
        .insert("p_values".into(), PluginValue::Table(p_values));
    model.extras.insert(
        "midas_weights".into(),
        PluginValue::float_array(result.midas_weights.to_vec()),
    );
    model.extras.insert(
        "midas_theta".into(),
        PluginValue::float_array(result.midas_theta.to_vec()),
    );
    model
        .extras
        .insert("aggregated".into(), PluginValue::Table(aggregated));
    model
        .extras
        .insert("resid_cov".into(), PluginValue::Table(resid_cov));
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_vars", PluginValue::Int(result.n_vars as i64)),
            ("lags", PluginValue::Int(result.lags as i64)),
            ("agg_ratio", PluginValue::Int(result.agg_ratio as i64)),
            ("aic", PluginValue::Float(result.aic)),
            ("bic", PluginValue::Float(result.bic)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_fapanel(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["id", "period", "factors", "terms"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "fapanel: first argument must be a DataFrame/table",
            ))
        }
    };
    let aux_table = match arg(args, 1, "aux data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "fapanel: second argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 2, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("fapanel: y column must be a string"))?;
    let x_names = string_list(args.get(3))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("fapanel: regressor list cannot be empty"))?;
    let mut design_options = BTreeMap::new();
    if let Some(terms) = options.get("terms") {
        design_options.insert("terms".to_string(), terms.clone());
    }
    let x_value = PluginValue::List(x_names.iter().cloned().map(PluginValue::Text).collect());
    let (y, x, _display_terms) = build_table_design(
        table,
        y_name,
        Some(&x_value),
        &design_options,
        true,
        "const",
        "fapanel",
    )?;
    let aux_col_names: Vec<String> = aux_table
        .columns
        .iter()
        .map(|(name, _)| name.clone())
        .collect();
    let aux_mat = table_column_matrix(aux_table, &aux_col_names, "fapanel")?;
    let id_col = option_string(options, "id")?
        .ok_or_else(|| PluginError::new("fapanel() requires id=\"column\" option"))?;
    let period_col = option_string(options, "period")?
        .ok_or_else(|| PluginError::new("fapanel() requires period=\"column\" option"))?;
    let n_factors = match options.get("factors") {
        Some(PluginValue::Int(value)) if *value >= 0 => *value as usize,
        Some(PluginValue::Float(value)) if *value >= 0.0 => *value as usize,
        None | Some(PluginValue::Nil) => 2,
        _ => return Err(PluginError::new("fapanel: factors must be an integer")),
    };
    let entity_ids = entity_ids_i64(table, &id_col, "fapanel")?;
    let period_ids = entity_ids_i64(table, &period_col, "fapanel")?;
    let result = greeners::fa_panel::FAPanel::fit(
        &y,
        &x,
        &aux_mat,
        &entity_ids,
        &period_ids,
        n_factors,
        Some(x_names),
    )
    .map_err(|error| PluginError::new(error.to_string()))?;
    let summary = format!(
        "FaPanel(k={}, factors={}, n={}), R2={:.4}",
        result.n_regressors, result.n_factors, result.n_obs, result.r_squared
    );
    let display = result.to_string();
    let regressor_table = coef_table(
        &result.regressor_names,
        result.beta.as_slice().unwrap_or(&[]),
        result.beta_se.as_slice().unwrap_or(&[]),
        result.beta_t.as_slice().unwrap_or(&[]),
        result.beta_p.as_slice().unwrap_or(&[]),
    )?;
    let factor_table = coef_table(
        &result.factor_names,
        result.gamma.as_slice().unwrap_or(&[]),
        result.gamma_se.as_slice().unwrap_or(&[]),
        result.gamma_t.as_slice().unwrap_or(&[]),
        result.gamma_p.as_slice().unwrap_or(&[]),
    )?;
    let factors = matrix_table(&result.factors, &result.factor_names)?;
    let mut model = PluginModel::new("FaPanelResult", summary)
        .with_coefficients(
            result.regressor_names.clone(),
            result.beta.to_vec(),
            result.beta_se.to_vec(),
            result.beta_t.to_vec(),
            result.beta_p.to_vec(),
        )
        .with_display(display);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model
        .fit
        .insert("n_entities".into(), result.n_entities as f64);
    model
        .fit
        .insert("n_regressors".into(), result.n_regressors as f64);
    model
        .fit
        .insert("n_factors".into(), result.n_factors as f64);
    model.fit.insert("r_squared".into(), result.r_squared);
    model.extras.insert(
        "regressor_coefficients".into(),
        PluginValue::Table(regressor_table),
    );
    model.extras.insert(
        "factor_coefficients".into(),
        PluginValue::Table(factor_table),
    );
    model
        .extras
        .insert("factors".into(), PluginValue::Table(factors));
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_entities", PluginValue::Int(result.n_entities as i64)),
            ("n_regressors", PluginValue::Int(result.n_regressors as i64)),
            ("n_factors", PluginValue::Int(result.n_factors as i64)),
            ("r_squared", PluginValue::Float(result.r_squared)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_panel_tobit(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["id", "censor", "terms", "intercept"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "panel_tobit: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("panel_tobit: y column must be a string"))?;
    let (y, x, names) = build_table_design(
        table,
        y_name,
        args.get(2),
        options,
        true,
        "const",
        "panel_tobit",
    )?;
    let id_col = option_string(options, "id")?
        .ok_or_else(|| PluginError::new("panel_tobit() requires id=\"column\" option"))?;
    let panel_ids = entity_ids_i64(table, &id_col, "panel_tobit")?;
    let censor = match options.get("censor") {
        Some(PluginValue::Float(value)) => *value,
        Some(PluginValue::Int(value)) => *value as f64,
        None | Some(PluginValue::Nil) => 0.0,
        _ => 0.0,
    };
    let result =
        greeners::panel_tobit::PanelTobit::fit(&y, &x, &panel_ids, censor, Some(names.clone()))
            .map_err(|error| PluginError::new(error.to_string()))?;
    let terms = result.variable_names.clone().unwrap_or(names);
    let summary = format!(
        "PanelTobit(k={}, n={}, panels={}), logLik={:.4}",
        result.beta.len(),
        result.n_obs,
        result.n_panels,
        result.log_likelihood
    );
    let display = result.to_string();
    let coefficients = coef_table(
        &terms,
        result.beta.as_slice().unwrap_or(&[]),
        result.std_errors.as_slice().unwrap_or(&[]),
        result.t_values.as_slice().unwrap_or(&[]),
        result.p_values.as_slice().unwrap_or(&[]),
    )?;
    let mut model = PluginModel::new("PanelTobitResult", summary)
        .with_coefficients(
            terms,
            result.beta.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model.fit.insert("n_panels".into(), result.n_panels as f64);
    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);
    model.fit.insert("log_lik".into(), result.log_likelihood);
    model.fit.insert("sigma_alpha".into(), result.sigma_alpha);
    model
        .fit
        .insert("sigma_epsilon".into(), result.sigma_epsilon);
    model.fit.insert("rho".into(), result.rho);
    model.fit.insert("censor_left".into(), result.censor_left);
    model
        .extras
        .insert("coefficients".into(), PluginValue::Table(coefficients));
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_panels", PluginValue::Int(result.n_panels as i64)),
            ("log_likelihood", PluginValue::Float(result.log_likelihood)),
            ("sigma_alpha", PluginValue::Float(result.sigma_alpha)),
            ("sigma_epsilon", PluginValue::Float(result.sigma_epsilon)),
            ("rho", PluginValue::Float(result.rho)),
            ("censor_left", PluginValue::Float(result.censor_left)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_panel_heckman(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &[
            "id",
            "outcome_y",
            "outcome_x",
            "selection_z",
            "selection_w",
            "outcome_terms",
            "selection_terms",
        ],
    )?;
    let table = match arg(args, 0, "outcome data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "panel_heckman: first argument must be a DataFrame/table",
            ))
        }
    };
    let selection_table = match arg(args, 1, "selection data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "panel_heckman: second argument must be a DataFrame/table",
            ))
        }
    };
    let outcome_y = option_string(options, "outcome_y")?
        .ok_or_else(|| PluginError::new("panel_heckman: outcome_y is required"))?;
    let selection_z = option_string(options, "selection_z")?
        .ok_or_else(|| PluginError::new("panel_heckman: selection_z is required"))?;
    let outcome_x = string_list(options.get("outcome_x"))?.unwrap_or_default();
    let selection_w = string_list(options.get("selection_w"))?.unwrap_or_default();
    let mut outcome_options = BTreeMap::new();
    if let Some(terms) = options.get("outcome_terms") {
        outcome_options.insert("terms".to_string(), terms.clone());
    }
    let mut selection_options = BTreeMap::new();
    if let Some(terms) = options.get("selection_terms") {
        selection_options.insert("terms".to_string(), terms.clone());
    }
    let outcome_x_value =
        PluginValue::List(outcome_x.iter().cloned().map(PluginValue::Text).collect());
    let selection_w_value =
        PluginValue::List(selection_w.iter().cloned().map(PluginValue::Text).collect());
    let (y, x, _out_terms) = build_table_design(
        table,
        &outcome_y,
        Some(&outcome_x_value),
        &outcome_options,
        true,
        "const",
        "panel_heckman",
    )?;
    let (_z_dummy, w, _sel_terms) = build_table_design(
        selection_table,
        &selection_z,
        Some(&selection_w_value),
        &selection_options,
        true,
        "const",
        "panel_heckman",
    )?;
    let z_vec = column_bool_like(selection_table, &selection_z, "panel_heckman")?;
    let id_col = option_string(options, "id")?
        .ok_or_else(|| PluginError::new("panel_heckman() requires id=\"column\" option"))?;
    let panel_ids = entity_ids_i64(table, &id_col, "panel_heckman")?;
    let result = greeners::panel_heckman::PanelHeckman::fit(
        &z_vec,
        &y,
        &w,
        &x,
        &panel_ids,
        Some(selection_w.clone()),
        Some(outcome_x.clone()),
    )
    .map_err(|error| PluginError::new(error.to_string()))?;
    let sel_names: Vec<String> = std::iter::once("const".to_string())
        .chain(result.sel_names.clone().unwrap_or_default())
        .collect();
    let out_names: Vec<String> = std::iter::once("const".to_string())
        .chain(result.out_names.clone().unwrap_or_default())
        .collect();
    let summary = format!(
        "PanelHeckman(k_out={}, k_sel={}, n={}), rho={:.4}",
        result.beta.len(),
        result.gamma.len(),
        result.n_obs,
        result.rho
    );
    let display = result.to_string();
    let selection_table = coef_table(
        &sel_names,
        result.gamma.as_slice().unwrap_or(&[]),
        result.gamma_se.as_slice().unwrap_or(&[]),
        result.gamma_t.as_slice().unwrap_or(&[]),
        result.gamma_p.as_slice().unwrap_or(&[]),
    )?;
    let outcome_table = coef_table(
        &out_names,
        result.beta.as_slice().unwrap_or(&[]),
        result.beta_se.as_slice().unwrap_or(&[]),
        result.beta_t.as_slice().unwrap_or(&[]),
        result.beta_p.as_slice().unwrap_or(&[]),
    )?;
    let mut model = PluginModel::new("PanelHeckmanResult", summary)
        .with_coefficients(
            out_names,
            result.beta.to_vec(),
            result.beta_se.to_vec(),
            result.beta_t.to_vec(),
            result.beta_p.to_vec(),
        )
        .with_display(display);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model
        .fit
        .insert("n_selected".into(), result.n_selected as f64);
    model.fit.insert("n_panels".into(), result.n_panels as f64);
    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);
    model.fit.insert("log_lik".into(), result.log_likelihood);
    model.fit.insert("rho".into(), result.rho);
    model.fit.insert("sigma".into(), result.sigma);
    model.fit.insert("sigma_alpha".into(), result.sigma_alpha);
    model.fit.insert("sigma_nu".into(), result.sigma_nu);
    model.fit.insert("imr_mean".into(), result.imr_mean);
    model.fit.insert("imr_coef".into(), result.imr_coef);
    model.extras.insert(
        "selection_coefficients".into(),
        PluginValue::Table(selection_table),
    );
    model.extras.insert(
        "outcome_coefficients".into(),
        PluginValue::Table(outcome_table),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_selected", PluginValue::Int(result.n_selected as i64)),
            ("n_panels", PluginValue::Int(result.n_panels as i64)),
            ("log_likelihood", PluginValue::Float(result.log_likelihood)),
            ("rho", PluginValue::Float(result.rho)),
            ("sigma", PluginValue::Float(result.sigma)),
            ("sigma_alpha", PluginValue::Float(result.sigma_alpha)),
            ("sigma_nu", PluginValue::Float(result.sigma_nu)),
            ("imr_mean", PluginValue::Float(result.imr_mean)),
            ("imr_coef", PluginValue::Float(result.imr_coef)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_panel_qreg(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["id", "tau", "terms"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "panel_qreg: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("panel_qreg: y column must be a string"))?;
    let x_names = string_list(args.get(2))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("panel_qreg: regressor list cannot be empty"))?;
    let mut design_options = BTreeMap::new();
    if let Some(terms) = options.get("terms") {
        design_options.insert("terms".to_string(), terms.clone());
    }
    let x_value = PluginValue::List(x_names.iter().cloned().map(PluginValue::Text).collect());
    let (y, x, _display_terms) = build_table_design(
        table,
        y_name,
        Some(&x_value),
        &design_options,
        false,
        "",
        "panel_qreg",
    )?;
    let id_col = option_string(options, "id")?
        .ok_or_else(|| PluginError::new("panel_qreg() requires id=\"column\" option"))?;
    let tau = match options.get("tau") {
        Some(PluginValue::Float(value)) => *value,
        Some(PluginValue::Int(value)) => *value as f64,
        None | Some(PluginValue::Nil) => 0.5,
        _ => 0.5,
    };
    let entity_ids = entity_ids_i64(table, &id_col, "panel_qreg")?;
    let result = greeners::panel_quantile::PanelQuantile::fit(
        &y,
        &x,
        &entity_ids,
        tau,
        Some(x_names.clone()),
    )
    .map_err(|error| PluginError::new(error.to_string()))?;
    let terms = result.variable_names.clone().unwrap_or(x_names);
    let summary = format!(
        "PanelQuantile(tau={:.2}, k={}, n={}), pseudoR2={:.4}",
        result.tau,
        result.beta.len(),
        result.n_obs,
        result.pseudo_r2
    );
    let display = result.to_string();
    let coefficients = coef_table(
        &terms,
        result.beta.as_slice().unwrap_or(&[]),
        result.std_errors.as_slice().unwrap_or(&[]),
        result.t_values.as_slice().unwrap_or(&[]),
        result.p_values.as_slice().unwrap_or(&[]),
    )?;
    let mut model = PluginModel::new("PanelQuantileResult", summary)
        .with_coefficients(
            terms,
            result.beta.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model
        .fit
        .insert("n_entities".into(), result.n_entities as f64);
    model.fit.insert("tau".into(), result.tau);
    model.fit.insert("pseudo_r2".into(), result.pseudo_r2);
    model
        .extras
        .insert("coefficients".into(), PluginValue::Table(coefficients));
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_entities", PluginValue::Int(result.n_entities as i64)),
            ("tau", PluginValue::Float(result.tau)),
            ("pseudo_r2", PluginValue::Float(result.pseudo_r2)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_pstr(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["id", "q", "terms"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "pstr: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("pstr: y column must be a string"))?;
    let x_names = string_list(args.get(2))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("pstr: regressor list cannot be empty"))?;
    let mut design_options = BTreeMap::new();
    if let Some(terms) = options.get("terms") {
        design_options.insert("terms".to_string(), terms.clone());
    }
    let x_value = PluginValue::List(x_names.iter().cloned().map(PluginValue::Text).collect());
    let (y, x, _display_terms) = build_table_design(
        table,
        y_name,
        Some(&x_value),
        &design_options,
        true,
        "const",
        "pstr",
    )?;
    let id_col = option_string(options, "id")?
        .ok_or_else(|| PluginError::new("pstr() requires id=\"column\" option"))?;
    let q_col = option_string(options, "q")?
        .ok_or_else(|| PluginError::new("pstr() requires q=\"transition_var\" option"))?;
    let q = Array1::from(column_f64(table, &q_col).map_err(|error| {
        PluginError::new(format!("pstr: transition variable '{q_col}': {error}"))
    })?);
    let entity_ids = entity_ids_i64(table, &id_col, "pstr")?;
    let result = greeners::pstr::PSTR::fit(&y, &x, &q, &entity_ids, Some(x_names.clone()))
        .map_err(|error| PluginError::new(error.to_string()))?;
    let summary = format!(
        "PSTR(k={}, n={}), gamma={:.4}, c={:.4}",
        result.n_regressors, result.n_obs, result.gamma, result.c
    );
    let display = result.to_string();
    let regime0 = coef_table(
        &result.variable_names,
        result.beta0.as_slice().unwrap_or(&[]),
        result.beta0_se.as_slice().unwrap_or(&[]),
        result.beta0_t.as_slice().unwrap_or(&[]),
        result.beta0_p.as_slice().unwrap_or(&[]),
    )?;
    let regime1 = coef_table(
        &result.variable_names,
        result.beta1.as_slice().unwrap_or(&[]),
        result.beta1_se.as_slice().unwrap_or(&[]),
        result.beta1_t.as_slice().unwrap_or(&[]),
        result.beta1_p.as_slice().unwrap_or(&[]),
    )?;
    let mut model = PluginModel::new("PstrResult", summary)
        .with_coefficients(
            result.variable_names.clone(),
            result.beta0.to_vec(),
            result.beta0_se.to_vec(),
            result.beta0_t.to_vec(),
            result.beta0_p.to_vec(),
        )
        .with_display(display);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model
        .fit
        .insert("n_entities".into(), result.n_entities as f64);
    model
        .fit
        .insert("n_regressors".into(), result.n_regressors as f64);
    model.fit.insert("gamma".into(), result.gamma);
    model.fit.insert("c".into(), result.c);
    model.fit.insert("r_squared".into(), result.r_squared);
    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);
    model.fit.insert("log_lik".into(), result.log_likelihood);
    model
        .extras
        .insert("regime0".into(), PluginValue::Table(regime0));
    model
        .extras
        .insert("regime1".into(), PluginValue::Table(regime1));
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_entities", PluginValue::Int(result.n_entities as i64)),
            ("n_regressors", PluginValue::Int(result.n_regressors as i64)),
            ("gamma", PluginValue::Float(result.gamma)),
            ("c", PluginValue::Float(result.c)),
            ("r_squared", PluginValue::Float(result.r_squared)),
            ("log_likelihood", PluginValue::Float(result.log_likelihood)),
            (
                "transition_var",
                PluginValue::Text(result.transition_var.clone()),
            ),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_pvar(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["id", "lags"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "pvar: first argument must be a DataFrame/table",
            ))
        }
    };
    let dependent = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("pvar: dependent column must be a string"))?;
    let independents = string_list(args.get(2))?.unwrap_or_default();
    let mut all_cols = vec![dependent.to_string()];
    all_cols.extend(independents);
    let y_mat = table_column_matrix(table, &all_cols, "pvar")?;
    let id_col = option_string(options, "id")?
        .ok_or_else(|| PluginError::new("pvar() requires id=\"column\" option"))?;
    let lags = match options.get("lags") {
        Some(PluginValue::Int(value)) if *value >= 0 => *value as usize,
        Some(PluginValue::Float(value)) if *value >= 0.0 => *value as usize,
        None | Some(PluginValue::Nil) => 1,
        _ => {
            return Err(PluginError::new(
                "pvar: lags must be a non-negative integer",
            ))
        }
    };
    let entity_ids = entity_ids_i64(table, &id_col, "pvar")?;
    let result = greeners::panel_var::PanelVAR::fit(&y_mat, &entity_ids, lags, Some(all_cols))
        .map_err(|error| PluginError::new(error.to_string()))?;
    let lag_names: Vec<String> = (1..=result.lags)
        .flat_map(|lag| {
            result
                .var_names
                .iter()
                .map(move |name| format!("L{lag}.{name}"))
        })
        .collect();
    let summary = format!(
        "PanelVAR(lags={}, k={}, n={}), J={:.4}",
        result.lags, result.n_vars, result.n_obs, result.j_stat
    );
    let display = result.to_string();
    let coefficients = matrix_table(&result.coeffs, &lag_names)?;
    let std_errors = matrix_table(&result.std_errors, &lag_names)?;
    let t_values = matrix_table(&result.t_values, &lag_names)?;
    let p_values = matrix_table(&result.p_values, &lag_names)?;
    let mut model = PluginModel::new("PanelVarResult", summary).with_display(display);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model
        .fit
        .insert("n_entities".into(), result.n_entities as f64);
    model.fit.insert("n_vars".into(), result.n_vars as f64);
    model.fit.insert("lags".into(), result.lags as f64);
    model
        .fit
        .insert("n_instruments".into(), result.n_instruments as f64);
    model.fit.insert("j_stat".into(), result.j_stat);
    model.fit.insert("j_p".into(), result.j_p);
    model
        .extras
        .insert("coefficients".into(), PluginValue::Table(coefficients));
    model
        .extras
        .insert("std_errors".into(), PluginValue::Table(std_errors));
    model
        .extras
        .insert("t_values".into(), PluginValue::Table(t_values));
    model
        .extras
        .insert("p_values".into(), PluginValue::Table(p_values));
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_entities", PluginValue::Int(result.n_entities as i64)),
            ("n_vars", PluginValue::Int(result.n_vars as i64)),
            ("lags", PluginValue::Int(result.lags as i64)),
            (
                "n_instruments",
                PluginValue::Int(result.n_instruments as i64),
            ),
            ("j_stat", PluginValue::Float(result.j_stat)),
            ("j_p", PluginValue::Float(result.j_p)),
        ]),
    );
    Ok(PluginValue::Model(model))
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

fn handle_var(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["lags"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "var: first argument must be a DataFrame/table",
            ))
        }
    };
    let names = string_list(args.get(1))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("var: variable column list cannot be empty"))?;
    let lags = match options.get("lags") {
        Some(PluginValue::Int(value)) if *value >= 0 => *value as usize,
        Some(PluginValue::Float(value)) if *value >= 0.0 => *value as usize,
        None | Some(PluginValue::Nil) => 1,
        _ => return Err(PluginError::new("var: lags must be a non-negative integer")),
    };
    let data = table_column_matrix(table, &names, "var")?;
    let result = greeners::VAR::fit(&data, lags, Some(names))
        .map_err(|error| PluginError::new(format!("VAR: {error}")))?;
    let display = result.to_string();
    let summary = format!(
        "VAR(vars={}, lags={}, n={})",
        result.n_vars, result.lags, result.n_obs
    );
    let (terms, params, std_errors) = flatten_var_fields(&result);
    let n = params.len();
    let mut model = PluginModel::new("VarResult", summary)
        .with_coefficients(terms, params, std_errors, vec![0.0; n], vec![1.0; n])
        .with_display(display);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model.fit.insert("n_vars".into(), result.n_vars as f64);
    model.fit.insert("lags".into(), result.lags as f64);
    model.fit.insert("aic".into(), result.aic);
    model.fit.insert("bic".into(), result.bic);
    model.extras.insert(
        "var_names".into(),
        PluginValue::List(
            result
                .var_names
                .iter()
                .cloned()
                .map(PluginValue::Text)
                .collect(),
        ),
    );
    model.extras.insert(
        "sigma_u".into(),
        PluginValue::Table(matrix_table(&result.sigma_u, &result.var_names)?),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("aic", PluginValue::Float(result.aic)),
            ("bic", PluginValue::Float(result.bic)),
            ("lags", PluginValue::Int(result.lags as i64)),
            ("n_vars", PluginValue::Int(result.n_vars as i64)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
        ]),
    );
    model.extras.insert(
        "_greeners_result".into(),
        PluginValue::Object(PluginObject::new("VarResult", result)),
    );
    Ok(PluginValue::Model(model))
}

fn handle_vecm(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["lags", "rank"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "vecm: first argument must be a DataFrame/table",
            ))
        }
    };
    let names = string_list(args.get(1))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("vecm: variable column list cannot be empty"))?;
    let lags = match options.get("lags") {
        Some(PluginValue::Int(value)) if *value >= 0 => *value as usize,
        Some(PluginValue::Float(value)) if *value >= 0.0 => *value as usize,
        None | Some(PluginValue::Nil) => 2,
        _ => {
            return Err(PluginError::new(
                "vecm: lags must be a non-negative integer",
            ))
        }
    };
    let rank = match options.get("rank") {
        Some(PluginValue::Int(value)) if *value >= 0 => *value as usize,
        Some(PluginValue::Float(value)) if *value >= 0.0 => *value as usize,
        None | Some(PluginValue::Nil) => 1,
        _ => {
            return Err(PluginError::new(
                "vecm: rank must be a non-negative integer",
            ))
        }
    };
    let data = table_column_matrix(table, &names, "vecm")?;
    let result = greeners::VECM::fit(&data, lags, rank)
        .map_err(|error| PluginError::new(format!("VECM: {error}")))?
        .with_inference(200)
        .map_err(|error| PluginError::new(format!("VECM inference: {error}")))?;
    let display = result.to_string();
    let summary = format!(
        "VECM(vars={}, rank={}, lags={}, n={})",
        result.n_vars, result.rank, result.lags, result.n_obs
    );
    let (terms, params, std_errors) = flatten_vecm_fields(&result);
    let n = params.len();
    let mut model = PluginModel::new("VecmResult", summary)
        .with_coefficients(terms, params, std_errors, vec![0.0; n], vec![1.0; n])
        .with_display(display);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model.fit.insert("n_vars".into(), result.n_vars as f64);
    model.fit.insert("rank".into(), result.rank as f64);
    model.fit.insert("lags".into(), result.lags as f64);
    model.extras.insert(
        "variable_names".into(),
        PluginValue::List(
            result
                .variable_names
                .iter()
                .cloned()
                .map(PluginValue::Text)
                .collect(),
        ),
    );
    let ec_names: Vec<String> = (0..result.rank).map(|i| format!("ec{}", i + 1)).collect();
    model.extras.insert(
        "alpha".into(),
        PluginValue::Table(matrix_table(&result.alpha, &ec_names)?),
    );
    model.extras.insert(
        "beta".into(),
        PluginValue::Table(matrix_table(&result.beta, &ec_names)?),
    );
    model.extras.insert(
        "gamma".into(),
        PluginValue::Table(matrix_table_auto(&result.gamma, "c")?),
    );
    model.extras.insert(
        "std_errors_alpha".into(),
        PluginValue::Table(matrix_table(&result.std_errors_alpha, &ec_names)?),
    );
    model.extras.insert(
        "std_errors_beta".into(),
        PluginValue::Table(matrix_table(&result.std_errors_beta, &ec_names)?),
    );
    model.extras.insert(
        "std_errors_gamma".into(),
        PluginValue::Table(matrix_table_auto(&result.std_errors_gamma, "c")?),
    );
    model.extras.insert(
        "residuals".into(),
        PluginValue::Table(matrix_table(&result.residuals, &result.variable_names)?),
    );
    model.extras.insert(
        "eigenvalues".into(),
        PluginValue::float_array(result.eigenvalues.to_vec()),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("rank", PluginValue::Int(result.rank as i64)),
            ("n_vars", PluginValue::Int(result.n_vars as i64)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("lags", PluginValue::Int(result.lags as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_svar(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["lags", "id"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "svar: first argument must be a DataFrame/table",
            ))
        }
    };
    let names = string_list(args.get(1))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("svar: variable column list cannot be empty"))?;
    let lags = match options.get("lags") {
        Some(PluginValue::Int(value)) if *value >= 0 => *value as usize,
        Some(PluginValue::Float(value)) if *value >= 0.0 => *value as usize,
        None | Some(PluginValue::Nil) => 1,
        _ => {
            return Err(PluginError::new(
                "svar: lags must be a non-negative integer",
            ))
        }
    };
    let identification = match option_string(options, "id")?.as_deref() {
        None | Some("cholesky") | Some("recursive") => greeners::SVarIdentification::Cholesky,
        Some("longrun") | Some("long_run") | Some("bq") | Some("blanchard_quah") => {
            let k = names.len();
            greeners::SVarIdentification::LongRun(Array2::from_elem((k, k), f64::NAN))
        }
        Some(other) => {
            return Err(PluginError::new(format!(
                "svar: id='{other}' unknown — use: cholesky, longrun"
            )))
        }
    };
    let data = table_column_matrix(table, &names, "svar")?;
    let result = greeners::SVAR::fit(&data, lags, identification)
        .map_err(|error| PluginError::new(format!("svar: {error}")))?;
    let display = result.to_string();
    let vr = &result.var_result;
    let summary = format!(
        "SVAR(vars={}, lags={}, n={}), id={}",
        vr.n_vars, vr.lags, vr.n_obs, result.identification
    );
    let (terms, params, std_errors) = flatten_var_fields(vr);
    let n = params.len();
    let mut model = PluginModel::new("SVarResult", summary)
        .with_coefficients(terms, params, std_errors, vec![0.0; n], vec![1.0; n])
        .with_display(display);
    model.fit.insert("n_obs".into(), vr.n_obs as f64);
    model.fit.insert("n_vars".into(), vr.n_vars as f64);
    model.fit.insert("lags".into(), vr.lags as f64);
    model.fit.insert("aic".into(), vr.aic);
    model.fit.insert("bic".into(), vr.bic);
    model.extras.insert(
        "identification".into(),
        PluginValue::Text(result.identification.clone()),
    );
    model.extras.insert(
        "var_names".into(),
        PluginValue::List(
            vr.var_names
                .iter()
                .cloned()
                .map(PluginValue::Text)
                .collect(),
        ),
    );
    model.extras.insert(
        "sigma_u".into(),
        PluginValue::Table(matrix_table(&vr.sigma_u, &vr.var_names)?),
    );
    model.extras.insert(
        "a_matrix".into(),
        PluginValue::Table(matrix_table_auto(&result.a_matrix, "c")?),
    );
    model.extras.insert(
        "b_matrix".into(),
        PluginValue::Table(matrix_table_auto(&result.b_matrix, "c")?),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("aic", PluginValue::Float(vr.aic)),
            ("bic", PluginValue::Float(vr.bic)),
            ("lags", PluginValue::Int(vr.lags as i64)),
            ("n_vars", PluginValue::Int(vr.n_vars as i64)),
            ("n_obs", PluginValue::Int(vr.n_obs as i64)),
        ]),
    );
    model.extras.insert(
        "_greeners_result".into(),
        PluginValue::Object(PluginObject::new("SVarResult", result)),
    );
    Ok(PluginValue::Model(model))
}

fn handle_var_tensor(
    kind: &str,
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
    structural: bool,
    fevd: bool,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["steps"])?;
    let model = match arg(args, 0, "model")? {
        PluginValue::Model(model) => model,
        _ => {
            return Err(PluginError::new(format!(
                "{kind}: first argument must be a timeseries model"
            )))
        }
    };
    let steps = match options.get("steps") {
        Some(PluginValue::Int(value)) => *value as usize,
        Some(PluginValue::Float(value)) => *value as usize,
        None | Some(PluginValue::Nil) => 10,
        _ => {
            return Err(PluginError::new(format!(
                "{kind}: steps must be an integer"
            )))
        }
    };
    let object = match model.extras.get("_greeners_result") {
        Some(PluginValue::Object(object)) => object,
        _ => return Err(PluginError::new(format!("{kind}: model has no state"))),
    };
    let (tensor, names, lags, identification) = if structural {
        let result = object
            .downcast_ref::<greeners::svar::SVarResult>()
            .ok_or_else(|| PluginError::new(format!("{kind}: invalid SVAR model state")))?;
        let tensor = if fevd {
            result.structural_fevd(steps)
        } else {
            result.structural_irf(steps)
        }
        .map_err(|error| PluginError::new(format!("{kind}: {error}")))?;
        (
            tensor,
            result.var_result.var_names.clone(),
            result.var_result.lags,
            Some(result.identification.clone()),
        )
    } else {
        let result = object
            .downcast_ref::<greeners::var::VarResult>()
            .ok_or_else(|| PluginError::new(format!("{kind}: invalid VAR model state")))?;
        let tensor = if fevd {
            result.fevd(steps)
        } else {
            result.irf(steps)
        }
        .map_err(|error| PluginError::new(format!("{kind}: {error}")))?;
        (tensor, result.var_names.clone(), result.lags, None)
    };
    let (n_steps, k1, k2) = tensor.dim();
    if k1 != k2 {
        return Err(PluginError::new(format!("{kind}: tensor is not square")));
    }
    let k = k1;
    let mut values = Vec::with_capacity(n_steps * k * k);
    for h in 0..n_steps {
        for i in 0..k {
            for j in 0..k {
                values.push(tensor[[h, i, j]]);
            }
        }
    }
    let mut entries = vec![
        ("values", PluginValue::float_array(values)),
        ("k", PluginValue::Int(k as i64)),
        ("lags", PluginValue::Int(lags as i64)),
        (
            "names",
            PluginValue::List(names.into_iter().map(PluginValue::Text).collect()),
        ),
    ];
    if let Some(identification) = identification {
        entries.push(("identification", PluginValue::Text(identification)));
    }
    Ok(PluginValue::dict(entries))
}

fn handle_arima(
    kind: &str,
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["p", "d", "q", "P", "D", "Q", "s", "method"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(format!(
                "{kind}: first argument must be a DataFrame/table"
            )))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new(format!("{kind}: column name must be a string")))?;
    let get_usize = |key: &str, default: usize| -> Result<usize, PluginError> {
        match options.get(key) {
            None | Some(PluginValue::Nil) => Ok(default),
            Some(PluginValue::Int(value)) if *value >= 0 => Ok(*value as usize),
            Some(PluginValue::Float(value)) if *value >= 0.0 => Ok(*value as usize),
            Some(_) => Err(PluginError::new(format!(
                "{kind}: {key} must be a non-negative integer"
            ))),
        }
    };
    let p = get_usize("p", 1)?;
    let d = get_usize("d", 1)?;
    let q = get_usize("q", 1)?;
    let method = option_string(options, "method")?.unwrap_or_else(|| "hr".to_string());
    let y = Array1::from(column_f64(table, y_name)?);
    let result = if kind == "sarima" {
        let sp = get_usize("P", 0)?;
        let sd = get_usize("D", 0)?;
        let sq = get_usize("Q", 0)?;
        let s = get_usize("s", 12)?;
        if method == "mle" && (sp > 0 || sd > 0 || sq > 0) {
            return Err(PluginError::new(
                "SARIMA MLE is not supported; use method='hr' for seasonal models",
            ));
        }
        if method == "mle" {
            greeners::ARIMA::fit_mle(&y, (p, d, q))
                .map_err(|error| PluginError::new(format!("ARIMA(MLE): {error}")))?
        } else {
            greeners::ARIMA::fit_sarimax(&y, (p, d, q), (sp, sd, sq, s), None)
                .map_err(|error| PluginError::new(format!("SARIMA: {error}")))?
        }
    } else if method == "mle" {
        greeners::ARIMA::fit_mle(&y, (p, d, q))
            .map_err(|error| PluginError::new(format!("ARIMA(MLE): {error}")))?
    } else {
        greeners::ARIMA::fit(&y, (p, d, q))
            .map_err(|error| PluginError::new(format!("ARIMA: {error}")))?
    };
    let mut all_params = Vec::new();
    all_params.push(result.intercept);
    all_params.extend(result.ar_params.iter().copied());
    all_params.extend(result.ma_params.iter().copied());
    all_params.extend(result.seasonal_ar_params.iter().copied());
    all_params.extend(result.seasonal_ma_params.iter().copied());
    if let Some(exog) = &result.exog_params {
        all_params.extend(exog.iter().copied());
    }
    let display = result.to_string();
    let summary = format!(
        "{}(p={},d={},q={}), n={}, logLik={:.4}",
        if kind == "sarima" { "SARIMA" } else { "ARIMA" },
        result.order.p,
        result.order.d,
        result.order.q,
        result.n_obs,
        result.log_likelihood
    );
    let mut model = PluginModel::new("ArimaResult", summary)
        .with_coefficients(
            result.param_names.clone(),
            all_params,
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display);
    model.conf_lower = Some(result.conf_lower.to_vec());
    model.conf_upper = Some(result.conf_upper.to_vec());
    model.residuals = Some(result.residuals.to_vec());
    model.fit.insert("sigma2".into(), result.sigma2);
    model.fit.insert("aic".into(), result.aic);
    model.fit.insert("bic".into(), result.bic);
    model.fit.insert("log_lik".into(), result.log_likelihood);
    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model.fit.insert("df_model".into(), result.df_model as f64);
    model.fit.insert("df_resid".into(), result.df_resid as f64);
    model.fit.insert("p".into(), result.order.p as f64);
    model.fit.insert("d".into(), result.order.d as f64);
    model.fit.insert("q".into(), result.order.q as f64);
    let mut fit_entries = vec![
        ("sigma2", PluginValue::Float(result.sigma2)),
        ("aic", PluginValue::Float(result.aic)),
        ("bic", PluginValue::Float(result.bic)),
        ("log_lik", PluginValue::Float(result.log_likelihood)),
        ("n_obs", PluginValue::Int(result.n_obs as i64)),
        ("df_model", PluginValue::Int(result.df_model as i64)),
        ("df_resid", PluginValue::Int(result.df_resid as i64)),
        ("p", PluginValue::Int(result.order.p as i64)),
        ("d", PluginValue::Int(result.order.d as i64)),
        ("q", PluginValue::Int(result.order.q as i64)),
        (
            "method",
            PluginValue::Text(result.estimation_method.clone()),
        ),
    ];
    if let Some(so) = &result.seasonal_order {
        model.fit.insert("seasonal_p".into(), so.p as f64);
        model.fit.insert("seasonal_d".into(), so.d as f64);
        model.fit.insert("seasonal_q".into(), so.q as f64);
        model.fit.insert("seasonal_period".into(), so.s as f64);
        fit_entries.push(("seasonal_p", PluginValue::Int(so.p as i64)));
        fit_entries.push(("seasonal_d", PluginValue::Int(so.d as i64)));
        fit_entries.push(("seasonal_q", PluginValue::Int(so.q as i64)));
        fit_entries.push(("seasonal_period", PluginValue::Int(so.s as i64)));
    }
    model.extras.insert(
        "method".into(),
        PluginValue::Text(result.estimation_method.clone()),
    );
    model
        .extras
        .insert("fit".into(), PluginValue::dict(fit_entries));
    model.extras.insert(
        "_greeners_result".into(),
        PluginValue::Object(PluginObject::new("ArimaResult", result)),
    );
    Ok(PluginValue::Model(model))
}

fn handle_arima_forecast(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["steps", "alpha"])?;
    let model = match arg(args, 0, "model")? {
        PluginValue::Model(model) => model,
        _ => {
            return Err(PluginError::new(
                "arima_forecast: first argument must be an ARIMA model",
            ))
        }
    };
    let steps = match options.get("steps") {
        Some(PluginValue::Int(value)) => *value as usize,
        Some(PluginValue::Float(value)) => *value as usize,
        None | Some(PluginValue::Nil) => 8,
        _ => return Err(PluginError::new("arima_forecast: steps must be an integer")),
    };
    let alpha = match options.get("alpha") {
        Some(PluginValue::Float(value)) => *value,
        Some(PluginValue::Int(value)) => *value as f64,
        None | Some(PluginValue::Nil) => 0.05,
        _ => return Err(PluginError::new("arima_forecast: alpha must be numeric")),
    };
    let result = match model.extras.get("_greeners_result") {
        Some(PluginValue::Object(object)) => object
            .downcast_ref::<greeners::arima::ArimaResult>()
            .ok_or_else(|| PluginError::new("arima_forecast: invalid model state"))?,
        _ => return Err(PluginError::new("arima_forecast: model has no ARIMA state")),
    };
    let (forecast, lower, upper) = result
        .predict_with_ci(steps, None, alpha)
        .map_err(|error| PluginError::new(format!("forecast: {error}")))?;
    Ok(PluginValue::dict(vec![
        ("forecast", PluginValue::float_array(forecast.to_vec())),
        ("lower", PluginValue::float_array(lower.to_vec())),
        ("upper", PluginValue::float_array(upper.to_vec())),
    ]))
}

fn handle_garch(
    kind: &str,
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["p", "q", "dist"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(format!(
                "{kind}: first argument must be a DataFrame/table"
            )))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new(format!("{kind}: column name must be a string")))?;
    let p = match options.get("p") {
        Some(PluginValue::Int(value)) => *value as usize,
        Some(PluginValue::Float(value)) => *value as usize,
        None | Some(PluginValue::Nil) => 1,
        _ => return Err(PluginError::new(format!("{kind}: p must be an integer"))),
    };
    let q = match options.get("q") {
        Some(PluginValue::Int(value)) => *value as usize,
        Some(PluginValue::Float(value)) => *value as usize,
        None | Some(PluginValue::Nil) => 1,
        _ => return Err(PluginError::new(format!("{kind}: q must be an integer"))),
    };
    let use_t_dist = matches!(
        option_string(options, "dist")?.as_deref(),
        Some("t") | Some("studentt") | Some("student_t")
    );
    let y = Array1::from(column_f64(table, y_name)?);
    let result = match (kind, use_t_dist) {
        ("garch", false) => greeners::garch::GARCH::fit(&y, p, q),
        ("garch", true) => greeners::garch::GARCH::fit_t(&y, p, q),
        ("egarch", false) => greeners::garch::EGARCH::fit(&y, p, q),
        ("egarch", true) => greeners::garch::EGARCH::fit_t(&y, p, q),
        ("gjrgarch", false) => greeners::garch::GJRGARCH::fit(&y, p, q),
        ("gjrgarch", true) => greeners::garch::GJRGARCH::fit_t(&y, p, q),
        _ => return Err(PluginError::new(format!("unknown GARCH variant '{kind}'"))),
    }
    .map_err(|error| PluginError::new(format!("{kind}: {error}")))?;
    let display = result.to_string();
    let summary = format!(
        "{}({}, p={}, q={}), n={}",
        result.model_type, result.dist, result.p, result.q, result.n_obs
    );
    let model_type = format!("{:?}", result.model_type);
    let dist = format!("{:?}", result.dist);
    let mut model = PluginModel::new("GarchResult", summary)
        .with_coefficients(
            result.variable_names.clone(),
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.z_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display);
    model.conf_lower = Some(result.conf_lower.to_vec());
    model.conf_upper = Some(result.conf_upper.to_vec());
    model.residuals = Some(result.residuals.to_vec());
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);
    model.fit.insert("log_lik".into(), result.log_likelihood);
    model.fit.insert("aic".into(), result.aic);
    model.fit.insert("bic".into(), result.bic);
    model.fit.insert("p".into(), result.p as f64);
    model.fit.insert("q".into(), result.q as f64);
    model.fit.insert("n_iter".into(), result.n_iter as f64);
    model
        .extras
        .insert("model_type".into(), PluginValue::Text(model_type.clone()));
    model
        .extras
        .insert("dist".into(), PluginValue::Text(dist.clone()));
    model
        .extras
        .insert("converged".into(), PluginValue::Bool(result.converged));
    model.extras.insert(
        "conditional_variance".into(),
        PluginValue::float_array(result.conditional_variance.to_vec()),
    );
    model.extras.insert(
        "standardized_residuals".into(),
        PluginValue::float_array(result.standardized_residuals.to_vec()),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("log_lik", PluginValue::Float(result.log_likelihood)),
            ("aic", PluginValue::Float(result.aic)),
            ("bic", PluginValue::Float(result.bic)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_iter", PluginValue::Int(result.n_iter as i64)),
            ("converged", PluginValue::Bool(result.converged)),
            ("p", PluginValue::Int(result.p as i64)),
            ("q", PluginValue::Int(result.q as i64)),
            ("model_type", PluginValue::Text(model_type)),
            ("dist", PluginValue::Text(dist)),
        ]),
    );
    Ok(PluginValue::Model(model))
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

fn handle_garch_forecast(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["steps"])?;
    let model = match arg(args, 0, "model")? {
        PluginValue::Model(model) => model,
        _ => {
            return Err(PluginError::new(
                "garch_forecast: first argument must be a GARCH model",
            ))
        }
    };
    let steps = match options.get("steps") {
        Some(PluginValue::Int(value)) => *value as usize,
        Some(PluginValue::Float(value)) => *value as usize,
        None | Some(PluginValue::Nil) => 10,
        _ => return Err(PluginError::new("garch_forecast: steps must be an integer")),
    };
    let fit_number = |key: &str| -> Result<f64, PluginError> {
        model
            .fit
            .get(key)
            .copied()
            .ok_or_else(|| PluginError::new(format!("garch_forecast: missing fit '{key}'")))
    };
    let text_extra = |key: &str| -> Result<String, PluginError> {
        match model.extras.get(key) {
            Some(PluginValue::Text(text)) => Ok(text.clone()),
            _ => Err(PluginError::new(format!(
                "garch_forecast: missing extra '{key}'"
            ))),
        }
    };
    let model_type = match text_extra("model_type")?.as_str() {
        "GARCH" => greeners::GarchModelType::GARCH,
        "EGARCH" => greeners::GarchModelType::EGARCH,
        "GJRGARCH" => greeners::GarchModelType::GJRGARCH,
        other => {
            return Err(PluginError::new(format!(
                "garch_forecast: unknown model_type '{other}'"
            )))
        }
    };
    let dist = match text_extra("dist")?.as_str() {
        "Normal" => greeners::GarchDist::Normal,
        "StudentT" => greeners::GarchDist::StudentT,
        other => {
            return Err(PluginError::new(format!(
                "garch_forecast: unknown distribution '{other}'"
            )))
        }
    };
    let conditional_variance = match model.extras.get("conditional_variance") {
        Some(value) => plugin_value_f64_vec(value, "conditional_variance")?,
        None => {
            return Err(PluginError::new(
                "garch_forecast: missing conditional_variance",
            ))
        }
    };
    let standardized_residuals = match model.extras.get("standardized_residuals") {
        Some(value) => plugin_value_f64_vec(value, "standardized_residuals")?,
        None => {
            return Err(PluginError::new(
                "garch_forecast: missing standardized_residuals",
            ))
        }
    };
    let params_len = model.estimates.len();
    let nan_vec = || vec![f64::NAN; params_len];
    let result = greeners::garch::GarchResult {
        params: Array1::from(model.estimates.clone()),
        std_errors: Array1::from(model.std_errors.clone()),
        z_values: Array1::from(model.test_values.clone()),
        p_values: Array1::from(model.p_values.clone()),
        conf_lower: Array1::from(model.conf_lower.clone().unwrap_or_else(nan_vec)),
        conf_upper: Array1::from(model.conf_upper.clone().unwrap_or_else(nan_vec)),
        log_likelihood: fit_number("log_likelihood").unwrap_or(0.0),
        aic: fit_number("aic").unwrap_or(0.0),
        bic: fit_number("bic").unwrap_or(0.0),
        n_iter: fit_number("n_iter").unwrap_or(0.0) as usize,
        converged: matches!(model.extras.get("converged"), Some(PluginValue::Bool(true))),
        residuals: Array1::from(model.residuals.clone().unwrap_or_default()),
        conditional_variance: Array1::from(conditional_variance),
        standardized_residuals: Array1::from(standardized_residuals),
        n_obs: fit_number("n_obs")? as usize,
        p: fit_number("p")? as usize,
        q: fit_number("q")? as usize,
        model_type,
        dist,
        variable_names: model.terms.clone(),
    };
    let vol = result.forecast_volatility(steps);
    Ok(PluginValue::float_array(vol.to_vec()))
}

fn handle_lpdid(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &[
            "first_treat",
            "treatment",
            "covariates",
            "estimand",
            "base_period",
            "clean_control",
            "nonabsorbing",
            "effect_stabilization",
            "anticipation",
            "include_lagged_outcome_change",
            "n_lagged_outcome_changes",
            "lag_covariates",
            "fixed_composition",
            "control_pool",
            "switch_in",
            "max_pre",
            "max_post",
            "alpha",
            "inference",
            "n_bootstrap",
            "seed",
        ],
    )?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "lpdid: first argument must be a DataFrame/table",
            ))
        }
    };
    let outcome = arg(args, 1, "outcome")?
        .as_str()
        .ok_or_else(|| PluginError::new("lpdid: outcome must be a string"))?;
    let unit = arg(args, 2, "unit")?
        .as_str()
        .ok_or_else(|| PluginError::new("lpdid: unit column must be a string"))?;
    let time = arg(args, 3, "time")?
        .as_str()
        .ok_or_else(|| PluginError::new("lpdid: time column must be a string"))?;
    let first_treat = option_string(options, "first_treat")?;
    let treatment = option_string(options, "treatment")?;
    let covariates = string_list(options.get("covariates"))?.unwrap_or_default();
    let mut estimator = greeners::lp_did::LpDid::new();
    if let Some(estimand) = option_string(options, "estimand")? {
        estimator = estimator.with_target_estimand(&estimand);
    }
    if let Some(base) = options.get("base_period") {
        estimator = match base {
            PluginValue::Int(value) => estimator.with_base_period_int(*value),
            PluginValue::Float(value) if value.fract() == 0.0 && *value < 0.0 => {
                estimator.with_base_period_int(*value as i64)
            }
            PluginValue::Float(value) if value.fract() != 0.0 || *value >= 0.0 => {
                return Err(PluginError::new(
                    "lpdid: base_period float must be a negative integer",
                ))
            }
            PluginValue::List(items) => {
                let mut values = Vec::with_capacity(items.len());
                for item in items {
                    match item {
                        PluginValue::Int(value) if *value < 0 => values.push(*value),
                        PluginValue::Float(value) if value.fract() == 0.0 && *value < 0.0 => {
                            values.push(*value as i64)
                        }
                        _ => {
                            return Err(PluginError::new(
                                "lpdid: base_period list must contain negative integers",
                            ))
                        }
                    }
                }
                estimator.with_base_period_list(&values)
            }
            PluginValue::Text(text) if text == "all_pre" => estimator.with_base_period_all_pre(),
            _ => return Err(PluginError::new(
                "lpdid: base_period must be a negative int, a list of negative ints, or 'all_pre'",
            )),
        };
    }
    if let Some(clean_control) = option_string(options, "clean_control")? {
        estimator = estimator.with_clean_control(&clean_control);
    }
    if options.contains_key("nonabsorbing") {
        estimator = estimator.with_nonabsorbing(parse_bool_option(options, "nonabsorbing", false)?);
    }
    if let Some(value) = options.get("effect_stabilization") {
        estimator = estimator
            .with_effect_stabilization(Some(parse_nonneg_usize(value, "effect_stabilization")?));
    }
    if let Some(value) = options.get("anticipation") {
        estimator = estimator.with_anticipation(parse_nonneg_usize(value, "anticipation")?);
    }
    if options.contains_key("include_lagged_outcome_change") {
        estimator = estimator.with_include_lagged_outcome_change(parse_bool_option(
            options,
            "include_lagged_outcome_change",
            false,
        )?);
    }
    if let Some(value) = options.get("n_lagged_outcome_changes") {
        estimator = estimator
            .with_n_lagged_outcome_changes(parse_nonneg_usize(value, "n_lagged_outcome_changes")?);
    }
    if options.contains_key("lag_covariates") {
        estimator =
            estimator.with_lag_covariates(parse_bool_option(options, "lag_covariates", false)?);
    }
    if options.contains_key("fixed_composition") {
        estimator = estimator.with_fixed_composition(parse_bool_option(
            options,
            "fixed_composition",
            false,
        )?);
    }
    if let Some(control_pool) = option_string(options, "control_pool")? {
        estimator = estimator.with_control_pool(&control_pool);
    }
    if let Some(switch_in) = option_string(options, "switch_in")? {
        estimator = estimator.with_switch_in(&switch_in);
    }
    if let Some(value) = options.get("max_pre") {
        estimator = estimator.with_max_pre(Some(parse_nonneg_usize(value, "max_pre")?));
    }
    if let Some(value) = options.get("max_post") {
        estimator = estimator.with_max_post(Some(parse_nonneg_usize(value, "max_post")?));
    }
    if let Some(value) = options.get("alpha") {
        let alpha = value
            .as_f64()
            .ok_or_else(|| PluginError::new("lpdid: alpha must be numeric"))?;
        estimator = estimator.with_alpha(alpha);
    }
    if let Some(inference) = option_string(options, "inference")? {
        estimator = estimator.with_inference(&inference);
    }
    if let Some(value) = options.get("n_bootstrap") {
        estimator = estimator.with_n_bootstrap(parse_nonneg_usize(value, "n_bootstrap")?);
    }
    if let Some(value) = options.get("seed") {
        let seed = match value {
            PluginValue::Int(value) if *value >= 0 => *value as u64,
            PluginValue::Float(value) if *value >= 0.0 => *value as u64,
            _ => {
                return Err(PluginError::new(
                    "lpdid: seed must be a non-negative integer",
                ))
            }
        };
        estimator = estimator.with_seed(seed);
    }
    let gdf = plugin_table_to_greeners_df(table)?;
    let result = estimator
        .fit(
            &gdf,
            outcome,
            unit,
            time,
            first_treat.as_deref(),
            treatment.as_deref(),
            if covariates.is_empty() {
                None
            } else {
                Some(&covariates)
            },
        )
        .map_err(|error| PluginError::new(format!("lpdid: {error}")))?;
    let horizons_str: Vec<String> = result.horizons.iter().map(|h| format!("h={h}")).collect();
    let event_coef = coef_table_with_ci(
        &horizons_str,
        result.estimates.as_slice().unwrap_or(&[]),
        result.standard_errors.as_slice().unwrap_or(&[]),
        result.t_values.as_slice().unwrap_or(&[]),
        result.p_values.as_slice().unwrap_or(&[]),
        result.conf_lower.as_slice().unwrap_or(&[]),
        result.conf_upper.as_slice().unwrap_or(&[]),
    )?;
    let scalar_coef = coef_table_with_ci(
        &result.scalar_terms,
        result.scalar_estimates.as_slice().unwrap_or(&[]),
        result.scalar_standard_errors.as_slice().unwrap_or(&[]),
        result.scalar_t_values.as_slice().unwrap_or(&[]),
        result.scalar_p_values.as_slice().unwrap_or(&[]),
        result.scalar_conf_lower.as_slice().unwrap_or(&[]),
        result.scalar_conf_upper.as_slice().unwrap_or(&[]),
    )?;
    let n_pre = result.horizons.iter().filter(|&&h| h < 0).count() as i64;
    let n_post = result.horizons.iter().filter(|&&h| h >= 0).count() as i64;
    let summary = format!(
        "LpDid(base={}, pre={}, post={}, n={})",
        result.base_period, n_pre, n_post, result.n_obs
    );
    let display = result.to_string();
    let mut model = PluginModel::new("LpDidResult", summary)
        .with_coefficients(
            horizons_str,
            result.estimates.to_vec(),
            result.standard_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display);
    model.conf_lower = Some(result.conf_lower.to_vec());
    model.conf_upper = Some(result.conf_upper.to_vec());
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model
        .fit
        .insert("n_treated_units".into(), result.n_treated_units as f64);
    model
        .fit
        .insert("n_control_units".into(), result.n_control_units as f64);
    model
        .fit
        .insert("n_cohorts".into(), result.n_cohorts as f64);
    model
        .fit
        .insert("n_periods".into(), result.n_periods as f64);
    model.fit.insert("max_pre".into(), result.max_pre as f64);
    model.fit.insert("max_post".into(), result.max_post as f64);
    model
        .fit
        .insert("n_horizons".into(), result.horizons.len() as f64);
    model.fit.insert("n_pre".into(), n_pre as f64);
    model.fit.insert("n_post".into(), n_post as f64);
    model
        .extras
        .insert("event_coefficients".into(), PluginValue::Table(event_coef));
    model.extras.insert(
        "scalar_coefficients".into(),
        PluginValue::Table(scalar_coef),
    );
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("base_period", PluginValue::Text(result.base_period)),
            ("max_pre", PluginValue::Int(result.max_pre as i64)),
            ("max_post", PluginValue::Int(result.max_post as i64)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            (
                "n_treated_units",
                PluginValue::Int(result.n_treated_units as i64),
            ),
            (
                "n_control_units",
                PluginValue::Int(result.n_control_units as i64),
            ),
            ("n_cohorts", PluginValue::Int(result.n_cohorts as i64)),
            ("n_periods", PluginValue::Int(result.n_periods as i64)),
            ("n_horizons", PluginValue::Int(result.horizons.len() as i64)),
            ("n_pre", PluginValue::Int(n_pre)),
            ("n_post", PluginValue::Int(n_post)),
            ("clean_control", PluginValue::Text(result.clean_control)),
            ("estimand", PluginValue::Text(result.estimand)),
        ]),
    );
    Ok(PluginValue::Model(model))
}

fn handle_rolling(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &["window", "date", "intercept", "terms", "intercept_only"],
    )?;
    let intercept = parse_bool_option(options, "intercept", true)?;
    let window = match options.get("window") {
        Some(PluginValue::Int(v)) if *v > 0 => *v as usize,
        Some(PluginValue::Float(v)) if *v > 0.0 => *v as usize,
        _ => return Err(PluginError::new("rolling: window option is required")),
    };
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "rolling: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("rolling: y column must be a string"))?;
    let (y, x, terms) = build_table_design(
        table,
        y_name,
        args.get(2),
        options,
        intercept,
        "const",
        "rolling",
    )?;
    let dates: Option<Vec<String>> = match option_string(options, "date")? {
        Some(col) => {
            let array = table.column(&col).ok_or_else(|| {
                PluginError::new(format!("rolling: date column '{col}' not found"))
            })?;
            if let Some(values) = array.as_any().downcast_ref::<StringArray>() {
                Some(values.iter().map(|v| v.unwrap_or("").to_string()).collect())
            } else {
                return Err(PluginError::new(format!(
                    "rolling: date column '{col}' must be string"
                )));
            }
        }
        None => None,
    };
    let result = greeners::RollingOLS::fit(&y, &x, window, dates.as_deref(), Some(terms.clone()))
        .map_err(|error| PluginError::new(format!("rolling failed: {error}")))?;
    let display = result.to_string();
    let k = result.params_history.ncols();
    let names = result
        .variable_names
        .clone()
        .unwrap_or_else(|| terms.clone());
    let final_params = if result.n_obs > 0 {
        result.params_history.row(result.n_obs - 1).to_owned()
    } else {
        Array1::zeros(k)
    };
    let summary = format!(
        "Rolling OLS(k={}, window={}, n={})",
        k, result.window, result.n_obs
    );
    let mut model = PluginModel::new("RollingResult", summary)
        .with_coefficients(
            names.clone(),
            final_params.to_vec(),
            vec![f64::NAN; k],
            vec![f64::NAN; k],
            vec![f64::NAN; k],
        )
        .with_display(display);
    model.residuals = Some(result.residuals.to_vec());
    model.fit.insert("window".into(), result.window as f64);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model.fit.insert("n".into(), result.n_obs as f64);
    model
        .extras
        .insert("window".into(), PluginValue::Int(result.window as i64));
    model
        .extras
        .insert("n_obs".into(), PluginValue::Int(result.n_obs as i64));
    model.extras.insert(
        "dates".into(),
        PluginValue::List(
            result
                .dates
                .iter()
                .cloned()
                .map(PluginValue::Text)
                .collect(),
        ),
    );
    model.extras.insert(
        "params_history".into(),
        PluginValue::Table(matrix_table(&result.params_history, &names)?),
    );
    model.extras.insert(
        "r_squared_history".into(),
        PluginValue::float_array(result.r_squared_history.to_vec()),
    );
    Ok(PluginValue::Model(model))
}

fn handle_recursive(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["intercept", "terms", "intercept_only"])?;
    let intercept = parse_bool_option(options, "intercept", true)?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "recursive: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("recursive: y column must be a string"))?;
    let (y, x, _terms) = build_table_design(
        table,
        y_name,
        args.get(2),
        options,
        intercept,
        "_cons",
        "recursive",
    )?;
    let result = greeners::RecursiveLS::fit(&y, &x)
        .map_err(|error| PluginError::new(format!("recursive failed: {error}")))?;
    let display = result.to_string();
    let k = result.params.len();
    let names: Vec<String> = (0..k).map(|i| format!("beta{i}")).collect();
    let summary = format!("Recursive LS(k={}, n={})", k, result.n_obs);
    let mut model = PluginModel::new("RecursiveLSResult", summary)
        .with_coefficients(
            names.clone(),
            result.params.to_vec(),
            vec![0.0; k],
            vec![0.0; k],
            vec![1.0; k],
        )
        .with_display(display);
    model.residuals = Some(result.residuals.to_vec());
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model.fit.insert("n".into(), result.n_obs as f64);
    model.extras.insert(
        "params_history".into(),
        PluginValue::Table(matrix_table(&result.params_history, &names)?),
    );
    model.extras.insert(
        "params".into(),
        PluginValue::float_array(result.params.to_vec()),
    );
    model.extras.insert(
        "cusum".into(),
        PluginValue::float_array(result.cusum.to_vec()),
    );
    model.extras.insert(
        "cusum_squares".into(),
        PluginValue::float_array(result.cusum_squares.to_vec()),
    );
    Ok(PluginValue::Model(model))
}

fn handle_count(
    kind: &str,
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &[
            "cov",
            "cov_type",
            "intercept",
            "intercept_only",
            "terms",
            "cluster",
            "cluster2",
            "nw",
            "nw_lags",
        ],
    )?;
    let intercept = parse_bool_option(options, "intercept", true)?;
    let cov_option = options.get("cov").or_else(|| options.get("cov_type"));
    let cluster_option = option_string(options, "cluster")?;
    let cluster2_option = option_string(options, "cluster2")?;
    if cluster2_option.is_some() && cluster_option.is_none() {
        return Err(PluginError::new(format!(
            "{kind}: cluster2 requires cluster"
        )));
    }
    let nw_option = options.get("nw").or_else(|| options.get("nw_lags"));
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(format!(
                "{kind}: first argument must be a DataFrame/table"
            )))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new(format!("{kind}: y column must be a string")))?;
    let (y, x, display_terms) = build_table_design(
        table,
        y_name,
        args.get(2),
        options,
        intercept,
        "_cons",
        kind,
    )?;
    let cov_type = if let Some(cluster) = cluster_option {
        let ids = cluster_ids(table, &cluster)?;
        if let Some(cluster2) = cluster2_option {
            let ids2 = cluster_ids(table, &cluster2)?;
            CovarianceType::ClusteredTwoWay(ids, ids2)
        } else {
            CovarianceType::Clustered(ids)
        }
    } else if let Some(nw_value) = nw_option {
        CovarianceType::NeweyWest(parse_nw_lags(nw_value, table.num_rows())?)
    } else {
        parse_cov_type(cov_option)?
    };
    if kind == "poisson" {
        let result = Poisson::fit_with_names(&y, &x, cov_type, Some(display_terms.clone()))
            .map_err(|error| PluginError::new(format!("Poisson failed: {error}")))?;
        let display = result.to_string();
        let summary = format!(
            "Poisson(k={}, n={}), pseudo-R2={:.4}",
            result.params.len(),
            result.n_obs,
            result.pseudo_r2
        );
        let terms = result
            .variable_names
            .clone()
            .unwrap_or_else(|| display_terms.clone());
        let design_names: Vec<String> = if terms.len() == x.ncols() {
            terms.clone()
        } else {
            (0..x.ncols()).map(|i| format!("x{i}")).collect()
        };
        let fitted = result.fitted_values();
        let mut model = PluginModel::new("PoissonResult", summary)
            .with_coefficients(
                terms,
                result.params.to_vec(),
                result.std_errors.to_vec(),
                result.z_values.to_vec(),
                result.p_values.to_vec(),
            )
            .with_display(display)
            .with_design_matrix(design_table(&x, &design_names)?);
        model.conf_lower = Some(result.conf_lower.to_vec());
        model.conf_upper = Some(result.conf_upper.to_vec());
        model.fitted_values = Some(fitted.to_vec());
        model.fit.insert("n_obs".into(), result.n_obs as f64);
        model
            .fit
            .insert("log_likelihood".into(), result.log_likelihood);
        model.fit.insert("aic".into(), result.aic);
        model.fit.insert("bic".into(), result.bic);
        model.fit.insert("pseudo_r2".into(), result.pseudo_r2);
        model.fit.insert("deviance".into(), result.deviance);
        model.fit.insert("df_resid".into(), result.df_resid as f64);
        model.fit.insert("df_model".into(), result.df_model as f64);
        model
            .extras
            .insert("y".into(), PluginValue::float_array(y.to_vec()));
        Ok(PluginValue::Model(model))
    } else {
        let result = NegBin::fit_with_names(&y, &x, cov_type, Some(display_terms.clone()))
            .map_err(|error| PluginError::new(format!("NegBin failed: {error}")))?;
        let display = result.to_string();
        let summary = format!(
            "Negative Binomial(k={}, n={}), alpha={:.4}",
            result.params.len(),
            result.n_obs,
            result.alpha
        );
        let terms = result
            .variable_names
            .clone()
            .unwrap_or_else(|| display_terms.clone());
        let design_names: Vec<String> = if terms.len() == x.ncols() {
            terms.clone()
        } else {
            (0..x.ncols()).map(|i| format!("x{i}")).collect()
        };
        let fitted = result.fitted_values();
        let mut model = PluginModel::new("NegBinResult", summary)
            .with_coefficients(
                terms,
                result.params.to_vec(),
                result.std_errors.to_vec(),
                result.z_values.to_vec(),
                result.p_values.to_vec(),
            )
            .with_display(display)
            .with_design_matrix(design_table(&x, &design_names)?);
        model.conf_lower = Some(result.conf_lower.to_vec());
        model.conf_upper = Some(result.conf_upper.to_vec());
        model.fitted_values = Some(fitted.to_vec());
        model.fit.insert("n_obs".into(), result.n_obs as f64);
        model
            .fit
            .insert("log_likelihood".into(), result.log_likelihood);
        model.fit.insert("aic".into(), result.aic);
        model.fit.insert("bic".into(), result.bic);
        model.fit.insert("pseudo_r2".into(), result.pseudo_r2);
        model.fit.insert("alpha".into(), result.alpha);
        model.fit.insert("deviance".into(), result.deviance);
        model.fit.insert("df_resid".into(), result.df_resid as f64);
        model.fit.insert("df_model".into(), result.df_model as f64);
        model
            .extras
            .insert("y".into(), PluginValue::float_array(y.to_vec()));
        Ok(PluginValue::Model(model))
    }
}

fn handle_glm(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &[
            "family",
            "link",
            "alpha",
            "power",
            "cov",
            "cov_type",
            "intercept",
            "intercept_only",
            "terms",
            "cluster",
            "cluster2",
            "nw",
            "nw_lags",
        ],
    )?;
    let intercept = parse_bool_option(options, "intercept", true)?;
    let alpha = match options.get("alpha") {
        Some(PluginValue::Float(value)) => Some(*value),
        Some(PluginValue::Int(value)) => Some(*value as f64),
        _ => None,
    };
    let power = match options.get("power") {
        Some(PluginValue::Float(value)) => Some(*value),
        Some(PluginValue::Int(value)) => Some(*value as f64),
        _ => None,
    };
    let alpha_val = alpha.unwrap_or(1.0);
    let power_val = power.unwrap_or(1.5);
    let family = match option_string(options, "family")?.as_deref() {
        None | Some("gaussian") | Some("normal") => Family::Gaussian,
        Some("binomial") | Some("logistic") => Family::Binomial,
        Some("poisson") => Family::Poisson,
        Some("gamma") => Family::Gamma,
        Some("inverse_gaussian") | Some("inversegaussian") => Family::InverseGaussian,
        Some("negbin") | Some("negative_binomial") => Family::NegativeBinomial(alpha_val),
        Some("tweedie") => Family::Tweedie(power_val),
        Some(other) => {
            return Err(PluginError::new(format!(
                "glm: family='{other}' unknown — use: gaussian, binomial, poisson, gamma, inverse_gaussian, negbin, tweedie"
            )))
        }
    };
    let link = match option_string(options, "link")?.as_deref() {
        None => None,
        Some("identity") => Some(Link::Identity),
        Some("log") => Some(Link::Log),
        Some("logit") => Some(Link::Logit),
        Some("probit") => Some(Link::Probit),
        Some("inverse") => Some(Link::InversePower),
        Some("cloglog") => Some(Link::CLogLog),
        Some(other) => {
            return Err(PluginError::new(format!(
                "glm: link='{other}' unknown — use: identity, log, logit, probit, inverse, cloglog"
            )))
        }
    };
    let cov_option = options.get("cov").or_else(|| options.get("cov_type"));
    let cluster_option = option_string(options, "cluster")?;
    let cluster2_option = option_string(options, "cluster2")?;
    if cluster2_option.is_some() && cluster_option.is_none() {
        return Err(PluginError::new("glm: cluster2 requires cluster"));
    }
    let nw_option = options.get("nw").or_else(|| options.get("nw_lags"));
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "glm: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("glm: y column must be a string"))?;
    let (y, x, display_terms) = build_table_design(
        table,
        y_name,
        args.get(2),
        options,
        intercept,
        "_cons",
        "glm",
    )?;
    let cov_type = if let Some(cluster) = cluster_option {
        let ids = cluster_ids(table, &cluster)?;
        if let Some(cluster2) = cluster2_option {
            let ids2 = cluster_ids(table, &cluster2)?;
            CovarianceType::ClusteredTwoWay(ids, ids2)
        } else {
            CovarianceType::Clustered(ids)
        }
    } else if let Some(nw_value) = nw_option {
        CovarianceType::NeweyWest(parse_nw_lags(nw_value, table.num_rows())?)
    } else {
        parse_cov_type(cov_option)?
    };
    let result = match link {
        None => GLM::fit_with_names(&y, &x, family, cov_type, Some(display_terms.clone())),
        Some(link) => {
            let mut result = GLM::fit_with_link(&y, &x, family, link, cov_type);
            if let Ok(ref mut fitted) = result {
                fitted.variable_names = Some(display_terms.clone());
            }
            result
        }
    }
    .map_err(|error| PluginError::new(format!("GLM failed: {error}")))?;
    let display = result.to_string();
    let summary = format!(
        "GLM(k={}, n={}), pseudo-R2={:.4}",
        result.params.len(),
        result.n_obs,
        result.pseudo_r2
    );
    let terms = result
        .variable_names
        .clone()
        .unwrap_or_else(|| display_terms.clone());
    let design_names: Vec<String> = if terms.len() == x.ncols() {
        terms.clone()
    } else {
        (0..x.ncols()).map(|i| format!("x{i}")).collect()
    };
    let fitted = result.predict_mean(&x);
    let residuals = result.residuals();
    let pearson = result.pearson_residuals();
    let working = result.working_residuals();
    let mut model = PluginModel::new("GlmResult", summary)
        .with_coefficients(
            terms,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.z_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display)
        .with_design_matrix(design_table(&x, &design_names)?);
    model.conf_lower = Some(result.conf_lower.to_vec());
    model.conf_upper = Some(result.conf_upper.to_vec());
    model.fitted_values = Some(fitted.to_vec());
    model.residuals = Some(residuals.to_vec());
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);
    model.fit.insert("aic".into(), result.aic);
    model.fit.insert("bic".into(), result.bic);
    model.fit.insert("pseudo_r2".into(), result.pseudo_r2);
    model.fit.insert("deviance".into(), result.deviance);
    model.fit.insert("dispersion".into(), result.dispersion);
    model.extras.insert(
        "family".into(),
        PluginValue::Text(format!("{:?}", result.family)),
    );
    model.extras.insert(
        "link".into(),
        PluginValue::Text(format!("{:?}", result.link)),
    );
    model
        .extras
        .insert("pearson".into(), PluginValue::float_array(pearson.to_vec()));
    model
        .extras
        .insert("working".into(), PluginValue::float_array(working.to_vec()));
    Ok(PluginValue::Model(model))
}

fn handle_gam(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &[
            "smooth",
            "spline_df",
            "degree",
            "alpha",
            "power",
            "family",
            "link",
            "intercept",
            "intercept_only",
            "terms",
        ],
    )?;
    let intercept = parse_bool_option(options, "intercept", true)?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "gam: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("gam: y column must be a string"))?;
    let (y, x_linear, linear_names) = build_table_design(
        table,
        y_name,
        args.get(2),
        options,
        intercept,
        "const",
        "gam",
    )?;
    let smooth_names: Vec<String> = match options.get("smooth") {
        None => Vec::new(),
        Some(PluginValue::Text(name)) => vec![name.clone()],
        Some(PluginValue::List(items)) => items
            .iter()
            .map(|item| {
                item.as_str().map(str::to_string).ok_or_else(|| {
                    PluginError::new("gam: smooth= must be string or list of strings")
                })
            })
            .collect::<Result<_, _>>()?,
        _ => {
            return Err(PluginError::new(
                "gam: smooth= must be string or list of strings",
            ))
        }
    };
    let spline_df = match options.get("spline_df") {
        Some(PluginValue::Int(value)) if *value > 0 => *value as usize,
        Some(PluginValue::Float(value)) if *value > 0.0 => *value as usize,
        Some(PluginValue::Int(value)) => *value as usize,
        Some(PluginValue::Float(value)) => *value as usize,
        None => 10,
        _ => return Err(PluginError::new("gam: spline_df must be an integer")),
    };
    let degree = match options.get("degree") {
        Some(PluginValue::Int(value)) => *value as usize,
        Some(PluginValue::Float(value)) => *value as usize,
        None => 3,
        _ => return Err(PluginError::new("gam: degree must be an integer")),
    };
    let alpha_option = match options.get("alpha") {
        Some(PluginValue::Float(value)) => Some(*value),
        Some(PluginValue::Int(value)) => Some(*value as f64),
        None => None,
        _ => return Err(PluginError::new("gam: alpha must be numeric")),
    };
    let spline_alpha = alpha_option.unwrap_or(0.1);
    let power_val = match options.get("power") {
        Some(PluginValue::Float(value)) => *value,
        Some(PluginValue::Int(value)) => *value as f64,
        None => 1.5,
        _ => return Err(PluginError::new("gam: power must be numeric")),
    };
    let family_alpha = alpha_option.unwrap_or(1.0);
    let family = match option_string(options, "family")?.as_deref() {
        None | Some("gaussian") | Some("normal") => Family::Gaussian,
        Some("binomial") | Some("logistic") => Family::Binomial,
        Some("poisson") => Family::Poisson,
        Some("gamma") => Family::Gamma,
        Some("inverse_gaussian") | Some("inversegaussian") => Family::InverseGaussian,
        Some("negbin") | Some("negative_binomial") => Family::NegativeBinomial(family_alpha),
        Some("tweedie") => Family::Tweedie(power_val),
        Some(other) => {
            return Err(PluginError::new(format!(
                "gam: family='{other}' unknown — use: gaussian, binomial, poisson, gamma, negbin"
            )))
        }
    };
    let link = match option_string(options, "link")?.as_deref() {
        None | Some("identity") => Link::Identity,
        Some("log") => Link::Log,
        Some("logit") => Link::Logit,
        Some("probit") => Link::Probit,
        Some("inverse") => Link::InversePower,
        Some("cloglog") => Link::CLogLog,
        Some(other) => {
            return Err(PluginError::new(format!(
                "gam: link='{other}' unknown — use: identity, log, logit, probit, inverse, cloglog"
            )))
        }
    };
    if smooth_names.is_empty() && x_linear.ncols() == 0 {
        return Err(PluginError::new(
            "gam: specify linear terms (formula) and/or smooth=",
        ));
    }
    let n = y.len();
    let q_total = spline_df * smooth_names.len();
    let (x_smooth_ref, alpha_pen_used) = if smooth_names.is_empty() {
        (Array2::<f64>::zeros((n, 1)), 0.0)
    } else {
        let mut x_smooth = Array2::<f64>::zeros((n, q_total));
        for (k, sname) in smooth_names.iter().enumerate() {
            let values = column_f64(table, sname)
                .map_err(|error| PluginError::new(format!("gam spline ({sname}): {error}")))?;
            let col = Array1::from(values);
            let basis = greeners::BSplineBasis::generate(&col, spline_df, degree)
                .map_err(|error| PluginError::new(format!("gam spline ({sname}): {error}")))?;
            for i in 0..n {
                for j in 0..spline_df {
                    x_smooth[[i, k * spline_df + j]] = basis[[i, j]];
                }
            }
        }
        (x_smooth, spline_alpha)
    };
    let result = greeners::GLMGam::fit_with_names(
        &y,
        &x_linear,
        &x_smooth_ref,
        &family,
        &link,
        alpha_pen_used,
        Some(linear_names.clone()),
    )
    .map_err(|error| PluginError::new(format!("gam: {error}")))?;
    let display = result.to_string();
    let summary = format!(
        "GAM(k={}, n={}), GCV={:.4}",
        result.params.len(),
        result.n_obs,
        result.gcv_score
    );
    let terms = result
        .variable_names
        .clone()
        .unwrap_or_else(|| linear_names.clone());
    let mut model = PluginModel::new("GamResult", summary)
        .with_coefficients(
            terms,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.z_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model.fit.insert("n".into(), result.n_obs as f64);
    model.fit.insert("n_linear".into(), result.n_linear as f64);
    model.fit.insert("n_smooth".into(), result.n_smooth as f64);
    model.fit.insert("edf".into(), result.edf);
    model.fit.insert("gcv_score".into(), result.gcv_score);
    model.fit.insert("gcv".into(), result.gcv_score);
    model.fit.insert("scale".into(), result.scale);
    model.fit.insert("n_iter".into(), result.n_iter as f64);
    model
        .extras
        .insert("converged".into(), PluginValue::Bool(result.converged));
    Ok(PluginValue::Model(model))
}

fn handle_gee(
    kind: &str,
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &[
            "id",
            "family",
            "corr",
            "terms",
            "intercept",
            "intercept_only",
        ],
    )?;
    let intercept = parse_bool_option(options, "intercept", true)?;
    let id_col = option_string(options, "id")?
        .ok_or_else(|| PluginError::new(format!("{kind}: id option is required")))?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(format!(
                "{kind}: first argument must be a DataFrame/table"
            )))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new(format!("{kind}: y column must be a string")))?;
    let (y, x, display_terms) = build_table_design(
        table,
        y_name,
        args.get(2),
        options,
        intercept,
        "_cons",
        kind,
    )?;
    let (family, link) = match kind {
        "xtlogit" => (Family::Binomial, Link::Logit),
        "xtprobit" => (Family::Binomial, Link::Probit),
        "xtpoisson" => (Family::Poisson, Link::Log),
        "gee" => {
            let family_str =
                option_string(options, "family")?.unwrap_or_else(|| "gaussian".to_string());
            match family_str.as_str() {
                "gaussian" | "normal" => (Family::Gaussian, Link::Identity),
                "binomial" | "logistic" | "logit" => (Family::Binomial, Link::Logit),
                "poisson" => (Family::Poisson, Link::Log),
                other => {
                    return Err(PluginError::new(format!(
                        "gee: family='{other}' unknown — use: gaussian, binomial, poisson"
                    )))
                }
            }
        }
        _ => {
            let family_str =
                option_string(options, "family")?.unwrap_or_else(|| "gaussian".to_string());
            match family_str.as_str() {
                "binomial" | "logit" => (Family::Binomial, Link::Logit),
                "poisson" => (Family::Poisson, Link::Log),
                _ => (Family::Gaussian, Link::Identity),
            }
        }
    };
    let default_corr = if kind == "gee" {
        "independence"
    } else {
        "exchangeable"
    };
    let corr_str = option_string(options, "corr")?.unwrap_or_else(|| default_corr.to_string());
    let corr = match corr_str.as_str() {
        "independence" | "ind" => CorrStructure::Independence,
        "exchangeable" | "exch" => CorrStructure::Exchangeable,
        "ar1" | "ar(1)" => CorrStructure::AR1,
        "unstructured" | "uns" => CorrStructure::Unstructured,
        other => {
            return Err(PluginError::new(format!(
                "corr='{other}' unknown — use: independence, exchangeable, ar1, unstructured"
            )))
        }
    };
    let ids = entity_ids_i64(table, &id_col, kind)?;
    let mut id_map = BTreeMap::new();
    let mut next_id = 0usize;
    let groups = Array1::from(
        ids.iter()
            .map(|&value| {
                *id_map.entry(value).or_insert_with(|| {
                    let id = next_id;
                    next_id += 1;
                    id
                })
            })
            .collect::<Vec<_>>(),
    );
    let result = GEE::fit_with_names(
        &y,
        &x,
        &groups,
        &family,
        &link,
        &corr,
        Some(display_terms.clone()),
    )
    .map_err(|error| PluginError::new(format!("GEE failed: {error}")))?;
    let display = result.to_string();
    let summary = format!(
        "GEE(k={}, n={}, groups={})",
        result.params.len(),
        result.n_obs,
        result.n_groups
    );
    let terms = result
        .variable_names
        .clone()
        .unwrap_or_else(|| display_terms.clone());
    let mut model = PluginModel::new("GeeResult", summary)
        .with_coefficients(
            terms,
            result.params.to_vec(),
            result.robust_se.to_vec(),
            result.z_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model.fit.insert("n_groups".into(), result.n_groups as f64);
    model.fit.insert("scale".into(), result.scale);
    model.fit.insert("qic".into(), result.qic);
    model
        .extras
        .insert("n_iter".into(), PluginValue::Int(result.n_iter as i64));
    model
        .extras
        .insert("converged".into(), PluginValue::Bool(result.converged));
    Ok(PluginValue::Model(model))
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

fn handle_fe(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &[
            "id", "terms", "cov", "cov_type", "cluster", "cluster2", "nw", "nw_lags",
        ],
    )?;
    let id_col = option_string(options, "id")?
        .ok_or_else(|| PluginError::new("fe: id option is required"))?;
    let cov_option = options.get("cov").or_else(|| options.get("cov_type"));
    let cluster_option = option_string(options, "cluster")?;
    let cluster2_option = option_string(options, "cluster2")?;
    if cluster2_option.is_some() && cluster_option.is_none() {
        return Err(PluginError::new("fe: cluster2 requires cluster"));
    }
    let nw_option = options.get("nw").or_else(|| options.get("nw_lags"));
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "fe: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("fe: y column must be a string"))?;
    let (y, x, display_terms) =
        build_table_design(table, y_name, args.get(2), options, false, "", "fe")?;
    let cov_type = if let Some(cluster) = cluster_option {
        let ids = cluster_ids(table, &cluster)?;
        if let Some(cluster2) = cluster2_option {
            let ids2 = cluster_ids(table, &cluster2)?;
            CovarianceType::ClusteredTwoWay(ids, ids2)
        } else {
            CovarianceType::Clustered(ids)
        }
    } else if let Some(nw_value) = nw_option {
        CovarianceType::NeweyWest(parse_nw_lags(nw_value, table.num_rows())?)
    } else {
        parse_cov_type(cov_option)?
    };
    let id_array = table
        .column(&id_col)
        .ok_or_else(|| PluginError::new(format!("fe: DataFrame has no column '{id_col}'")))?;
    let result = if id_array.as_any().is::<StringArray>() {
        let ids: Vec<String> = id_array
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("checked StringArray")
            .iter()
            .map(|value| value.unwrap_or("").to_string())
            .collect();
        FixedEffects::fit_with_names(&y, &x, &ids, Some(display_terms.clone()), cov_type)
    } else {
        let ids = entity_ids_i64(table, &id_col, "fe")?;
        FixedEffects::fit_with_names(&y, &x, &ids, Some(display_terms.clone()), cov_type)
    }
    .map_err(|error| PluginError::new(format!("FE failed: {error}")))?;
    let display = result.to_string();
    let summary = format!(
        "Fixed Effects(k={}, n={}, panels={}), R2={:.4}",
        result.params.len(),
        result.n_obs,
        result.n_entities,
        result.r_squared
    );
    let terms = result
        .variable_names
        .clone()
        .unwrap_or_else(|| display_terms.clone());
    let mut model = PluginModel::new("PanelResult", summary)
        .with_coefficients(
            terms,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model
        .fit
        .insert("n_entities".into(), result.n_entities as f64);
    model.fit.insert("r_squared".into(), result.r_squared);
    model.fit.insert("df_resid".into(), result.df_resid as f64);
    model.fit.insert("sigma".into(), result.sigma);
    model.extras.insert(
        "inference_type".into(),
        PluginValue::Text(format!("{:?}", result.inference_type)),
    );
    Ok(PluginValue::Model(model))
}

fn handle_re(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["id", "terms", "intercept", "intercept_only"])?;
    let intercept = parse_bool_option(options, "intercept", true)?;
    let id_col = option_string(options, "id")?
        .ok_or_else(|| PluginError::new("re: id option is required"))?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "re: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("re: y column must be a string"))?;
    let (y, x, display_terms) = build_table_design(
        table,
        y_name,
        args.get(2),
        options,
        intercept,
        "const",
        "re",
    )?;
    let mut ids = entity_ids_i64(table, &id_col, "re")?;
    let entity_ids = Array1::from_vec(std::mem::take(&mut ids));
    let mut result = RandomEffects::fit(&y, &x, &entity_ids)
        .map_err(|error| PluginError::new(format!("RE failed: {error}")))?;
    result.variable_names = Some(display_terms);
    let display = result.to_string();
    let summary = format!(
        "Random Effects(k={}), R2={:.4}",
        result.params.len(),
        result.r_squared_overall
    );
    let terms = result.variable_names.clone().unwrap_or_default();
    let mut model = PluginModel::new("ReResult", summary)
        .with_coefficients(
            terms,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display);
    model
        .fit
        .insert("r_squared_overall".into(), result.r_squared_overall);
    model.fit.insert("sigma_u".into(), result.sigma_u);
    model.fit.insert("sigma_e".into(), result.sigma_e);
    model.fit.insert("theta".into(), result.theta);
    model.extras.insert(
        "inference_type".into(),
        PluginValue::Text(format!("{:?}", result.inference_type)),
    );
    Ok(PluginValue::Model(model))
}

fn handle_qreg(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &["intercept", "terms", "intercept_only", "tau", "boot"],
    )?;
    let intercept = parse_bool_option(options, "intercept", true)?;
    let intercept_only = parse_bool_option(options, "intercept_only", false)?;
    let terms_option = string_list(options.get("terms"))?;
    let tau = match options.get("tau") {
        None | Some(PluginValue::Nil) => 0.5,
        Some(PluginValue::Float(value)) => *value,
        Some(PluginValue::Int(value)) => *value as f64,
        Some(_) => return Err(PluginError::new("qreg: tau must be numeric")),
    };
    let n_boot = match options.get("boot") {
        None | Some(PluginValue::Nil) => 200,
        Some(value) => parse_nonneg_usize(value, "boot")?,
    };
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "qreg: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("qreg: y column must be a string"))?;
    let y_values = column_f64(table, y_name)?;
    let requested = string_list(args.get(2))?.filter(|names| !names.is_empty());
    let mut regressors = Vec::new();
    let mut base_terms = Vec::new();
    if !intercept_only {
        if let Some(names) = requested {
            if let Some(provided) = terms_option.as_ref() {
                if provided.len() != names.len() {
                    return Err(PluginError::new(format!(
                        "qreg: terms has {} names but there are {} regressor terms",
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
        return Err(PluginError::new(
            "qreg: no regressors and no intercept requested",
        ));
    }
    let x = if regressors.is_empty() {
        Array2::<f64>::ones((y_values.len(), 1))
    } else {
        build_design(intercept, &regressors).1
    };
    let display_terms: Vec<String> = if intercept {
        std::iter::once("_cons".to_string())
            .chain(base_terms)
            .collect()
    } else {
        base_terms
    };
    let y = Array1::from_vec(y_values);
    let result =
        greeners::QuantileReg::fit_with_names(&y, &x, tau, n_boot, Some(display_terms.clone()))
            .map_err(|error| PluginError::new(format!("QREG failed: {error}")))?;
    let display = result.to_string();
    let summary = format!(
        "Quantile Regression(tau={:.2}, k={})",
        result.tau,
        result.params.len()
    );
    let terms = result
        .variable_names
        .clone()
        .unwrap_or_else(|| display_terms.clone());
    let design_names: Vec<String> = if terms.len() == x.ncols() {
        terms.clone()
    } else {
        (0..x.ncols()).map(|i| format!("x{i}")).collect()
    };
    let mut model = PluginModel::new("QuantileResult", summary)
        .with_coefficients(
            terms,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display)
        .with_design_matrix(design_table(&x, &design_names)?);
    model.fit.insert("tau".into(), result.tau);
    model.fit.insert("r_squared".into(), result.r_squared);
    model.fit.insert("pseudo_r2".into(), result.r_squared);
    model
        .fit
        .insert("iterations".into(), result.iterations as f64);
    model.fit.insert("n_obs".into(), x.nrows() as f64);
    model.fit.insert("n".into(), x.nrows() as f64);
    Ok(PluginValue::Model(model))
}

fn handle_wls(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &[
            "cov",
            "cov_type",
            "intercept",
            "terms",
            "intercept_only",
            "weights",
            "cluster",
            "cluster2",
            "nw",
            "nw_lags",
        ],
    )?;
    let intercept = parse_bool_option(options, "intercept", true)?;
    let intercept_only = parse_bool_option(options, "intercept_only", false)?;
    let terms_option = string_list(options.get("terms"))?;
    let cov_option = options.get("cov").or_else(|| options.get("cov_type"));
    let cluster_option = option_string(options, "cluster")?;
    let cluster2_option = option_string(options, "cluster2")?;
    if cluster2_option.is_some() && cluster_option.is_none() {
        return Err(PluginError::new("wls: cluster2 requires cluster"));
    }
    let nw_option = options.get("nw").or_else(|| options.get("nw_lags"));
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "wls: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("wls: y column must be a string"))?;
    let y_values = column_f64(table, y_name)?;
    let weights_col = match option_string(options, "weights")? {
        Some(weights) => weights,
        None => arg(args, 4, "weights")?
            .as_str()
            .ok_or_else(|| PluginError::new("wls: weights column must be a string"))?
            .to_string(),
    };
    let weights = column_f64(table, &weights_col)?;
    let requested = string_list(args.get(2))?.filter(|names| !names.is_empty());
    let mut regressors = Vec::new();
    let mut base_terms = Vec::new();
    if !intercept_only {
        if let Some(names) = requested {
            if let Some(provided) = terms_option.as_ref() {
                if provided.len() != names.len() {
                    return Err(PluginError::new(format!(
                        "wls: terms has {} names but there are {} regressor terms",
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
        return Err(PluginError::new(
            "wls: no regressors and no intercept requested",
        ));
    }
    let cov_type = if let Some(cluster) = cluster_option {
        let ids = cluster_ids(table, &cluster)?;
        if let Some(cluster2) = cluster2_option {
            let ids2 = cluster_ids(table, &cluster2)?;
            CovarianceType::ClusteredTwoWay(ids, ids2)
        } else {
            CovarianceType::Clustered(ids)
        }
    } else if let Some(nw_value) = nw_option {
        CovarianceType::NeweyWest(parse_nw_lags(nw_value, table.num_rows())?)
    } else {
        parse_cov_type(cov_option.or(args.get(3)))?
    };
    let x = if regressors.is_empty() {
        Array2::<f64>::ones((y_values.len(), 1))
    } else {
        build_design(intercept, &regressors).1
    };
    let display_terms: Vec<String> = if intercept {
        std::iter::once("_cons".to_string())
            .chain(base_terms)
            .collect()
    } else {
        base_terms
    };
    let weights_len = weights.len();
    let weights = Array1::from_vec(weights);
    let y = Array1::from_vec(y_values);
    if x.nrows() != y.len() || weights.len() != y.len() || x.ncols() == 0 {
        return Err(PluginError::new(format!(
            "wls: dimension mismatch y={} X={}x{} weights={}",
            y.len(),
            x.nrows(),
            x.ncols(),
            weights_len
        )));
    }
    let result =
        greeners::WLS::fit_with_names(&y, &x, &weights, cov_type, Some(display_terms.clone()))
            .map_err(|error| PluginError::new(format!("WLS failed: {error}")))?;
    let x_used = result.x_clean.clone().unwrap_or(x);
    let fitted = x_used.dot(&result.params);
    let residuals: Vec<f64> = y
        .iter()
        .zip(fitted.iter())
        .map(|(&yi, &fi)| yi - fi)
        .collect();
    ols_model_from_result(result, x_used, residuals, display_terms)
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

fn handle_binary(
    kind: &str,
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["intercept", "terms", "intercept_only"])?;
    let intercept = parse_bool_option(options, "intercept", true)?;
    let intercept_only = parse_bool_option(options, "intercept_only", false)?;
    let terms_option = string_list(options.get("terms"))?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(format!(
                "{kind}: first argument must be a DataFrame/table"
            )))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new(format!("{kind}: y column must be a string")))?;
    let y_values = column_f64(table, y_name)?;
    let requested = string_list(args.get(2))?.filter(|names| !names.is_empty());
    let mut regressors = Vec::new();
    let mut base_terms = Vec::new();
    if !intercept_only {
        if let Some(names) = requested {
            if let Some(provided) = terms_option.as_ref() {
                if provided.len() != names.len() {
                    return Err(PluginError::new(format!(
                        "{kind}: terms has {} names but there are {} regressor terms",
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
            "{kind}: no regressors and no intercept requested"
        )));
    }
    let x = if regressors.is_empty() {
        Array2::<f64>::ones((y_values.len(), 1))
    } else {
        build_design(intercept, &regressors).1
    };
    let display_terms: Vec<String> = if intercept {
        std::iter::once("_cons".to_string())
            .chain(base_terms)
            .collect()
    } else {
        base_terms
    };
    let y = Array1::from_vec(y_values);
    let result = if kind == "logit" {
        Logit::fit_with_names(&y, &x, Some(display_terms.clone()))
    } else {
        Probit::fit_with_names(&y, &x, Some(display_terms.clone()))
    }
    .map_err(|error| PluginError::new(format!("{kind} failed: {error}")))?;
    let display = result.to_string();
    let summary = format!(
        "{}(k={}), pseudo-R2={:.4}",
        result.model_name,
        result.params.len(),
        result.pseudo_r2
    );
    let terms = result
        .variable_names
        .clone()
        .unwrap_or_else(|| display_terms.clone());
    let design_names: Vec<String> = if terms.len() == x.ncols() {
        terms.clone()
    } else {
        (0..x.ncols()).map(|i| format!("x{i}")).collect()
    };
    let probabilities = result.predict_proba(&x);
    let mut model = PluginModel::new("BinaryResult", summary)
        .with_coefficients(
            terms,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.z_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display)
        .with_design_matrix(design_table(&x, &design_names)?);
    model.fitted_values = Some(probabilities.to_vec());
    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);
    model.fit.insert("log_lik".into(), result.log_likelihood);
    model.fit.insert("pseudo_r2".into(), result.pseudo_r2);
    model.fit.insert("n".into(), x.nrows() as f64);
    model.fit.insert("n_obs".into(), x.nrows() as f64);
    model
        .extras
        .insert("kind".into(), PluginValue::Text(kind.to_string()));
    model
        .extras
        .insert("y".into(), PluginValue::float_array(y.to_vec()));
    Ok(PluginValue::Model(model))
}

fn handle_iv(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &[
            "cov",
            "cov_type",
            "intercept",
            "instr_intercept",
            "cluster",
            "cluster2",
            "nw",
            "nw_lags",
        ],
    )?;
    let intercept = parse_bool_option(options, "intercept", true)?;
    let instr_intercept = parse_bool_option(options, "instr_intercept", true)?;
    let cov_option = options.get("cov").or_else(|| options.get("cov_type"));
    let cluster_option = option_string(options, "cluster")?;
    let cluster2_option = option_string(options, "cluster2")?;
    if cluster2_option.is_some() && cluster_option.is_none() {
        return Err(PluginError::new("iv: cluster2 requires cluster"));
    }
    let nw_option = options.get("nw").or_else(|| options.get("nw_lags"));
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "iv: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("iv: y column must be a string"))?
        .to_string();
    if table.column(&y_name).is_none() {
        return Err(PluginError::new(format!(
            "iv: DataFrame has no column '{y_name}'"
        )));
    }
    let x_names = string_list(args.get(2))?.unwrap_or_default();
    for name in &x_names {
        if table.column(name).is_none() {
            return Err(PluginError::new(format!(
                "iv: DataFrame has no column '{name}'"
            )));
        }
    }
    let instrument_names = string_list(args.get(3))?.unwrap_or_default();
    for name in &instrument_names {
        if table.column(name).is_none() {
            return Err(PluginError::new(format!(
                "iv: DataFrame has no instrument column '{name}'"
            )));
        }
    }
    let cov_type = if let Some(cluster) = cluster_option {
        let ids = cluster_ids(table, &cluster)?;
        if let Some(cluster2) = cluster2_option {
            let ids2 = cluster_ids(table, &cluster2)?;
            CovarianceType::ClusteredTwoWay(ids, ids2)
        } else {
            CovarianceType::Clustered(ids)
        }
    } else if let Some(nw_value) = nw_option {
        CovarianceType::NeweyWest(parse_nw_lags(nw_value, table.num_rows())?)
    } else {
        parse_cov_type(cov_option.or(args.get(4)))?
    };
    let df = plugin_table_to_dataframe(table)?;
    let endog_formula = Formula {
        dependent: y_name,
        independents: x_names,
        intercept,
    };
    let instrument_formula = Formula {
        dependent: String::new(),
        independents: instrument_names,
        intercept: instr_intercept,
    };
    let result = IV::from_formula(&endog_formula, &instrument_formula, &df, cov_type)
        .map_err(|error| PluginError::new(format!("IV failed: {error}")))?;
    let display = result.to_string();
    let summary = format!(
        "IV/2SLS(k={}, n={}), R2={:.4}",
        result.params.len(),
        result.n_obs,
        result.r_squared
    );
    let terms = result.variable_names.clone().unwrap_or_else(|| {
        (0..result.params.len())
            .map(|index| format!("x{index}"))
            .collect()
    });
    let cov_label = cov_type_label(&result.cov_type);
    let mut model = PluginModel::new("IvResult", summary)
        .with_coefficients(
            terms,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display);
    model.fit.insert("r2".into(), result.r_squared);
    model.fit.insert("r_squared".into(), result.r_squared);
    model.fit.insert("n".into(), result.n_obs as f64);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model.fit.insert("df_resid".into(), result.df_resid as f64);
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

fn handle_fmb(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["time", "nw", "nw_lags"])?;
    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,
        _ => {
            return Err(PluginError::new(
                "fmb: first argument must be a DataFrame/table",
            ))
        }
    };
    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("fmb: y column must be a string"))?;
    if table.column(y_name).is_none() {
        return Err(PluginError::new(format!(
            "fmb: DataFrame has no column '{y_name}'"
        )));
    }
    let x_names = string_list(args.get(2))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("fmb: regressor column list cannot be empty"))?;
    for name in &x_names {
        if table.column(name).is_none() {
            return Err(PluginError::new(format!(
                "fmb: DataFrame has no column '{name}'"
            )));
        }
    }
    let time_col = match option_string(options, "time")? {
        Some(time_col) => time_col,
        None => arg(args, 3, "time")?
            .as_str()
            .ok_or_else(|| PluginError::new("fmb: time column must be a string"))?
            .to_string(),
    };
    if table.column(&time_col).is_none() {
        return Err(PluginError::new(format!(
            "fmb: DataFrame has no time column '{time_col}'"
        )));
    }
    let nw_lags = if let Some(value) = options.get("nw").or_else(|| options.get("nw_lags")) {
        parse_nonneg_usize(value, "nw_lags")?
    } else if let Some(value) = args.get(4) {
        parse_nonneg_usize(value, "nw_lags")?
    } else {
        0usize
    };
    let formula_text = format!("{} ~ {}", y_name, x_names.join(" + "));
    let formula = Formula::parse(&formula_text)
        .map_err(|error| PluginError::new(format!("fmb: formula error: {error}")))?;
    let df = plugin_table_to_dataframe(table)?;
    let result = greeners::fama_macbeth::FamaMacBeth::fit(&formula, &df, &time_col, nw_lags)
        .map_err(|error| PluginError::new(format!("Fama-MacBeth failed: {error}")))?;
    let summary = format!(
        "FamaMacBeth(k={}, n_periods={}, n_obs_total={}), NWlags={}",
        result.params.len(),
        result.n_periods,
        result.n_obs_total,
        result.nw_lags
    );
    let display = result.to_string();
    let coefficients = coef_table(
        &result.variable_names,
        result.params.as_slice().unwrap_or(&[]),
        result.std_errors.as_slice().unwrap_or(&[]),
        result.t_values.as_slice().unwrap_or(&[]),
        result.p_values.as_slice().unwrap_or(&[]),
    )?;
    let mut model = PluginModel::new("FamaMacBethResult", summary)
        .with_coefficients(
            result.variable_names,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display);
    model
        .fit
        .insert("n_periods".into(), result.n_periods as f64);
    model
        .fit
        .insert("n_obs_total".into(), result.n_obs_total as f64);
    model.fit.insert("nw_lags".into(), result.nw_lags as f64);
    model
        .extras
        .insert("coefficients".into(), PluginValue::Table(coefficients));
    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("n_periods", PluginValue::Int(result.n_periods as i64)),
            ("n_obs_total", PluginValue::Int(result.n_obs_total as i64)),
            ("nw_lags", PluginValue::Int(result.nw_lags as i64)),
        ]),
    );
    Ok(PluginValue::Model(model))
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
