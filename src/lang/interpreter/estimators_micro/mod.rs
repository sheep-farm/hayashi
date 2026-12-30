use super::*;
#[cfg(feature = "causal")]
mod causal;
mod cross_section;
#[cfg(feature = "diagnostics")]
mod diagnostics;
#[cfg(feature = "glm")]
mod discrete;
mod finance;
#[cfg(feature = "ml")]
mod ml;
#[cfg(feature = "ols")]
mod nls;
#[cfg(feature = "panel")]
mod panel;
mod production;
mod robust;
#[cfg(all(feature = "spatial", feature = "experimental"))]
mod spatial;
#[cfg(feature = "survival")]
mod survival;
#[cfg(feature = "timeseries")]
mod timeseries;

impl Interpreter {
    pub(super) fn eval_call_estimators_micro(
        &mut self,
        func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Option<Value>> {
        let result: Result<Value> = match func {
            #[cfg(feature = "ols")]
            "reg" | "regress" => self.eval_call("ols", args, opts),
            #[cfg(feature = "diagnostics")]
            "fmb" | "fama_macbeth" | "xtfmb" => self.fmb(func, args, opts, opt_map),
            "portsort" | "portfolio_sort" | "psort" => self.portsort(func, args, opts, opt_map),
            "doublesort" | "double_sort" | "bivariate_sort" => {
                self.doublesort(func, args, opts, opt_map)
            }
            #[cfg(feature = "ols")]
            "ols" => self.ols(func, args, opts, opt_map),
            #[cfg(feature = "ols")]
            "iv" => self.iv(func, args, opts, opt_map),
            #[cfg(feature = "diagnostics")]
            "weak_iv" => self.weak_iv(func, args, opts, opt_map),
            #[cfg(feature = "diagnostics")]
            "estat_overid" | "sargan" | "overid" | "sargan_test" => {
                self.estat_overid(func, args, opts, opt_map)
            }
            #[cfg(all(feature = "diagnostics", feature = "ols"))]
            "estat_endog" | "endog_test" | "dwh" => self.estat_endog(func, args, opts, opt_map),
            #[cfg(all(feature = "diagnostics", feature = "glm"))]
            "estat_classification" | "classification" => {
                self.estat_classification(func, args, opts, opt_map)
            }
            #[cfg(all(feature = "diagnostics", feature = "glm"))]
            "lroc" | "roc" | "estat_roc" => self.lroc(func, args, opts, opt_map),
            #[cfg(all(feature = "diagnostics", feature = "glm"))]
            "estat_gof" | "hosmer_lemeshow" | "hltest" => self.estat_gof(func, args, opts, opt_map),
            #[cfg(all(feature = "diagnostics", feature = "glm"))]
            "linktest" => self.linktest(func, args, opts, opt_map),
            #[cfg(feature = "glm")]
            "logit" => self.logit(func, args, opts, opt_map),
            #[cfg(feature = "glm")]
            "probit" => self.probit(func, args, opts, opt_map),
            #[cfg(feature = "glm")]
            "heckman" | "heckit" => self.heckman(func, args, opts, opt_map),
            #[cfg(feature = "glm")]
            "tobit" => self.tobit(func, args, opts, opt_map),
            #[cfg(feature = "causal")]
            "rd" => self.rd(func, args, opts, opt_map),
            #[cfg(feature = "causal")]
            "fuzzy_rd" => self.fuzzy_rd(func, args, opts, opt_map),
            #[cfg(feature = "causal")]
            "psm" => self.psm(func, args, opts, opt_map),
            #[cfg(feature = "causal")]
            "synth" => self.synth(func, args, opts, opt_map),
            #[cfg(feature = "glm")]
            "poisson" => self.poisson(func, args, opts, opt_map),
            #[cfg(feature = "glm")]
            "nbreg" | "negbin" => self.nbreg(func, args, opts, opt_map),
            #[cfg(feature = "glm")]
            "ologit" => self.ologit(func, args, opts, opt_map),
            #[cfg(feature = "glm")]
            "oprobit" => self.oprobit(func, args, opts, opt_map),
            #[cfg(feature = "glm")]
            "mlogit" => self.mlogit(func, args, opts, opt_map),
            #[cfg(feature = "causal")]
            "did" => self.did(func, args, opts, opt_map),
            #[cfg(feature = "causal")]
            "lpdid" => self.lpdid(func, args, opts, opt_map),
            #[cfg(feature = "causal")]
            "eventstudy" | "event_study" | "es" => self.eventstudy(func, args, opts, opt_map),
            #[cfg(feature = "ols")]
            "nls_exp" | "nls_power" | "nls_logistic" | "nls_cobb_douglas" | "nls_ces" => {
                self.nls_exp(func, args, opts, opt_map)
            }
            #[cfg(feature = "causal")]
            "double_ml" | "dml" => self.double_ml(func, args, opts, opt_map),
            #[cfg(feature = "timeseries")]
            "sfa_production" | "sfa_cost" | "frontier" => {
                self.sfa_production(func, args, opts, opt_map)
            }
            #[cfg(feature = "panel")]
            "panel_tobit" => self.panel_tobit(func, args, opts, opt_map),
            #[cfg(feature = "panel")]
            "panel_heckman" => self.panel_heckman(func, args, opts, opt_map),
            #[cfg(all(feature = "spatial", feature = "experimental"))]
            "spatial_panel_sar" | "spatial_panel_sem" => {
                self.spatial_panel_sar(func, args, opts, opt_map)
            }
            #[cfg(all(feature = "bayesian", feature = "experimental"))]
            "bayes_sfa_production" | "bayes_sfa_cost" | "bayes_frontier" => {
                self.bayes_sfa_production(func, args, opts, opt_map)
            }
            #[cfg(feature = "timeseries")]
            "midas" => self.midas(func, args, opts, opt_map),
            #[cfg(feature = "timeseries")]
            "tvp" => self.tvp(func, args, opts, opt_map),
            #[cfg(feature = "timeseries")]
            "setar" => self.setar(func, args, opts, opt_map),
            #[cfg(feature = "panel")]
            "panel_qreg" | "panel_quantile" => self.panel_qreg(func, args, opts, opt_map),
            #[cfg(feature = "timeseries")]
            "msvar" | "ms_var" => self.msvar(func, args, opts, opt_map),
            #[cfg(all(feature = "bayesian", feature = "timeseries"))]
            "favar" => self.favar(func, args, opts, opt_map),
            #[cfg(all(feature = "spatial", feature = "experimental"))]
            "spatial_durbin" | "sdm" => self.spatial_durbin(func, args, opts, opt_map),
            #[cfg(all(feature = "timeseries", feature = "experimental"))]
            "johansen_break" => self.johansen_break(func, args, opts, opt_map),
            #[cfg(all(feature = "timeseries", feature = "experimental"))]
            "tvp_var" => self.tvp_var(func, args, opts, opt_map),
            #[cfg(all(feature = "spatial", feature = "experimental"))]
            "spatial_durbin_error" | "sdem" => self.spatial_durbin_error(func, args, opts, opt_map),
            #[cfg(all(all(feature = "ols", feature = "panel"), feature = "experimental"))]
            "fmols" => self.fmols(func, args, opts, opt_map),
            #[cfg(feature = "timeseries")]
            "qvar" | "quantile_var" => self.qvar(func, args, opts, opt_map),
            #[cfg(feature = "panel")]
            "pstr" => self.pstr(func, args, opts, opt_map),
            #[cfg(feature = "timeseries")]
            "modwt" => self.modwt(func, args, opts, opt_map),
            #[cfg(feature = "timeseries")]
            "copula" => self.copula(func, args, opts, opt_map),
            #[cfg(feature = "timeseries")]
            "nardl" => self.nardl(func, args, opts, opt_map),
            #[cfg(feature = "panel")]
            "pvar" | "panel_var" => self.pvar(func, args, opts, opt_map),
            #[cfg(all(feature = "panel", feature = "experimental"))]
            "fcoef" | "functional_coef" => self.fcoef(func, args, opts, opt_map),
            #[cfg(feature = "timeseries")]
            "dcc_garch" | "dcc" => self.dcc_garch(func, args, opts, opt_map),
            #[cfg(feature = "timeseries")]
            "tvar" | "threshold_var" => self.tvar(func, args, opts, opt_map),
            #[cfg(all(
                all(feature = "bayesian", feature = "timeseries"),
                feature = "experimental"
            ))]
            "bvar" | "bayesian_var" => self.bvar(func, args, opts, opt_map),
            #[cfg(all(all(feature = "bayesian", feature = "panel"), feature = "experimental"))]
            "mfvar" | "mixed_freq_var" => self.mfvar(func, args, opts, opt_map),
            #[cfg(all(feature = "timeseries", feature = "experimental"))]
            "tvcopula" | "tv_copula" => self.tvcopula(func, args, opts, opt_map),
            #[cfg(feature = "timeseries")]
            "sv" | "stochastic_vol" => self.sv(func, args, opts, opt_map),
            #[cfg(all(feature = "panel", feature = "experimental"))]
            "fapanel" | "fa_panel" => self.fapanel(func, args, opts, opt_map),
            #[cfg(feature = "timeseries")]
            "hawkes" => self.hawkes(func, args, opts, opt_map),
            #[cfg(feature = "ml")]
            "rf" | "random_forest" => self.rf(func, args, opts, opt_map),
            #[cfg(feature = "ml")]
            "gbm" | "gradient_boosting" => self.gbm(func, args, opts, opt_map),
            #[cfg(feature = "ml")]
            "mlp" | "neural_net" => self.mlp(func, args, opts, opt_map),
            #[cfg(feature = "causal")]
            "synthdid" | "synthetic_did" => self.synthdid(func, args, opts, opt_map),
            #[cfg(feature = "causal")]
            "cuped" => self.cuped(func, args, opts, opt_map),
            #[cfg(feature = "ml")]
            "qrf" | "quantile_forest" => self.qrf(func, args, opts, opt_map),
            #[cfg(feature = "ml")]
            "xgboost" | "xgb" => self.xgboost(func, args, opts, opt_map),
            #[cfg(feature = "causal")]
            "dml_crossfit" | "dml_cf" => self.dml_crossfit(func, args, opts, opt_map),
            #[cfg(all(
                all(feature = "bayesian", feature = "causal"),
                feature = "experimental"
            ))]
            "bsc" | "bayesian_sc" => self.bsc(func, args, opts, opt_map),
            #[cfg(all(all(feature = "ml", feature = "timeseries"), feature = "experimental"))]
            "lstm" => self.lstm(func, args, opts, opt_map),
            #[cfg(all(feature = "causal", feature = "ml"))]
            "causalforest" | "causal_forest" => self.causalforest(func, args, opts, opt_map),
            #[cfg(feature = "ml")]
            "grf" | "generalized_rf" => self.grf(func, args, opts, opt_map),
            #[cfg(all(feature = "causal", feature = "ml"))]
            "conformal" | "conformal_pred" => self.conformal(func, args, opts, opt_map),
            #[cfg(all(feature = "ml", feature = "experimental"))]
            "transformer" | "transformer_ts" => self.transformer(func, args, opts, opt_map),
            #[cfg(all(feature = "causal", feature = "ml"))]
            "dr_learner" | "drlearner" => self.dr_learner(func, args, opts, opt_map),
            #[cfg(feature = "ml")]
            "bart" | "bayesian_trees" => self.bart(func, args, opts, opt_map),
            #[cfg(feature = "ml")]
            "gp" | "gaussian_process" => self.gp(func, args, opts, opt_map),
            #[cfg(all(feature = "causal", feature = "ml"))]
            "tmle" => self.tmle(func, args, opts, opt_map),
            #[cfg(feature = "ml")]
            "orf" | "orthogonal_forest" => self.orf(func, args, opts, opt_map),
            #[cfg(all(all(feature = "ml", feature = "timeseries"), feature = "experimental"))]
            "spectral" | "spectral_clustering" => self.spectral(func, args, opts, opt_map),
            #[cfg(feature = "ml")]
            "isotonic" | "isotonic_reg" => self.isotonic(func, args, opts, opt_map),
            #[cfg(feature = "causal")]
            "causal_impact" | "causalimpact" => self.causal_impact(func, args, opts, opt_map),
            #[cfg(all(feature = "imputation", feature = "ml"))]
            "mice_chained" | "mice_eq" => self.mice_chained(func, args, opts, opt_map),
            #[cfg(feature = "ml")]
            "kmeans" | "k_means" => self.kmeans(func, args, opts, opt_map),
            #[cfg(feature = "bayesian")]
            "bayes_lm" | "bayesian_lm" => self.bayes_lm(func, args, opts, opt_map),
            #[cfg(feature = "ml")]
            "dbscan" | "dbscan_clust" => self.dbscan(func, args, opts, opt_map),
            #[cfg(feature = "ml")]
            "gmm_clust" | "gmm_clustering" => self.gmm_clust(func, args, opts, opt_map),
            #[cfg(all(feature = "ml", feature = "ols"))]
            "reg_path" | "regpath" => self.reg_path(func, args, opts, opt_map),
            #[cfg(feature = "ml")]
            "qrf_inf" | "qrf_inference" => self.qrf_inf(func, args, opts, opt_map),
            #[cfg(feature = "ml")]
            "hclust" | "hierarchical" => self.hclust(func, args, opts, opt_map),
            #[cfg(feature = "ml")]
            "tsne" | "t_sne" => self.tsne(func, args, opts, opt_map),
            #[cfg(feature = "ml")]
            "umap" => self.umap(func, args, opts, opt_map),
            #[cfg(feature = "ml")]
            "biplot" | "pca_biplot" => self.biplot(func, args, opts, opt_map),
            #[cfg(all(feature = "spatial", feature = "experimental"))]
            "spatial_sar" | "spatial_sem" => self.spatial_sar(func, args, opts, opt_map),
            #[cfg(feature = "ols")]
            "qreg" => self.qreg(func, args, opts, opt_map),
            #[cfg(feature = "survival")]
            "km" => self.km(func, args, opts, opt_map),
            #[cfg(feature = "survival")]
            "cox" => self.cox(func, args, opts, opt_map),
            #[cfg(feature = "ols")]
            "rlm" => self.rlm(func, args, opts, opt_map),
            #[cfg(feature = "glm")]
            "gee" => self.gee(func, args, opts, opt_map),
            #[cfg(feature = "glm")]
            "xtlogit" | "xtprobit" | "xtpoisson" | "xtgee" => {
                self.xtlogit(func, args, opts, opt_map)
            }
            #[cfg(feature = "ols")]
            "wls" => self.wls(func, args, opts, opt_map),
            #[cfg(feature = "glm")]
            "zip" | "zinb" => self.zip(func, args, opts, opt_map),
            #[cfg(feature = "bayesian")]
            "mixed" | "mixedlm" => self.mixed(func, args, opts, opt_map),
            #[cfg(feature = "diagnostics")]
            "testparm" => self.testparm(func, args, opts, opt_map),
            #[cfg(feature = "ols")]
            "glsar" | "prais" => self.glsar(func, args, opts, opt_map),
            "anova" => self.anova(func, args, opts, opt_map),
            #[cfg(feature = "glm")]
            "betareg" | "beta" => self.betareg(func, args, opts, opt_map),
            #[cfg(feature = "glm")]
            "glm" => self.glm(func, args, opts, opt_map),
            #[cfg(feature = "diagnostics")]
            "influence" => self.influence(func, args, opts, opt_map),
            #[cfg(feature = "ml")]
            "lowess" => self.lowess(func, args, opts, opt_map),
            #[cfg(feature = "ml")]
            "kde" => self.kde(func, args, opts, opt_map),
            #[cfg(feature = "ml")]
            "pca" | "princomp" => self.pca(func, args, opts, opt_map),
            #[cfg(feature = "ml")]
            "factor" => self.factor(func, args, opts, opt_map),
            "manova" => self.manova(func, args, opts, opt_map),
            _ => return Ok(None),
        };
        result.map(Some)
    }
}
