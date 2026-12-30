//! Formal contracts between the host runtime and in-process plugins.
//!
//! Peer helper responses and model extras shared with the host are declared
//! here so both sides validate the same schema rather than relying on
//! informal string-key dictionaries. The wire representation remains
//! `PluginValue::Dict` for plugin API v2 compatibility.
use crate::PluginValue;
use std::collections::BTreeMap;
/// Shape of a peer helper response.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordShape {
    /// Dictionary with exactly these field names.
    Record(&'static [&'static str]),
    /// Raw numeric vector (e.g. ACF/PACF).
    FloatArray,
}
/// Formal schema for a peer helper operation.
#[derive(Clone, Copy, Debug)]
pub struct RecordSpec {
    pub id: &'static str,
    pub shape: RecordShape,
}
/// Complete registry of peer helper schemas.
pub const PEER_RECORD_SPECS: &[RecordSpec] = &[
    RecordSpec {
        id: "margins_peer.ame_ordered",
        shape: RecordShape::Record(&["category_names", "effects", "n_obs", "variable_names"]),
    },
    RecordSpec {
        id: "margins_peer.ame_logit_mle",
        shape: RecordShape::Record(&[
            "effects",
            "n_obs",
            "p_values",
            "std_errors",
            "variable_names",
            "z_values",
        ]),
    },
    RecordSpec {
        id: "margins_peer.ame_probit_mle",
        shape: RecordShape::Record(&[
            "effects",
            "n_obs",
            "p_values",
            "std_errors",
            "variable_names",
            "z_values",
        ]),
    },
    RecordSpec {
        id: "margins_peer.ame_exponential",
        shape: RecordShape::Record(&[
            "effects",
            "n_obs",
            "p_values",
            "std_errors",
            "variable_names",
            "z_values",
        ]),
    },
    RecordSpec {
        id: "margins_peer.ame_logit",
        shape: RecordShape::Record(&[
            "effects",
            "n_obs",
            "p_values",
            "std_errors",
            "variable_names",
            "z_values",
        ]),
    },
    RecordSpec {
        id: "margins_peer.ame_probit",
        shape: RecordShape::Record(&[
            "effects",
            "n_obs",
            "p_values",
            "std_errors",
            "variable_names",
            "z_values",
        ]),
    },
    RecordSpec {
        id: "micro_diag.classification",
        shape: RecordShape::Record(&[
            "correct_rate",
            "display",
            "fn",
            "fp",
            "n",
            "sensitivity",
            "specificity",
            "threshold",
            "tn",
            "tp",
        ]),
    },
    RecordSpec {
        id: "micro_diag.endogeneity",
        shape: RecordShape::Record(&["df", "display", "endogenous_vars", "f_stat", "p_value"]),
    },
    RecordSpec {
        id: "micro_diag.hosmer_lemeshow",
        shape: RecordShape::Record(&["df", "display", "hl_stat", "n_groups", "p_value"]),
    },
    RecordSpec {
        id: "micro_diag.weak_iv",
        shape: RecordShape::Record(&[
            "n",
            "k_endog",
            "n_instruments",
            "df_first_stage",
            "cragg_donald_f",
            "first_stage_names",
            "first_stage_f",
            "first_stage_p",
        ]),
    },
    RecordSpec {
        id: "micro_diag.influence",
        shape: RecordShape::Record(&[
            "dfbetas",
            "dfbetas_threshold",
            "dffits",
            "dffits_threshold",
            "display",
            "influential_dffits",
            "leverage",
            "n_obs",
            "n_params",
            "student_resid",
            "student_resid_external",
        ]),
    },
    RecordSpec {
        id: "micro_diag.linktest",
        shape: RecordShape::Record(&[
            "display",
            "hat_coef",
            "hat_p",
            "hat_se",
            "hat_z",
            "hatsq_coef",
            "hatsq_p",
            "hatsq_se",
            "hatsq_z",
            "n",
        ]),
    },
    RecordSpec {
        id: "micro_diag.roc",
        shape: RecordShape::Record(&["auc", "display", "fpr", "gini", "n_thresholds", "tpr"]),
    },
    RecordSpec {
        id: "micro_diag.sargan",
        shape: RecordShape::Record(&[
            "df",
            "display",
            "j_stat",
            "n_instruments",
            "n_regressors",
            "p_value",
        ]),
    },
    RecordSpec {
        id: "ols_inference.t_test",
        shape: RecordShape::Record(&["t_stat", "p_value"]),
    },
    RecordSpec {
        id: "ols_inference.f_test",
        shape: RecordShape::Record(&["f_stat", "p_value"]),
    },
    RecordSpec {
        id: "ols_inference.wald_test",
        shape: RecordShape::Record(&["f_stat", "p_value"]),
    },
    RecordSpec {
        id: "ols_inference.delta",
        shape: RecordShape::Record(&["se", "t_stat", "p_value"]),
    },
    RecordSpec {
        id: "panel_diag.ab_test",
        shape: RecordShape::Record(&["m1", "m2", "p1", "p2"]),
    },
    RecordSpec {
        id: "panel_diag.akaike_weights",
        shape: RecordShape::Record(&["deltas", "weights"]),
    },
    RecordSpec {
        id: "panel_diag.bootstrap_pairs",
        shape: RecordShape::Record(&["ci_high", "ci_low", "replicates", "se"]),
    },
    RecordSpec {
        id: "panel_diag.bootstrap_stats",
        shape: RecordShape::Record(&["ci_high", "ci_low", "se"]),
    },
    RecordSpec {
        id: "panel_diag.bplm",
        shape: RecordShape::Record(&["lm_stat", "p_value"]),
    },
    RecordSpec {
        id: "panel_diag.breusch_pagan",
        shape: RecordShape::Record(&["lm_stat", "p_value"]),
    },
    RecordSpec {
        id: "panel_diag.chamberlain",
        shape: RecordShape::Record(&[
            "df_denom",
            "f_stat",
            "k_active",
            "n_entities",
            "p_value",
            "t_count",
        ]),
    },
    RecordSpec {
        id: "panel_diag.f_test_fe",
        shape: RecordShape::Record(&["f_stat", "p_value", "ssr_pooled"]),
    },
    RecordSpec {
        id: "panel_diag.goldfeld_quandt",
        shape: RecordShape::Record(&["df1", "df2", "f_stat", "p_value"]),
    },
    RecordSpec {
        id: "panel_diag.lr_test",
        shape: RecordShape::Record(&[
            "df",
            "display",
            "ll_restricted",
            "ll_unrestricted",
            "lr_stat",
            "p_value",
        ]),
    },
    RecordSpec {
        id: "panel_diag.mundlak",
        shape: RecordShape::Record(&["f_stat", "gamma", "gamma_se", "k", "p_value"]),
    },
    RecordSpec {
        id: "panel_diag.pesaran_cd",
        shape: RecordShape::Record(&["cd_stat", "p_value"]),
    },
    RecordSpec {
        id: "panel_diag.pooled_ols",
        shape: RecordShape::Record(&["df_resid", "params", "residuals", "sigma"]),
    },
    RecordSpec {
        id: "panel_diag.robust_ftest",
        shape: RecordShape::Record(&["display"]),
    },
    RecordSpec {
        id: "panel_diag.robust_hausman",
        shape: RecordShape::Record(&["display"]),
    },
    RecordSpec {
        id: "panel_diag.wooldridge",
        shape: RecordShape::Record(&["n_pairs", "p_value", "rho", "t_stat"]),
    },
    RecordSpec {
        id: "state_space.llt",
        shape: RecordShape::Record(&[
            "filtered_level",
            "filtered_slope",
            "log_likelihood",
            "n_obs",
            "smoothed_level",
            "smoothed_slope",
        ]),
    },
    RecordSpec {
        id: "predict.binary",
        shape: RecordShape::Record(&["values"]),
    },
    RecordSpec {
        id: "predict.beta",
        shape: RecordShape::Record(&["values"]),
    },
    RecordSpec {
        id: "predict.cox",
        shape: RecordShape::Record(&["values"]),
    },
    RecordSpec {
        id: "predict.ordered",
        shape: RecordShape::Record(&["values"]),
    },
    RecordSpec {
        id: "predict.zero_inflated",
        shape: RecordShape::Record(&["values"]),
    },
    RecordSpec {
        id: "stats_helper.anova_oneway",
        shape: RecordShape::Record(&[
            "df_between",
            "df_within",
            "display",
            "f_stat",
            "ms_between",
            "ms_within",
            "n_groups",
            "n_obs",
            "p_value",
            "ss_between",
            "ss_total",
            "ss_within",
        ]),
    },
    RecordSpec {
        id: "stats_helper.collinearity",
        shape: RecordShape::Record(&["keep", "omit"]),
    },
    RecordSpec {
        id: "stats_helper.kde",
        shape: RecordShape::Record(&["bandwidth", "density", "n_obs", "support"]),
    },
    RecordSpec {
        id: "stats_helper.manova",
        shape: RecordShape::Record(&[
            "display",
            "f_values",
            "hotelling_lawley",
            "n_groups",
            "n_obs",
            "n_vars",
            "p_values",
            "pillai_trace",
            "roys_largest_root",
            "wilks_lambda",
        ]),
    },
    RecordSpec {
        id: "stats_helper.ttest_one_sample",
        shape: RecordShape::Record(&[
            "ci_lower", "ci_upper", "df", "mean", "n", "p_value", "std_dev", "std_err", "t_stat",
        ]),
    },
    RecordSpec {
        id: "stats_helper.ttest_paired",
        shape: RecordShape::Record(&[
            "ci_lower", "ci_upper", "df", "mean", "n", "p_value", "std_dev", "std_err", "t_stat",
        ]),
    },
    RecordSpec {
        id: "stats_helper.ttest_two_sample",
        shape: RecordShape::Record(&[
            "ci_lower", "ci_upper", "cohens_d", "df", "diff", "mean1", "mean2", "n1", "n2",
            "p_value", "std_dev1", "std_dev2", "std_err1", "std_err2", "t_stat",
        ]),
    },
    RecordSpec {
        id: "ts_diag.acf",
        shape: RecordShape::FloatArray,
    },
    RecordSpec {
        id: "ts_diag.anderson_darling",
        shape: RecordShape::Record(&[
            "critical_values",
            "n_obs",
            "significance_levels",
            "statistic",
        ]),
    },
    RecordSpec {
        id: "ts_diag.arch_test",
        shape: RecordShape::Record(&[
            "f_pvalue",
            "f_stat",
            "lags",
            "lm_pvalue",
            "lm_stat",
            "n_obs",
            "r_squared",
        ]),
    },
    RecordSpec {
        id: "ts_diag.breusch_godfrey",
        shape: RecordShape::Record(&["df", "lm_stat", "p_value"]),
    },
    RecordSpec {
        id: "ts_diag.chi2_contingency",
        shape: RecordShape::Record(&["chi2", "p_value"]),
    },
    RecordSpec {
        id: "ts_diag.condition_number",
        shape: RecordShape::Record(&["value"]),
    },
    RecordSpec {
        id: "ts_diag.cooks_distance",
        shape: RecordShape::Record(&["values"]),
    },
    RecordSpec {
        id: "ts_diag.cusum_test",
        shape: RecordShape::Record(&[
            "cusum",
            "display",
            "is_stable",
            "lower_bound",
            "n_obs",
            "upper_bound",
        ]),
    },
    RecordSpec {
        id: "ts_diag.durbin_watson",
        shape: RecordShape::Record(&["value"]),
    },
    RecordSpec {
        id: "ts_diag.eigvalsh",
        shape: RecordShape::Record(&["values"]),
    },
    RecordSpec {
        id: "ts_diag.harvey_collier",
        shape: RecordShape::Record(&["p_value", "statistic"]),
    },
    RecordSpec {
        id: "ts_diag.jarque_bera",
        shape: RecordShape::Record(&["p_value", "stat"]),
    },
    RecordSpec {
        id: "ts_diag.leverage",
        shape: RecordShape::Record(&["values"]),
    },
    RecordSpec {
        id: "ts_diag.lilliefors",
        shape: RecordShape::Record(&["p_value", "statistic"]),
    },
    RecordSpec {
        id: "ts_diag.ljung_box",
        shape: RecordShape::Record(&["acf", "lags", "n_obs", "p_value", "q_stat"]),
    },
    RecordSpec {
        id: "ts_diag.moments",
        shape: RecordShape::Record(&["jb", "jb_p", "k2", "k2_p", "kurtosis", "skewness"]),
    },
    RecordSpec {
        id: "ts_diag.multipletests",
        shape: RecordShape::Record(&["pvals_adj", "rejects"]),
    },
    RecordSpec {
        id: "ts_diag.omnibus",
        shape: RecordShape::Record(&["p_value", "statistic"]),
    },
    RecordSpec {
        id: "ts_diag.pacf",
        shape: RecordShape::FloatArray,
    },
    RecordSpec {
        id: "ts_diag.prop_confint",
        shape: RecordShape::Record(&["hi", "lo"]),
    },
    RecordSpec {
        id: "ts_diag.prop_ztest_1",
        shape: RecordShape::Record(&["p_value", "z"]),
    },
    RecordSpec {
        id: "ts_diag.prop_ztest_2",
        shape: RecordShape::Record(&["p_value", "z"]),
    },
    RecordSpec {
        id: "ts_diag.reset_test",
        shape: RecordShape::Record(&["df1", "df2", "f_stat", "p_value"]),
    },
    RecordSpec {
        id: "ts_diag.shapiro_francia",
        shape: RecordShape::Record(&["n_obs", "p_value", "w_prime"]),
    },
    RecordSpec {
        id: "ts_diag.shapiro_wilk",
        shape: RecordShape::Record(&["n_obs", "p_value", "w"]),
    },
    RecordSpec {
        id: "ts_diag.vif",
        shape: RecordShape::Record(&["values"]),
    },
    RecordSpec {
        id: "ts_diag.white_test",
        shape: RecordShape::Record(&["df", "lm_stat", "p_value"]),
    },
];
/// Looks up a peer helper schema by `function.op` id.
pub fn record_spec(id: &str) -> Option<&'static RecordSpec> {
    PEER_RECORD_SPECS.iter().find(|spec| spec.id == id)
}

/// Validates record fields against the formal schema.
pub fn validate_record_keys(id: &str, keys: &[String]) -> Result<(), String> {
    let spec = record_spec(id).ok_or_else(|| format!("unknown peer helper contract '{id}'"))?;
    let RecordShape::Record(expected) = spec.shape else {
        return Err(format!("{id}: expected a numeric array, not a record"));
    };
    for key in keys {
        if !expected.contains(&key.as_str()) {
            return Err(format!("{id}: unexpected field '{key}'"));
        }
    }
    for field in expected {
        if !keys.iter().any(|key| key == field) {
            return Err(format!("{id}: missing field '{field}'"));
        }
    }
    Ok(())
}

/// Validates that a peer helper response is a numeric array.
pub fn validate_float_array_shape(id: &str) -> Result<(), String> {
    let spec = record_spec(id).ok_or_else(|| format!("unknown peer helper contract '{id}'"))?;
    match spec.shape {
        RecordShape::FloatArray => Ok(()),
        RecordShape::Record(_) => Err(format!("{id}: expected a record, not a numeric array")),
    }
}

/// Value kinds allowed for host-visible model extras.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExtraKind {
    Float,
    Int,
    Bool,
    Text,
    FloatArray,
    IntArray,
    StringArray,
    Table,
    List,
    Matrix,
    Any,
}

/// One host-visible extra field in a model family schema.
#[derive(Clone, Copy, Debug)]
pub struct ExtraField {
    pub name: &'static str,
    pub kind: ExtraKind,
    pub required: bool,
}

/// Formal schema for host-visible extras of a model family.
#[derive(Clone, Copy, Debug)]
pub struct ModelExtraSchema {
    pub model_type: &'static str,
    pub fields: &'static [ExtraField],
}

const fn f(name: &'static str, kind: ExtraKind) -> ExtraField {
    ExtraField {
        name,
        kind,
        required: true,
    }
}
const fn opt(name: &'static str, kind: ExtraKind) -> ExtraField {
    ExtraField {
        name,
        kind,
        required: false,
    }
}

/// Per-family schemas for extras consumed by the host.
pub const MODEL_EXTRA_SCHEMAS: &[ModelExtraSchema] = &[
    ModelExtraSchema {
        model_type: "OlsResult",
        fields: &[
            opt("cov_type", ExtraKind::Text),
            opt("inference_type", ExtraKind::Text),
        ],
    },
    ModelExtraSchema {
        model_type: "BinaryResult",
        fields: &[f("kind", ExtraKind::Text)],
    },
    ModelExtraSchema {
        model_type: "OrderedResult",
        fields: &[
            opt("model_name", ExtraKind::Text),
            opt("thresholds", ExtraKind::FloatArray),
            opt("n_categories", ExtraKind::Int),
            opt("slope_names", ExtraKind::StringArray),
        ],
    },
    ModelExtraSchema {
        model_type: "GarchResult",
        fields: &[
            opt("model_type", ExtraKind::Text),
            opt("dist", ExtraKind::Text),
            opt("standardized_residuals", ExtraKind::FloatArray),
            opt("trend", ExtraKind::Any),
        ],
    },
    ModelExtraSchema {
        model_type: "VarResult",
        fields: &[
            opt("var_names", ExtraKind::StringArray),
            opt("lags", ExtraKind::Int),
            opt("n_obs", ExtraKind::Int),
            opt("sigma_u", ExtraKind::Matrix),
            opt("alpha", ExtraKind::List),
            opt("beta", ExtraKind::List),
            opt("cycle", ExtraKind::List),
        ],
    },
    ModelExtraSchema {
        model_type: "MarkovSwitchingResult",
        fields: &[
            opt("n_regimes", ExtraKind::Int),
            opt("k_regimes", ExtraKind::Int),
        ],
    },
    ModelExtraSchema {
        model_type: "MSARResult",
        fields: &[
            opt("n_regimes", ExtraKind::Int),
            opt("k_regimes", ExtraKind::Int),
        ],
    },
    ModelExtraSchema {
        model_type: "PcaResult",
        fields: &[
            opt("scores", ExtraKind::List),
            opt("eigenvalues", ExtraKind::List),
        ],
    },
    ModelExtraSchema {
        model_type: "FactorResult",
        fields: &[
            opt("factors", ExtraKind::List),
            opt("scores", ExtraKind::List),
        ],
    },
    ModelExtraSchema {
        model_type: "DFMResult",
        fields: &[opt("factors", ExtraKind::List)],
    },
    ModelExtraSchema {
        model_type: "RollingResult",
        fields: &[
            opt("window", ExtraKind::Int),
            opt("n_obs", ExtraKind::Int),
            opt("params_history", ExtraKind::Table),
        ],
    },
    ModelExtraSchema {
        model_type: "RecursiveLSResult",
        fields: &[
            opt("window", ExtraKind::Int),
            opt("n_obs", ExtraKind::Int),
            opt("params_history", ExtraKind::Table),
        ],
    },
    ModelExtraSchema {
        model_type: "PsmResult",
        fields: &[opt("balance", ExtraKind::Table)],
    },
    ModelExtraSchema {
        model_type: "BetaResult",
        fields: &[opt("link", ExtraKind::Text)],
    },
    ModelExtraSchema {
        model_type: "ZeroInflatedResult",
        fields: &[
            opt("count_names", ExtraKind::StringArray),
            opt("inflate_names", ExtraKind::StringArray),
            opt("count_params", ExtraKind::FloatArray),
            opt("inflate_params", ExtraKind::FloatArray),
            opt("link", ExtraKind::Text),
        ],
    },
    ModelExtraSchema {
        model_type: "EtsResult",
        fields: &[
            opt("level", ExtraKind::FloatArray),
            opt("trend", ExtraKind::FloatArray),
            opt("seasonal", ExtraKind::FloatArray),
            opt("residual", ExtraKind::FloatArray),
            opt("fitted", ExtraKind::FloatArray),
        ],
    },
    ModelExtraSchema {
        model_type: "DecompResult",
        fields: &[
            opt("trend", ExtraKind::FloatArray),
            opt("seasonal", ExtraKind::FloatArray),
            opt("residual", ExtraKind::FloatArray),
            opt("fitted", ExtraKind::FloatArray),
        ],
    },
    ModelExtraSchema {
        model_type: "MstlResult",
        fields: &[
            opt("trend", ExtraKind::FloatArray),
            opt("seasonal", ExtraKind::FloatArray),
            opt("residual", ExtraKind::FloatArray),
            opt("fitted", ExtraKind::FloatArray),
        ],
    },
    ModelExtraSchema {
        model_type: "UCResult",
        fields: &[
            opt("level", ExtraKind::FloatArray),
            opt("trend", ExtraKind::FloatArray),
            opt("seasonal", ExtraKind::FloatArray),
            opt("residual", ExtraKind::FloatArray),
            opt("fitted", ExtraKind::FloatArray),
        ],
    },
    ModelExtraSchema {
        model_type: "CommonResult",
        fields: &[opt("family", ExtraKind::Text)],
    },
];

/// Returns the formal extra schema for a model family, when declared.
pub fn model_extra_schema(model_type: &str) -> Option<&'static ModelExtraSchema> {
    MODEL_EXTRA_SCHEMAS
        .iter()
        .find(|schema| schema.model_type == model_type)
}

fn matches_kind(kind: ExtraKind, value: &PluginValue) -> bool {
    match kind {
        ExtraKind::Any => true,
        ExtraKind::Float => matches!(value, PluginValue::Float(_) | PluginValue::Int(_)),
        ExtraKind::Int => matches!(value, PluginValue::Int(_)),
        ExtraKind::Bool => matches!(value, PluginValue::Bool(_)),
        ExtraKind::Text => matches!(value, PluginValue::Text(_)),
        ExtraKind::FloatArray => matches!(value, PluginValue::Array(_) | PluginValue::List(_)),
        ExtraKind::IntArray => matches!(value, PluginValue::Array(_) | PluginValue::List(_)),
        ExtraKind::StringArray => matches!(value, PluginValue::Array(_) | PluginValue::List(_)),
        ExtraKind::Table => matches!(value, PluginValue::Table(_)),
        ExtraKind::List => matches!(value, PluginValue::List(_) | PluginValue::Array(_)),
        ExtraKind::Matrix => matches!(value, PluginValue::List(_) | PluginValue::Table(_)),
    }
}

/// Validates host-visible extras against the schema of the model family.
///
/// Plugin-private extras are allowed; for every declared host-visible field
/// the type and optional presence are checked.
pub fn validate_model_extras(
    model_type: &str,
    extras: &BTreeMap<String, PluginValue>,
) -> Result<(), String> {
    let Some(schema) = model_extra_schema(model_type) else {
        return Ok(());
    };
    for field in schema.fields {
        match extras.get(field.name) {
            Some(value) => {
                if !matches_kind(field.kind, value) {
                    return Err(format!(
                        "{model_type}: extra '{}' has wrong type (expected {:?})",
                        field.name, field.kind
                    ));
                }
            }
            None if field.required => {
                return Err(format!(
                    "{model_type}: missing required extra '{}'",
                    field.name
                ));
            }
            None => {}
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peer_record_schema_validates_exact_fields() {
        let keys = vec!["lm_stat".to_string(), "p_value".to_string()];
        assert!(validate_record_keys("panel_diag.breusch_pagan", &keys).is_ok());
        let missing = vec!["lm_stat".to_string()];
        assert!(validate_record_keys("panel_diag.breusch_pagan", &missing).is_err());
        let extra = vec![
            "lm_stat".to_string(),
            "p_value".to_string(),
            "bogus".to_string(),
        ];
        assert!(validate_record_keys("panel_diag.breusch_pagan", &extra).is_err());
    }

    #[test]
    fn peer_array_schema_is_declared() {
        assert!(validate_float_array_shape("ts_diag.acf").is_ok());
        assert!(validate_float_array_shape("ts_diag.pacf").is_ok());
        assert!(validate_float_array_shape("ts_diag.ljung_box").is_err());
    }

    #[test]
    fn model_extra_schema_enforces_host_visible_types() {
        let valid = BTreeMap::from([("kind".to_string(), PluginValue::Text("logit".into()))]);
        assert!(validate_model_extras("BinaryResult", &valid).is_ok());

        let wrong = BTreeMap::from([("kind".to_string(), PluginValue::Float(1.0))]);
        assert!(validate_model_extras("BinaryResult", &wrong).is_err());

        let private =
            BTreeMap::from([("plugin_private_cache".to_string(), PluginValue::Bool(true))]);
        assert!(validate_model_extras("BinaryResult", &private).is_err());
        assert!(validate_model_extras("SomePluginPrivateModel", &private).is_ok());
    }
}
