use hay_data::DataFrame;
use hayashi_lang::lang::ast::Expr;
use hayashi_lang::lang::error::{HayashiError, Result};
use hayashi_lang::lang::host_extension::HostContext;
use hayashi_lang::lang::interpreter::model_view::ModelView;
use hayashi_lang::lang::interpreter::value::Value;
use std::collections::HashMap;
use std::sync::Arc;

pub(crate) fn predict_model_values(
    host: &mut HostContext<'_>,
    model_val: &Value,
    kind: &str,
    df: &DataFrame,
    _varname: &str,
) -> Result<Vec<f64>> {
    // Canonical linear predictor: any ModelView whose variable names map
    // directly to DataFrame columns can produce xb/fitted/residuals without
    // a dedicated method.  Specific predictors (proba, count, hazard,
    // categorical expansions, etc.) fall through to the match below.
    if let Some(mv) = model_val.to_model_view() {
        let names_map_to_df = mv.variable_names.iter().all(|name| {
            matches!(
                name.as_str(),
                "_cons" | "const" | "Intercept" | "(Intercept)"
            ) || df.get_column(name).is_ok()
        });
        if !mv.variable_names.is_empty() && names_map_to_df {
            match kind {
                "xb" | "fitted" | "linear" | "yhat" => {
                    let x = build_x_from_varnames(df, &mv.variable_names)?;
                    return Ok(x.dot(&mv.params).to_vec());
                }
                "residuals" | "resid" | "e" => {
                    if let Some(resid) = mv.residuals.as_ref() {
                        return Ok(resid.to_vec());
                    }
                }
                _ => {}
            }
        }
    }
    match (model_val, kind) {
        (Value::Model(m), k) if m.type_name() == "OrderedResult" => {
            predict_ordered_generic(host, &m.to_model_view(), k, df)
        }
        (Value::Model(m), k) if m.type_name() == "ZeroInflatedResult" => {
            predict_zero_inflated_generic(host, &m.to_model_view(), k, df)
        }
        (Value::Model(m), k) if m.type_name() == "BetaResult" => {
            predict_beta_generic(host, &m.to_model_view(), k, df)
        }
        (Value::Model(m), k) if m.type_name() == "ThresholdResult" => Err(
            HayashiError::Runtime(format!(
                "predict pthresh: kind '{k}' — use print() to see thresholds and coefficients"
            )),
        ),
        (Value::Model(m), _) if m.type_name() == "ConditionalResult" => {
            unsupported_predict(
                "clogit/cpoisson",
                "fixed effects absorbed — unconditional prediction not available; use β̂ coefficients for odds ratios or marginal effects",
            )
        }
        (Value::Model(m), k) if m.type_name() == "RollingResult" => {
            predict_rolling_generic(&m.to_model_view(), k)
        }
        (Value::Model(m), k) if m.type_name() == "RecursiveLSResult" => {
            predict_recursive_generic(&m.to_model_view(), k)
        }
        (Value::Model(m), k) if m.type_name() == "CoxResult" => {
            predict_cox_generic(host, &m.to_model_view(), k, df)
        }
        (Value::Model(m), k) if m.type_name() == "LowessResult" => {
            predict_lowess_generic(&m.to_model_view(), k)
        }
        (Value::Model(m), k) if m.type_name() == "PcaResult" => {
            predict_pca_generic(&m.to_model_view(), k)
        }
        (Value::Model(m), k) if m.type_name() == "DFMResult" => {
            predict_dfm_generic(&m.to_model_view(), k)
        }
        (Value::Model(m), _) if m.type_name() == "MiceResult" => unsupported_predict(
            "mice",
            "MICE returns multiple datasets; access via model pooling",
        ),
        (Value::Model(m), k) if m.type_name() == "MarkovSwitchingResult" => {
            predict_markov_generic(&m.to_model_view(), k)
        }
        (Value::Model(m), k) if m.type_name() == "MSARResult" => {
            predict_msar_generic(&m.to_model_view(), k)
        }
        (Value::Model(m), _) if m.type_name() == "VarmaResult" => unsupported_predict(
            "varma",
            "multivariate prediction not supported as a column — use print() for diagnostics",
        ),
        (Value::Model(m), k) if m.type_name() == "EtsResult" => {
            predict_ets_generic(&m.to_model_view(), k)
        }
        (Value::Model(m), k) if m.type_name() == "DecompResult" => {
            predict_decomp_generic(&m.to_model_view(), k)
        }
        (Value::Model(m), k) if m.type_name() == "MstlResult" => {
            predict_mstl_generic(&m.to_model_view(), k)
        }
        (Value::Model(m), k) if m.type_name() == "UCResult" => {
            predict_ucm_generic(&m.to_model_view(), k)
        }
        (Value::Model(m), k) => m.predict(k, None),


        _ => Err(HayashiError::Type("predict: model type not supported".into())),
    }
}

fn predict_peer_values(host: &mut HostContext<'_>, op: &str, args: Vec<Value>) -> Result<Vec<f64>> {
    let helper = host.call_helper(
        "predict",
        args,
        HashMap::from([("op".to_string(), Value::Str(op.to_string()))]),
    )?;
    HostContext::helper_vec_f64(&helper, "values")
}

fn predict_ordered_generic(
    host: &mut HostContext<'_>,
    view: &ModelView,
    kind: &str,
    df: &DataFrame,
) -> Result<Vec<f64>> {
    let slope_names: Vec<String> = view
        .extras
        .get("slope_names")
        .and_then(|value| match value {
            Value::List(items) => Some(
                items
                    .iter()
                    .filter_map(|item| match item {
                        Value::Str(name) => Some(name.clone()),
                        _ => None,
                    })
                    .collect(),
            ),
            _ => None,
        })
        .unwrap_or_else(|| view.variable_names.clone());
    let k_slopes = slope_names.len();
    let beta = view.params.slice(ndarray::s![..k_slopes]).to_owned();
    let cuts: Vec<f64> = match view.extras.get("thresholds") {
        Some(Value::List(items)) => items
            .iter()
            .filter_map(|item| match item {
                Value::Float(v) => Some(*v),
                Value::Int(v) => Some(*v as f64),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    };
    let n_categories = match view.extras.get("n_categories") {
        Some(Value::Int(value)) => *value as usize,
        Some(Value::Float(value)) => *value as usize,
        _ => cuts.len() + 1,
    };
    let model_name = match view.extras.get("model_name") {
        Some(Value::Str(name)) => name.clone(),
        _ => "Ordered".to_string(),
    };
    let x = build_x_from_varnames(df, &slope_names)?;
    let x_table = host.matrix_value_table("x", &x)?;
    predict_peer_values(
        host,
        "ordered",
        vec![
            Value::Str(kind.to_string()),
            HostContext::f64_value_list(&beta.to_vec()),
            x_table,
            HostContext::f64_value_list(&cuts),
            Value::Int(n_categories as i64),
            Value::Str(model_name),
        ],
    )
}
fn predict_rolling_generic(view: &ModelView, kind: &str) -> Result<Vec<f64>> {
    match kind {
        "residuals" | "resid" | "e" => {
            view.residuals.as_ref().map(|v| v.to_vec()).ok_or_else(|| {
                HayashiError::Runtime("predict RollingOLS: residuals unavailable".into())
            })
        }
        k => Err(HayashiError::Runtime(format!(
            "predict RollingOLS: kind '{k}' unknown — use: residuals"
        ))),
    }
}

fn predict_recursive_generic(view: &ModelView, kind: &str) -> Result<Vec<f64>> {
    match kind {
        "residuals" | "resid" | "e" => {
            view.residuals.as_ref().map(|v| v.to_vec()).ok_or_else(|| {
                HayashiError::Runtime("predict RecursiveLS: residuals unavailable".into())
            })
        }
        "cusum" => extra_f64_vec(view, "cusum")
            .ok_or_else(|| HayashiError::Runtime("predict RecursiveLS: cusum unavailable".into())),
        "cusum_sq" => extra_f64_vec(view, "cusum_squares").ok_or_else(|| {
            HayashiError::Runtime("predict RecursiveLS: cusum_sq unavailable".into())
        }),
        k => Err(HayashiError::Runtime(format!(
            "predict RecursiveLS: kind '{k}' unknown — use: residuals, cusum, cusum_sq"
        ))),
    }
}

fn predict_cox_generic(
    host: &mut HostContext<'_>,
    view: &ModelView,
    kind: &str,
    df: &DataFrame,
) -> Result<Vec<f64>> {
    let x = build_x_from_varnames(df, &view.variable_names)?;
    let x_table = host.matrix_value_table("x", &x)?;
    predict_peer_values(
        host,
        "cox",
        vec![
            Value::Str(kind.to_string()),
            HostContext::f64_value_list(&view.params.to_vec()),
            x_table,
        ],
    )
}

fn predict_lowess_generic(view: &ModelView, kind: &str) -> Result<Vec<f64>> {
    match kind {
        "smoothed" | "yhat" | "fitted" => extra_f64_vec(view, "smoothed")
            .or_else(|| view.fitted_values.as_ref().map(|v| v.to_vec()))
            .ok_or_else(|| {
                HayashiError::Runtime("predict LOWESS: smoothed values unavailable".into())
            }),
        "residuals" | "resid" | "e" => {
            view.residuals.as_ref().map(|v| v.to_vec()).ok_or_else(|| {
                HayashiError::Runtime("predict LOWESS: residuals unavailable".into())
            })
        }
        k => Err(HayashiError::Runtime(format!(
            "predict LOWESS: kind '{k}' unknown — use: smoothed, residuals"
        ))),
    }
}

#[allow(clippy::needless_range_loop)]
fn predict_dfm_generic(view: &ModelView, kind: &str) -> Result<Vec<f64>> {
    let n_factors = match view.fit.get("n_factors") {
        Some(Value::Int(value)) => *value as usize,
        Some(Value::Float(value)) => *value as usize,
        _ => 0,
    };
    if let Some(rest) = kind.strip_prefix('f') {
        let idx = rest
            .parse::<usize>()
            .map(|n| n.saturating_sub(1))
            .unwrap_or(0);
        if idx >= n_factors {
            return Err(HayashiError::Runtime(format!(
                "predict dfm: factor f{} does not exist — model has {} factors",
                idx + 1,
                n_factors
            )));
        }
        let column = match view.extras.get("factors") {
            Some(Value::List(columns)) => columns.get(idx),
            _ => None,
        };
        let values = match column {
            Some(Value::Series(series)) => series
                .values
                .iter()
                .map(|value| match value {
                    Value::Float(v) => Some(*v),
                    Value::Int(v) => Some(*v as f64),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>(),
            Some(Value::List(items)) => items
                .iter()
                .map(|value| match value {
                    Value::Float(v) => Some(*v),
                    Value::Int(v) => Some(*v as f64),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>(),
            _ => None,
        };
        values.ok_or_else(|| {
            HayashiError::Runtime(format!("predict dfm: factor f{} is not available", idx + 1))
        })
    } else {
        Err(HayashiError::Runtime(format!(
            "predict dfm: kind '{kind}' unknown — use: f1, f2, ... (1-based index of latent factor)"
        )))
    }
}

fn predict_pca_generic(view: &ModelView, kind: &str) -> Result<Vec<f64>> {
    if kind.starts_with("pc") && kind.len() > 2 {
        let n_components = match view.fit.get("n_components") {
            Some(Value::Int(value)) => *value as usize,
            Some(Value::Float(value)) => *value as usize,
            _ => 0,
        };
        let comp: usize = kind[2..].parse::<usize>().map_err(|_| {
            HayashiError::Runtime(format!(
                "predict PCA: '{kind}' invalid — use pcN where N=1..{n_components}"
            ))
        })?;
        if comp == 0 || comp > n_components {
            return Err(HayashiError::Runtime(format!(
                "predict PCA: component {comp} out of range 1..{n_components}"
            )));
        }
        let column = match view.extras.get("scores") {
            Some(Value::List(columns)) => columns.get(comp - 1),
            _ => None,
        };
        let values = match column {
            Some(Value::Series(series)) => series
                .values
                .iter()
                .map(|value| match value {
                    Value::Float(v) => Some(*v),
                    Value::Int(v) => Some(*v as f64),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>(),
            Some(Value::List(items)) => items
                .iter()
                .map(|value| match value {
                    Value::Float(v) => Some(*v),
                    Value::Int(v) => Some(*v as f64),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>(),
            _ => None,
        };
        values.ok_or_else(|| {
            HayashiError::Runtime(format!(
                "predict PCA: scores for component {comp} are not available"
            ))
        })
    } else {
        let n_components = match view.fit.get("n_components") {
            Some(Value::Int(value)) => *value as usize,
            Some(Value::Float(value)) => *value as usize,
            _ => 0,
        };
        Err(HayashiError::Runtime(format!(
            "predict PCA: kind '{kind}' unknown — use: pc1, pc2, ..., pc{n_components}"
        )))
    }
}
#[allow(clippy::needless_range_loop)]
fn predict_markov_generic(view: &ModelView, kind: &str) -> Result<Vec<f64>> {
    let n_regimes = match view.extras.get("n_regimes") {
        Some(Value::Int(value)) => *value as usize,
        Some(Value::Float(value)) => *value as usize,
        _ => 0,
    };
    let regime_col =
        |idx: usize| -> Option<Vec<f64>> { extra_f64_vec(view, &format!("smoothed_regime_{idx}")) };
    match kind {
        "smoothed" | "regime" | "state" => {
            let mut cols = Vec::with_capacity(n_regimes);
            for idx in 0..n_regimes {
                cols.push(regime_col(idx).ok_or_else(|| {
                    HayashiError::Runtime(
                        "predict MarkovSwitching: smoothed probabilities unavailable".into(),
                    )
                })?);
            }
            let len = cols.first().map(|c| c.len()).unwrap_or(0);
            let mut out = Vec::with_capacity(len);
            for t in 0..len {
                let (best, _) = (0..n_regimes)
                    .map(|j| (j, cols[j][t]))
                    .max_by(|(_, a), (_, b)| nan_last_cmp(a, b))
                    .unwrap_or((0, 0.0));
                out.push((best + 1) as f64);
            }
            Ok(out)
        }
        s if s.starts_with("regime") && s.len() > 6 => {
            let idx: usize = s[6..].parse::<usize>().map_err(|_| {
                HayashiError::Runtime(format!(
                    "predict MarkovSwitching: '{s}' invalid — use regimeN where N=1..{n_regimes}"
                ))
            })?;
            if idx == 0 || idx > n_regimes {
                return Err(HayashiError::Runtime(format!(
                    "predict MarkovSwitching: regime {idx} out of range 1..{n_regimes}"
                )));
            }
            regime_col(idx - 1).ok_or_else(|| {
                HayashiError::Runtime(
                    "predict MarkovSwitching: smoothed probabilities unavailable".into(),
                )
            })
        }
        k => Err(HayashiError::Runtime(format!(
            "predict MarkovSwitching: kind '{k}' unknown — use: regime, regime1, regime2, ..."
        ))),
    }
}

#[allow(clippy::needless_range_loop)]
fn predict_msar_generic(view: &ModelView, kind: &str) -> Result<Vec<f64>> {
    let k_regimes = match view.extras.get("k_regimes") {
        Some(Value::Int(value)) => *value as usize,
        Some(Value::Float(value)) => *value as usize,
        _ => 0,
    };
    let regime_col =
        |idx: usize| -> Option<Vec<f64>> { extra_f64_vec(view, &format!("smoothed_regime_{idx}")) };
    match kind {
        "regime" | "state" => {
            let mut cols = Vec::with_capacity(k_regimes);
            for idx in 0..k_regimes {
                cols.push(regime_col(idx).ok_or_else(|| {
                    HayashiError::Runtime(
                        "predict msauto: smoothed probabilities unavailable".into(),
                    )
                })?);
            }
            let len = cols.first().map(|c| c.len()).unwrap_or(0);
            let mut out = Vec::with_capacity(len);
            for t in 0..len {
                let (best, _) = (0..k_regimes)
                    .map(|j| (j, cols[j][t]))
                    .max_by(|(_, a), (_, b)| nan_last_cmp(a, b))
                    .unwrap_or((0, 0.0));
                out.push((best + 1) as f64);
            }
            Ok(out)
        }
        s if s.starts_with("regime") && s.len() > 6 => {
            let idx = s["regime".len()..]
                .parse::<usize>()
                .map(|n| n.saturating_sub(1))
                .unwrap_or(0);
            if idx >= k_regimes {
                return Err(HayashiError::Runtime(format!(
                    "predict msauto: regime{} out of range 1..{}",
                    idx + 1,
                    k_regimes
                )));
            }
            regime_col(idx).ok_or_else(|| {
                HayashiError::Runtime("predict msauto: smoothed probabilities unavailable".into())
            })
        }
        k => Err(HayashiError::Runtime(format!(
            "predict msauto: kind '{k}' unknown — use: regime, regime1, regime2, ..."
        ))),
    }
}

fn extra_f64_vec(view: &ModelView, key: &str) -> Option<Vec<f64>> {
    match view.extras.get(key) {
        Some(Value::List(items)) => items
            .iter()
            .map(|item| match item {
                Value::Float(v) => Some(*v),
                Value::Int(v) => Some(*v as f64),
                _ => None,
            })
            .collect(),
        _ => None,
    }
}

fn predict_ets_generic(view: &ModelView, kind: &str) -> Result<Vec<f64>> {
    match kind {
        "fitted" | "yhat" | "xb" => view
            .fitted_values
            .as_ref()
            .map(|v| v.to_vec())
            .ok_or_else(|| HayashiError::Runtime("predict ets: fitted values unavailable".into())),
        "residuals" | "resid" | "e" => view
            .residuals
            .as_ref()
            .map(|v| v.to_vec())
            .ok_or_else(|| HayashiError::Runtime("predict ets: residuals unavailable".into())),
        "level" | "trend" | "seasonal" => extra_f64_vec(view, kind)
            .ok_or_else(|| HayashiError::Runtime(format!("predict ets: '{kind}' unavailable"))),
        k => Err(HayashiError::Runtime(format!(
            "predict ets: kind '{k}' unknown — use: fitted, residuals, level, trend, seasonal"
        ))),
    }
}

fn predict_decomp_generic(view: &ModelView, kind: &str) -> Result<Vec<f64>> {
    match kind {
        "trend" | "seasonal" => extra_f64_vec(view, kind).ok_or_else(|| {
            HayashiError::Runtime(format!("predict decompose: '{kind}' unavailable"))
        }),
        "residual" | "resid" | "e" => {
            view.residuals.as_ref().map(|v| v.to_vec()).ok_or_else(|| {
                HayashiError::Runtime("predict decompose: residual unavailable".into())
            })
        }
        "observed" | "fitted" => extra_f64_vec(view, "observed")
            .or_else(|| view.fitted_values.as_ref().map(|v| v.to_vec()))
            .ok_or_else(|| HayashiError::Runtime("predict decompose: observed unavailable".into())),
        k => Err(HayashiError::Runtime(format!(
            "predict decompose: kind '{k}' unknown — use: trend, seasonal, residual, observed"
        ))),
    }
}

fn predict_mstl_generic(view: &ModelView, kind: &str) -> Result<Vec<f64>> {
    match kind {
        "trend" => extra_f64_vec(view, "trend")
            .ok_or_else(|| HayashiError::Runtime("predict mstl: trend unavailable".into())),
        "resid" | "residual" | "e" => view
            .residuals
            .as_ref()
            .map(|v| v.to_vec())
            .or_else(|| extra_f64_vec(view, "resid"))
            .ok_or_else(|| HayashiError::Runtime("predict mstl: residual unavailable".into())),
        s if s.starts_with("seasonal") => {
            let idx = if s == "seasonal" {
                0usize
            } else {
                s["seasonal".len()..]
                    .parse::<usize>()
                    .map(|n| n.saturating_sub(1))
                    .unwrap_or(0)
            };
            extra_f64_vec(view, &format!("seasonal_idx_{idx}")).ok_or_else(|| {
                HayashiError::Runtime(format!(
                    "predict mstl: seasonal{} component does not exist",
                    idx + 1
                ))
            })
        }
        k => Err(HayashiError::Runtime(format!(
            "predict mstl: kind '{k}' unknown — use: trend, resid, seasonal, seasonal1, seasonal2, ..."
        ))),
    }
}

fn predict_ucm_generic(view: &ModelView, kind: &str) -> Result<Vec<f64>> {
    let missing = || {
        let n = view.n_obs().unwrap_or(0);
        vec![f64::NAN; n]
    };
    match kind {
        "level" => Ok(extra_f64_vec(view, "level").unwrap_or_else(missing)),
        "trend" => Ok(extra_f64_vec(view, "trend").unwrap_or_else(missing)),
        "seasonal" => Ok(extra_f64_vec(view, "seasonal").unwrap_or_else(missing)),
        "residuals" | "resid" | "e" => view
            .residuals
            .as_ref()
            .map(|v| v.to_vec())
            .ok_or_else(|| HayashiError::Runtime("predict ucm: residuals unavailable".into())),
        k => Err(HayashiError::Runtime(format!(
            "predict ucm: kind '{k}' unknown — use: level, trend, seasonal, residuals"
        ))),
    }
}

fn predict_beta_generic(
    host: &mut HostContext<'_>,
    view: &ModelView,
    kind: &str,
    df: &DataFrame,
) -> Result<Vec<f64>> {
    let x = build_x_from_varnames(df, &view.variable_names)?;
    let link = match view.extras.get("link") {
        Some(Value::Str(name)) => name.clone(),
        _ => "logit".to_string(),
    };
    let x_table = host.matrix_value_table("x", &x)?;
    predict_peer_values(
        host,
        "beta",
        vec![
            Value::Str(kind.to_string()),
            HostContext::f64_value_list(&view.params.to_vec()),
            x_table,
            Value::Str(link),
        ],
    )
}

fn predict_zero_inflated_generic(
    host: &mut HostContext<'_>,
    view: &ModelView,
    kind: &str,
    df: &DataFrame,
) -> Result<Vec<f64>> {
    let list_strings = |key: &str| -> Option<Vec<String>> {
        match view.extras.get(key) {
            Some(Value::List(items)) => Some(
                items
                    .iter()
                    .filter_map(|item| match item {
                        Value::Str(name) => Some(name.clone()),
                        _ => None,
                    })
                    .collect(),
            ),
            _ => None,
        }
    };
    let list_f64 = |key: &str| -> Vec<f64> {
        match view.extras.get(key) {
            Some(Value::List(items)) => items
                .iter()
                .filter_map(|item| match item {
                    Value::Float(value) => Some(*value),
                    Value::Int(value) => Some(*value as f64),
                    _ => None,
                })
                .collect(),
            _ => Vec::new(),
        }
    };
    let count_names = list_strings("count_names").unwrap_or_default();
    let inflate_names = list_strings("inflate_names").unwrap_or_else(|| count_names.clone());
    let count_params = list_f64("count_params");
    let inflate_params = list_f64("inflate_params");
    let x_count = build_x_from_varnames(df, &count_names)?;
    let x_inflate = build_x_from_varnames(df, &inflate_names)?;
    let x_count_table = host.matrix_value_table("x_count", &x_count)?;
    let x_inflate_table = host.matrix_value_table("x_inflate", &x_inflate)?;
    let alpha = match view.fit.get("alpha") {
        Some(Value::Float(value)) => Some(*value),
        Some(Value::Int(value)) => Some(*value as f64),
        _ => None,
    };
    predict_peer_values(
        host,
        "zero_inflated",
        vec![
            Value::Str(kind.to_string()),
            HostContext::f64_value_list(&count_params),
            x_count_table,
            HostContext::f64_value_list(&inflate_params),
            x_inflate_table,
            alpha.map(Value::Float).unwrap_or(Value::Nil),
        ],
    )
}
fn unsupported_predict(model: &str, detail: &str) -> Result<Vec<f64>> {
    Err(HayashiError::Runtime(format!("predict {model}: {detail}")))
}

pub(crate) fn exec_predict(
    host: &mut HostContext<'_>,
    df: &str,
    varname: &str,
    model: &Expr,
    kind: &Expr,
) -> Result<()> {
    let mut df_val = match host.get_value(df) {
        Some(Value::DataFrame(d)) => d.clone(),
        _ => return Err(host.runtime_error(format!("'{df}' is not a DataFrame"))),
    };
    let model_val = host.eval_expr(model)?;
    let kind_str = match host.eval_expr(kind)? {
        Value::Str(s) => s,
        other => {
            return Err(HayashiError::Type(format!(
                "predict kind must be a string, got {other}"
            )))
        }
    };

    let vals = predict_model_values(host, &model_val, &kind_str, &df_val, varname)?;

    let arr = ndarray::Array1::from(vals);
    Arc::make_mut(&mut df_val)
        .insert(varname.to_string(), arr)
        .map_err(|e: hay_data::DataError| host.runtime_error(e.to_string()))?;
    println!(
        "({} obs)  {df}.{varname} ({kind_str}) predicted",
        df_val.n_rows()
    );
    host.set_value(df, Value::DataFrame(df_val))?;
    Ok(())
}

fn nan_last_cmp(a: &f64, b: &f64) -> std::cmp::Ordering {
    match (a.is_nan(), b.is_nan()) {
        (false, false) => a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal),
        (true, false) => std::cmp::Ordering::Greater,
        (false, true) => std::cmp::Ordering::Less,
        (true, true) => std::cmp::Ordering::Equal,
    }
}

fn build_x_from_varnames(df: &DataFrame, names: &[String]) -> Result<ndarray::Array2<f64>> {
    let n = df.n_rows();
    let k = names.len();
    let mut x = ndarray::Array2::<f64>::zeros((n, k));
    for (j, name) in names.iter().enumerate() {
        match name.as_str() {
            "_cons" | "const" | "Intercept" | "(Intercept)" => {
                x.column_mut(j).fill(1.0);
            }
            other => {
                let col = df.get_column(other).map_err(|_| {
                    HayashiError::Runtime(format!(
                        "predict: column '{other}' not found in DataFrame"
                    ))
                })?;
                x.column_mut(j).assign(&col.to_float());
            }
        }
    }
    Ok(x)
}
