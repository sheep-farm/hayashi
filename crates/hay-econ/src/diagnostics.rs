use hayashi_lang::lang::ast::Expr;
use hayashi_lang::lang::dap::model_expansion;
use hayashi_lang::lang::error::{HayashiError, Result};
use hayashi_lang::lang::host_extension::HostContext;
use hayashi_lang::lang::interpreter::binary_view::BinaryView;
use hayashi_lang::lang::interpreter::ols_view::OlsView;
use hayashi_lang::lang::interpreter::value::Value;
use std::collections::HashMap;
use std::sync::Arc;

fn binary_mle_probabilities(host: &mut HostContext<'_>, model: &BinaryView) -> Result<Vec<f64>> {
    if let Some(values) = &model.view.fitted_values {
        return Ok(values.to_vec());
    }
    let x_table = host.matrix_value_table("x", &model.x)?;
    let helper = host.call_helper(
        "predict",
        vec![
            Value::Str(model.kind.clone()),
            HostContext::f64_value_list(&model.params.to_vec()),
            x_table,
        ],
        HashMap::from([("op".to_string(), Value::Str("binary".into()))]),
    )?;
    HostContext::helper_vec_f64(&helper, "values")
}

pub(crate) fn estat_classification(
    host: &mut HostContext<'_>,
    args: &[Expr],
    opt_map: &HashMap<String, Value>,
) -> Result<Value> {
    if args.is_empty() {
        return Err(host.runtime_error("estat_classification(model) requires a logit/probit model"));
    }
    let v = host.eval_expr(&args[0])?;
    let model = BinaryView::from_value(&v)
        .ok_or_else(|| host.runtime_error("expected a logit/probit model".to_string()))?;
    let threshold = match opt_map.get("threshold") {
        Some(Value::Float(v)) => *v,
        Some(Value::Int(v)) => *v as f64,
        _ => 0.5,
    };
    let probs = binary_mle_probabilities(host, &model)?;
    let helper = host.call_helper(
        "micro_diag",
        vec![
            HostContext::f64_value_list(&model.y.to_vec()),
            HostContext::f64_value_list(&probs),
            Value::Float(threshold),
        ],
        HashMap::from([("op".to_string(), Value::Str("classification".into()))]),
    )?;
    host.print(&HostContext::helper_str(&helper, "display")?);
    let mut map = HashMap::new();
    map.insert("test".into(), Value::Str("Classification Table".into()));
    map.insert(
        "threshold".into(),
        Value::Float(HostContext::helper_f64(&helper, "threshold")?),
    );
    map.insert(
        "tp".into(),
        Value::Int(HostContext::helper_i64(&helper, "tp")?),
    );
    map.insert(
        "tn".into(),
        Value::Int(HostContext::helper_i64(&helper, "tn")?),
    );
    map.insert(
        "fp".into(),
        Value::Int(HostContext::helper_i64(&helper, "fp")?),
    );
    map.insert(
        "fn".into(),
        Value::Int(HostContext::helper_i64(&helper, "fn")?),
    );
    map.insert(
        "sensitivity".into(),
        Value::Float(HostContext::helper_f64(&helper, "sensitivity")?),
    );
    map.insert(
        "specificity".into(),
        Value::Float(HostContext::helper_f64(&helper, "specificity")?),
    );
    map.insert(
        "correct_rate".into(),
        Value::Float(HostContext::helper_f64(&helper, "correct_rate")?),
    );
    map.insert(
        "n".into(),
        Value::Int(HostContext::helper_i64(&helper, "n")?),
    );
    Ok(Value::Dict(Arc::new(map)))
}

pub(crate) fn lroc(host: &mut HostContext<'_>, args: &[Expr]) -> Result<Value> {
    if args.is_empty() {
        return Err(host.runtime_error("lroc(model) requires a logit/probit model"));
    }
    let v = host.eval_expr(&args[0])?;
    let model = BinaryView::from_value(&v)
        .ok_or_else(|| host.runtime_error("expected a logit/probit model".to_string()))?;
    let probs = binary_mle_probabilities(host, &model)?;
    let helper = host.call_helper(
        "micro_diag",
        vec![
            HostContext::f64_value_list(&model.y.to_vec()),
            HostContext::f64_value_list(&probs),
        ],
        HashMap::from([("op".to_string(), Value::Str("roc".into()))]),
    )?;
    host.print(&HostContext::helper_str(&helper, "display")?);
    let mut map = HashMap::new();
    map.insert("test".into(), Value::Str("ROC / AUC".into()));
    map.insert(
        "auc".into(),
        Value::Float(HostContext::helper_f64(&helper, "auc")?),
    );
    map.insert(
        "gini".into(),
        Value::Float(HostContext::helper_f64(&helper, "gini")?),
    );
    map.insert(
        "n_thresholds".into(),
        Value::Int(HostContext::helper_i64(&helper, "n_thresholds")?),
    );
    map.insert(
        "fpr".into(),
        Value::List(Arc::new(
            HostContext::helper_vec_f64(&helper, "fpr")?
                .into_iter()
                .map(Value::Float)
                .collect(),
        )),
    );
    map.insert(
        "tpr".into(),
        Value::List(Arc::new(
            HostContext::helper_vec_f64(&helper, "tpr")?
                .into_iter()
                .map(Value::Float)
                .collect(),
        )),
    );
    Ok(Value::Dict(Arc::new(map)))
}

pub(crate) fn estat_gof(
    host: &mut HostContext<'_>,
    args: &[Expr],
    opt_map: &HashMap<String, Value>,
) -> Result<Value> {
    if args.is_empty() {
        return Err(host.runtime_error("estat_gof(model) requires a logit/probit model"));
    }
    let v = host.eval_expr(&args[0])?;
    let model = BinaryView::from_value(&v)
        .ok_or_else(|| host.runtime_error("expected a logit/probit model".to_string()))?;
    let n_groups = match opt_map.get("groups") {
        Some(Value::Int(v)) => *v as usize,
        Some(Value::Float(v)) => *v as usize,
        _ => 10,
    };
    let probs = binary_mle_probabilities(host, &model)?;
    let helper = host.call_helper(
        "micro_diag",
        vec![
            HostContext::f64_value_list(&model.y.to_vec()),
            HostContext::f64_value_list(&probs),
            Value::Int(n_groups as i64),
        ],
        HashMap::from([("op".to_string(), Value::Str("hosmer_lemeshow".into()))]),
    )?;
    host.print(&HostContext::helper_str(&helper, "display")?);
    let p_value = HostContext::helper_f64(&helper, "p_value")?;
    let mut map = HashMap::new();
    map.insert(
        "test".into(),
        Value::Str("Hosmer-Lemeshow Goodness-of-Fit".into()),
    );
    map.insert(
        "hl_stat".into(),
        Value::Float(HostContext::helper_f64(&helper, "hl_stat")?),
    );
    map.insert("p_value".into(), Value::Float(p_value));
    map.insert(
        "n_groups".into(),
        Value::Int(HostContext::helper_i64(&helper, "n_groups")?),
    );
    map.insert(
        "df".into(),
        Value::Int(HostContext::helper_i64(&helper, "df")?),
    );
    let conclusion = if p_value < 0.05 {
        "reject H0 -> model does not fit adequately"
    } else {
        "do not reject H0 -> model fits adequately"
    };
    map.insert("conclusion".into(), Value::Str(conclusion.into()));
    Ok(Value::Dict(Arc::new(map)))
}

pub(crate) fn linktest(host: &mut HostContext<'_>, args: &[Expr]) -> Result<Value> {
    if args.is_empty() {
        return Err(host.runtime_error("linktest(model) requires a logit/probit model"));
    }
    let v = host.eval_expr(&args[0])?;
    let model = BinaryView::from_value(&v)
        .ok_or_else(|| host.runtime_error("expected a logit/probit model".to_string()))?;
    let x_table = host.matrix_value_table("x", &model.x)?;
    let helper = host.call_helper(
        "micro_diag",
        vec![
            HostContext::f64_value_list(&model.y.to_vec()),
            x_table,
            HostContext::f64_value_list(&model.params.to_vec()),
        ],
        HashMap::from([("op".to_string(), Value::Str("linktest".into()))]),
    )?;
    host.print(&HostContext::helper_str(&helper, "display")?);
    let mut map = HashMap::new();
    map.insert(
        "test".into(),
        Value::Str("Linktest (Specification Test)".into()),
    );
    map.insert(
        "n".into(),
        Value::Int(HostContext::helper_i64(&helper, "n")?),
    );
    map.insert(
        "hat_coef".into(),
        Value::Float(HostContext::helper_f64(&helper, "hat_coef")?),
    );
    map.insert(
        "hat_se".into(),
        Value::Float(HostContext::helper_f64(&helper, "hat_se")?),
    );
    map.insert(
        "hat_z".into(),
        Value::Float(HostContext::helper_f64(&helper, "hat_z")?),
    );
    map.insert(
        "hat_p".into(),
        Value::Float(HostContext::helper_f64(&helper, "hat_p")?),
    );
    map.insert(
        "hatsq_coef".into(),
        Value::Float(HostContext::helper_f64(&helper, "hatsq_coef")?),
    );
    map.insert(
        "hatsq_se".into(),
        Value::Float(HostContext::helper_f64(&helper, "hatsq_se")?),
    );
    map.insert(
        "hatsq_z".into(),
        Value::Float(HostContext::helper_f64(&helper, "hatsq_z")?),
    );
    let hatsq_p = HostContext::helper_f64(&helper, "hatsq_p")?;
    map.insert("hatsq_p".into(), Value::Float(hatsq_p));
    let conclusion = if hatsq_p < 0.05 {
        "reject H0 -> possible specification error (hatsq significant)"
    } else {
        "do not reject H0 -> model appears correctly specified"
    };
    map.insert("conclusion".into(), Value::Str(conclusion.into()));
    Ok(Value::Dict(Arc::new(map)))
}

pub(crate) fn influence(host: &mut HostContext<'_>, args: &[Expr]) -> Result<Value> {
    if args.is_empty() {
        return Err(HayashiError::Runtime("influence(model, df)".into()));
    }
    let model_val = host.eval_expr(&args[0])?;
    let ols = OlsView::require(&model_val, "influence")?;
    let mse = ols.sigma * ols.sigma;
    let x_table = host.matrix_value_table("x", &ols.x)?;
    let helper = host.call_helper(
        "micro_diag",
        vec![
            HostContext::f64_value_list(&ols.residuals.to_vec()),
            x_table,
            Value::Float(mse),
        ],
        HashMap::from([("op".to_string(), Value::Str("influence".into()))]),
    )?;
    let n_obs = HostContext::helper_i64(&helper, "n_obs")?;
    let n_params = HostContext::helper_i64(&helper, "n_params")?;
    let influential: Vec<usize> = HostContext::helper_i64_vec(&helper, "influential_dffits")?
        .into_iter()
        .map(|v| v as usize)
        .collect();
    let summary = format!(
        "Influence(n={}, k={}, influential={})",
        n_obs,
        n_params,
        influential.len()
    );
    let coef_names = ols.variable_names.as_slice();
    let dfbetas = HostContext::helper_matrix(&helper, "dfbetas")?;
    let fields = vec![
        (
            "dffits".into(),
            model_expansion::array1_to_series(
                "dffits",
                &ndarray::Array1::from(HostContext::helper_vec_f64(&helper, "dffits")?),
            ),
        ),
        (
            "leverage".into(),
            model_expansion::array1_to_series(
                "leverage",
                &ndarray::Array1::from(HostContext::helper_vec_f64(&helper, "leverage")?),
            ),
        ),
        (
            "student_resid".into(),
            model_expansion::array1_to_series(
                "student_resid",
                &ndarray::Array1::from(HostContext::helper_vec_f64(&helper, "student_resid")?),
            ),
        ),
        (
            "student_resid_external".into(),
            model_expansion::array1_to_series(
                "student_resid_external",
                &ndarray::Array1::from(HostContext::helper_vec_f64(
                    &helper,
                    "student_resid_external",
                )?),
            ),
        ),
        (
            "dfbetas".into(),
            model_expansion::array2_to_dataframe_named(&dfbetas, coef_names),
        ),
        (
            "fit".into(),
            model_expansion::fit_dict(&[
                ("n_obs", Value::Int(n_obs)),
                ("n_params", Value::Int(n_params)),
                (
                    "dfbetas_threshold",
                    Value::Float(HostContext::helper_f64(&helper, "dfbetas_threshold")?),
                ),
                (
                    "dffits_threshold",
                    Value::Float(HostContext::helper_f64(&helper, "dffits_threshold")?),
                ),
                (
                    "influential_dffits",
                    model_expansion::int_series("influential_dffits", &influential),
                ),
            ]),
        ),
    ];
    Ok(model_expansion::model_result(
        HostContext::helper_str(&helper, "display")?,
        summary,
        "InfluenceResult",
        fields,
    ))
}
