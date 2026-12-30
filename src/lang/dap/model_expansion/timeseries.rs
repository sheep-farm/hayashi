use super::*;

#[cfg(feature = "greeners-panel")]
#[cfg(feature = "greeners-timeseries")]
pub fn var_children(r: &greeners::var::VarResult) -> Vec<(String, Value)> {
    let mut vars = Vec::new();
    let k = r.n_vars;
    let p = r.lags;
    let param_names = var_param_names(k, p, &r.var_names);
    let total_rows = r.params.nrows();
    for i in 0..k {
        let dep = r
            .var_names
            .get(i)
            .cloned()
            .unwrap_or_else(|| format!("var{i}"));
        let params_col = r.params.column(i).to_owned();
        let se_col = r.std_errors.column(i).to_owned();
        let zeros = Array1::zeros(total_rows);
        let coef = coef_dataframe(
            &param_names,
            &params_col,
            &se_col,
            &zeros,
            &zeros,
            None,
            None,
        );
        let mut wrap = HashMap::new();
        wrap.insert("coefficients".into(), coef);
        vars.push((dep, Value::Dict(Arc::new(wrap))));
    }
    vars.push((
        "sigma_u".into(),
        array2_to_dataframe_named(&r.sigma_u, &r.var_names),
    ));
    vars.push(("fit".into(), var_fit_dict(r)));
    vars
}
#[cfg(feature = "greeners-timeseries")]
pub fn var_fit_dict(r: &greeners::var::VarResult) -> Value {
    fit_dict(&[
        ("aic", Value::Float(r.aic)),
        ("bic", Value::Float(r.bic)),
        ("lags", Value::Int(r.lags as i64)),
        ("n_vars", Value::Int(r.n_vars as i64)),
        ("n_obs", Value::Int(r.n_obs as i64)),
    ])
}
#[cfg(feature = "greeners-timeseries")]
pub fn vecm_children(r: &greeners::vecm::VecmResult) -> Vec<(String, Value)> {
    let mut vars = Vec::new();
    let row_labels: Vec<String> = (0..r.beta.nrows()).map(|i| format!("eq{i}")).collect();
    let col_labels = r.variable_names.clone();
    vars.push((
        "beta".into(),
        array2_to_dataframe_named(&r.beta, &col_labels),
    ));
    vars.push((
        "alpha".into(),
        array2_to_dataframe_named(&r.alpha, &col_labels),
    ));
    vars.push((
        "gamma".into(),
        array2_to_dataframe_named(&r.gamma, &row_labels),
    ));
    vars.push((
        "std_errors_beta".into(),
        array2_to_dataframe_named(&r.std_errors_beta, &col_labels),
    ));
    vars.push((
        "std_errors_alpha".into(),
        array2_to_dataframe_named(&r.std_errors_alpha, &col_labels),
    ));
    vars.push((
        "std_errors_gamma".into(),
        array2_to_dataframe_named(&r.std_errors_gamma, &row_labels),
    ));
    vars.push((
        "residuals".into(),
        array2_to_dataframe_named(&r.residuals, &col_labels),
    ));
    vars.push((
        "eigenvalues".into(),
        array1_to_series("eigenvalues", &r.eigenvalues),
    ));
    vars.push(("fit".into(), vecm_fit_dict(r)));
    vars
}
#[cfg(feature = "greeners-timeseries")]
pub fn vecm_fit_dict(r: &greeners::vecm::VecmResult) -> Value {
    fit_dict(&[
        ("rank", Value::Int(r.rank as i64)),
        ("n_vars", Value::Int(r.n_vars as i64)),
        ("n_obs", Value::Int(r.n_obs as i64)),
        ("lags", Value::Int(r.lags as i64)),
    ])
}
#[cfg(feature = "greeners-timeseries")]
pub fn svar_children(r: &greeners::svar::SVarResult) -> Vec<(String, Value)> {
    let mut vars = var_children(&r.var_result);
    let k = r.var_result.n_vars;
    let names: Vec<String> = (0..k).map(|i| format!("var{i}")).collect();
    vars.push((
        "a_matrix".into(),
        array2_to_dataframe_named(&r.a_matrix, &names),
    ));
    vars.push((
        "b_matrix".into(),
        array2_to_dataframe_named(&r.b_matrix, &names),
    ));
    vars.push((
        "identification".into(),
        Value::Str(r.identification.clone()),
    ));
    vars
}
