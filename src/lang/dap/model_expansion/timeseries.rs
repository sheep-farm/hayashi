use super::*;

#[cfg(feature = "greeners-timeseries")]
pub fn arima_children(r: &greeners::arima::ArimaResult) -> Vec<(String, Value)> {
    let mut params = vec![r.intercept];
    params.extend(r.ar_params.iter());
    params.extend(r.ma_params.iter());
    params.extend(r.seasonal_ar_params.iter());
    params.extend(r.seasonal_ma_params.iter());
    if let Some(exog) = &r.exog_params {
        params.extend(exog.iter());
    }
    let params = Array1::from_vec(params);
    let names = r.param_names.clone();
    regression_children(RegressionCtx {
        names,
        params: &params,
        std_errors: &r.std_errors,
        test_values: &r.t_values,
        p_values: &r.p_values,
        conf_lower: Some(&r.conf_lower),
        conf_upper: Some(&r.conf_upper),
        fit: arima_fit_dict(r),
        residuals: Some(&r.residuals),
        fitted_values: None,
        x: None,
    })
}
#[cfg(feature = "greeners-timeseries")]
pub fn arima_fit_dict(r: &greeners::arima::ArimaResult) -> Value {
    let mut entries = vec![
        ("sigma2", Value::Float(r.sigma2)),
        ("aic", Value::Float(r.aic)),
        ("bic", Value::Float(r.bic)),
        ("log_lik", Value::Float(r.log_likelihood)),
        ("n_obs", Value::Int(r.n_obs as i64)),
        ("df_model", Value::Int(r.df_model as i64)),
        ("df_resid", Value::Int(r.df_resid as i64)),
        ("p", Value::Int(r.order.p as i64)),
        ("d", Value::Int(r.order.d as i64)),
        ("q", Value::Int(r.order.q as i64)),
        ("method", Value::Str(r.estimation_method.clone())),
    ];
    if let Some(so) = &r.seasonal_order {
        entries.push(("seasonal_p", Value::Int(so.p as i64)));
        entries.push(("seasonal_d", Value::Int(so.d as i64)));
        entries.push(("seasonal_q", Value::Int(so.q as i64)));
        entries.push(("seasonal_period", Value::Int(so.s as i64)));
    }
    fit_dict(&entries)
}
#[cfg(feature = "greeners-timeseries")]
pub fn garch_children(r: &greeners::garch::GarchResult) -> Vec<(String, Value)> {
    let mut vars = regression_children(RegressionCtx {
        names: r.variable_names.clone(),
        params: &r.params,
        std_errors: &r.std_errors,
        test_values: &r.z_values,
        p_values: &r.p_values,
        conf_lower: Some(&r.conf_lower),
        conf_upper: Some(&r.conf_upper),
        fit: garch_fit_dict(r),
        residuals: Some(&r.residuals),
        fitted_values: None,
        x: None,
    });
    vars.push((
        "conditional_variance".into(),
        array1_to_series("conditional_variance", &r.conditional_variance),
    ));
    vars.push((
        "standardized_residuals".into(),
        array1_to_series("standardized_residuals", &r.standardized_residuals),
    ));
    vars
}
#[cfg(feature = "greeners-timeseries")]
pub fn garch_fit_dict(r: &greeners::garch::GarchResult) -> Value {
    fit_dict(&[
        ("log_lik", Value::Float(r.log_likelihood)),
        ("aic", Value::Float(r.aic)),
        ("bic", Value::Float(r.bic)),
        ("n_obs", Value::Int(r.n_obs as i64)),
        ("n_iter", Value::Int(r.n_iter as i64)),
        ("converged", Value::Bool(r.converged)),
        ("p", Value::Int(r.p as i64)),
        ("q", Value::Int(r.q as i64)),
        ("model_type", Value::Str(format!("{:?}", r.model_type))),
        ("dist", Value::Str(format!("{:?}", r.dist))),
    ])
}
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
#[cfg(feature = "greeners-ols")]
pub fn rolling_children(r: &greeners::rolling::RollingResult) -> Vec<(String, Value)> {
    let mut vars = Vec::new();
    let k = r.params_history.ncols();
    let param_names = r
        .variable_names
        .clone()
        .unwrap_or_else(|| (0..k).map(|i| format!("beta{i}")).collect());
    vars.push((
        "params_history".into(),
        array2_to_dataframe_named(&r.params_history, &param_names),
    ));
    vars.push((
        "r_squared_history".into(),
        array1_to_series("r_squared_history", &r.r_squared_history),
    ));
    vars.push((
        "residuals".into(),
        array1_to_series("residuals", &r.residuals),
    ));
    vars.push(("fit".into(), rolling_fit_dict(r)));
    vars
}
#[cfg(feature = "greeners-ols")]
pub fn rolling_fit_dict(r: &greeners::rolling::RollingResult) -> Value {
    fit_dict(&[
        ("window", Value::Int(r.window as i64)),
        ("n_obs", Value::Int(r.n_obs as i64)),
    ])
}
#[cfg(feature = "greeners-ols")]
pub fn recursive_ls_children(r: &greeners::rolling::RecursiveLSResult) -> Vec<(String, Value)> {
    let mut vars = Vec::new();
    let k = r.params_history.ncols();
    let param_names: Vec<String> = (0..k).map(|i| format!("beta{i}")).collect();
    vars.push((
        "params_history".into(),
        array2_to_dataframe_named(&r.params_history, &param_names),
    ));
    vars.push(("params".into(), array1_to_series("params", &r.params)));
    vars.push((
        "residuals".into(),
        array1_to_series("residuals", &r.residuals),
    ));
    vars.push(("cusum".into(), array1_to_series("cusum", &r.cusum)));
    vars.push((
        "cusum_squares".into(),
        array1_to_series("cusum_squares", &r.cusum_squares),
    ));
    vars.push(("fit".into(), recursive_ls_fit_dict(r)));
    vars
}
#[cfg(feature = "greeners-ols")]
pub fn recursive_ls_fit_dict(r: &greeners::rolling::RecursiveLSResult) -> Value {
    fit_dict(&[("n_obs", Value::Int(r.n_obs as i64))])
}
