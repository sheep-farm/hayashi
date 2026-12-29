use super::*;

pub fn ols_fit_dict(r: &greeners::OlsResult) -> Value {
    fit_dict(&[
        ("r2", Value::Float(r.r_squared)),
        ("adj_r2", Value::Float(r.adj_r_squared)),
        ("f_stat", Value::Float(r.f_statistic)),
        ("prob_f", Value::Float(r.prob_f)),
        ("aic", Value::Float(r.aic)),
        ("bic", Value::Float(r.bic)),
        ("log_lik", Value::Float(r.log_likelihood)),
        ("sigma", Value::Float(r.sigma)),
        ("n_obs", Value::Int(r.n_obs as i64)),
        ("df_model", Value::Int(r.df_model as i64)),
        ("df_resid", Value::Int(r.df_resid as i64)),
        ("cov_type", Value::Str(format!("{:?}", r.cov_type))),
        ("inference", Value::Str(format!("{:?}", r.inference_type))),
    ])
}

#[cfg(feature = "greeners-ols")]
pub fn iv_fit_dict(r: &greeners::iv::IvResult) -> Value {
    fit_dict(&[
        ("r2", Value::Float(r.r_squared)),
        ("n_obs", Value::Int(r.n_obs as i64)),
        ("df_resid", Value::Int(r.df_resid as i64)),
        ("sigma", Value::Float(r.sigma)),
        ("cov_type", Value::Str(format!("{:?}", r.cov_type))),
        ("inference", Value::Str(format!("{:?}", r.inference_type))),
    ])
}
#[cfg(feature = "greeners-glm")]
#[cfg(feature = "greeners-ols")]
pub fn gmm_fit_dict(r: &greeners::gmm::GmmResult) -> Value {
    fit_dict(&[
        ("j_stat", Value::Float(r.j_stat)),
        ("j_p_value", Value::Float(r.j_p_value)),
        ("n_obs", Value::Int(r.n_obs as i64)),
        ("df_model", Value::Int(r.df_model as i64)),
        ("df_overid", Value::Int(r.df_overid as i64)),
    ])
}
#[cfg(feature = "greeners-panel")]
#[cfg(feature = "greeners-panel")]
#[cfg(feature = "greeners-panel")]
#[cfg(feature = "greeners-panel")]
#[cfg(feature = "greeners-bayesian")]
#[cfg(feature = "greeners-glm")]
#[cfg(feature = "greeners-glm")]
#[cfg(feature = "greeners-glm")]
pub fn conditional_children(r: &greeners::conditional::ConditionalResult) -> Vec<(String, Value)> {
    let mut vars = Vec::new();
    let names = r.variable_names.clone().unwrap_or_default();
    let coef = coef_dataframe(
        &names,
        &r.params,
        &r.std_errors,
        &r.z_values,
        &r.p_values,
        None,
        None,
    );
    vars.push(("coefficients".into(), coef));
    vars.push(("fit".into(), conditional_fit_dict(r)));
    vars
}
#[cfg(feature = "greeners-glm")]
pub fn conditional_fit_dict(r: &greeners::conditional::ConditionalResult) -> Value {
    fit_dict(&[
        ("model_name", Value::Str(r.model_name.clone())),
        ("log_lik", Value::Float(r.log_likelihood)),
        ("aic", Value::Float(r.aic)),
        ("bic", Value::Float(r.bic)),
        ("n_obs", Value::Int(r.n_obs as i64)),
        ("n_groups", Value::Int(r.n_groups as i64)),
        ("iterations", Value::Int(r.iterations as i64)),
        ("converged", Value::Bool(r.converged)),
        (
            "inference_type",
            Value::Str(format!("{:?}", r.inference_type)),
        ),
    ])
}
