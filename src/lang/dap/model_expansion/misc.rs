use super::*;

#[cfg(feature = "greeners-glm")]
pub fn gam_children(r: &greeners::glmgam::GamResult) -> Vec<(String, Value)> {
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
    vars.push(("fit".into(), gam_fit_dict(r)));
    vars
}
#[cfg(feature = "greeners-glm")]
pub fn gam_fit_dict(r: &greeners::glmgam::GamResult) -> Value {
    fit_dict(&[
        ("n_linear", Value::Int(r.n_linear as i64)),
        ("n_smooth", Value::Int(r.n_smooth as i64)),
        ("edf", Value::Float(r.edf)),
        ("gcv_score", Value::Float(r.gcv_score)),
        ("scale", Value::Float(r.scale)),
        ("n_obs", Value::Int(r.n_obs as i64)),
        ("n_iter", Value::Int(r.n_iter as i64)),
        ("converged", Value::Bool(r.converged)),
    ])
}
