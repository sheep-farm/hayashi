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
