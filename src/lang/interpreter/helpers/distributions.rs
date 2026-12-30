use statrs::distribution::{ChiSquared, ContinuousCDF, FisherSnedecor, StudentsT};

pub(in crate::lang::interpreter) fn norm_pdf(x: f64) -> f64 {
    (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt()
}

pub(in crate::lang::interpreter) fn logistic(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

pub(in crate::lang::interpreter) fn chi2_pvalue(stat: f64, df: f64) -> f64 {
    if !stat.is_finite() || df <= 0.0 || !df.is_finite() {
        return f64::NAN;
    }
    match ChiSquared::new(df) {
        Ok(_dist) if stat <= 0.0 => 1.0,
        Ok(dist) => (1.0 - dist.cdf(stat)).clamp(0.0, 1.0),
        Err(_) => f64::NAN,
    }
}

pub(in crate::lang::interpreter) fn f_pvalue(stat: f64, df1: f64, df2: f64) -> f64 {
    if !stat.is_finite() || df1 <= 0.0 || df2 <= 0.0 || !df1.is_finite() || !df2.is_finite() {
        return f64::NAN;
    }
    match FisherSnedecor::new(df1, df2) {
        Ok(_dist) if stat <= 0.0 => 1.0,
        Ok(dist) => (1.0 - dist.cdf(stat)).clamp(0.0, 1.0),
        Err(_) => f64::NAN,
    }
}

pub(in crate::lang::interpreter) fn t_pvalue_two(t: f64, df: f64) -> f64 {
    if !t.is_finite() || df <= 0.0 || !df.is_finite() {
        return f64::NAN;
    }
    match StudentsT::new(0.0, 1.0, df) {
        Ok(dist) => (2.0 * (1.0 - dist.cdf(t.abs()))).clamp(0.0, 1.0),
        Err(_) => f64::NAN,
    }
}

pub(in crate::lang::interpreter) fn t_quantile(p: f64, df: f64) -> f64 {
    if !(0.0..=1.0).contains(&p) || df <= 0.0 || !df.is_finite() {
        return f64::NAN;
    }
    match StudentsT::new(0.0, 1.0, df) {
        Ok(dist) => dist.inverse_cdf(p),
        Err(_) => f64::NAN,
    }
}
