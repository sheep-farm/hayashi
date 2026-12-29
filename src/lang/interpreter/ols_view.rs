use crate::lang::error::{HayashiError, Result};
use crate::lang::interpreter::model_view::ModelView;
use crate::lang::interpreter::value::Value;
use greeners::linalg::LinalgInverse as _;
use hay_plugin_api::PluginModel;
use ndarray::{Array1, Array2};
use statrs::distribution::{ContinuousCDF, FisherSnedecor, Normal};

/// Generic OLS surface extracted from any model exposing `ModelView`
/// (legacy `OlsModel` or an in-process plugin `GenericModel`).
#[derive(Clone)]
pub struct OlsView {
    pub view: ModelView,
    pub params: Array1<f64>,
    pub std_errors: Array1<f64>,
    pub residuals: Array1<f64>,
    pub x: Array2<f64>,
    pub variable_names: Vec<String>,
    pub n_obs: usize,
    pub df_resid: usize,
    pub sigma: f64,
    pub log_likelihood: f64,
    pub r_squared: f64,
    pub adj_r_squared: f64,
    pub cov_type: String,
    pub inference_type: String,
}

pub fn cov_type_label(cov_type: &greeners::CovarianceType) -> &'static str {
    match cov_type {
        greeners::CovarianceType::NonRobust => "NonRobust",
        greeners::CovarianceType::HC1 => "HC1",
        greeners::CovarianceType::HC2 => "HC2",
        greeners::CovarianceType::HC3 => "HC3",
        greeners::CovarianceType::HC4 => "HC4",
        greeners::CovarianceType::NeweyWest(_) => "NeweyWest",
        greeners::CovarianceType::Clustered(_) => "Clustered",
        greeners::CovarianceType::ClusteredTwoWay(_, _) => "ClusteredTwoWay",
    }
}

impl OlsView {
    pub fn from_value(value: &Value) -> Option<Self> {
        let Value::Model(model) = value else {
            return None;
        };
        Self::from_model_view(model.to_model_view())
    }

    pub fn require(value: &Value, context: &str) -> Result<Self> {
        Self::from_value(value).ok_or_else(|| {
            HayashiError::Type(format!(
                "{context} only supports OLS models with design matrix"
            ))
        })
    }

    pub fn from_model_view(view: ModelView) -> Option<Self> {
        if view.type_name != "OlsResult" {
            return None;
        }
        let x = view.x.clone()?;
        let residuals = view.residuals.clone()?;
        let fit_f64 = |key: &str| match view.fit.get(key) {
            Some(Value::Float(value)) => Some(*value),
            Some(Value::Int(value)) => Some(*value as f64),
            _ => None,
        };
        let k = view.params.len();
        let n_obs = match view.fit.get("n_obs").or_else(|| view.fit.get("n")) {
            Some(Value::Int(value)) => *value as usize,
            Some(Value::Float(value)) => *value as usize,
            _ => x.nrows(),
        };
        let df_resid = fit_f64("df_resid")
            .map(|value| value as usize)
            .unwrap_or_else(|| n_obs.saturating_sub(k));
        let sigma = fit_f64("sigma").unwrap_or(f64::NAN);
        let log_likelihood = fit_f64("log_lik")
            .or_else(|| fit_f64("log_likelihood"))
            .unwrap_or(f64::NAN);
        let r_squared = fit_f64("r2")
            .or_else(|| fit_f64("r_squared"))
            .unwrap_or(f64::NAN);
        let adj_r_squared = fit_f64("adj_r2")
            .or_else(|| fit_f64("adj_r_squared"))
            .unwrap_or(f64::NAN);
        let cov_type = match view.extras.get("cov_type") {
            Some(Value::Str(label)) => label.clone(),
            _ => "NonRobust".into(),
        };
        let inference_type = match view.extras.get("inference_type") {
            Some(Value::Str(label)) => label.clone(),
            _ => "StudentT".into(),
        };
        Some(Self {
            params: view.params.clone(),
            std_errors: view.std_errors.clone(),
            variable_names: view.variable_names.clone(),
            view,
            residuals,
            x,
            n_obs,
            df_resid,
            sigma,
            log_likelihood,
            r_squared,
            adj_r_squared,
            cov_type,
            inference_type,
        })
    }

    pub fn fitted(&self) -> Array1<f64> {
        match &self.view.fitted_values {
            Some(values) => values.clone(),
            None => self.x.dot(&self.params),
        }
    }

    pub fn y_obs(&self) -> Array1<f64> {
        &self.fitted() + &self.residuals
    }

    pub fn cov_label(&self) -> &'static str {
        match self.cov_type.as_str() {
            "HC1" => " (robust)",
            "HC2" => " (HC2)",
            "HC3" => " (HC3)",
            "HC4" => " (HC4)",
            "NeweyWest" => " (NW)",
            "Clustered" => " (cluster)",
            "ClusteredTwoWay" => " (2w-cluster)",
            _ => "",
        }
    }

    pub fn vcov_homoskedastic(&self) -> Result<Array2<f64>> {
        let xt_x = self.x.t().dot(&self.x);
        let inverse = xt_x
            .inv()
            .map_err(|error| HayashiError::Runtime(error.to_string()))?;
        Ok(inverse * self.sigma.powi(2))
    }

    pub fn t_test(&self, r: &Array1<f64>, q: f64) -> Result<(f64, f64)> {
        let cov = self.vcov_homoskedastic()?;
        let se = r.dot(&cov.dot(r)).max(0.0).sqrt();
        if se < 1e-15 {
            return Err(HayashiError::Runtime("Standard error is zero".into()));
        }
        let t_stat = (r.dot(&self.params) - q) / se;
        let p_value = if self.inference_type == "Normal" {
            let normal =
                Normal::new(0.0, 1.0).map_err(|error| HayashiError::Runtime(error.to_string()))?;
            2.0 * (1.0 - normal.cdf(t_stat.abs()))
        } else {
            greeners::distributions::t_pvalue_two(t_stat, self.df_resid as f64)
        };
        Ok((t_stat, p_value))
    }

    pub fn wald_test(&self, r_matrix: &Array2<f64>, q: &Array1<f64>) -> Result<(f64, f64)> {
        let j = r_matrix.nrows();
        let diff = &r_matrix.dot(&self.params) - q;
        let cov = self.vcov_homoskedastic()?;
        let r_cov_r = r_matrix.dot(&cov).dot(&r_matrix.t());
        let r_cov_r_inv = r_cov_r
            .inv()
            .map_err(|error| HayashiError::Runtime(error.to_string()))?;
        let wald_stat = diff.dot(&r_cov_r_inv.dot(&diff)) / j as f64;
        let f_dist = FisherSnedecor::new(j as f64, self.df_resid as f64)
            .map_err(|error| HayashiError::Runtime(error.to_string()))?;
        let p_value = 1.0 - f_dist.cdf(wald_stat);
        Ok((wald_stat, p_value))
    }

    pub fn f_test(&self, indices: &[usize]) -> Result<(f64, f64)> {
        let j = indices.len();
        let k = self.params.len();
        let mut r_matrix = Array2::<f64>::zeros((j, k));
        for (row, &col) in indices.iter().enumerate() {
            r_matrix[[row, col]] = 1.0;
        }
        let q = Array1::<f64>::zeros(j);
        self.wald_test(&r_matrix, &q)
    }

    pub fn nlcom<F>(&self, g: F) -> Result<(f64, f64, f64, f64)>
    where
        F: Fn(&[f64]) -> f64,
    {
        let params = self
            .params
            .as_slice()
            .ok_or_else(|| HayashiError::Runtime("non-contiguous parameter array".into()))?;
        let k = params.len();
        let g_hat = g(params);
        let h = 1e-7;
        let mut grad = Array1::<f64>::zeros(k);
        let mut perturbed = params.to_vec();
        for j in 0..k {
            let orig = perturbed[j];
            perturbed[j] = orig + h;
            let g_plus = g(&perturbed);
            perturbed[j] = orig - h;
            let g_minus = g(&perturbed);
            grad[j] = (g_plus - g_minus) / (2.0 * h);
            perturbed[j] = orig;
        }
        let vcov = self.vcov_homoskedastic()?;
        let se = grad.dot(&vcov.dot(&grad)).max(0.0).sqrt();
        let t = if se > 1e-15 { g_hat / se } else { f64::NAN };
        let p = greeners::distributions::t_pvalue_two(t, self.df_resid as f64);
        Ok((g_hat, se, t, p))
    }
}

/// Converts a legacy Greeners OLS/WLS result into the same generic model
/// shape used by in-process plugins. Used only by the core fallback when no
/// Greeners plugin is registered.
pub fn generic_model_from_ols_result(
    result: greeners::OlsResult,
    x: Array2<f64>,
    residuals: Array1<f64>,
) -> Result<Value> {
    let display = result.to_string();
    let summary = format!(
        "OLS(k={}, n={}), R2={:.4}",
        result.params.len(),
        result.n_obs,
        result.r_squared
    );
    let terms = result.variable_names.clone().unwrap_or_else(|| {
        (0..result.params.len())
            .map(|index| format!("x{index}"))
            .collect()
    });
    let design_names: Vec<String> = if terms.len() == x.ncols() {
        terms.clone()
    } else {
        (0..x.ncols()).map(|index| format!("x{index}")).collect()
    };
    let design_matrix = crate::lang::plugin::inprocess::array2_to_plugin_table(&x, &design_names)
        .map_err(HayashiError::Runtime)?;
    let fitted = x.dot(&result.params);
    let mut model = PluginModel::new("OlsResult", summary)
        .with_coefficients(
            terms,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display)
        .with_design_matrix(design_matrix);
    model.conf_lower = Some(result.conf_lower.to_vec());
    model.conf_upper = Some(result.conf_upper.to_vec());
    model.residuals = Some(residuals.to_vec());
    model.fitted_values = Some(fitted.to_vec());
    model.fit.insert("r2".into(), result.r_squared);
    model.fit.insert("adj_r2".into(), result.adj_r_squared);
    model.fit.insert("n".into(), result.n_obs as f64);
    model.fit.insert("n_obs".into(), result.n_obs as f64);
    model.fit.insert("df_resid".into(), result.df_resid as f64);
    model.fit.insert("df_model".into(), result.df_model as f64);
    model.fit.insert("f_stat".into(), result.f_statistic);
    model.fit.insert("prob_f".into(), result.prob_f);
    model.fit.insert("log_lik".into(), result.log_likelihood);
    model.fit.insert("aic".into(), result.aic);
    model.fit.insert("bic".into(), result.bic);
    model.fit.insert("sigma".into(), result.sigma);
    model.extras.insert(
        "cov_type".into(),
        hay_plugin_api::PluginValue::Text(cov_type_label(&result.cov_type).into()),
    );
    model.extras.insert(
        "inference_type".into(),
        hay_plugin_api::PluginValue::Text(format!("{:?}", result.inference_type)),
    );
    if let greeners::CovarianceType::NeweyWest(lags) = &result.cov_type {
        model.extras.insert(
            "nw_lags".into(),
            hay_plugin_api::PluginValue::Int(*lags as i64),
        );
    }
    crate::lang::plugin::inprocess::plugin_model_to_value(model).map_err(HayashiError::Runtime)
}
