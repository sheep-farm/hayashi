use crate::lang::error::{HayashiError, Result};
use crate::lang::interpreter::model_view::ModelView;
use crate::lang::interpreter::value::Value;
use ndarray::{Array1, Array2};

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
                "{context}() only supports OLS models with design matrix"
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
}
