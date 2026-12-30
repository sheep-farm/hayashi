use crate::lang::interpreter::model::Model;
use crate::lang::interpreter::model_view::ModelView;
use crate::lang::interpreter::value::Value;
use ndarray::Array1;

// ── Wrappers that preserve the X matrix for diagnostics and predict ─────────

#[derive(Clone)]
#[cfg(feature = "greeners-ols")]
pub struct PenalizedModel {
    pub params: Array1<f64>,
    pub std_errors: Array1<f64>,
    pub variable_names: Vec<String>,
    pub r_squared: f64,
    pub n_obs: usize,
    pub alpha: f64,
    pub l1_ratio: Option<f64>,
    pub kind: String,
}

#[cfg(feature = "greeners-ols")]
impl std::fmt::Display for PenalizedModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let title = match self.kind.as_str() {
            "ridge" => "Ridge Regression",
            "lasso" => "Lasso Regression",
            "elasticnet" => "ElasticNet Regression",
            _ => "Penalized Regression",
        };
        writeln!(f, "\n{:=^60}", format!(" {title} "))?;
        writeln!(f, "{:<20} {:>10}", "Observations:", self.n_obs)?;
        writeln!(f, "{:<20} {:>10.6}", "Alpha:", self.alpha)?;
        if let Some(l1r) = self.l1_ratio {
            writeln!(f, "{:<20} {:>10.6}", "L1 ratio:", l1r)?;
        }
        writeln!(f, "{:<20} {:>10.4}", "R-squared:", self.r_squared)?;

        writeln!(f, "\n{:-^60}", " Coefficients ")?;
        writeln!(
            f,
            "{:<15} {:>12} {:>12} {:>12} {:>12}",
            "Variable", "coef", "std err", "t", "P>|t|"
        )?;
        writeln!(f, "{}", "-".repeat(60))?;
        for i in 0..self.params.len() {
            writeln!(
                f,
                "{:<15} {:>12.6} {:>12.6} {:>12.4} {:>12.4}",
                self.variable_names[i], self.params[i], self.std_errors[i], 0.0, 0.0
            )?;
        }
        writeln!(f, "{:=^60}", "")
    }
}

#[cfg(feature = "greeners-ols")]
impl Model for PenalizedModel {
    fn type_name(&self) -> &str {
        "PenalizedResult"
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn summary(&self) -> String {
        format!(
            "{}(k={}, n={}), R2={:.4}",
            match self.kind.as_str() {
                "ridge" => "Ridge",
                "lasso" => "Lasso",
                "elasticnet" => "ElasticNet",
                _ => "Penalized Regression",
            },
            self.params.len(),
            self.n_obs,
            self.r_squared
        )
    }

    fn to_model_view(&self) -> ModelView {
        let mut fit = std::collections::HashMap::new();
        fit.insert("n_obs".into(), Value::Int(self.n_obs as i64));
        fit.insert("r_squared".into(), Value::Float(self.r_squared));
        fit.insert("alpha".into(), Value::Float(self.alpha));
        if let Some(l1r) = self.l1_ratio {
            fit.insert("l1_ratio".into(), Value::Float(l1r));
        }

        let mut extras = std::collections::HashMap::new();
        extras.insert("kind".into(), Value::Str(self.kind.clone()));

        ModelView {
            type_name: "PenalizedResult".into(),
            summary: self.summary(),
            variable_names: self.variable_names.clone(),
            params: self.params.clone(),
            std_errors: self.std_errors.clone(),
            test_values: Array1::zeros(self.params.len()),
            p_values: Array1::ones(self.params.len()),
            conf_lower: None,
            conf_upper: None,
            fit,
            residuals: None,
            fitted_values: None,
            x: None,
            extras,
        }
    }

    fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "__model_type__": self.kind.as_str(),
            "variable": self.variable_names.clone(),
            "coef": self.params.to_vec(),
            "std_err": self.std_errors.to_vec(),
            "r2": self.r_squared,
            "n": self.n_obs,
            "alpha": self.alpha,
            "l1_ratio": self.l1_ratio,
        })
    }
}
