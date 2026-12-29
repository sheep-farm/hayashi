use crate::lang::error::{HayashiError, Result};
use crate::lang::interpreter::model_view::ModelView;
use crate::lang::interpreter::value::Value;
use ndarray::Array1;
use serde_json;
use std::any::Any;

/// Common interface for all Hayashi model results.
///
/// This trait replaces the scattered `match` over `Value::*Result` variants.
/// Each adapter wraps a Greeners result and exposes the operations needed by
/// the interpreter: display, summary, coefficient extraction, prediction,
/// residual access, field lookup, and DAP/JSON serialization.
pub trait Model: std::fmt::Display + Any + Send + Sync {
    /// Estimator name shown to the user, e.g. "OlsResult".
    fn type_name(&self) -> &str;

    /// Downcasting support for estimator-specific logic (margins, DAP, diagnostics).
    fn as_any(&self) -> &dyn Any;

    /// One-line summary for DAP hover and `summary` field access.
    fn summary(&self) -> String;

    /// Canonical view used by `tidy()`, `glance()`, `esttab`, DAP, etc.
    fn to_model_view(&self) -> ModelView;

    /// `tidy()` output: a Dict with canonical columns `term`, `estimate`,
    /// `std_error`, `statistic`, `p_value`, `conf_low`, `conf_high`.
    fn tidy(&self) -> Value {
        let mv = self.to_model_view();
        Value::Dict(std::sync::Arc::new(mv.to_tidy_map()))
    }

    /// `glance()` output: a Dict of fit statistics.
    fn glance(&self) -> Value {
        let mv = self.to_model_view();
        Value::Dict(std::sync::Arc::new(mv.to_glance_map()))
    }

    /// In-sample prediction or residual extraction.
    ///
    /// `kind` is one of the supported predict keys (e.g. "xb", "fitted",
    /// "residuals"). `newdata` is `None` for in-sample; some adapters may
    /// support out-of-sample prediction when a DataFrame is supplied.
    fn predict(&self, kind: &str, _newdata: Option<&hay_data::DataFrame>) -> Result<Vec<f64>> {
        Err(HayashiError::Runtime(format!(
            "predict: kind '{kind}' not supported for {}",
            self.type_name()
        )))
    }

    /// Residuals, when available.
    fn residuals(&self) -> Option<Array1<f64>> {
        None
    }

    /// Fitted values, when available or cheaply computable.
    fn fitted_values(&self) -> Option<Array1<f64>> {
        None
    }

    /// Field access for `model.field` and `model[\"field\"]`.
    fn field(&self, name: &str) -> Result<Value> {
        Err(HayashiError::Runtime(format!(
            "{} has no field '{name}'",
            self.type_name()
        )))
    }

    /// JSON serialization for plugins and `json(model)`.
    fn to_json(&self) -> serde_json::Value {
        serde_json::Value::Null
    }
}

/// Generic model result backed by a precomputed `ModelView`.
///
/// Used for estimators that only need display, `tidy`/`glance`, and DAP
/// expansion, without type-specific `predict` or field logic. It allows
/// wrapping any `ModelView` behind the `Model` trait so the interpreter can
/// treat it uniformly.
#[derive(Clone)]
pub struct GenericModel {
    view: ModelView,
    fields: std::collections::HashMap<String, Value>,
    display: Option<String>,
}

impl GenericModel {
    pub fn new(view: ModelView, fields: std::collections::HashMap<String, Value>) -> Self {
        Self {
            view,
            fields,
            display: None,
        }
    }

    pub fn with_display(mut self, display: Option<String>) -> Self {
        self.display = display;
        self
    }

    pub fn view(&self) -> &ModelView {
        &self.view
    }

    pub fn fields(&self) -> &std::collections::HashMap<String, Value> {
        &self.fields
    }
}

impl std::fmt::Display for GenericModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.display {
            Some(display) => write!(f, "{display}"),
            None => write!(f, "{}", self.view.summary),
        }
    }
}

impl Model for GenericModel {
    fn type_name(&self) -> &str {
        &self.view.type_name
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn summary(&self) -> String {
        self.view.summary.clone()
    }

    fn to_model_view(&self) -> ModelView {
        self.view.clone()
    }

    fn residuals(&self) -> Option<Array1<f64>> {
        self.view.residuals.clone()
    }

    fn fitted_values(&self) -> Option<Array1<f64>> {
        self.view.fitted_values.clone()
    }

    fn predict(&self, kind: &str, _newdata: Option<&hay_data::DataFrame>) -> Result<Vec<f64>> {
        match kind {
            "count" | "mu"
                if matches!(
                    self.view.type_name.as_str(),
                    "PoissonResult" | "NegBinResult"
                ) =>
            {
                self.fitted_values()
                    .map(|values| values.to_vec())
                    .ok_or_else(|| {
                        HayashiError::Runtime(format!(
                            "predict: kind '{kind}' needs fitted counts for {}",
                            self.view.type_name
                        ))
                    })
            }
            "pr" | "mu" if self.view.type_name == "GlmResult" => self
                .fitted_values()
                .map(|values| values.to_vec())
                .ok_or_else(|| {
                    HayashiError::Runtime(format!(
                        "predict: kind '{kind}' needs fitted values for {}",
                        self.view.type_name
                    ))
                }),
            "pearson" | "working" if self.view.type_name == "GlmResult" => {
                match self.view.extras.get(kind) {
                    Some(Value::List(items)) => items
                        .iter()
                        .map(|value| match value {
                            Value::Float(value) => Some(*value),
                            Value::Int(value) => Some(*value as f64),
                            _ => None,
                        })
                        .collect::<Option<Vec<_>>>()
                        .ok_or_else(|| {
                            HayashiError::Runtime(format!(
                                "predict: GLM residual '{kind}' contains non-numeric values"
                            ))
                        }),
                    _ => Err(HayashiError::Runtime(format!(
                        "predict: GLM residual '{kind}' not available"
                    ))),
                }
            }
            "deviance" if self.view.type_name == "GlmResult" => self
                .residuals()
                .map(|values| values.to_vec())
                .ok_or_else(|| {
                    HayashiError::Runtime("predict: GLM deviance residuals not available".into())
                }),
            "pr" | "prob" if self.view.type_name == "BinaryResult" => self
                .fitted_values()
                .map(|values| values.to_vec())
                .ok_or_else(|| {
                    HayashiError::Runtime(format!(
                        "predict: kind '{kind}' needs fitted probabilities for {}",
                        self.view.type_name
                    ))
                }),
            "xb" | "fitted" => {
                if let Some(values) = self.fitted_values() {
                    return Ok(values.to_vec());
                }
                if let Some(x) = self.view.x.as_ref() {
                    if x.ncols() == self.view.params.len() {
                        return Ok(x.dot(&self.view.params).to_vec());
                    }
                }
                Err(HayashiError::Runtime(format!(
                    "predict: kind '{kind}' needs a design matrix for {}",
                    self.view.type_name
                )))
            }
            "residuals" | "resid" | "e" => self
                .residuals()
                .map(|values| values.to_vec())
                .ok_or_else(|| {
                    HayashiError::Runtime(format!(
                        "predict: kind '{kind}' not available for {}",
                        self.view.type_name
                    ))
                }),
            other => Err(HayashiError::Runtime(format!(
                "predict: kind '{other}' not supported for {}",
                self.view.type_name
            ))),
        }
    }

    fn field(&self, name: &str) -> Result<Value> {
        self.fields
            .get(name)
            .cloned()
            .ok_or_else(|| HayashiError::Runtime(format!("field '{name}' not found")))
    }

    fn to_json(&self) -> serde_json::Value {
        let numbers = |values: &Array1<f64>| {
            values
                .iter()
                .map(|value| {
                    if value.is_finite() {
                        serde_json::json!(value)
                    } else {
                        serde_json::Value::Null
                    }
                })
                .collect::<Vec<_>>()
        };
        let mut map = serde_json::Map::new();
        map.insert(
            "__model_type__".into(),
            serde_json::json!(self.view.type_name),
        );
        map.insert(
            "variable".into(),
            serde_json::json!(self.view.variable_names),
        );
        map.insert("coef".into(), serde_json::json!(numbers(&self.view.params)));
        map.insert(
            "std_err".into(),
            serde_json::json!(numbers(&self.view.std_errors)),
        );
        map.insert(
            "t".into(),
            serde_json::json!(numbers(&self.view.test_values)),
        );
        map.insert(
            "p_value".into(),
            serde_json::json!(numbers(&self.view.p_values)),
        );
        if let Some(n) = self.view.n_obs() {
            map.insert("n".into(), serde_json::json!(n));
        }
        let mut stats = serde_json::Map::new();
        for (key, value) in &self.view.fit {
            let mut temp = Vec::new();
            let json_value = crate::lang::plugin::value_to_json(value, false, &mut temp);
            stats.insert(key.clone(), json_value.clone());
            map.entry(key.clone()).or_insert(json_value);
        }
        map.insert("stats".into(), serde_json::Value::Object(stats));
        serde_json::Value::Object(map)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lang::interpreter::model_view::ModelView;
    use ndarray::array;
    use std::collections::HashMap;

    #[test]
    fn generic_model_to_json_exposes_coefficients_and_fit() {
        let mut fit = HashMap::new();
        fit.insert("n_obs".to_string(), Value::Int(8));
        fit.insert("r2".to_string(), Value::Float(0.75));
        let view = ModelView {
            type_name: "OlsResult".to_string(),
            summary: "OLS".to_string(),
            variable_names: vec!["_cons".to_string(), "x".to_string()],
            params: array![1.0, 2.0],
            std_errors: array![0.1, 0.2],
            test_values: array![10.0, 10.0],
            p_values: array![0.0, 0.0],
            conf_lower: None,
            conf_upper: None,
            fit,
            residuals: None,
            fitted_values: None,
            x: None,
            extras: HashMap::new(),
        };
        let model = GenericModel::new(view, HashMap::new());
        let json = model.to_json();
        assert_eq!(json["__model_type__"], "OlsResult");
        assert_eq!(json["variable"][1], "x");
        assert_eq!(json["coef"][1], 2.0);
        assert_eq!(json["stats"]["n_obs"], 8);
        assert_eq!(json["r2"], 0.75);
    }
}
