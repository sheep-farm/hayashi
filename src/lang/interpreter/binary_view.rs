use crate::lang::interpreter::model_view::ModelView;
use crate::lang::interpreter::value::Value;
use ndarray::{Array1, Array2};
use statrs::distribution::{ContinuousCDF, Normal};

/// Generic logit/probit surface extracted from any model exposing `ModelView`
/// (`BinaryResult`), whether from the legacy wrapper or the Greeners plugin.
#[derive(Clone)]
pub struct BinaryView {
    pub view: ModelView,
    pub kind: String,
    pub params: Array1<f64>,
    pub variable_names: Vec<String>,
    pub y: Array1<f64>,
    pub x: Array2<f64>,
}

impl BinaryView {
    pub fn from_value(value: &Value) -> Option<Self> {
        let Value::Model(model) = value else {
            return None;
        };
        Self::from_model_view(model.to_model_view())
    }

    pub fn from_model_view(view: ModelView) -> Option<Self> {
        if view.type_name != "BinaryResult" {
            return None;
        }
        let x = view.x.clone()?;
        let kind = match view.extras.get("kind") {
            Some(Value::Str(kind)) => kind.clone(),
            _ => return None,
        };
        let y_values = match view.extras.get("y") {
            Some(Value::List(items)) => items
                .iter()
                .map(|value| match value {
                    Value::Float(value) => Some(*value),
                    Value::Int(value) => Some(*value as f64),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>()?,
            Some(Value::Series(series)) => series.numeric_values(),
            _ => return None,
        };
        let params = view.params.clone();
        let variable_names = view.variable_names.clone();
        Some(Self {
            view,
            kind,
            params,
            variable_names,
            y: Array1::from_vec(y_values),
            x,
        })
    }

    pub fn probabilities(&self) -> Array1<f64> {
        if let Some(values) = &self.view.fitted_values {
            return values.clone();
        }
        let linear = self.x.dot(&self.params);
        if self.kind == "logit" {
            linear.mapv(|value| 1.0 / (1.0 + (-value).exp()))
        } else {
            let normal = Normal::new(0.0, 1.0).expect("standard normal");
            linear.mapv(|value| normal.cdf(value))
        }
    }

    pub fn coef_names(&self) -> &[String] {
        &self.variable_names
    }
}
