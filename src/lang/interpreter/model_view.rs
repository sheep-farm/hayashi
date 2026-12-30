use super::{Series, Value};
use indexmap::IndexMap;
use ndarray::{Array1, Array2};
use std::collections::HashMap;
use std::sync::Arc;

/// Canonical, Hayashi-side view of any model result.
///
/// `ModelView` decouples consumers (DAP, `predict`, `esttab`, `tidy`,
/// `glance`, `export`) from the heterogeneous `Value::*Result` variants and
/// from the `Greeners` result types.
///
/// Optional fields are `None` when the underlying estimator does not
/// provide them.  Extra estimator-specific data lives in `extras`.
#[derive(Clone)]
pub struct ModelView {
    /// Type name shown to the user, e.g. "OlsResult".
    pub type_name: String,
    /// Short summary line for DAP / hover.
    pub summary: String,
    /// Names of the right-hand-side variables (including "_cons" when an
    /// intercept is present).  May be generated as "x0", "x1", ... when the
    /// result does not store names.
    pub variable_names: Vec<String>,
    pub params: Array1<f64>,
    pub std_errors: Array1<f64>,
    /// t-statistics or z-statistics, depending on the estimator.
    pub test_values: Array1<f64>,
    pub p_values: Array1<f64>,
    pub conf_lower: Option<Array1<f64>>,
    pub conf_upper: Option<Array1<f64>>,
    /// Fit / summary statistics such as `r2`, `aic`, `bic`, `log_lik`.
    pub fit: HashMap<String, Value>,
    pub residuals: Option<Array1<f64>>,
    pub fitted_values: Option<Array1<f64>>,
    /// Design matrix, kept for post-estimation diagnostics and `predict`.
    pub x: Option<Array2<f64>>,
    /// Estimator-specific extras.  Examples:
    /// - `kind`: "logit" | "probit" for binary models.
    /// - `y`: response vector for binary models.
    /// - `eq_var_names`: variable names per equation for SUR/3SLS.
    /// - `var_names`: original variable names for PCA/Factor/DFM.
    pub extras: HashMap<String, Value>,
}

impl ModelView {
    /// Number of observations, when available in `fit`.
    pub fn n_obs(&self) -> Option<usize> {
        match self.fit.get("n_obs").or_else(|| self.fit.get("n")) {
            Some(Value::Int(n)) => Some(*n as usize),
            Some(Value::Float(n)) => Some(*n as usize),
            _ => None,
        }
    }

    /// Pseudo / adjusted / within R-squared, when available.
    pub fn r_squared(&self) -> Option<f64> {
        match self.fit.get("r_squared") {
            Some(Value::Float(v)) => Some(*v),
            _ => None,
        }
    }

    /// Access an extra field, typed as a list of floats, if present.
    pub fn extra_vec(&self, key: &str) -> Option<Vec<f64>> {
        match self.extras.get(key) {
            Some(Value::List(v)) => v
                .iter()
                .map(|x| match x {
                    Value::Float(f) => Some(*f),
                    Value::Int(i) => Some(*i as f64),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>(),
            Some(Value::Series(s)) => s
                .values
                .iter()
                .map(|v| match v {
                    Value::Float(f) => Some(*f),
                    Value::Int(i) => Some(*i as f64),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>(),
            _ => None,
        }
    }

    /// Build the `tidy()` output map with canonical column names:
    /// `term`, `estimate`, `std_error`, `statistic`, `p_value`,
    /// `conf_low`, `conf_high`.
    pub fn to_tidy_map(&self) -> HashMap<String, Value> {
        let n = self.params.len();
        let terms: Vec<Value> = (0..n)
            .map(|i| {
                Value::Str(
                    self.variable_names
                        .get(i)
                        .cloned()
                        .unwrap_or_else(|| format!("x{i}")),
                )
            })
            .collect();
        let estimates: Vec<Value> = self.params.iter().map(|&v| Value::Float(v)).collect();
        let ses: Vec<Value> = self.std_errors.iter().map(|&v| Value::Float(v)).collect();
        let stats: Vec<Value> = self.test_values.iter().map(|&v| Value::Float(v)).collect();
        let ps: Vec<Value> = self.p_values.iter().map(|&v| Value::Float(v)).collect();

        let (cl, cu): (Vec<Value>, Vec<Value>) = match (&self.conf_lower, &self.conf_upper) {
            (Some(l), Some(u)) if l.len() == n && u.len() == n => (
                l.iter().map(|&v| Value::Float(v)).collect(),
                u.iter().map(|&v| Value::Float(v)).collect(),
            ),
            _ => {
                let nan = vec![Value::Float(f64::NAN); n];
                (nan.clone(), nan)
            }
        };

        let mut map = HashMap::new();
        map.insert("term".into(), Value::List(Arc::new(terms)));
        map.insert("estimate".into(), Value::List(Arc::new(estimates)));
        map.insert("std_error".into(), Value::List(Arc::new(ses)));
        map.insert("statistic".into(), Value::List(Arc::new(stats)));
        map.insert("p_value".into(), Value::List(Arc::new(ps)));
        map.insert("conf_low".into(), Value::List(Arc::new(cl)));
        map.insert("conf_high".into(), Value::List(Arc::new(cu)));
        map
    }

    /// Build coefficient rows for `esttab` and similar table builders.
    /// Tuple is `(variable, coef, std_err, p_value)`.
    pub fn to_coef_rows(&self) -> Vec<(String, f64, Option<f64>, Option<f64>)> {
        self.variable_names
            .iter()
            .zip(self.params.iter())
            .zip(self.std_errors.iter())
            .zip(self.p_values.iter())
            .map(|(((n, &c), &s), &p)| (n.clone(), c, Some(s), Some(p)))
            .collect()
    }

    /// Build the `glance()` output: a copy of `fit` as a one-row Dict,
    /// wrapping each scalar in a single-element `Value::List` so that
    /// `dict_to_dataframe` can materialise it.
    pub fn to_glance_map(&self) -> HashMap<String, Value> {
        self.fit
            .iter()
            .map(|(k, v)| {
                let wrapped = match v {
                    Value::List(_) | Value::Series(_) => v.clone(),
                    _ => Value::List(Arc::new(vec![v.clone()])),
                };
                (k.clone(), wrapped)
            })
            .collect()
    }

    /// Export coefficients as CSV (same layout as OLS result export).
    pub fn to_csv(&self) -> String {
        let mut out = String::from("Variable,Coef,Std_Err,t_z,P_value,CI_Lower,CI_Upper\n");
        let n = self.params.len();
        let se = &self.std_errors;
        let t = &self.test_values;
        let p = &self.p_values;
        let cl = self.conf_lower.as_ref();
        let cu = self.conf_upper.as_ref();
        for i in 0..n {
            let name = self
                .variable_names
                .get(i)
                .cloned()
                .unwrap_or_else(|| format!("x{i}"));
            out.push_str(&format!(
                "{},{},{},{},{},{},{}\n",
                name,
                self.params[i],
                se.get(i).copied().unwrap_or(f64::NAN),
                t.get(i).copied().unwrap_or(f64::NAN),
                p.get(i).copied().unwrap_or(f64::NAN),
                cl.map(|v| v[i]).unwrap_or(f64::NAN),
                cu.map(|v| v[i]).unwrap_or(f64::NAN),
            ));
        }
        out
    }

    fn fmt_row(&self, i: usize, use_html: bool) -> String {
        let name = self
            .variable_names
            .get(i)
            .cloned()
            .unwrap_or_else(|| format!("x{i}"));
        let c = self.params[i];
        let se = self.std_errors.get(i).copied().unwrap_or(f64::NAN);
        let p = self.p_values.get(i).copied().unwrap_or(1.0);
        let stars = if p < 0.01 {
            "***"
        } else if p < 0.05 {
            "**"
        } else if p < 0.10 {
            "*"
        } else {
            ""
        };
        if use_html {
            format!(
                "<tr><td>{}</td><td>{:.4} {}</td><td>({:.4})</td><td>{:.4}</td></tr>\n",
                name, c, stars, se, p
            )
        } else {
            format!(
                "{} & {:.4} {} & ({:.4}) & {:.4} \\\\\n",
                name, c, stars, se, p
            )
        }
    }

    /// Export coefficients as a LaTeX table fragment.
    pub fn to_latex(&self) -> String {
        let mut out = String::new();
        out.push_str("\\begin{tabular}{lccc}\n");
        out.push_str("\\hline\n");
        out.push_str("Variable & Coef. & Std. Err. & p-value \\\\\n");
        out.push_str("\\hline\n");
        for i in 0..self.params.len() {
            out.push_str(&self.fmt_row(i, false));
        }
        out.push_str("\\hline\n");
        out.push_str("\\end{tabular}\n");
        out
    }

    /// Export coefficients as an HTML table fragment.
    pub fn to_html(&self) -> String {
        let mut out = String::new();
        out.push_str("<table>\n");
        out.push_str(
            "<tr><th>Variable</th><th>Coef.</th><th>Std. Err.</th><th>p-value</th></tr>\n",
        );
        for i in 0..self.params.len() {
            out.push_str(&self.fmt_row(i, true));
        }
        out.push_str("</table>\n");
        out
    }
}

impl std::fmt::Debug for ModelView {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ModelView")
            .field("type_name", &self.type_name)
            .field("summary", &self.summary)
            .field("variable_names", &self.variable_names)
            .field("params_len", &self.params.len())
            .finish()
    }
}

/// Convert any `Value` model result into a `ModelView`.
///
/// Returns `None` for non-model values.
impl Value {
    pub fn to_model_view(&self) -> Option<ModelView> {
        match self {
            Value::ModelResult {
                display,
                summary,
                type_name,
                variable_names,
                params,
                std_errors,
                test_values,
                p_values,
                conf_lower,
                conf_upper,
                fit,
                residuals,
                fitted_values,
                x,
                extras,
                fields: _,
            } => Some(ModelView::from_model_result_fields(
                display.clone(),
                summary.clone(),
                type_name,
                variable_names.clone(),
                params.clone(),
                std_errors.clone(),
                test_values.clone(),
                p_values.clone(),
                conf_lower.clone(),
                conf_upper.clone(),
                fit.clone(),
                residuals.clone(),
                fitted_values.clone(),
                x.clone(),
                extras.clone(),
            )),
            Value::Model(m) => Some(m.to_model_view()),
            _ => None,
        }
    }
}

/// Create a ModelView directly from ModelResult fields.
/// This is the unified constructor that replaces 50+ individual `model_view_from_*` functions.
impl ModelView {
    #[allow(clippy::too_many_arguments)]
    pub fn from_model_result_fields(
        _display: String,
        summary: String,
        type_name: &'static str,
        variable_names: Vec<String>,
        params: Option<Array1<f64>>,
        std_errors: Option<Array1<f64>>,
        test_values: Option<Array1<f64>>,
        p_values: Option<Array1<f64>>,
        conf_lower: Option<Array1<f64>>,
        conf_upper: Option<Array1<f64>>,
        fit: HashMap<String, Value>,
        residuals: Option<Array1<f64>>,
        fitted_values: Option<Array1<f64>>,
        x: Option<Array2<f64>>,
        extras: HashMap<String, Value>,
    ) -> ModelView {
        ModelView {
            type_name: type_name.to_string(),
            summary,
            variable_names,
            params: params.unwrap_or_else(|| Array1::zeros(0)),
            std_errors: std_errors.unwrap_or_else(|| Array1::zeros(0)),
            test_values: test_values.unwrap_or_else(|| Array1::zeros(0)),
            p_values: p_values.unwrap_or_else(|| Array1::zeros(0)),
            conf_lower,
            conf_upper,
            fit,
            residuals,
            fitted_values,
            x,
            extras,
        }
    }
}

// ── DAP / field expansion helpers ──────────────────────────────────────────

fn array1_to_series(name: &str, arr: &Array1<f64>) -> Value {
    let values: Vec<Value> = arr.iter().map(|&v| Value::Float(v)).collect();
    Value::Series(Arc::new(Series::new(name, values)))
}

fn f64_array_column(arr: &Array1<f64>) -> hay_data::Column {
    hay_data::Column::Float(Array1::from(arr.iter().copied().collect::<Vec<_>>()))
}

pub fn coef_dataframe(
    names: &[String],
    params: &Array1<f64>,
    std_errors: &Array1<f64>,
    test_values: &Array1<f64>,
    p_values: &Array1<f64>,
    conf_lower: Option<&Array1<f64>>,
    conf_upper: Option<&Array1<f64>>,
) -> Value {
    let n = params.len();
    let mut columns: IndexMap<String, hay_data::Column> = IndexMap::new();

    let name_col: Vec<String> = (0..n)
        .map(|i| names.get(i).cloned().unwrap_or_else(|| format!("x{i}")))
        .collect();
    columns.insert("variable".into(), hay_data::Column::from_strings(name_col));
    columns.insert("coef".into(), f64_array_column(params));
    columns.insert("std_err".into(), f64_array_column(std_errors));
    columns.insert("t".into(), f64_array_column(test_values));
    columns.insert("p_value".into(), f64_array_column(p_values));
    if let Some(cl) = conf_lower {
        columns.insert("conf_low".into(), f64_array_column(cl));
    }
    if let Some(cu) = conf_upper {
        columns.insert("conf_high".into(), f64_array_column(cu));
    }

    Value::DataFrame(Arc::new(
        hay_data::DataFrame::from_columns(columns)
            .unwrap_or_else(|_| hay_data::DataFrame::from_columns(IndexMap::new()).unwrap()),
    ))
}

/// Generate DAP-style `(name, Value)` children from a `ModelView`.
pub fn model_view_to_children(mv: &ModelView) -> Vec<(String, Value)> {
    let mut vars = Vec::new();

    let coef_df = coef_dataframe(
        &mv.variable_names,
        &mv.params,
        &mv.std_errors,
        &mv.test_values,
        &mv.p_values,
        mv.conf_lower.as_ref(),
        mv.conf_upper.as_ref(),
    );
    vars.push(("coefficients".into(), coef_df));

    let fit = Value::Dict(Arc::new(mv.fit.clone()));
    vars.push(("fit".into(), fit));

    if let Some(resid) = mv.residuals.as_ref() {
        if !resid.is_empty() {
            vars.push(("residuals".into(), array1_to_series("residuals", resid)));
        }
    }
    if let Some(fitted) = mv.fitted_values.as_ref() {
        if !fitted.is_empty() {
            vars.push((
                "fitted_values".into(),
                array1_to_series("fitted_values", fitted),
            ));
        }
    } else if let Some(x) = mv.x.as_ref() {
        if !x.is_empty() && x.ncols() == mv.params.len() {
            let fitted = x.dot(&mv.params);
            vars.push((
                "fitted_values".into(),
                array1_to_series("fitted_values", &fitted),
            ));
        }
    }

    vars.push(("params".into(), array1_to_series("params", &mv.params)));
    vars.push((
        "std_errors".into(),
        array1_to_series("std_errors", &mv.std_errors),
    ));
    vars.push((
        "test_values".into(),
        array1_to_series("test_values", &mv.test_values),
    ));
    vars.push((
        "p_values".into(),
        array1_to_series("p_values", &mv.p_values),
    ));
    if let Some(cl) = mv.conf_lower.as_ref() {
        vars.push(("conf_lower".into(), array1_to_series("conf_lower", cl)));
    }
    if let Some(cu) = mv.conf_upper.as_ref() {
        vars.push(("conf_upper".into(), array1_to_series("conf_upper", cu)));
    }

    // Expose public extras at the top level so `m.kind`, `m.var_names`, etc.
    // work. Keys prefixed with `_` are internal plugin state.
    for (k, v) in &mv.extras {
        if !k.starts_with('_') {
            vars.push((k.clone(), v.clone()));
        }
    }

    vars
}

#[allow(dead_code)]
fn model_view_from_model_result(
    _display: &str,
    summary: &str,
    type_name: &str,
    fields: &std::sync::Arc<HashMap<String, Value>>,
) -> ModelView {
    // Heuristic: try to extract common fields from the generic ModelResult.
    let empty = Array1::zeros(0);
    let params = match fields.get("params") {
        Some(Value::List(v)) => v
            .iter()
            .map(|x| match x {
                Value::Float(f) => *f,
                Value::Int(i) => *i as f64,
                _ => f64::NAN,
            })
            .collect::<Vec<_>>()
            .into(),
        _ => empty.clone(),
    };
    let names = match fields.get("variable_names") {
        Some(Value::List(v)) => v
            .iter()
            .map(|x| match x {
                Value::Str(s) => s.clone(),
                _ => "?".into(),
            })
            .collect(),
        _ => (0..params.len()).map(|i| format!("x{i}")).collect(),
    };

    ModelView {
        type_name: type_name.to_string(),
        summary: summary.to_string(),
        variable_names: names,
        params,
        std_errors: Array1::zeros(0),
        test_values: Array1::zeros(0),
        p_values: Array1::zeros(0),
        conf_lower: None,
        conf_upper: None,
        fit: fields.as_ref().clone(),
        residuals: None,
        fitted_values: None,
        x: None,
        extras: HashMap::new(),
    }
}
