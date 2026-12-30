#[allow(unused_imports)]
use super::super::*;
use crate::lang::dap::model_expansion;

impl Interpreter {
    #[cfg(all(feature = "diagnostics", feature = "glm"))]
    fn binary_mle_probabilities(
        &mut self,
        model: &crate::lang::interpreter::binary_view::BinaryView,
    ) -> Result<Vec<f64>> {
        if let Some(values) = &model.view.fitted_values {
            return Ok(values.to_vec());
        }
        let x_table = self.matrix_value_table("x", &model.x)?;
        let helper = self.call_greeners_helper(
            "predict",
            vec![
                Value::Str(model.kind.clone()),
                Self::f64_value_list(&model.params.to_vec()),
                x_table,
            ],
            HashMap::from([("op".to_string(), Value::Str("binary".into()))]),
        )?;
        Self::helper_vec_f64(&helper, "values")
    }

    #[cfg(all(feature = "diagnostics", feature = "glm"))]
    pub(super) fn estat_classification(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(self.rt_err("estat_classification(model) requires a logit/probit model"));
        }
        let v = self.eval_expr(&args[0])?;
        let model = crate::lang::interpreter::binary_view::BinaryView::from_value(&v)
            .ok_or_else(|| self.rt_err("expected a logit/probit model".to_string()))?;
        let threshold = match opt_map.get("threshold") {
            Some(Value::Float(v)) => *v,
            Some(Value::Int(v)) => *v as f64,
            _ => 0.5,
        };
        let probs = self.binary_mle_probabilities(&model)?;
        let y_slice: Vec<f64> = model.y.to_vec();
        let probs_slice: Vec<f64> = probs;
        let helper = self.call_greeners_helper(
            "micro_diag",
            vec![
                Self::f64_value_list(&y_slice),
                Self::f64_value_list(&probs_slice),
                Value::Float(threshold),
            ],
            HashMap::from([("op".to_string(), Value::Str("classification".into()))]),
        )?;
        print!("{}", Self::helper_str(&helper, "display")?);
        let mut map = HashMap::new();
        map.insert("test".into(), Value::Str("Classification Table".into()));
        map.insert(
            "threshold".into(),
            Value::Float(Self::helper_f64(&helper, "threshold")?),
        );
        map.insert("tp".into(), Value::Int(Self::helper_i64(&helper, "tp")?));
        map.insert("tn".into(), Value::Int(Self::helper_i64(&helper, "tn")?));
        map.insert("fp".into(), Value::Int(Self::helper_i64(&helper, "fp")?));
        map.insert("fn".into(), Value::Int(Self::helper_i64(&helper, "fn")?));
        map.insert(
            "sensitivity".into(),
            Value::Float(Self::helper_f64(&helper, "sensitivity")?),
        );
        map.insert(
            "specificity".into(),
            Value::Float(Self::helper_f64(&helper, "specificity")?),
        );
        map.insert(
            "correct_rate".into(),
            Value::Float(Self::helper_f64(&helper, "correct_rate")?),
        );
        map.insert("n".into(), Value::Int(Self::helper_i64(&helper, "n")?));
        Ok(Value::Dict(Arc::new(map)))
    }

    #[cfg(all(feature = "diagnostics", feature = "glm"))]
    pub(super) fn lroc(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(self.rt_err("lroc(model) requires a logit/probit model"));
        }
        let v = self.eval_expr(&args[0])?;
        let model = crate::lang::interpreter::binary_view::BinaryView::from_value(&v)
            .ok_or_else(|| self.rt_err("expected a logit/probit model".to_string()))?;
        let probs = self.binary_mle_probabilities(&model)?;
        let y_slice: Vec<f64> = model.y.to_vec();
        let probs_slice: Vec<f64> = probs;
        let helper = self.call_greeners_helper(
            "micro_diag",
            vec![
                Self::f64_value_list(&y_slice),
                Self::f64_value_list(&probs_slice),
            ],
            HashMap::from([("op".to_string(), Value::Str("roc".into()))]),
        )?;
        print!("{}", Self::helper_str(&helper, "display")?);
        let mut map = HashMap::new();
        map.insert("test".into(), Value::Str("ROC / AUC".into()));
        map.insert(
            "auc".into(),
            Value::Float(Self::helper_f64(&helper, "auc")?),
        );
        map.insert(
            "gini".into(),
            Value::Float(Self::helper_f64(&helper, "gini")?),
        );
        map.insert(
            "n_thresholds".into(),
            Value::Int(Self::helper_i64(&helper, "n_thresholds")?),
        );
        map.insert(
            "fpr".into(),
            Value::List(Arc::new(
                Self::helper_vec_f64(&helper, "fpr")?
                    .into_iter()
                    .map(Value::Float)
                    .collect(),
            )),
        );
        map.insert(
            "tpr".into(),
            Value::List(Arc::new(
                Self::helper_vec_f64(&helper, "tpr")?
                    .into_iter()
                    .map(Value::Float)
                    .collect(),
            )),
        );
        Ok(Value::Dict(Arc::new(map)))
    }

    #[cfg(all(feature = "diagnostics", feature = "glm"))]
    pub(super) fn estat_gof(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(self.rt_err("estat_gof(model) requires a logit/probit model"));
        }
        let v = self.eval_expr(&args[0])?;
        let model = crate::lang::interpreter::binary_view::BinaryView::from_value(&v)
            .ok_or_else(|| self.rt_err("expected a logit/probit model".to_string()))?;
        let n_groups = match opt_map.get("groups") {
            Some(Value::Int(v)) => *v as usize,
            Some(Value::Float(v)) => *v as usize,
            _ => 10,
        };
        let probs = self.binary_mle_probabilities(&model)?;
        let y_slice: Vec<f64> = model.y.to_vec();
        let probs_slice: Vec<f64> = probs;
        let helper = self.call_greeners_helper(
            "micro_diag",
            vec![
                Self::f64_value_list(&y_slice),
                Self::f64_value_list(&probs_slice),
                Value::Int(n_groups as i64),
            ],
            HashMap::from([("op".to_string(), Value::Str("hosmer_lemeshow".into()))]),
        )?;
        print!("{}", Self::helper_str(&helper, "display")?);
        let p_value = Self::helper_f64(&helper, "p_value")?;
        let mut map = HashMap::new();
        map.insert(
            "test".into(),
            Value::Str("Hosmer-Lemeshow Goodness-of-Fit".into()),
        );
        map.insert(
            "hl_stat".into(),
            Value::Float(Self::helper_f64(&helper, "hl_stat")?),
        );
        map.insert("p_value".into(), Value::Float(p_value));
        map.insert(
            "n_groups".into(),
            Value::Int(Self::helper_i64(&helper, "n_groups")?),
        );
        map.insert("df".into(), Value::Int(Self::helper_i64(&helper, "df")?));
        let conclusion = if p_value < 0.05 {
            "reject H0 -> model does not fit adequately"
        } else {
            "do not reject H0 -> model fits adequately"
        };
        map.insert("conclusion".into(), Value::Str(conclusion.into()));
        Ok(Value::Dict(Arc::new(map)))
    }

    #[cfg(all(feature = "diagnostics", feature = "glm"))]
    pub(super) fn linktest(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(self.rt_err("linktest(model) requires a logit/probit model"));
        }
        let v = self.eval_expr(&args[0])?;
        let model = crate::lang::interpreter::binary_view::BinaryView::from_value(&v)
            .ok_or_else(|| self.rt_err("expected a logit/probit model".to_string()))?;
        let helper = self.call_greeners_helper(
            "micro_diag",
            vec![
                Self::f64_value_list(&model.y.to_vec()),
                self.matrix_value_table("x", &model.x)?,
                Self::f64_value_list(&model.params.to_vec()),
            ],
            HashMap::from([("op".to_string(), Value::Str("linktest".into()))]),
        )?;
        print!("{}", Self::helper_str(&helper, "display")?);
        let mut map = HashMap::new();
        map.insert(
            "test".into(),
            Value::Str("Linktest (Specification Test)".into()),
        );
        map.insert("n".into(), Value::Int(Self::helper_i64(&helper, "n")?));
        map.insert(
            "hat_coef".into(),
            Value::Float(Self::helper_f64(&helper, "hat_coef")?),
        );
        map.insert(
            "hat_se".into(),
            Value::Float(Self::helper_f64(&helper, "hat_se")?),
        );
        map.insert(
            "hat_z".into(),
            Value::Float(Self::helper_f64(&helper, "hat_z")?),
        );
        map.insert(
            "hat_p".into(),
            Value::Float(Self::helper_f64(&helper, "hat_p")?),
        );
        map.insert(
            "hatsq_coef".into(),
            Value::Float(Self::helper_f64(&helper, "hatsq_coef")?),
        );
        map.insert(
            "hatsq_se".into(),
            Value::Float(Self::helper_f64(&helper, "hatsq_se")?),
        );
        map.insert(
            "hatsq_z".into(),
            Value::Float(Self::helper_f64(&helper, "hatsq_z")?),
        );
        let hatsq_p = Self::helper_f64(&helper, "hatsq_p")?;
        map.insert("hatsq_p".into(), Value::Float(hatsq_p));
        let conclusion = if hatsq_p < 0.05 {
            "reject H0 -> possible specification error (hatsq significant)"
        } else {
            "do not reject H0 -> model appears correctly specified"
        };
        map.insert("conclusion".into(), Value::Str(conclusion.into()));
        Ok(Value::Dict(Arc::new(map)))
    }

    #[cfg(feature = "diagnostics")]
    pub(super) fn influence(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime("influence(model, df)".into()));
        }
        let model_val = self.eval_expr(&args[0])?;
        let ols = crate::lang::interpreter::ols_view::OlsView::require(&model_val, "influence")?;
        let mse = ols.sigma * ols.sigma;
        let helper = self.call_greeners_helper(
            "micro_diag",
            vec![
                Self::f64_value_list(&ols.residuals.to_vec()),
                self.matrix_value_table("x", &ols.x)?,
                Value::Float(mse),
            ],
            HashMap::from([("op".to_string(), Value::Str("influence".into()))]),
        )?;
        let n_obs = Self::helper_i64(&helper, "n_obs")?;
        let n_params = Self::helper_i64(&helper, "n_params")?;
        let influential: Vec<usize> = Self::helper_i64_vec(&helper, "influential_dffits")?
            .into_iter()
            .map(|v| v as usize)
            .collect();
        let summary = format!(
            "Influence(n={}, k={}, influential={})",
            n_obs,
            n_params,
            influential.len()
        );
        let coef_names = ols.variable_names.as_slice();
        let dfbetas = Self::helper_matrix(&helper, "dfbetas")?;
        let fields = vec![
            (
                "dffits".into(),
                model_expansion::array1_to_series(
                    "dffits",
                    &ndarray::Array1::from(Self::helper_vec_f64(&helper, "dffits")?),
                ),
            ),
            (
                "leverage".into(),
                model_expansion::array1_to_series(
                    "leverage",
                    &ndarray::Array1::from(Self::helper_vec_f64(&helper, "leverage")?),
                ),
            ),
            (
                "student_resid".into(),
                model_expansion::array1_to_series(
                    "student_resid",
                    &ndarray::Array1::from(Self::helper_vec_f64(&helper, "student_resid")?),
                ),
            ),
            (
                "student_resid_external".into(),
                model_expansion::array1_to_series(
                    "student_resid_external",
                    &ndarray::Array1::from(Self::helper_vec_f64(
                        &helper,
                        "student_resid_external",
                    )?),
                ),
            ),
            (
                "dfbetas".into(),
                model_expansion::array2_to_dataframe_named(&dfbetas, coef_names),
            ),
            (
                "fit".into(),
                model_expansion::fit_dict(&[
                    ("n_obs", Value::Int(n_obs)),
                    ("n_params", Value::Int(n_params)),
                    (
                        "dfbetas_threshold",
                        Value::Float(Self::helper_f64(&helper, "dfbetas_threshold")?),
                    ),
                    (
                        "dffits_threshold",
                        Value::Float(Self::helper_f64(&helper, "dffits_threshold")?),
                    ),
                    (
                        "influential_dffits",
                        model_expansion::int_series("influential_dffits", &influential),
                    ),
                ]),
            ),
        ];
        Ok(model_expansion::model_result(
            Self::helper_str(&helper, "display")?,
            summary,
            "InfluenceResult",
            fields,
        ))
    }
}
