use super::super::*;
impl Interpreter {
    #[cfg(all(
        feature = "greeners-bayesian",
        feature = "greeners-causal",
        feature = "greeners-glm",
        feature = "greeners-imputation",
        feature = "greeners-ols",
        feature = "greeners-panel",
        feature = "greeners-survival",
        feature = "greeners-timeseries"
    ))]
    pub(super) fn glance(
        &mut self,
        func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        match func {
            "glance" => {
                if args.len() != 1 {
                    return Err(HayashiError::Runtime(
                        "glance(model) requires 1 argument".into(),
                    ));
                }
                let val = self.eval_expr(&args[0])?;

                // Diagnostic and generic model results already expose their
                // structured fields as a dict; glance() just returns it.
                if let Value::DiagResult(r) = &val {
                    return Ok(Value::Dict(Arc::new(r.fields.clone())));
                }
                if let Value::ModelResult { fields, .. } = &val {
                    return Ok(Value::Dict(Arc::new(fields.as_ref().clone())));
                }
                if let Value::Dict(d) = val {
                    return Ok(Value::Dict(d));
                }

                let mut map = std::collections::HashMap::<String, Value>::new();

                if let Some(mv) = val.to_model_view() {
                    map = mv.to_glance_map();
                } else {
                    match val {
                        #[cfg(feature = "greeners-timeseries")]
                        Value::ArimaResult(r) => {
                            let scalar = |v: f64| self.gf(v);
                            map.insert("aic".into(), scalar(r.aic));
                            map.insert("bic".into(), scalar(r.bic));
                            map.insert("log_lik".into(), scalar(r.log_likelihood));
                            map.insert("sigma2".into(), scalar(r.sigma2));
                        }
                        #[cfg(feature = "greeners-timeseries")]
                        Value::GarchResult(r) => {
                            let scalar = |v: f64| self.gf(v);
                            map.insert("log_lik".into(), scalar(r.log_likelihood));
                            map.insert("aic".into(), scalar(r.aic));
                            map.insert("bic".into(), scalar(r.bic));
                        }
                        #[cfg(feature = "greeners-timeseries")]
                        Value::VarResult(r) => {
                            let scalar = |v: f64| self.gf(v);
                            map.insert("aic".into(), scalar(r.aic));
                            map.insert("bic".into(), scalar(r.bic));
                            map.insert(
                                "n".into(),
                                Value::List(Arc::new(vec![Value::Int(r.n_obs as i64)])),
                            );
                        }
                        #[cfg(feature = "greeners-timeseries")]
                        Value::VecmResult(r) => {
                            map.insert(
                                "rank".into(),
                                Value::List(Arc::new(vec![Value::Int(r.rank as i64)])),
                            );
                            map.insert(
                                "n".into(),
                                Value::List(Arc::new(vec![Value::Int(r.n_obs as i64)])),
                            );
                        }
                        #[cfg(feature = "greeners-ols")]
                        Value::RecursiveLSResult(r) => {
                            map.insert(
                                "n".into(),
                                Value::List(Arc::new(vec![Value::Int(r.n_obs as i64)])),
                            );
                        }
                        #[cfg(feature = "greeners-glm")]
                        Value::GamResult(r) => {
                            let scalar = |v: f64| self.gf(v);
                            map.insert("gcv".into(), scalar(r.gcv_score));
                            map.insert(
                                "n".into(),
                                Value::List(Arc::new(vec![Value::Int(r.n_obs as i64)])),
                            );
                        }
                        #[cfg(feature = "greeners-ols")]
                        Value::RollingResult(r) => {
                            map.insert(
                                "n".into(),
                                Value::List(Arc::new(vec![Value::Int(r.n_obs as i64)])),
                            );
                            map.insert(
                                "window".into(),
                                Value::List(Arc::new(vec![Value::Int(r.window as i64)])),
                            );
                        }
                        #[cfg(feature = "greeners-timeseries")]
                        Value::SVarResult(r) => {
                            map.insert(
                                "n".into(),
                                Value::List(Arc::new(vec![Value::Int(r.var_result.n_obs as i64)])),
                            );
                            map.insert(
                                "n_vars".into(),
                                Value::List(Arc::new(vec![Value::Int(r.var_result.n_vars as i64)])),
                            );
                            map.insert(
                                "lags".into(),
                                Value::List(Arc::new(vec![Value::Int(r.var_result.lags as i64)])),
                            );
                            map.insert(
                                "identification".into(),
                                Value::List(Arc::new(vec![Value::Str(r.identification.clone())])),
                            );
                        }
                        _ => {
                            return Err(HayashiError::Type("glance: unsupported model type".into()))
                        }
                    }
                }

                let df = self.dict_to_dataframe(&map)?;
                Ok(Value::DataFrame(Arc::new(df)))
            }
            _ => unreachable!(),
        }
    }
}
