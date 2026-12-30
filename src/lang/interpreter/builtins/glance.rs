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

                let map = match val.to_model_view() {
                    Some(mv) => mv.to_glance_map(),
                    None => {
                        return Err(HayashiError::Type("glance: unsupported model type".into()))
                    }
                };

                let df = self.dict_to_dataframe(&map)?;
                Ok(Value::DataFrame(Arc::new(df)))
            }
            _ => unreachable!(),
        }
    }
}
