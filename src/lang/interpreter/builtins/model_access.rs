use super::super::*;

impl Interpreter {
    /// Generic model access builtins: `coef(model, term)` and `se(model, term)`.
    ///
    /// Works for any model exposing the canonical `ModelView` (including
    /// in-process plugin models) and for `tidy()` dicts with
    /// `term`/`estimate`/`std_error` columns.
    pub(super) fn model_access(
        &mut self,
        func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() != 2 {
            return Err(self.rt_err(format!("{func}(model, term) requires 2 arguments")));
        }
        let model = self.eval_expr(&args[0])?;
        let term = match self.eval_expr(&args[1])? {
            Value::Str(value) => value,
            other => return Err(self.type_mismatch("string", &other)),
        };
        let want_se = func == "se";
        let extracted = model_terms_and_values(&model, want_se)?
            .ok_or_else(|| self.type_err(format!("{func}() requires a model or tidy dict")))?;
        let (terms, values) = extracted;
        for (index, name) in terms.iter().enumerate() {
            if name == &term {
                return Ok(Value::Float(values.get(index).copied().unwrap_or(f64::NAN)));
            }
        }
        let available = terms.join(", ");
        Err(self.rt_err(format!(
            "{func}: term '{term}' not found (available: {available})"
        )))
    }
}

fn model_terms_and_values(value: &Value, want_se: bool) -> Result<Option<(Vec<String>, Vec<f64>)>> {
    if let Some(view) = value.to_model_view() {
        let terms = view.variable_names;
        let values = if want_se {
            view.std_errors.to_vec()
        } else {
            view.params.to_vec()
        };
        return Ok(Some((terms, values)));
    }
    if let Value::DataFrame(df) = value {
        let terms = df.get_column("term").ok().and_then(column_string_values);
        let value_key = if want_se {
            ["std_error", "std_err", "se"]
                .into_iter()
                .find_map(|key| df.get_column(key).ok())
        } else {
            ["estimate", "coef", "coefficient"]
                .into_iter()
                .find_map(|key| df.get_column(key).ok())
        };
        if let (Some(terms), Some(column)) = (terms, value_key) {
            if let Some(values) = column_f64_values(column) {
                return Ok(Some((terms, values)));
            }
        }
        return Ok(None);
    }
    if let Value::Dict(map) = value {
        let Some(terms) = map.get("term").and_then(value_as_string_list) else {
            return Ok(None);
        };
        let value_key = if want_se {
            ["std_error", "std_err", "se"]
                .into_iter()
                .find_map(|key| map.get(key))
        } else {
            ["estimate", "coef", "coefficient"]
                .into_iter()
                .find_map(|key| map.get(key))
        };
        let Some(values) = value_key.and_then(value_as_f64_list) else {
            return Ok(None);
        };
        return Ok(Some((terms, values)));
    }
    Ok(None)
}

fn value_as_string_list(value: &Value) -> Option<Vec<String>> {
    match value {
        Value::List(items) => items
            .iter()
            .map(|item| match item {
                Value::Str(text) => Some(text.clone()),
                _ => None,
            })
            .collect(),
        Value::Series(series) => series
            .values
            .iter()
            .map(|item| match item {
                Value::Str(text) => Some(text.clone()),
                _ => None,
            })
            .collect(),
        _ => None,
    }
}

fn value_as_f64_list(value: &Value) -> Option<Vec<f64>> {
    match value {
        Value::List(items) => items
            .iter()
            .map(|item| match item {
                Value::Float(number) => Some(*number),
                Value::Int(number) => Some(*number as f64),
                _ => None,
            })
            .collect(),
        Value::Series(series) => series
            .values
            .iter()
            .map(|item| match item {
                Value::Float(number) => Some(*number),
                Value::Int(number) => Some(*number as f64),
                _ => None,
            })
            .collect(),
        _ => None,
    }
}

fn column_string_values(column: &greeners::Column) -> Option<Vec<String>> {
    match column {
        greeners::Column::String(values) => Some(values.iter().cloned().collect()),
        greeners::Column::Categorical(categorical) => Some(categorical.to_strings()),
        _ => None,
    }
}

fn column_f64_values(column: &greeners::Column) -> Option<Vec<f64>> {
    match column {
        greeners::Column::Float(values) => Some(values.iter().copied().collect()),
        greeners::Column::Int(values) => Some(values.iter().map(|&v| v as f64).collect()),
        _ => None,
    }
}
