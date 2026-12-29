use super::super::*;
use std::cmp::Ordering;

impl Interpreter {
    /// `order(list [, descending=true])` / `argsort(list)` — stable indices
    /// that sort a list. Numbers sort numerically (NaN last), strings
    /// lexicographically, booleans false < true; nil sorts last.
    pub(super) fn order_method(
        &mut self,
        func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() != 1 {
            return Err(self.rt_err(format!("{func}(list) requires 1 argument")));
        }
        let value = self.eval_expr(&args[0])?;
        let values: Vec<Value> = match value {
            Value::List(items) => (*items).clone(),
            Value::Series(series) => series.values.clone(),
            other => return Err(self.type_mismatch("list", &other)),
        };
        let descending = ["descending", "decreasing", "desc"]
            .into_iter()
            .find_map(|key| opt_map.get(key))
            .map(|value| matches!(value, Value::Bool(true) | Value::Int(1)))
            .unwrap_or(false);
        let mut indices: Vec<usize> = (0..values.len()).collect();
        indices.sort_by(|&a, &b| {
            let ordering = compare_order_values(&values[a], &values[b]);
            if descending {
                ordering.reverse()
            } else {
                ordering
            }
        });
        Ok(Value::List(Arc::new(
            indices
                .into_iter()
                .map(|index| Value::Int(index as i64))
                .collect(),
        )))
    }
}

fn numeric_value(value: &Value) -> Option<f64> {
    match value {
        Value::Float(number) => Some(*number),
        Value::Int(number) => Some(*number as f64),
        _ => None,
    }
}

fn compare_order_values(a: &Value, b: &Value) -> Ordering {
    if let (Some(x), Some(y)) = (numeric_value(a), numeric_value(b)) {
        return match (x.is_nan(), y.is_nan()) {
            (true, true) => Ordering::Equal,
            (true, false) => Ordering::Greater,
            (false, true) => Ordering::Less,
            (false, false) => x.partial_cmp(&y).unwrap_or(Ordering::Equal),
        };
    }
    match (a, b) {
        (Value::Nil, Value::Nil) => Ordering::Equal,
        (Value::Nil, _) => Ordering::Greater,
        (_, Value::Nil) => Ordering::Less,
        (Value::Str(x), Value::Str(y)) => x.cmp(y),
        (Value::Bool(x), Value::Bool(y)) => x.cmp(y),
        _ => format!("{a}").cmp(&format!("{b}")),
    }
}
