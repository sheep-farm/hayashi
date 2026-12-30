use super::*;

impl Interpreter {
    /// `vecm(df, y1, y2, ..., lags=2, rank=1)` — Vector Error Correction.
    #[cfg(feature = "greeners-timeseries")]
    pub(super) fn eval_vecm(
        &mut self,
        args: &[Expr],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 3 {
            return Err(HayashiError::Runtime(
                "vecm() requires arguments: dataframe, var1, var2, ..., lags=p, rank=r".into(),
            ));
        }

        let df = match self.eval_expr(&args[0])? {
            Value::DataFrame(d) => d,
            _ => {
                return Err(HayashiError::Type(
                    "vecm(): first argument must be a DataFrame".into(),
                ))
            }
        };

        let var_names = self.resolve_var_list(&args[1..], &df)?;

        let lags = match opt_map.get("lags") {
            Some(Value::Int(v)) => *v as usize,
            Some(Value::Float(v)) => *v as usize,
            _ => 2,
        };
        let rank = match opt_map.get("rank") {
            Some(Value::Int(v)) => *v as usize,
            Some(Value::Float(v)) => *v as usize,
            _ => 1,
        };

        // build T×k matrix
        let n = df.n_rows();
        let k = var_names.len();
        let mut data = ndarray::Array2::<f64>::zeros((n, k));
        for (j, vname) in var_names.iter().enumerate() {
            let col = self.eval_col_expr(&Expr::Var(vname.clone()), &df)?;
            for (i, &v) in col.iter().enumerate() {
                data[[i, j]] = v;
            }
        }

        let result = greeners::VECM::fit(&data, lags, rank)
            .map_err(|e| self.rt_err(format!("VECM: {e}")))?
            .with_inference(200)
            .map_err(|e| self.rt_err(format!("VECM inference: {e}")))?;

        Ok(Value::VecmResult(Arc::new(result)))
    }

    /// `var(df, y1, y2, ..., lags=2)` — Vetor Auto-regressivo.
    #[cfg(feature = "greeners-timeseries")]
    pub(super) fn eval_var(
        &mut self,
        args: &[Expr],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 3 {
            return Err(HayashiError::Runtime(
                "var() requires arguments: dataframe, var1, var2, ..., lags=p".into(),
            ));
        }

        let df = match self.eval_expr(&args[0])? {
            Value::DataFrame(d) => d,
            _ => {
                return Err(HayashiError::Type(
                    "var(): first argument must be a DataFrame".into(),
                ))
            }
        };

        let var_names = self.resolve_var_list(&args[1..], &df)?;

        let lags = match opt_map.get("lags") {
            Some(Value::Int(v)) => *v as usize,
            Some(Value::Float(v)) => *v as usize,
            _ => 1,
        };

        // build T×k matrix
        let n = df.n_rows();
        let k = var_names.len();
        let mut data = ndarray::Array2::<f64>::zeros((n, k));
        for (j, vname) in var_names.iter().enumerate() {
            let col = self.eval_col_expr(&Expr::Var(vname.clone()), &df)?;
            for (i, &v) in col.iter().enumerate() {
                data[[i, j]] = v;
            }
        }

        let result = greeners::VAR::fit(&data, lags, Some(var_names))
            .map_err(|e| self.rt_err(format!("VAR: {e}")))?;

        Ok(Value::VarResult(Arc::new(result)))
    }

    /// `irf(model, steps=10)` — Impulse Response Function.
    #[cfg(feature = "greeners-timeseries")]
    pub(super) fn eval_irf(
        &mut self,
        args: &[Expr],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime("irf() requires a VAR model".into()));
        }
        let model = match self.eval_expr(&args[0])? {
            #[cfg(feature = "greeners-timeseries")]
            Value::VarResult(m) => m,
            _ => return Err(HayashiError::Type("irf() requires a VAR model".into())),
        };

        let steps = match opt_map.get("steps") {
            Some(Value::Int(v)) => *v as usize,
            Some(Value::Float(v)) => *v as usize,
            _ => 10,
        };

        let tensor = model
            .irf(steps)
            .map_err(|e| self.rt_err(format!("IRF: {e}")))?;

        let k = model.n_vars;
        let names = &model.var_names;
        let sep = "─".repeat(14 + k * 12);

        println!("\nIRF — VAR({}) — {} steps", model.lags, steps);

        let mut h_vec = Vec::new();
        let mut impulse_vec = Vec::new();
        let mut response_vec = Vec::new();
        let mut irf_vec = Vec::new();

        for j in 0..k {
            println!("\n  Impulse: {}", names[j]);
            println!("  {sep}");
            let header: String = names
                .iter()
                .map(|n| format!("{:>12}", n))
                .collect::<Vec<_>>()
                .join("");
            println!("  {:>6}{header}", "h");
            println!("  {sep}");
            for h in 0..steps {
                let row: String = (0..k)
                    .map(|i| {
                        h_vec.push((h + 1) as i64);
                        impulse_vec.push(Value::Str(names[j].clone()));
                        response_vec.push(Value::Str(names[i].clone()));
                        irf_vec.push(Value::Float(tensor[[h, i, j]]));
                        format!("{:>12.4}", tensor[[h, i, j]])
                    })
                    .collect::<Vec<_>>()
                    .join("");
                println!("  {:>6}{row}", h + 1);
            }
            println!("  {sep}");
        }
        println!();

        let mut columns = HashMap::new();
        columns.insert(
            "h".into(),
            Value::List(Arc::new(h_vec.into_iter().map(Value::Int).collect())),
        );
        columns.insert("impulse".into(), Value::List(Arc::new(impulse_vec)));
        columns.insert("response".into(), Value::List(Arc::new(response_vec)));
        columns.insert("irf".into(), Value::List(Arc::new(irf_vec)));
        let df = self.dict_to_dataframe(&columns)?;
        Ok(Value::DataFrame(Arc::new(df)))
    }

    /// `fevd(model, steps=10)` — Forecast Error Variance Decomposition.
    #[cfg(feature = "greeners-timeseries")]
    pub(super) fn eval_fevd(
        &mut self,
        args: &[Expr],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime("fevd() requires a VAR model".into()));
        }
        let model = match self.eval_expr(&args[0])? {
            #[cfg(feature = "greeners-timeseries")]
            Value::VarResult(m) => m,
            _ => return Err(HayashiError::Type("fevd() requires a VAR model".into())),
        };

        let steps = match opt_map.get("steps") {
            Some(Value::Int(v)) => *v as usize,
            Some(Value::Float(v)) => *v as usize,
            _ => 10,
        };

        let tensor = model
            .fevd(steps)
            .map_err(|e| self.rt_err(format!("FEVD: {e}")))?;

        let k = model.n_vars;
        let names = &model.var_names;
        let col_w = names.iter().map(|n| n.len()).max().unwrap_or(8).max(8) + 2;
        let sep = "─".repeat(8 + k * col_w);

        println!(
            "\nFEVD — VAR({}) — {} steps  (% of forecast error variance)",
            model.lags, steps
        );

        let mut h_vec = Vec::new();
        let mut response_vec = Vec::new();
        let mut source_vec = Vec::new();
        let mut fevd_vec = Vec::new();

        for i in 0..k {
            println!("\n  Variable: {}", names[i]);
            println!("  {sep}");
            let header: String = names
                .iter()
                .map(|n| format!("{:>col_w$}", n))
                .collect::<Vec<_>>()
                .join("");
            println!("  {:>6}{header}", "h");
            println!("  {sep}");
            for h in 0..steps {
                let row: String = (0..k)
                    .map(|j| {
                        h_vec.push((h + 1) as i64);
                        response_vec.push(Value::Str(names[i].clone()));
                        source_vec.push(Value::Str(names[j].clone()));
                        fevd_vec.push(Value::Float(tensor[[h, i, j]]));
                        format!("{:>col_w$.1}%", tensor[[h, i, j]] * 100.0)
                    })
                    .collect::<Vec<_>>()
                    .join("");
                println!("  {:>6}{row}", h + 1);
            }
            println!("  {sep}");
        }
        println!();

        let mut columns = HashMap::new();
        columns.insert(
            "h".into(),
            Value::List(Arc::new(h_vec.into_iter().map(Value::Int).collect())),
        );
        columns.insert("response".into(), Value::List(Arc::new(response_vec)));
        columns.insert("source".into(), Value::List(Arc::new(source_vec)));
        columns.insert("fevd".into(), Value::List(Arc::new(fevd_vec)));
        let df = self.dict_to_dataframe(&columns)?;
        Ok(Value::DataFrame(Arc::new(df)))
    }

    /// `arima` / `sarima(df, varname, p=1, d=1, q=1, ...)`.
    #[cfg(feature = "greeners-timeseries")]
    pub(super) fn eval_arima(
        &mut self,
        func: &str,
        args: &[Expr],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 2 {
            return Err(HayashiError::Runtime(
                "arima() requires arguments: dataframe, variable, p=, d=, q=".into(),
            ));
        }

        let df = match self.eval_expr(&args[0])? {
            Value::DataFrame(d) => d,
            _ => {
                return Err(HayashiError::Type(format!(
                    "{func}(): first argument must be a DataFrame"
                )))
            }
        };

        let col_name = match &args[1] {
            Expr::Var(n) | Expr::Str(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(format!(
                    "{func}(): second argument must be a variable name"
                )))
            }
        };

        let mut plugin_options = HashMap::new();
        for key in ["p", "d", "q", "P", "D", "Q", "s", "method"] {
            if let Some(value) = opt_map.get(key) {
                plugin_options.insert(key.to_string(), value.clone());
            }
        }
        let plugin_args = vec![Value::DataFrame(df), Value::Str(col_name)];
        if let Some(value) = self.call_builtin_plugin(func, plugin_args, plugin_options)? {
            return Ok(value);
        }
        Err(HayashiError::Runtime(format!(
            "{func}: no plugin registered for builtin '{func}' (register GreenersPlugin as 'greeners')"
        )))
    }
}
