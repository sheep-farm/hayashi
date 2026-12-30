use super::eval_expr::ColResult;
#[allow(unused_imports)]
use super::*;
use std::sync::Arc;

/// Wrapper for thread results in `parallel for` — values created inside a
/// child thread are moved to the parent thread. This is checked because:
/// - Value uses Arc for shared data and model results.
/// - Model implementations must satisfy Send + Sync.
/// - Nested values carry the same guarantees, including aliases retained
///   by another worker or by the parent.
// Send is inferred from the fields instead of asserted with unsafe.
struct ThreadResult(std::result::Result<Value, HayashiError>);

struct LoadOptions {
    sheet: Option<String>,
    #[cfg_attr(not(feature = "sqlite"), allow(dead_code))]
    table: Option<String>,
    query: Option<String>,
    sep: Option<String>,
    columns: Option<Vec<String>>,
    predicate: Option<crate::lang::predicate::RowPredicate>,
    types: Option<Vec<String>>,
    na: Option<Vec<String>>,
    #[allow(dead_code)]
    encoding: Option<String>,
}

impl Interpreter {
    pub(crate) fn exec(&mut self, spanned: &Spanned) -> Result<()> {
        let (stmt, line) = spanned;
        self.current_line = *line;
        let file = self.current_source.clone();
        self.debug_check(&file, *line)?;
        match stmt {
            Stmt::Let { name, value } => {
                self.capturing = true;
                let val = self.eval_expr(value)?;
                self.capturing = false;
                self.env.declare(name, val)?;
            }

            Stmt::Const { name, value } => {
                self.capturing = true;
                let val = self.eval_expr(value)?;
                self.capturing = false;
                self.env.declare_const(name, val);
            }

            Stmt::Assign { name, value } => {
                self.capturing = true;
                let val = self.eval_expr(value)?;
                self.capturing = false;
                self.env.set(name, val)?;
            }

            Stmt::Input {
                alias,
                headers,
                rows,
            } => self.exec_input(alias, headers, rows)?,

            // ── display expr ─────────────────────────────────────────────────
            Stmt::Display(expr) => {
                eprintln!("warning: 'display' is deprecated; use 'print' instead");
                let val = self.eval_expr(expr)?;
                match &val {
                    Value::Float(v) => println!("{v}"),
                    Value::Int(v) => println!("{v}"),
                    Value::Bool(v) => println!("{v}"),
                    Value::Str(v) => println!("\"{v}\""),
                    Value::Nil => println!("(nil)"),
                    Value::List(lst) => {
                        for v in lst.iter() {
                            print!("  {v}");
                        }
                        println!();
                    }
                    _ => println!("{val}"),
                }
            }

            Stmt::Load { path, alias, opts } => self.exec_load(path, alias, opts)?,

            #[cfg(feature = "ols")]
            Stmt::Predict {
                df,
                varname,
                model,
                kind,
            } => self.exec_predict(df, varname, model, kind)?,
            #[cfg(not(feature = "ols"))]
            Stmt::Predict { .. } => {
                return Err(self.rt_err("predict requires the 'ols' feature".to_string()))
            }

            Stmt::Count { df, cond } => {
                let df_val = match self.env.get(df) {
                    Some(Value::DataFrame(d)) => d.clone(),
                    _ => return Err(self.rt_err(format!("'{df}' is not a DataFrame"))),
                };
                let n = if let Some(cond_expr) = cond {
                    let mask = self.eval_col_expr(cond_expr, &df_val)?;
                    mask.iter().filter(|&&v| v != 0.0).count()
                } else {
                    df_val.n_rows()
                };
                println!("{n}");
            }

            Stmt::Replace {
                df,
                varname,
                expr,
                cond,
            } => self.exec_replace(df, varname, expr, cond.as_ref())?,

            Stmt::Generate { df, varname, expr } => {
                let mut df_val = match self.env.get(df) {
                    Some(Value::DataFrame(d)) => d.clone(),
                    _ => return Err(self.rt_err(format!("'{df}' is not a DataFrame"))),
                };
                let col_name = match varname {
                    // t-strings in column-name position are used for dynamic
                    // names: generate df t"{var}" = expr uses the generated
                    // source text as the column name, not as an expression.
                    Expr::Template(parts) => self.eval_template_string(parts)?,
                    _ => match self.eval_expr(varname)? {
                        Value::Str(s) => s,
                        other => {
                            return Err(self.type_err(format!(
                                "generate: column name must evaluate to a string, got {other}"
                            )))
                        }
                    },
                };
                let col_result = self.eval_col_expr_typed(expr, &df_val)?;
                match col_result {
                    ColResult::Float(vals) => {
                        let arr = ndarray::Array1::from(vals);
                        Arc::make_mut(&mut df_val)
                            .insert(col_name.clone(), arr)
                            .map_err(|e: hay_data::DataError| self.rt_err(e.to_string()))?;
                    }
                    ColResult::String(strs) => {
                        use hay_data::Column;
                        let col = Column::String(ndarray::Array1::from(strs));
                        Arc::make_mut(&mut df_val)
                            .insert_column(col_name.clone(), col)
                            .map_err(|e: hay_data::DataError| self.rt_err(e.to_string()))?;
                    }
                }
                emitln!(self, "({} obs)  {df}.{col_name} generated", df_val.n_rows());
                self.env.set(df, Value::DataFrame(df_val))?;
            }

            Stmt::Print(exprs, opts) => {
                let opt_map: HashMap<String, Value> = opts
                    .iter()
                    .map(|o| Ok((o.name.clone(), self.eval_expr(&o.value)?)))
                    .collect::<Result<_>>()?;
                let sep = match opt_map.get("sep") {
                    Some(Value::Str(s)) => s.clone(),
                    _ => " ".to_string(),
                };
                let end = match opt_map.get("end") {
                    Some(Value::Str(s)) => s.clone(),
                    _ => "\n".to_string(),
                };
                let mut output = String::new();
                for (i, expr) in exprs.iter().enumerate() {
                    if i > 0 {
                        output.push_str(&sep);
                    }
                    let val = self.eval_expr(expr)?;
                    output.push_str(&format!("{val}"));
                }
                output.push_str(&end);
                self.print_output(output);
            }

            Stmt::Export {
                value,
                fmt,
                path,
                append,
            } => self.exec_export(value, fmt, path, append)?,

            Stmt::Tsset { df, t_var } => {
                let frame = match self
                    .env
                    .get(df)
                    .ok_or_else(|| self.rt_err(format!("'{df}' not defined")))?
                {
                    Value::DataFrame(d) => d.clone(),
                    _ => return Err(self.type_err(format!("'{df}' is not a DataFrame"))),
                };

                let sorted = sort_df_by(&frame, t_var)?;
                let t_vals = self.eval_col_expr(&Expr::Var(t_var.clone()), &sorted)?;
                let t_min = t_vals.iter().cloned().fold(f64::INFINITY, f64::min);
                let t_max = t_vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let n = sorted.n_rows();

                self.ts_info.insert(df.clone(), t_var.clone());
                self.env.set(df, Value::DataFrame(Arc::new(sorted)))?;

                println!("tsset {df}");
                println!("  time variable : {t_var}  ({t_min} to {t_max})");
                println!("  n = {n}");
                println!();
            }

            // ── if / else ────────────────────────────────────────────────────
            Stmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let cond_val = self.eval_expr(cond)?;
                if value_as_bool(&cond_val) {
                    self.env.push_scope();
                    for s in then_body {
                        self.exec(s)?;
                    }
                    self.env.pop_scope();
                } else if let Some(else_stmts) = else_body {
                    self.env.push_scope();
                    for s in else_stmts {
                        self.exec(s)?;
                    }
                    self.env.pop_scope();
                }
            }

            Stmt::TryCatch {
                try_body,
                error_var,
                catch_body,
                finally_body,
            } => self.exec_try_catch(try_body, error_var, catch_body, finally_body)?,

            // ── for var in iter { ... } ───────────────────────────────────────
            Stmt::For {
                var,
                var2,
                iter,
                body,
            } => self.exec_for(var, var2.as_deref(), iter, body)?,

            // ── parallel for var in iter { ... } ──────────────────────────────
            Stmt::ParallelFor {
                var,
                var2,
                iter,
                body,
                threads,
            } => {
                let n_threads = match threads {
                    Some(e) => match self.eval_expr(e)? {
                        Value::Int(n) if n > 0 => Some(n as usize),
                        Value::Float(f) if f > 0.0 => Some(f as usize),
                        _ => None,
                    },
                    None => None,
                };
                let result = self.exec_parallel_for(var, var2.as_deref(), iter, body, n_threads)?;
                self.env.set(var, result)?;
            }

            // ── fn name(params) { body } ─────────────────────────────────────
            Stmt::Fn {
                name,
                params,
                defaults,
                doc,
                body,
            } => {
                self.env.set(
                    name,
                    Value::UserFn(Arc::new(UserFn {
                        params: params.clone(),
                        defaults: defaults.clone(),
                        doc: doc.clone(),
                        body: body.clone(),
                    })),
                )?;
            }

            // ── return [expr] ─────────────────────────────────────────────────
            Stmt::Return(expr) => {
                let val = match expr {
                    Some(e) => self.eval_expr(e)?,
                    None => Value::Nil,
                };
                self.return_value = Some(val);
                return Err(HayashiError::Return);
            }

            Stmt::Break => return Err(HayashiError::Break),
            Stmt::Continue => return Err(HayashiError::Continue),

            // ── while cond { ... } ───────────────────────────────────────────
            Stmt::While { cond, body } => 'outer: loop {
                let cond_val = self.eval_expr(cond)?;
                if !value_as_bool(&cond_val) {
                    break;
                }
                self.env.push_scope();
                for s in body {
                    match self.exec(s) {
                        Ok(()) => {}
                        Err(HayashiError::Break) => {
                            self.env.pop_scope();
                            break 'outer;
                        }
                        Err(HayashiError::Continue) => break,
                        Err(e) => {
                            self.env.pop_scope();
                            return Err(e);
                        }
                    }
                }
                self.env.pop_scope();
            },

            Stmt::Expr(expr) => {
                if let Expr::Pipe {
                    source,
                    expr: inner,
                } = expr
                {
                    let val = self.eval_expr(inner)?;
                    if let Expr::Var(name) = source.as_ref() {
                        self.env.set(name, val)?;
                    }
                    self.last_expr_value = Some(Value::Nil);
                } else {
                    let val = self.eval_expr(expr)?;
                    self.last_expr_value = Some(val.clone());
                    if self.auto_display && !matches!(val, Value::Nil) {
                        match &val {
                            Value::Str(v) => emitln!(self, "\"{v}\""),
                            _ => emitln!(self, "{val}"),
                        }
                    }
                }
            }

            Stmt::Block(stmts) => {
                self.env.push_scope();
                for s in stmts {
                    match self.exec(s) {
                        Ok(()) => {}
                        Err(e) => {
                            self.env.pop_scope();
                            return Err(e);
                        }
                    }
                }
                self.env.pop_scope();
            }

            Stmt::QuietlyOn => {
                self.env.set_quiet_mode(true);
            }

            Stmt::QuietlyOff => {
                self.env.set_quiet_mode(false);
            }
        }
        Ok(())
    }

    // ── input ────────────────────────────────────────────────────────────────

    fn exec_input(&mut self, alias: &str, headers: &[String], rows: &[Vec<f64>]) -> Result<()> {
        if headers.is_empty() {
            return Err(self.rt_err("input: no variables in header"));
        }
        if rows.is_empty() {
            return Err(self.rt_err("input: no data rows"));
        }
        let k = headers.len();
        for (i, row) in rows.iter().enumerate() {
            if row.len() != k {
                return Err(HayashiError::Runtime(format!(
                    "input: row {} has {} values, expected {} ({})",
                    i + 1,
                    row.len(),
                    k,
                    headers.join(", ")
                )));
            }
        }
        let n = rows.len();
        let mut col_map: indexmap::IndexMap<String, ndarray::Array1<f64>> =
            indexmap::IndexMap::new();
        for (j, name) in headers.iter().enumerate() {
            let col: ndarray::Array1<f64> =
                ndarray::Array1::from(rows.iter().map(|r| r[j]).collect::<Vec<_>>());
            col_map.insert(name.clone(), col);
        }
        let df = hay_data::DataFrame::new(col_map).map_err(|e| self.rt_err(e.to_string()))?;
        emitln!(
            self,
            "input → {alias} ({n} obs, {} vars: {})",
            k,
            headers.join(", ")
        );
        self.env.set(alias, Value::DataFrame(Arc::new(df)))?;
        Ok(())
    }

    fn parse_load_options(&mut self, opts: &[Opt]) -> Result<LoadOptions> {
        let mut opt_sheet: Option<String> = None;
        let mut opt_table: Option<String> = None;
        let mut opt_query: Option<String> = None;
        let mut opt_sep: Option<String> = None;
        let mut opt_columns: Option<Vec<String>> = None;
        let mut opt_where: Option<String> = None;
        let mut opt_types: Option<Vec<String>> = None;
        let mut opt_na: Option<Vec<String>> = None;
        let mut opt_encoding: Option<String> = None;
        for o in opts {
            if o.name == "columns" {
                opt_columns = Some(extract_column_names(&o.value)?);
                continue;
            }
            if o.name == "types" {
                opt_types = Some(extract_column_names(&o.value)?);
                continue;
            }
            if o.name == "na" {
                opt_na = Some(extract_column_names(&o.value)?);
                continue;
            }
            let val = match self.eval_expr(&o.value)? {
                Value::Str(s) => s,
                Value::Float(f) => format!("{f}"),
                Value::Int(i) => format!("{i}"),
                other => format!("{other}"),
            };
            match o.name.as_str() {
                "sheet" => opt_sheet = Some(val),
                "table" => opt_table = Some(val),
                "query" => opt_query = Some(val),
                "sep" | "delimiter" => opt_sep = Some(val),
                "where" => opt_where = Some(val),
                "encoding" => opt_encoding = Some(val),
                k => {
                    return Err(HayashiError::Runtime(format!(
                        "load: unknown option '{k}' — use: sheet, table, query, sep, columns, where, types, na, encoding"
                    )))
                }
            }
        }
        let predicate = match opt_where.as_deref() {
            Some(s) => Some(crate::lang::predicate::RowPredicate::parse(s)?),
            None => None,
        };
        Ok(LoadOptions {
            sheet: opt_sheet,
            table: opt_table,
            query: opt_query,
            sep: opt_sep,
            columns: opt_columns,
            predicate,
            types: opt_types,
            na: opt_na,
            encoding: opt_encoding,
        })
    }

    fn exec_load_odbc(&mut self, path_str: &str, alias: &str, options: &LoadOptions) -> Result<()> {
        #[cfg(feature = "odbc")]
        {
            let conn_str = &path_str["odbc://".len()..];
            let sql = if let Some(t) = &options.table {
                let cols = options
                    .columns
                    .as_deref()
                    .map(|c| c.join(", "))
                    .unwrap_or_else(|| "*".to_string());
                let mut s = format!("SELECT {cols} FROM \"{t}\"");
                if let Some(p) = &options.predicate {
                    s.push_str(&format!(" WHERE {}", p.to_sql()));
                }
                s
            } else {
                return Err(HayashiError::Runtime(
                    "load odbc: requires table= (with optional columns=/where=) or query=".into(),
                ));
            };
            let (df, n_rows) = crate::io::odbc::load_odbc(conn_str, &sql)?;
            emitln!(self, "Loaded ODBC → {alias} ({n_rows} rows)");
            self.env.set(alias, Value::DataFrame(Arc::new(df)))?;
            Ok(())
        }
        #[cfg(not(feature = "odbc"))]
        {
            let _ = (path_str, alias, options);
            Err(HayashiError::Runtime(
                "ODBC support not enabled. Rebuild with: cargo build --features odbc\n\
                 Requires: unixodbc (pacman -S unixodbc)"
                    .into(),
            ))
        }
    }

    fn exec_load_file(&mut self, path_str: &str, alias: &str, options: &LoadOptions) -> Result<()> {
        // ── File / URL ───────────────────────────────────────────
        #[cfg(feature = "network")]
        let _tmp;
        #[cfg(feature = "network")]
        let local_path: &str = if crate::io::fetch::is_url(path_str) {
            emitln!(self, "Downloading '{}'…", path_str);
            _tmp = crate::io::fetch::download_to_temp(path_str)?;
            _tmp.to_str()
                .ok_or_else(|| self.rt_err("temp path is not UTF-8"))?
        } else {
            path_str
        };
        #[cfg(not(feature = "network"))]
        let local_path: &str = path_str;

        let ext = local_path.rsplit('.').next().unwrap_or("").to_lowercase();

        let (df, n_rows) = self.load_from_extension(local_path, &ext, options)?;
        emitln!(self, "Loaded '{}' → {alias} ({} rows)", path_str, n_rows);
        self.env.set(alias, Value::DataFrame(Arc::new(df)))?;
        Ok(())
    }

    fn load_from_extension(
        &mut self,
        local_path: &str,
        ext: &str,
        options: &LoadOptions,
    ) -> Result<(DataFrame, usize)> {
        let opt_columns = options.columns.as_deref();
        let predicate = options.predicate.as_ref();

        if ext == "json" && (opt_columns.is_some() || predicate.is_some()) {
            return Err(HayashiError::Runtime(
                "load: columns=/where= not yet supported for JSON \
                 (use a different format or post-load filter/keep)"
                    .into(),
            ));
        }

        match ext {
            #[cfg(feature = "dta")]
            "dta" => crate::io::dta::load_dta(local_path, opt_columns, predicate),
            "xlsx" | "xls" | "ods" => crate::io::excel::load_excel(
                local_path,
                options.sheet.as_deref(),
                opt_columns,
                predicate,
            ),
            #[cfg(feature = "sqlite")]
            "sqlite" | "sqlite3" | "db" => crate::io::sqlite::load_sqlite(
                local_path,
                options.table.as_deref(),
                options.query.as_deref(),
                opt_columns,
                predicate,
            ),
            "json" => {
                let df =
                    DataFrame::from_json(local_path).map_err(|e| self.rt_err(e.to_string()))?;
                let n = df.n_rows();
                Ok((df, n))
            }
            "tsv" | "tab" => crate::io::dsv::load_dsv(
                local_path,
                b'\t',
                opt_columns,
                predicate,
                options.types.as_deref(),
                options.na.as_deref(),
            ),
            "parquet" | "pq" => {
                crate::io::parquet::load_parquet(local_path, opt_columns, predicate)
            }
            _ => {
                let delim = match options.sep.as_deref() {
                    Some("\\t") | Some("tab") => b'\t',
                    Some(s) if s.len() == 1 => s.as_bytes()[0],
                    Some(s) => {
                        return Err(HayashiError::Runtime(format!(
                            "load: sep must be a single character, got '{s}'"
                        )))
                    }
                    None => b',',
                };
                crate::io::dsv::load_dsv(
                    local_path,
                    delim,
                    opt_columns,
                    predicate,
                    options.types.as_deref(),
                    options.na.as_deref(),
                )
            }
        }
    }

    // ── load ─────────────────────────────────────────────────────────────────

    fn exec_load(&mut self, path: &Expr, alias: &str, opts: &[Opt]) -> Result<()> {
        let path_str = match self.eval_expr(path)? {
            Value::Str(s) => s,
            _ => return Err(self.type_err("load requires a string path")),
        };

        let options = self.parse_load_options(opts)?;

        if options.query.is_some() && (options.columns.is_some() || options.predicate.is_some()) {
            return Err(HayashiError::Runtime(
                "load: query= cannot be combined with columns= or where=".into(),
            ));
        }

        if let Some(conn_str) = path_str.strip_prefix("odbc://") {
            self.exec_load_odbc(conn_str, alias, &options)
        } else {
            self.exec_load_file(&path_str, alias, &options)
        }
    }

    // ── predict ──────────────────────────────────────────────────────────────

    #[cfg(feature = "ols")]
    fn predict_model_values(
        &self,
        model_val: &Value,
        kind: &str,
        df: &DataFrame,
        _varname: &str,
    ) -> Result<Vec<f64>> {
        // Canonical linear predictor: any ModelView whose variable names map
        // directly to DataFrame columns can produce xb/fitted/residuals without
        // a dedicated method.  Specific predictors (proba, count, hazard,
        // categorical expansions, etc.) fall through to the match below.
        if let Some(mv) = model_val.to_model_view() {
            let names_map_to_df = mv.variable_names.iter().all(|name| {
                matches!(
                    name.as_str(),
                    "_cons" | "const" | "Intercept" | "(Intercept)"
                ) || df.get_column(name).is_ok()
            });
            if !mv.variable_names.is_empty() && names_map_to_df {
                match kind {
                    "xb" | "fitted" | "linear" | "yhat" => {
                        let x = build_x_from_varnames(df, &mv.variable_names)?;
                        return Ok(x.dot(&mv.params).to_vec());
                    }
                    "residuals" | "resid" | "e" => {
                        if let Some(resid) = mv.residuals.as_ref() {
                            return Ok(resid.to_vec());
                        }
                    }
                    _ => {}
                }
            }
        }
        match (model_val, kind) {
            (Value::Model(m), k) if m.type_name() == "OrderedResult" => {
                Self::predict_ordered_generic(&m.to_model_view(), k, df)
            }
            (Value::Model(m), k) if m.type_name() == "ZeroInflatedResult" => {
                Self::predict_zero_inflated_generic(&m.to_model_view(), k, df)
            }
            (Value::Model(m), k) if m.type_name() == "BetaResult" => {
                Self::predict_beta_generic(&m.to_model_view(), k, df)
            }
            (Value::Model(m), k) if m.type_name() == "ThresholdResult" => Err(
                HayashiError::Runtime(format!(
                    "predict pthresh: kind '{k}' — use print() to see thresholds and coefficients"
                )),
            ),
            (Value::Model(m), _) if m.type_name() == "ConditionalResult" => {
                Self::unsupported_predict(
                    "clogit/cpoisson",
                    "fixed effects absorbed — unconditional prediction not available; use β̂ coefficients for odds ratios or marginal effects",
                )
            }
            (Value::Model(m), k) if m.type_name() == "RollingResult" => {
                Self::predict_rolling_generic(&m.to_model_view(), k)
            }
            (Value::Model(m), k) if m.type_name() == "RecursiveLSResult" => {
                Self::predict_recursive_generic(&m.to_model_view(), k)
            }
            (Value::Model(m), k) if m.type_name() == "CoxResult" => {
                Self::predict_cox_generic(&m.to_model_view(), k, df)
            }
            (Value::Model(m), k) if m.type_name() == "LowessResult" => {
                Self::predict_lowess_generic(&m.to_model_view(), k)
            }
            (Value::Model(m), k) if m.type_name() == "PcaResult" => {
                Self::predict_pca_generic(&m.to_model_view(), k)
            }
            (Value::Model(m), k) if m.type_name() == "DFMResult" => {
                Self::predict_dfm_generic(&m.to_model_view(), k)
            }
            (Value::Model(m), _) if m.type_name() == "MiceResult" => Self::unsupported_predict(
                "mice",
                "MICE returns multiple datasets; access via model pooling",
            ),
            (Value::Model(m), k) if m.type_name() == "MarkovSwitchingResult" => {
                Self::predict_markov_generic(&m.to_model_view(), k)
            }
            (Value::Model(m), k) if m.type_name() == "MSARResult" => {
                Self::predict_msar_generic(&m.to_model_view(), k)
            }
            (Value::Model(m), _) if m.type_name() == "VarmaResult" => Self::unsupported_predict(
                "varma",
                "multivariate prediction not supported as a column — use print() for diagnostics",
            ),
            (Value::Model(m), k) if m.type_name() == "EtsResult" => {
                Self::predict_ets_generic(&m.to_model_view(), k)
            }
            (Value::Model(m), k) if m.type_name() == "DecompResult" => {
                Self::predict_decomp_generic(&m.to_model_view(), k)
            }
            (Value::Model(m), k) if m.type_name() == "MstlResult" => {
                Self::predict_mstl_generic(&m.to_model_view(), k)
            }
            (Value::Model(m), k) if m.type_name() == "UCResult" => {
                Self::predict_ucm_generic(&m.to_model_view(), k)
            }
            (Value::Model(m), k) => m.predict(k, None),


            _ => Err(HayashiError::Type("predict: model type not supported".into())),
        }
    }

    fn predict_ordered_generic(
        view: &crate::lang::interpreter::model_view::ModelView,
        kind: &str,
        df: &DataFrame,
    ) -> Result<Vec<f64>> {
        let slope_names: Vec<String> = view
            .extras
            .get("slope_names")
            .and_then(|value| match value {
                Value::List(items) => Some(
                    items
                        .iter()
                        .filter_map(|item| match item {
                            Value::Str(name) => Some(name.clone()),
                            _ => None,
                        })
                        .collect(),
                ),
                _ => None,
            })
            .unwrap_or_else(|| view.variable_names.clone());
        let k_slopes = slope_names.len();
        let beta = view.params.slice(ndarray::s![..k_slopes]).to_owned();
        let cuts: Vec<f64> = match view.extras.get("thresholds") {
            Some(Value::List(items)) => items
                .iter()
                .filter_map(|item| match item {
                    Value::Float(v) => Some(*v),
                    Value::Int(v) => Some(*v as f64),
                    _ => None,
                })
                .collect(),
            _ => Vec::new(),
        };
        let n_categories = match view.extras.get("n_categories") {
            Some(Value::Int(value)) => *value as usize,
            Some(Value::Float(value)) => *value as usize,
            _ => cuts.len() + 1,
        };
        let model_name = match view.extras.get("model_name") {
            Some(Value::Str(name)) => name.clone(),
            _ => "Ordered".to_string(),
        };
        let is_logit = model_name.to_lowercase().contains("logit");
        let link_cdf = |u: f64| -> f64 {
            if is_logit {
                1.0 / (1.0 + (-u).exp())
            } else {
                norm_cdf(u)
            }
        };
        let x = build_x_from_varnames(df, &slope_names)?;
        let probs_row = |i: usize| -> Vec<f64> {
            let xb = x.row(i).dot(&beta);
            let mut probs = Vec::with_capacity(n_categories);
            let mut prev = 0.0;
            for cut in cuts.iter().take(n_categories.saturating_sub(1)) {
                let cur = link_cdf(cut - xb);
                probs.push((cur - prev).max(1e-15));
                prev = cur;
            }
            probs.push((1.0 - prev).max(1e-15));
            probs
        };
        match kind {
            "xb" => Ok(x.dot(&beta).to_vec()),
            "yhat" => Ok((0..x.nrows())
                .map(|i| {
                    let probs = probs_row(i);
                    let (cat, _) = probs
                        .iter()
                        .enumerate()
                        .max_by(|(_, a), (_, b)| nan_last_cmp(a, b))
                        .unwrap_or((0, &0.0));
                    (cat + 1) as f64
                })
                .collect()),
            s if s.starts_with("pr") && s.len() > 2 => {
                let cat: usize = s[2..].parse::<usize>().map_err(|_| {
                    HayashiError::Runtime(format!(
                        "predict Ordered: '{s}' — use prN where N is the category (1-indexed)"
                    ))
                })?;
                if cat == 0 || cat > n_categories {
                    return Err(HayashiError::Runtime(format!(
                        "predict Ordered: category {cat} out of range 1..{n_categories}"
                    )));
                }
                Ok((0..x.nrows()).map(|i| probs_row(i)[cat - 1]).collect())
            }
            "pr" => {
                let last = n_categories - 1;
                Ok((0..x.nrows()).map(|i| probs_row(i)[last]).collect())
            }
            k => Err(HayashiError::Runtime(format!(
                "predict Ordered: kind '{k}' unknown — use: pr, prN, yhat, xb"
            ))),
        }
    }
    fn predict_rolling_generic(
        view: &crate::lang::interpreter::model_view::ModelView,
        kind: &str,
    ) -> Result<Vec<f64>> {
        match kind {
            "residuals" | "resid" | "e" => {
                view.residuals.as_ref().map(|v| v.to_vec()).ok_or_else(|| {
                    HayashiError::Runtime("predict RollingOLS: residuals unavailable".into())
                })
            }
            k => Err(HayashiError::Runtime(format!(
                "predict RollingOLS: kind '{k}' unknown — use: residuals"
            ))),
        }
    }

    fn predict_recursive_generic(
        view: &crate::lang::interpreter::model_view::ModelView,
        kind: &str,
    ) -> Result<Vec<f64>> {
        match kind {
            "residuals" | "resid" | "e" => {
                view.residuals.as_ref().map(|v| v.to_vec()).ok_or_else(|| {
                    HayashiError::Runtime("predict RecursiveLS: residuals unavailable".into())
                })
            }
            "cusum" => Self::extra_f64_vec(view, "cusum").ok_or_else(|| {
                HayashiError::Runtime("predict RecursiveLS: cusum unavailable".into())
            }),
            "cusum_sq" => Self::extra_f64_vec(view, "cusum_squares").ok_or_else(|| {
                HayashiError::Runtime("predict RecursiveLS: cusum_sq unavailable".into())
            }),
            k => Err(HayashiError::Runtime(format!(
                "predict RecursiveLS: kind '{k}' unknown — use: residuals, cusum, cusum_sq"
            ))),
        }
    }

    fn predict_cox_generic(
        view: &crate::lang::interpreter::model_view::ModelView,
        kind: &str,
        df: &DataFrame,
    ) -> Result<Vec<f64>> {
        let x = build_x_from_varnames(df, &view.variable_names)?;
        match kind {
            "loghr" | "xb" => Ok(x.dot(&view.params).to_vec()),
            "hr" | "hazard" => Ok(x.dot(&view.params).mapv(f64::exp).to_vec()),
            k => Err(HayashiError::Runtime(format!(
                "predict Cox: kind '{k}' unknown — use: loghr, hr"
            ))),
        }
    }

    fn predict_lowess_generic(
        view: &crate::lang::interpreter::model_view::ModelView,
        kind: &str,
    ) -> Result<Vec<f64>> {
        match kind {
            "smoothed" | "yhat" | "fitted" => Self::extra_f64_vec(view, "smoothed")
                .or_else(|| view.fitted_values.as_ref().map(|v| v.to_vec()))
                .ok_or_else(|| {
                    HayashiError::Runtime("predict LOWESS: smoothed values unavailable".into())
                }),
            "residuals" | "resid" | "e" => {
                view.residuals.as_ref().map(|v| v.to_vec()).ok_or_else(|| {
                    HayashiError::Runtime("predict LOWESS: residuals unavailable".into())
                })
            }
            k => Err(HayashiError::Runtime(format!(
                "predict LOWESS: kind '{k}' unknown — use: smoothed, residuals"
            ))),
        }
    }

    #[allow(clippy::needless_range_loop)]
    fn predict_dfm_generic(
        view: &crate::lang::interpreter::model_view::ModelView,
        kind: &str,
    ) -> Result<Vec<f64>> {
        let n_factors = match view.fit.get("n_factors") {
            Some(Value::Int(value)) => *value as usize,
            Some(Value::Float(value)) => *value as usize,
            _ => 0,
        };
        if let Some(rest) = kind.strip_prefix('f') {
            let idx = rest
                .parse::<usize>()
                .map(|n| n.saturating_sub(1))
                .unwrap_or(0);
            if idx >= n_factors {
                return Err(HayashiError::Runtime(format!(
                    "predict dfm: factor f{} does not exist — model has {} factors",
                    idx + 1,
                    n_factors
                )));
            }
            let column = match view.extras.get("factors") {
                Some(Value::List(columns)) => columns.get(idx),
                _ => None,
            };
            let values = match column {
                Some(Value::Series(series)) => series
                    .values
                    .iter()
                    .map(|value| match value {
                        Value::Float(v) => Some(*v),
                        Value::Int(v) => Some(*v as f64),
                        _ => None,
                    })
                    .collect::<Option<Vec<_>>>(),
                Some(Value::List(items)) => items
                    .iter()
                    .map(|value| match value {
                        Value::Float(v) => Some(*v),
                        Value::Int(v) => Some(*v as f64),
                        _ => None,
                    })
                    .collect::<Option<Vec<_>>>(),
                _ => None,
            };
            values.ok_or_else(|| {
                HayashiError::Runtime(format!("predict dfm: factor f{} is not available", idx + 1))
            })
        } else {
            Err(HayashiError::Runtime(format!(
                "predict dfm: kind '{kind}' unknown — use: f1, f2, ... (1-based index of latent factor)"
            )))
        }
    }

    fn predict_pca_generic(
        view: &crate::lang::interpreter::model_view::ModelView,
        kind: &str,
    ) -> Result<Vec<f64>> {
        if kind.starts_with("pc") && kind.len() > 2 {
            let n_components = match view.fit.get("n_components") {
                Some(Value::Int(value)) => *value as usize,
                Some(Value::Float(value)) => *value as usize,
                _ => 0,
            };
            let comp: usize = kind[2..].parse::<usize>().map_err(|_| {
                HayashiError::Runtime(format!(
                    "predict PCA: '{kind}' invalid — use pcN where N=1..{n_components}"
                ))
            })?;
            if comp == 0 || comp > n_components {
                return Err(HayashiError::Runtime(format!(
                    "predict PCA: component {comp} out of range 1..{n_components}"
                )));
            }
            let column = match view.extras.get("scores") {
                Some(Value::List(columns)) => columns.get(comp - 1),
                _ => None,
            };
            let values = match column {
                Some(Value::Series(series)) => series
                    .values
                    .iter()
                    .map(|value| match value {
                        Value::Float(v) => Some(*v),
                        Value::Int(v) => Some(*v as f64),
                        _ => None,
                    })
                    .collect::<Option<Vec<_>>>(),
                Some(Value::List(items)) => items
                    .iter()
                    .map(|value| match value {
                        Value::Float(v) => Some(*v),
                        Value::Int(v) => Some(*v as f64),
                        _ => None,
                    })
                    .collect::<Option<Vec<_>>>(),
                _ => None,
            };
            values.ok_or_else(|| {
                HayashiError::Runtime(format!(
                    "predict PCA: scores for component {comp} are not available"
                ))
            })
        } else {
            let n_components = match view.fit.get("n_components") {
                Some(Value::Int(value)) => *value as usize,
                Some(Value::Float(value)) => *value as usize,
                _ => 0,
            };
            Err(HayashiError::Runtime(format!(
                "predict PCA: kind '{kind}' unknown — use: pc1, pc2, ..., pc{n_components}"
            )))
        }
    }
    #[allow(clippy::needless_range_loop)]
    fn predict_markov_generic(
        view: &crate::lang::interpreter::model_view::ModelView,
        kind: &str,
    ) -> Result<Vec<f64>> {
        let n_regimes = match view.extras.get("n_regimes") {
            Some(Value::Int(value)) => *value as usize,
            Some(Value::Float(value)) => *value as usize,
            _ => 0,
        };
        let regime_col = |idx: usize| -> Option<Vec<f64>> {
            Self::extra_f64_vec(view, &format!("smoothed_regime_{idx}"))
        };
        match kind {
            "smoothed" | "regime" | "state" => {
                let mut cols = Vec::with_capacity(n_regimes);
                for idx in 0..n_regimes {
                    cols.push(regime_col(idx).ok_or_else(|| {
                        HayashiError::Runtime(
                            "predict MarkovSwitching: smoothed probabilities unavailable".into(),
                        )
                    })?);
                }
                let len = cols.first().map(|c| c.len()).unwrap_or(0);
                let mut out = Vec::with_capacity(len);
                for t in 0..len {
                    let (best, _) = (0..n_regimes)
                        .map(|j| (j, cols[j][t]))
                        .max_by(|(_, a), (_, b)| nan_last_cmp(a, b))
                        .unwrap_or((0, 0.0));
                    out.push((best + 1) as f64);
                }
                Ok(out)
            }
            s if s.starts_with("regime") && s.len() > 6 => {
                let idx: usize = s[6..].parse::<usize>().map_err(|_| {
                    HayashiError::Runtime(format!(
                        "predict MarkovSwitching: '{s}' invalid — use regimeN where N=1..{n_regimes}"
                    ))
                })?;
                if idx == 0 || idx > n_regimes {
                    return Err(HayashiError::Runtime(format!(
                        "predict MarkovSwitching: regime {idx} out of range 1..{n_regimes}"
                    )));
                }
                regime_col(idx - 1).ok_or_else(|| {
                    HayashiError::Runtime(
                        "predict MarkovSwitching: smoothed probabilities unavailable".into(),
                    )
                })
            }
            k => Err(HayashiError::Runtime(format!(
                "predict MarkovSwitching: kind '{k}' unknown — use: regime, regime1, regime2, ..."
            ))),
        }
    }

    #[allow(clippy::needless_range_loop)]
    fn predict_msar_generic(
        view: &crate::lang::interpreter::model_view::ModelView,
        kind: &str,
    ) -> Result<Vec<f64>> {
        let k_regimes = match view.extras.get("k_regimes") {
            Some(Value::Int(value)) => *value as usize,
            Some(Value::Float(value)) => *value as usize,
            _ => 0,
        };
        let regime_col = |idx: usize| -> Option<Vec<f64>> {
            Self::extra_f64_vec(view, &format!("smoothed_regime_{idx}"))
        };
        match kind {
            "regime" | "state" => {
                let mut cols = Vec::with_capacity(k_regimes);
                for idx in 0..k_regimes {
                    cols.push(regime_col(idx).ok_or_else(|| {
                        HayashiError::Runtime(
                            "predict msauto: smoothed probabilities unavailable".into(),
                        )
                    })?);
                }
                let len = cols.first().map(|c| c.len()).unwrap_or(0);
                let mut out = Vec::with_capacity(len);
                for t in 0..len {
                    let (best, _) = (0..k_regimes)
                        .map(|j| (j, cols[j][t]))
                        .max_by(|(_, a), (_, b)| nan_last_cmp(a, b))
                        .unwrap_or((0, 0.0));
                    out.push((best + 1) as f64);
                }
                Ok(out)
            }
            s if s.starts_with("regime") && s.len() > 6 => {
                let idx = s["regime".len()..]
                    .parse::<usize>()
                    .map(|n| n.saturating_sub(1))
                    .unwrap_or(0);
                if idx >= k_regimes {
                    return Err(HayashiError::Runtime(format!(
                        "predict msauto: regime{} out of range 1..{}",
                        idx + 1,
                        k_regimes
                    )));
                }
                regime_col(idx).ok_or_else(|| {
                    HayashiError::Runtime(
                        "predict msauto: smoothed probabilities unavailable".into(),
                    )
                })
            }
            k => Err(HayashiError::Runtime(format!(
                "predict msauto: kind '{k}' unknown — use: regime, regime1, regime2, ..."
            ))),
        }
    }

    fn extra_f64_vec(
        view: &crate::lang::interpreter::model_view::ModelView,
        key: &str,
    ) -> Option<Vec<f64>> {
        match view.extras.get(key) {
            Some(Value::List(items)) => items
                .iter()
                .map(|item| match item {
                    Value::Float(v) => Some(*v),
                    Value::Int(v) => Some(*v as f64),
                    _ => None,
                })
                .collect(),
            _ => None,
        }
    }

    fn predict_ets_generic(
        view: &crate::lang::interpreter::model_view::ModelView,
        kind: &str,
    ) -> Result<Vec<f64>> {
        match kind {
            "fitted" | "yhat" | "xb" => {
                view.fitted_values
                    .as_ref()
                    .map(|v| v.to_vec())
                    .ok_or_else(|| {
                        HayashiError::Runtime("predict ets: fitted values unavailable".into())
                    })
            }
            "residuals" | "resid" | "e" => {
                view.residuals.as_ref().map(|v| v.to_vec()).ok_or_else(|| {
                    HayashiError::Runtime("predict ets: residuals unavailable".into())
                })
            }
            "level" | "trend" | "seasonal" => Self::extra_f64_vec(view, kind)
                .ok_or_else(|| HayashiError::Runtime(format!("predict ets: '{kind}' unavailable"))),
            k => Err(HayashiError::Runtime(format!(
                "predict ets: kind '{k}' unknown — use: fitted, residuals, level, trend, seasonal"
            ))),
        }
    }

    fn predict_decomp_generic(
        view: &crate::lang::interpreter::model_view::ModelView,
        kind: &str,
    ) -> Result<Vec<f64>> {
        match kind {
            "trend" | "seasonal" => Self::extra_f64_vec(view, kind).ok_or_else(|| {
                HayashiError::Runtime(format!("predict decompose: '{kind}' unavailable"))
            }),
            "residual" | "resid" | "e" => {
                view.residuals.as_ref().map(|v| v.to_vec()).ok_or_else(|| {
                    HayashiError::Runtime("predict decompose: residual unavailable".into())
                })
            }
            "observed" | "fitted" => Self::extra_f64_vec(view, "observed")
                .or_else(|| view.fitted_values.as_ref().map(|v| v.to_vec()))
                .ok_or_else(|| {
                    HayashiError::Runtime("predict decompose: observed unavailable".into())
                }),
            k => Err(HayashiError::Runtime(format!(
                "predict decompose: kind '{k}' unknown — use: trend, seasonal, residual, observed"
            ))),
        }
    }

    fn predict_mstl_generic(
        view: &crate::lang::interpreter::model_view::ModelView,
        kind: &str,
    ) -> Result<Vec<f64>> {
        match kind {
            "trend" => Self::extra_f64_vec(view, "trend")
                .ok_or_else(|| HayashiError::Runtime("predict mstl: trend unavailable".into())),
            "resid" | "residual" | "e" => view
                .residuals
                .as_ref()
                .map(|v| v.to_vec())
                .or_else(|| Self::extra_f64_vec(view, "resid"))
                .ok_or_else(|| HayashiError::Runtime("predict mstl: residual unavailable".into())),
            s if s.starts_with("seasonal") => {
                let idx = if s == "seasonal" {
                    0usize
                } else {
                    s["seasonal".len()..]
                        .parse::<usize>()
                        .map(|n| n.saturating_sub(1))
                        .unwrap_or(0)
                };
                Self::extra_f64_vec(view, &format!("seasonal_idx_{idx}")).ok_or_else(|| {
                    HayashiError::Runtime(format!(
                        "predict mstl: seasonal{} component does not exist",
                        idx + 1
                    ))
                })
            }
            k => Err(HayashiError::Runtime(format!(
                "predict mstl: kind '{k}' unknown — use: trend, resid, seasonal, seasonal1, seasonal2, ..."
            ))),
        }
    }

    fn predict_ucm_generic(
        view: &crate::lang::interpreter::model_view::ModelView,
        kind: &str,
    ) -> Result<Vec<f64>> {
        let missing = || {
            let n = view.n_obs().unwrap_or(0);
            vec![f64::NAN; n]
        };
        match kind {
            "level" => Ok(Self::extra_f64_vec(view, "level").unwrap_or_else(missing)),
            "trend" => Ok(Self::extra_f64_vec(view, "trend").unwrap_or_else(missing)),
            "seasonal" => Ok(Self::extra_f64_vec(view, "seasonal").unwrap_or_else(missing)),
            "residuals" | "resid" | "e" => {
                view.residuals.as_ref().map(|v| v.to_vec()).ok_or_else(|| {
                    HayashiError::Runtime("predict ucm: residuals unavailable".into())
                })
            }
            k => Err(HayashiError::Runtime(format!(
                "predict ucm: kind '{k}' unknown — use: level, trend, seasonal, residuals"
            ))),
        }
    }

    fn predict_beta_generic(
        view: &crate::lang::interpreter::model_view::ModelView,
        kind: &str,
        df: &DataFrame,
    ) -> Result<Vec<f64>> {
        let x = build_x_from_varnames(df, &view.variable_names)?;
        match kind {
            "pr" | "mu" | "fitted" => {
                let eta = x.dot(&view.params);
                let link = match view.extras.get("link") {
                    Some(Value::Str(name)) => name.as_str(),
                    _ => "logit",
                };
                Ok(eta
                    .iter()
                    .map(|&value| match link {
                        "probit" => norm_cdf(value),
                        "cloglog" => 1.0 - (-value.exp()).exp(),
                        _ => 1.0 / (1.0 + (-value).exp()),
                    })
                    .collect())
            }
            "xb" => Ok(x.dot(&view.params).to_vec()),
            k => Err(HayashiError::Runtime(format!(
                "predict BetaReg: kind '{k}' unknown — use: pr, xb"
            ))),
        }
    }

    fn predict_zero_inflated_generic(
        view: &crate::lang::interpreter::model_view::ModelView,
        kind: &str,
        df: &DataFrame,
    ) -> Result<Vec<f64>> {
        let list_strings = |key: &str| -> Option<Vec<String>> {
            match view.extras.get(key) {
                Some(Value::List(items)) => Some(
                    items
                        .iter()
                        .filter_map(|item| match item {
                            Value::Str(name) => Some(name.clone()),
                            _ => None,
                        })
                        .collect(),
                ),
                _ => None,
            }
        };
        let list_f64 = |key: &str| -> Vec<f64> {
            match view.extras.get(key) {
                Some(Value::List(items)) => items
                    .iter()
                    .filter_map(|item| match item {
                        Value::Float(value) => Some(*value),
                        Value::Int(value) => Some(*value as f64),
                        _ => None,
                    })
                    .collect(),
                _ => Vec::new(),
            }
        };
        let count_names = list_strings("count_names").unwrap_or_default();
        let inflate_names = list_strings("inflate_names").unwrap_or_else(|| count_names.clone());
        let count_params = list_f64("count_params");
        let inflate_params = list_f64("inflate_params");
        let x_count = build_x_from_varnames(df, &count_names)?;
        let x_inflate = build_x_from_varnames(df, &inflate_names)?;
        let mu = x_count.dot(&Array1::from(count_params)).mapv(f64::exp);
        let pi = x_inflate
            .dot(&Array1::from(inflate_params))
            .mapv(|v| 1.0 / (1.0 + (-v).exp()));
        match kind {
            "count" | "mu" | "fitted" => Ok(((1.0 - &pi) * mu).to_vec()),
            "pr0" => {
                let alpha = match view.fit.get("alpha") {
                    Some(Value::Float(value)) => Some(*value),
                    Some(Value::Int(value)) => Some(*value as f64),
                    _ => None,
                };
                let n = mu.len();
                let mut out = Vec::with_capacity(n);
                for i in 0..n {
                    let f0 = match alpha {
                        Some(alpha) if alpha > 0.0 => {
                            let r = 1.0 / alpha;
                            (r / (r + mu[i])).powf(r)
                        }
                        _ => (-mu[i]).exp(),
                    };
                    out.push(pi[i] + (1.0 - pi[i]) * f0);
                }
                Ok(out)
            }
            k => Err(HayashiError::Runtime(format!(
                "predict ZIP/ZINB: kind '{k}' unknown — use: count, pr0"
            ))),
        }
    }
    #[cfg(feature = "timeseries")]
    fn unsupported_predict(model: &str, detail: &str) -> Result<Vec<f64>> {
        Err(HayashiError::Runtime(format!("predict {model}: {detail}")))
    }

    #[cfg(feature = "ols")]
    fn exec_predict(&mut self, df: &str, varname: &str, model: &Expr, kind: &Expr) -> Result<()> {
        let mut df_val = match self.env.get(df) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => return Err(self.rt_err(format!("'{df}' is not a DataFrame"))),
        };
        let model_val = self.eval_expr(model)?;
        let kind_str = match self.eval_expr(kind)? {
            Value::Str(s) => s,
            other => {
                return Err(HayashiError::Type(format!(
                    "predict kind must be a string, got {other}"
                )))
            }
        };

        let vals = self.predict_model_values(&model_val, &kind_str, &df_val, varname)?;

        let arr = ndarray::Array1::from(vals);
        Arc::make_mut(&mut df_val)
            .insert(varname.to_string(), arr)
            .map_err(|e: hay_data::DataError| self.rt_err(e.to_string()))?;
        println!(
            "({} obs)  {df}.{varname} ({kind_str}) predicted",
            df_val.n_rows()
        );
        self.env.set(df, Value::DataFrame(df_val))?;
        Ok(())
    }

    // ── replace ──────────────────────────────────────────────────────────────

    fn exec_replace(
        &mut self,
        df: &str,
        varname: &str,
        expr: &Expr,
        cond: Option<&Expr>,
    ) -> Result<()> {
        let mut df_val = match self.env.get(df) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => return Err(self.rt_err(format!("'{df}' is not a DataFrame"))),
        };
        let new_vals = self.eval_col_expr(expr, &df_val)?;

        let final_vals: Vec<f64> = if let Some(cond_expr) = cond {
            let mask = self.eval_col_expr(cond_expr, &df_val)?;
            use hay_data::Column;
            let old_vals: Vec<f64> = match df_val.get_column(varname) {
                Ok(Column::Float(arr)) => arr.to_vec(),
                Ok(Column::Int(arr)) => arr.iter().map(|&v| v as f64).collect(),
                _ => vec![f64::NAN; new_vals.len()],
            };
            let n_replaced = mask.iter().filter(|&&m| m != 0.0).count();
            println!("({n_replaced} real changes made)");
            mask.into_iter()
                .zip(old_vals)
                .zip(new_vals)
                .map(|((m, old), new)| if m != 0.0 { new } else { old })
                .collect()
        } else {
            let n = new_vals.len();
            println!("({n} real changes made)");
            new_vals
        };

        let arr = ndarray::Array1::from(final_vals);
        Arc::make_mut(&mut df_val)
            .insert(varname.to_string(), arr)
            .map_err(|e: hay_data::DataError| self.rt_err(e.to_string()))?;
        self.env.set(df, Value::DataFrame(df_val))?;
        Ok(())
    }

    // ── export ───────────────────────────────────────────────────────────────

    fn exec_export(&mut self, value: &Expr, fmt: &Expr, path: &Expr, append: &Expr) -> Result<()> {
        let val = self.eval_expr(value)?;
        let fmt_str = match self.eval_expr(fmt)? {
            Value::Str(s) => s,
            other => {
                return Err(HayashiError::Type(format!(
                    "export format must be a string, got {other}"
                )))
            }
        };
        let path_str = match self.eval_expr(path)? {
            Value::Str(s) => s,
            _ => return Err(self.type_err("export path must be a string")),
        };
        let append_bool = match self.eval_expr(append)? {
            Value::Bool(b) => b,
            other => {
                return Err(HayashiError::Type(format!(
                    "export append must be a boolean, got {other}"
                )))
            }
        };

        let ext = path_str.rsplit('.').next().unwrap_or("").to_lowercase();
        let fmt_lower = fmt_str.to_lowercase();
        let effective_fmt = if fmt_lower == "auto" {
            ext.as_str()
        } else {
            fmt_lower.as_str()
        };

        match (&val, effective_fmt) {
            // ── DataFrame ─────────────────────────────────────────────
            (Value::DataFrame(df), "csv" | "delimited") => {
                df.to_csv_with_append(&path_str, append_bool)
                    .map_err(|e| self.rt_err(e.to_string()))?;
                let mode = if append_bool { "appended to" } else { "exported to" };
                println!("DataFrame {} '{path_str}' ({} rows)", mode, df.n_rows());
            }
            (Value::DataFrame(df), "json") => {
                if append_bool {
                    // Para JSON append, precisamos ler o arquivo existente, mesclar e escrever de volta
                    let existing_data = if std::path::Path::new(&path_str).exists() {
                        let existing_content = std::fs::read_to_string(&path_str)
                            .map_err(|e| HayashiError::Io(e.to_string()))?;
                        Some(serde_json::from_str::<serde_json::Value>(&existing_content)
                            .map_err(|e| HayashiError::Runtime(format!("JSON parse error: {e}")))?)
                    } else {
                        None
                    };

                    // Converter DataFrame atual para JSON
                    let mut temp: Vec<(usize, usize)> = Vec::new();
                    let new_data = crate::lang::plugin::value_to_json(&Value::DataFrame(df.clone()), false, &mut temp);

                    // Mesclar dados
                    let merged_data = if let Some(mut existing) = existing_data {
                        if let serde_json::Value::Object(ref mut map) = existing {
                            if let serde_json::Value::Object(new_map) = new_data {
                                for (key, value) in new_map {
                                    map.insert(key, value);
                                }
                            }
                        }
                        existing
                    } else {
                        new_data
                    };

                    let content = serde_json::to_string_pretty(&merged_data)
                        .map_err(|e| self.rt_err(e.to_string()))?;
                    std::fs::write(&path_str, content).map_err(|e| HayashiError::Io(e.to_string()))?;
                    println!("DataFrame appended to '{path_str}' ({} rows)", df.n_rows());
                } else {
                    df.to_json(&path_str)
                        .map_err(|e| self.rt_err(e.to_string()))?;
                    if path_str.contains("stdout") {
                        std::fs::write(&path_str, b"\n")
                            .map_err(|e| HayashiError::Io(e.to_string()))?;
                    } else {
                        println!("DataFrame exported to '{path_str}' ({} rows)", df.n_rows());
                    }
                }
            }
            (Value::Dict(_) | Value::List(_) | Value::Series(_) | Value::DiagResult(_) | Value::ModelResult { .. }, "json") => {
                let mut temp: Vec<(usize, usize)> = Vec::new();
                let json_val = crate::lang::plugin::value_to_json(&val, false, &mut temp);
                let mut content = serde_json::to_string_pretty(&json_val)
                    .map_err(|e| self.rt_err(e.to_string()))?;
                content.push('\n');
                std::fs::write(&path_str, content).map_err(|e| HayashiError::Io(e.to_string()))?;
                if !path_str.contains("stdout") {
                    println!("Exported value → '{path_str}'");
                }
            }
            (Value::DataFrame(df), "tsv" | "tab") => {
                crate::io::dsv::write_dsv_with_append(df, &path_str, b'\t', append_bool)?;
                let mode = if append_bool { "appended to" } else { "exported to" };
                println!("DataFrame {} '{path_str}' ({} rows)", mode, df.n_rows());
            }
            (Value::DataFrame(df), "xlsx" | "xls") => {
                crate::io::excel::write_excel_with_append(df, &path_str, append_bool)?;
                let mode = if append_bool { "appended to" } else { "exported to" };
                println!("DataFrame {} '{path_str}' ({} rows)", mode, df.n_rows());
            }
            (Value::DataFrame(_df), "sqlite" | "sqlite3" | "db") => {
                #[cfg(feature = "sqlite")]
                {
                    crate::io::sqlite::write_sqlite_with_append(_df, &path_str, "data", append_bool)?;
                    let mode = if append_bool { "appended to" } else { "exported to" };
                    println!("DataFrame {} '{path_str}' ({} rows)", mode, _df.n_rows());
                }
                #[cfg(not(feature = "sqlite"))]
                return Err(self.rt_err("SQLite export requires 'sqlite' feature"));
            }
            (Value::DataFrame(df), "parquet" | "pq") => {
                if append_bool {
                    return Err(self.rt_err("Parquet format does not support append mode - use CSV/TSV/SQLite/JSON/Excel for append operations"));
                }
                crate::io::parquet::write_parquet(df, &path_str)?;
                println!("DataFrame exported to '{path_str}' ({} rows)", df.n_rows());
            }

            // ── OLS / Model → CSV / LaTeX / HTML ──────────────────────────────
            (Value::Model(m), "csv") => {
                if append_bool {
                    return Err(self.rt_err("Model result export does not support append mode - use DataFrame export for append operations"));
                }
                let mv = m.to_model_view();
                let content = mv.to_csv();
                std::fs::write(&path_str, &content).map_err(|e| HayashiError::Io(e.to_string()))?;
                println!("Exported {} → '{path_str}'", mv.type_name);
            }
            (Value::Model(m), "latex" | "tex") => {
                if append_bool {
                    return Err(self.rt_err("Model result export does not support append mode - use DataFrame export for append operations"));
                }
                let mv = m.to_model_view();
                let content = mv.to_latex();
                let label = if mv.type_name == "OlsResult" {
                    "OLS".to_string()
                } else {
                    mv.type_name.clone()
                };
                std::fs::write(&path_str, &content).map_err(|e| HayashiError::Io(e.to_string()))?;
                println!("Exported {label} → '{path_str}'");
            }
            (Value::Model(m), "html" | "htm") => {
                if append_bool {
                    return Err(self.rt_err("Model result export does not support append mode - use DataFrame export for append operations"));
                }
                let mv = m.to_model_view();
                let content = mv.to_html();
                let label = if mv.type_name == "OlsResult" {
                    "OLS".to_string()
                } else {
                    mv.type_name.clone()
                };
                std::fs::write(&path_str, &content).map_err(|e| HayashiError::Io(e.to_string()))?;
                println!("Exported {label} → '{path_str}'");
            }

            // ── Any model result → TXT via Display ─────────────────────────
            (_, "txt" | "text") => {
                if append_bool {
                    return Err(self.rt_err("Model result export does not support append mode - use DataFrame export for append operations"));
                }
                std::fs::write(&path_str, format!("{val}"))
                    .map_err(|e| HayashiError::Io(e.to_string()))?;
                let label = if let Some(mv) = val.to_model_view() {
                    match mv.type_name.as_str() {
                        "PanelResult" => "FE results",
                        "ReResult" => "RE results",
                        "BinaryResult" => "logit/probit results",
                        "IvResult" => "IV results",
                        _ => "results",
                    }
                } else {
                    "results"
                };
                println!("Exported {label} → '{path_str}'");
            }

            // ── Model results → CSV / LaTeX / HTML via ModelView ────────────
            (_, fmt @ ("csv" | "latex" | "tex" | "html" | "htm")) => {
                if append_bool {
                    return Err(self.rt_err("Model result export does not support append mode - use DataFrame export for append operations"));
                }
                if let Some(mv) = val.to_model_view() {
                    let content = match fmt {
                        "csv" => mv.to_csv(),
                        "latex" | "tex" => mv.to_latex(),
                        "html" | "htm" => mv.to_html(),
                        _ => unreachable!(),
                    };
                    std::fs::write(&path_str, content)
                        .map_err(|e| HayashiError::Io(e.to_string()))?;
                    let label = match mv.type_name.as_str() {
                        "PanelResult" => "FE results".to_string(),
                        "ReResult" => "RE results".to_string(),
                        "BinaryResult" => "logit/probit results".to_string(),
                        "IvResult" => "IV results".to_string(),
                        other => format!("{other} results"),
                    };
                    println!("Exported {label} → '{path_str}'");
                } else {
                    return Err(HayashiError::Runtime(
                        "export: value is not an exportable model result".to_string(),
                    ));
                }
            }

            (_, fmt) => {
                return Err(HayashiError::Runtime(format!(
                    "unsupported export format '{fmt}' for this value type\n\
                 DataFrame → csv, json, tsv, xlsx, sqlite, parquet (append: csv, tsv, json, xlsx, sqlite)\n\
                 Models    → csv, latex, html, txt (append not supported)"
                )))
            }
        }
        Ok(())
    }

    // ── try/catch/finally ────────────────────────────────────────────────────

    fn exec_try_catch(
        &mut self,
        try_body: &[Spanned],
        error_var: &str,
        catch_body: &[Spanned],
        finally_body: &[Spanned],
    ) -> Result<()> {
        let run_block = |this: &mut Self, body: &[Spanned]| -> Result<()> {
            for s in body {
                this.exec(s)?;
            }
            Ok(())
        };

        self.env.push_scope();
        let mut try_result = Ok(());
        let mut caught: Option<ErrorValue> = None;
        for s in try_body {
            match self.exec(s) {
                Ok(()) => {}
                Err(HayashiError::Return | HayashiError::Break | HayashiError::Continue) => {
                    try_result = Err(HayashiError::Return);
                    break;
                }
                Err(e) => {
                    caught = Some(ErrorValue::from_hayashi_error(&e, self.current_line));
                    break;
                }
            }
        }
        self.env.pop_scope();

        if let Some(err) = caught {
            self.env.push_scope();
            let catch_result = (|| -> Result<()> {
                self.env.declare(error_var, Value::Error(Arc::new(err)))?;
                run_block(self, catch_body)
            })();
            self.env.pop_scope();
            if catch_result.is_err() {
                try_result = catch_result;
            }
        }

        if !finally_body.is_empty() {
            self.env.push_scope();
            let finally_result = run_block(self, finally_body);
            self.env.pop_scope();
            if finally_result.is_err() {
                try_result = finally_result;
            }
        }

        try_result
    }

    // ── for ──────────────────────────────────────────────────────────────────

    fn exec_for(
        &mut self,
        var: &str,
        var2: Option<&str>,
        iter: &ForIter,
        body: &[Spanned],
    ) -> Result<()> {
        macro_rules! run_body {
            () => {{
                let mut do_break = false;
                self.env.push_scope();
                for s in body {
                    match self.exec(s) {
                        Ok(()) => {}
                        Err(HayashiError::Continue) => break,
                        Err(HayashiError::Break) => {
                            do_break = true;
                            break;
                        }
                        Err(e) => {
                            self.env.pop_scope();
                            return Err(e);
                        }
                    }
                }
                self.env.pop_scope();
                do_break
            }};
        }

        match iter {
            ForIter::Range(start_expr, end_expr) => {
                let start = match self.eval_expr(start_expr)? {
                    Value::Int(i) => i,
                    Value::Float(f) => f as i64,
                    v => {
                        return Err(HayashiError::Type(format!(
                            "for: range start must be integer, not {v}"
                        )))
                    }
                };
                let end = match self.eval_expr(end_expr)? {
                    Value::Int(i) => i,
                    Value::Float(f) => f as i64,
                    v => {
                        return Err(HayashiError::Type(format!(
                            "for: range end must be integer, not {v}"
                        )))
                    }
                };
                let step: i64 = if start <= end { 1 } else { -1 };
                let mut cur = start;
                while if step > 0 { cur < end } else { cur > end } {
                    self.env.set(var, Value::Int(cur))?;
                    if run_body!() {
                        break;
                    }
                    cur += step;
                }
            }
            ForIter::RangeInclusive(start_expr, end_expr) => {
                let start = match self.eval_expr(start_expr)? {
                    Value::Int(i) => i,
                    Value::Float(f) => f as i64,
                    v => {
                        return Err(HayashiError::Type(format!(
                            "for: range start must be integer, not {v}"
                        )))
                    }
                };
                let end = match self.eval_expr(end_expr)? {
                    Value::Int(i) => i,
                    Value::Float(f) => f as i64,
                    v => {
                        return Err(HayashiError::Type(format!(
                            "for: range end must be integer, not {v}"
                        )))
                    }
                };
                let step: i64 = if start <= end { 1 } else { -1 };
                let mut cur = start;
                while if step > 0 { cur <= end } else { cur >= end } {
                    self.env.set(var, Value::Int(cur))?;
                    if run_body!() {
                        break;
                    }
                    cur += step;
                }
            }
            ForIter::Items(iter_expr) => {
                let value = self.eval_expr(iter_expr)?;
                match value {
                    Value::List(v) => {
                        let items = (*v).clone();
                        if let Some(v2) = var2 {
                            for (i, item) in items.into_iter().enumerate() {
                                self.env.set(var, Value::Int(i as i64))?;
                                self.env.set(v2, item)?;
                                if run_body!() {
                                    break;
                                }
                            }
                        } else {
                            for item in items {
                                self.env.set(var, item)?;
                                if run_body!() {
                                    break;
                                }
                            }
                        }
                    }
                    Value::Dict(d) => {
                        let Some(v2) = var2 else {
                            return Err(HayashiError::Type(
                                "for: dict iteration requires two variables (for k, v in dict)"
                                    .into(),
                            ));
                        };
                        let items = (*d).clone();
                        for (k, v) in items {
                            self.env.set(var, Value::Str(k))?;
                            self.env.set(v2, v)?;
                            if run_body!() {
                                break;
                            }
                        }
                    }
                    other => {
                        return Err(HayashiError::Type(format!(
                            "for: iterator must be a list or dict, not {other}"
                        )))
                    }
                }
            }
        }
        Ok(())
    }

    // ── parallel for ──────────────────────────────────────────────────────────

    /// Materializes a `ForIter` into a `Vec<Value>` on the calling thread.
    fn materialize_iter(&mut self, iter: &ForIter) -> Result<Vec<Value>> {
        match iter {
            ForIter::Range(start_expr, end_expr) => {
                let start = match self.eval_expr(start_expr)? {
                    Value::Int(i) => i,
                    Value::Float(f) => f as i64,
                    v => {
                        return Err(HayashiError::Type(format!(
                            "for: range start must be integer, not {v}"
                        )))
                    }
                };
                let end = match self.eval_expr(end_expr)? {
                    Value::Int(i) => i,
                    Value::Float(f) => f as i64,
                    v => {
                        return Err(HayashiError::Type(format!(
                            "for: range end must be integer, not {v}"
                        )))
                    }
                };
                let step: i64 = if start <= end { 1 } else { -1 };
                let mut items = Vec::new();
                let mut cur = start;
                while if step > 0 { cur < end } else { cur > end } {
                    items.push(Value::Int(cur));
                    cur += step;
                }
                Ok(items)
            }
            ForIter::RangeInclusive(start_expr, end_expr) => {
                let start = match self.eval_expr(start_expr)? {
                    Value::Int(i) => i,
                    Value::Float(f) => f as i64,
                    v => {
                        return Err(HayashiError::Type(format!(
                            "for: range start must be integer, not {v}"
                        )))
                    }
                };
                let end = match self.eval_expr(end_expr)? {
                    Value::Int(i) => i,
                    Value::Float(f) => f as i64,
                    v => {
                        return Err(HayashiError::Type(format!(
                            "for: range end must be integer, not {v}"
                        )))
                    }
                };
                let step: i64 = if start <= end { 1 } else { -1 };
                let mut items = Vec::new();
                let mut cur = start;
                while if step > 0 { cur <= end } else { cur >= end } {
                    items.push(Value::Int(cur));
                    cur += step;
                }
                Ok(items)
            }
            ForIter::Items(iter_expr) => {
                let value = self.eval_expr(iter_expr)?;
                match value {
                    Value::List(v) => Ok((*v).clone()),
                    Value::Dict(d) => {
                        let mut items = Vec::new();
                        for (k, v) in d.iter() {
                            let mut entry = HashMap::new();
                            entry.insert("key".to_string(), Value::Str(k.clone()));
                            entry.insert("value".to_string(), v.clone());
                            items.push(Value::Dict(Arc::new(entry)));
                        }
                        Ok(items)
                    }
                    other => Err(HayashiError::Type(format!(
                        "for: iterator must be a list or dict, not {other}"
                    ))),
                }
            }
        }
    }

    pub(super) fn exec_parallel_for(
        &mut self,
        var: &str,
        var2: Option<&str>,
        iter: &ForIter,
        body: &[Spanned],
        max_threads: Option<usize>,
    ) -> Result<Value> {
        // 1. Materialize the iterator on the main thread.
        let items = self.materialize_iter(iter)?;

        // 2. Snapshot the current environment (only send-safe values).
        let names = self.env.all_names();
        let mut snapshot: Vec<(String, SendValue)> = Vec::with_capacity(names.len());
        for name in &names {
            if let Some(v) = self.env.get(name) {
                let v = v.clone();
                if v.is_send_safe() {
                    snapshot.push((
                        name.clone(),
                        SendValue::new(v).map_err(HayashiError::Runtime)?,
                    ));
                }
            }
        }

        // 3. Determine the number of threads.
        //    Explicit `threads=N` takes precedence; otherwise use available CPUs.
        let n_threads = max_threads
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4)
            })
            .min(items.len().max(1));

        if items.is_empty() || n_threads == 1 {
            // Fallback: sequential execution (same semantics, no threads).
            let mut results = Vec::with_capacity(items.len());
            for (i, item) in items.into_iter().enumerate() {
                self.env.push_scope();
                self.env.set(var, item)?;
                if let Some(v2) = var2 {
                    self.env.set(v2, Value::Int(i as i64))?;
                }
                let val = self.exec_parallel_body(body)?;
                self.env.pop_scope();
                results.push(val);
            }
            return Ok(Value::List(Arc::new(results)));
        }

        // 4. Divide items into chunks.
        //    Iterator items are wrapped in `ParallelItem` (not `SendValue`)
        //    because they are not subject to the environment capture policy.
        //    Arc-backed models remain safe even when items share allocations.
        //    This allows the result of one `parallel for` to be fed into
        //    another, e.g. estimating models in parallel and then
        //    post-processing them in a second `parallel for`.
        //
        //    Items are MOVED (not cloned) into ParallelItem to avoid
        //    incrementing Arc refcounts unnecessarily.
        let chunk_size = items.len().div_ceil(n_threads);
        let mut chunks: Vec<Vec<ParallelItem>> = Vec::with_capacity(n_threads);
        {
            let mut iter = items.into_iter();
            for _ in 0..n_threads {
                let chunk: Vec<ParallelItem> =
                    iter.by_ref().take(chunk_size).map(ParallelItem).collect();
                chunks.push(chunk);
            }
        }

        // 5. Shared stdout mutex for thread-safe printing.
        let stdout_lock = Arc::new(std::sync::Mutex::new(()));

        // 6. Spawn threads via scoped threads.
        let plugin_sets: Vec<HashMap<String, Box<dyn crate::lang::plugin::HayashiPlugin>>> = (0
            ..chunks.len())
            .map(|_| {
                self.plugins
                    .iter()
                    .filter_map(|(namespace, plugin)| {
                        plugin
                            .clone_for_thread()
                            .map(|clone| (namespace.clone(), clone))
                    })
                    .collect()
            })
            .collect();
        let mut plugin_sets = plugin_sets.into_iter();
        let builtin_bindings = self.builtin_bindings.clone();
        let chunk_results: Vec<Value> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(chunks.len());
            for (chunk_idx, chunk) in chunks.into_iter().enumerate() {
                let snapshot = snapshot.clone(); // cheap: Arc clones inside
                let body = body.to_vec();
                let var = var.to_string();
                let var2 = var2.map(|s| s.to_string());
                let stdout_lock = stdout_lock.clone();
                let plugins = plugin_sets.next().unwrap_or_default();
                let bindings = builtin_bindings.clone();

                let handle = s.spawn(move || -> Vec<ThreadResult> {
                    let _guard = stdout_lock.lock().unwrap();

                    // Each thread gets a fresh interpreter with cloned
                    // cloneable plugins and the same builtin routing table.
                    let mut interp = Interpreter::new();
                    interp.plugins = plugins;
                    interp.builtin_bindings = bindings;
                    // Suppress auto-display: the body's last expression is
                    // collected as a result, not printed. Only explicit
                    // print() calls should produce output.
                    interp.env.set_quiet_mode(true);

                    // Load the snapshot into the global scope.
                    for (name, sv) in &snapshot {
                        let _ = interp.env.set(name, sv.0.clone());
                    }

                    drop(_guard); // release stdout during compute

                    let mut results = Vec::with_capacity(chunk.len());
                    for (i, item) in chunk.into_iter().enumerate() {
                        let item = item.0; // unwrap ParallelItem
                        interp.env.push_scope();
                        let _ = interp.env.set(&var, item);
                        if let Some(ref v2) = var2 {
                            let _ = interp.env.set(v2, Value::Int(i as i64));
                        }

                        let val = interp.exec_parallel_body(&body);
                        interp.env.pop_scope();
                        results.push(ThreadResult(val));
                    }
                    results
                });
                handles.push((chunk_idx, handle));
            }

            // Join in order, collect results.
            let mut all = Vec::new();
            for (_idx, h) in handles {
                let chunk_results = h.join().unwrap_or_default();
                for tr in chunk_results {
                    match tr.0 {
                        Ok(v) => all.push(v),
                        Err(e) => {
                            eprintln!("parallel for: iteration error: {e}");
                            all.push(Value::Nil);
                        }
                    }
                }
            }
            all
        });

        Ok(Value::List(Arc::new(chunk_results)))
    }

    /// Executes the body of a `parallel for` iteration and returns the
    /// iteration's result value.
    ///
    /// The result is determined by:
    /// 1. An explicit `return expr` inside the body (captured via HayashiError::Return)
    /// 2. Otherwise, the value of the last `Stmt::Expr` in the body
    /// 3. Otherwise, `Value::Nil`
    fn exec_parallel_body(&mut self, body: &[Spanned]) -> Result<Value> {
        let mut last_expr_val = Value::Nil;

        for s in body {
            match self.exec(s) {
                Ok(()) => {
                    // Track the value of standalone expressions.
                    if let Stmt::Expr(expr) = &s.0 {
                        last_expr_val = self.eval_expr(expr)?;
                    }
                }
                Err(HayashiError::Return) => {
                    // Explicit return — use the stored return_value.
                    let val = self.return_value.take().unwrap_or(Value::Nil);
                    return Ok(val);
                }
                Err(HayashiError::Break) | Err(HayashiError::Continue) => {
                    // break/continue skip the rest; return last expr seen.
                    break;
                }
                Err(e) => return Err(e),
            }
        }

        Ok(last_expr_val)
    }
}

/// Extrai nomes de colunas da AST de `columns=` sem avaliar contra o
/// ambiente. Aceita `Expr::Var` (identificador sem aspas) e `Expr::Str`
/// (string literal), em lista ou único.
fn extract_column_names(expr: &Expr) -> Result<Vec<String>> {
    match expr {
        Expr::List(items) => {
            let mut out = Vec::with_capacity(items.len());
            for e in items {
                out.push(col_name_from_expr(e)?);
            }
            Ok(out)
        }
        other => Ok(vec![col_name_from_expr(other)?]),
    }
}

fn col_name_from_expr(e: &Expr) -> Result<String> {
    match e {
        Expr::Var(name) => Ok(name.clone()),
        Expr::Str(s) => Ok(s.clone()),
        other => Err(HayashiError::Type(format!(
            "load: columns= expects column names (identifiers or strings), got {:?}",
            other
        ))),
    }
}
