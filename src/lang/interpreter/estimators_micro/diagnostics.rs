use super::super::helpers::*;
#[allow(unused_imports)]
use super::super::*;
use crate::lang::dap::model_expansion;

impl Interpreter {
    #[cfg(feature = "greeners-diagnostics")]
    pub(super) fn weak_iv(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 3 {
            return Err(HayashiError::Runtime(
                "weak_iv() requires (structural_formula, instrument_formula, df)".into(),
            ));
        }
        let endog_ast = self.resolve_formula_allow_no_intercept(&args[0])?;
        let instr_ast = self.resolve_formula_allow_no_intercept(&args[1])?;
        let df_name = match &args[2] {
            Expr::Var(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "weak_iv(): third argument must be DataFrame".into(),
                ))
            }
        };
        let df = match self.env.get(&df_name) {
            Some(Value::DataFrame(df)) => df.clone(),
            _ => return Err(self.rt_err(format!("weak_iv: '{df_name}' is not a DataFrame"))),
        };

        // ── Identify variables ──
        let endog_vars: std::collections::HashSet<String> = endog_ast
            .rhs
            .iter()
            .filter_map(|t| t.as_var().map(|s| s.to_string()))
            .collect();
        let instr_vars: std::collections::HashSet<String> = instr_ast
            .rhs
            .iter()
            .filter_map(|t| t.as_var().map(|s| s.to_string()))
            .collect();

        // endogenous = in endog but NOT in instr
        let x_endog_names: Vec<String> = endog_ast
            .rhs
            .iter()
            .filter_map(|t| t.as_var().map(|s| s.to_string()))
            .filter(|v| !instr_vars.contains(v))
            .collect();
        // excluded instruments = in instr but NOT in endog
        let z_excl_names: Vec<String> = instr_ast
            .rhs
            .iter()
            .filter_map(|t| t.as_var().map(|s| s.to_string()))
            .filter(|v| !endog_vars.contains(v))
            .collect();
        // included exogenous = in both
        let x_exog_names: Vec<String> = instr_ast
            .rhs
            .iter()
            .filter_map(|t| t.as_var().map(|s| s.to_string()))
            .filter(|v| endog_vars.contains(v.as_str()))
            .collect();

        if x_endog_names.is_empty() {
            return Err(HayashiError::Runtime(
                "weak_iv: no endogenous variable identified (vars in endog but not in instr)"
                    .into(),
            ));
        }
        if z_excl_names.is_empty() {
            return Err(HayashiError::Runtime(
                "weak_iv: no excluded instrument identified (vars in instr but not in endog)"
                    .into(),
            ));
        }

        let n = df.n_rows();
        let k_endog = x_endog_names.len();
        let l = z_excl_names.len(); // number of excluded instruments
        let intercept_offset = usize::from(instr_ast.intercept);
        let k_exog = x_exog_names.len() + intercept_offset;
        let first_stage_regressors = k_exog + l;
        if n <= first_stage_regressors {
            return Err(HayashiError::Runtime(format!(
                "weak_iv: requires more observations than first-stage regressors (n={n}, regressors={first_stage_regressors})"
            )));
        }

        // ── Build matrices ──
        // X_exog: optional intercept + included exogenous  (n × k_exog)
        let mut x_exog = Array2::<f64>::zeros((n, k_exog));
        if instr_ast.intercept {
            x_exog.column_mut(0).fill(1.0);
        }
        for (j, col) in x_exog_names.iter().enumerate() {
            let v = df
                .get(col)
                .map_err(|e| HayashiError::Runtime(e.to_string()))?;
            for i in 0..n {
                x_exog[[i, j + intercept_offset]] = v[i];
            }
        }

        // Z_excl: excluded instruments  (n × L)
        let mut z_excl = Array2::<f64>::zeros((n, l));
        for (j, col) in z_excl_names.iter().enumerate() {
            let v = df
                .get(col)
                .map_err(|e| HayashiError::Runtime(e.to_string()))?;
            for i in 0..n {
                z_excl[[i, j]] = v[i];
            }
        }

        // W = [X_exog | Z_excl]  (n × (k_exog + L))
        let mut w_full = Array2::<f64>::zeros((n, k_exog + l));
        w_full.slice_mut(ndarray::s![.., ..k_exog]).assign(&x_exog);
        w_full.slice_mut(ndarray::s![.., k_exog..]).assign(&z_excl);

        // X_endog: endogenous variables  (n × k_endog)
        let mut x_endog_mat = Array2::<f64>::zeros((n, k_endog));
        for (j, col) in x_endog_names.iter().enumerate() {
            let v = df
                .get(col)
                .map_err(|e| HayashiError::Runtime(e.to_string()))?;
            for i in 0..n {
                x_endog_mat[[i, j]] = v[i];
            }
        }

        // ── M_exog = I - X_exog (X_exog'X_exog)⁻¹ X_exog' ──
        // to partial out included exogenous
        let xtx_exog_inv = if k_exog == 0 {
            None
        } else {
            Some(invert_matrix(&x_exog.t().dot(&x_exog)).ok_or_else(|| {
                HayashiError::Runtime("weak_iv: singular exogenous matrix".into())
            })?)
        };
        // P_exog aplicado a qualquer matriz A: P_exog A = X_exog (X_exog'X_exog)⁻¹ X_exog' A
        let proj_exog = |a: &Array2<f64>| -> Array2<f64> {
            match &xtx_exog_inv {
                Some(inv) => x_exog.dot(&inv.dot(&x_exog.t().dot(a))),
                None => Array2::zeros(a.raw_dim()),
            }
        };
        // M_exog Z_excl (partialling out exog from Z_excl)
        let mz = &z_excl - &proj_exog(&z_excl); // n × L
                                                // M_exog X_endog
        let _mx = &x_endog_mat - &proj_exog(&x_endog_mat); // n × k_endog

        // ── First stage: regress X_endog on W_full ──
        let wtw = w_full.t().dot(&w_full);
        let wtw_inv = invert_matrix(&wtw)
            .ok_or_else(|| HayashiError::Runtime("weak_iv: singular first-stage matrix".into()))?;
        let pi_hat = wtw_inv.dot(&w_full.t().dot(&x_endog_mat)); // (k_exog+L) × k_endog
        let x_hat = w_full.dot(&pi_hat); // n × k_endog
        let v_hat = &x_endog_mat - &x_hat; // 1st stage residuals

        // ── Π̂_Z: rows of pi_hat corresponding to Z_excl ──
        let pi_z = pi_hat.slice(ndarray::s![k_exog.., ..]).to_owned(); // L × k_endog

        // ── Σ̂_v = v̂'v̂ / (n - k_exog - L) ──
        let df_fs = n - k_exog - l;
        let vtv = v_hat.t().dot(&v_hat); // k_endog × k_endog
        let sigma_v = &vtv / df_fs as f64;

        // ── Matriz de Cragg-Donald: A = Π̂_Z' (Z'M_exog Z) Π̂_Z ──
        let zmz = mz.t().dot(&mz); // L × L  (= Z'M_exog Z)
        let cd_mat = pi_z.t().dot(&zmz.dot(&pi_z)); // k_endog × k_endog

        // ── 1st Stage F by endogenous variable (partial F on Z_excl) ──
        let mut first_stage_lines = String::new();
        let mut first_stage_f = Vec::new();
        let mut first_stage_p = Vec::new();
        let mut first_stage_names = Vec::new();
        for j in 0..k_endog {
            // partial F = (Π̂_Zj' Z'M Z Π̂_Zj / L) / Σ̂_vj
            let pi_zj = pi_z.column(j);
            let numerator = pi_zj.dot(&zmz.dot(&pi_zj)) / l as f64;
            let sigma_vj = sigma_v[[j, j]];
            let f_j = if sigma_vj > 1e-15 {
                numerator / sigma_vj
            } else {
                f64::NAN
            };
            let p_j = if f_j.is_finite() {
                f_pvalue(f_j, l as f64, df_fs as f64)
            } else {
                f64::NAN
            };
            first_stage_f.push(f_j);
            first_stage_p.push(p_j);
            first_stage_names.push(x_endog_names[j].clone());
            first_stage_lines.push_str(&format!(
                "   {:<20} F({},{}) = {:>10.3}   p = {:.4}\n",
                x_endog_names[j], l, df_fs, f_j, p_j
            ));
        }

        // ── Cragg-Donald Wald F ──
        let sigma_v_inv = invert_matrix(&sigma_v)
            .ok_or_else(|| HayashiError::Runtime("weak_iv: singular residual covariance".into()))?;
        let cd_core = sigma_v_inv.dot(&cd_mat); // k_endog × k_endog

        let cd_stat = if k_endog == 1 {
            cd_core[[0, 0]] / l as f64
        } else {
            // λ_min of cd_core / L
            let helper = self.call_greeners_helper(
                "ts_diag",
                vec![self.matrix_value_table("x", &cd_core)?],
                HashMap::from([("op".to_string(), Value::Str("eigvalsh".into()))]),
            )?;
            let eigenvalues = Self::helper_vec_f64(&helper, "values")?;
            eigenvalues[0] / l as f64 // eigenvalues in ascending order
        };

        // ── Stock & Yogo (2005) critical values (k_endog=1, TSLS bias) ──
        let sy_table: Vec<(usize, [f64; 4])> = vec![
            (1, [16.38, 8.96, 6.66, 5.53]),
            (2, [19.93, 11.59, 8.75, 7.25]),
            (3, [22.30, 12.83, 9.54, 7.80]),
            (4, [24.58, 13.96, 10.26, 8.31]),
            (5, [26.87, 15.09, 11.04, 8.84]),
            (6, [28.55, 16.00, 11.65, 9.23]),
            (7, [30.10, 16.87, 12.26, 9.63]),
            (8, [31.49, 17.60, 12.82, 10.00]),
            (9, [32.84, 18.37, 13.44, 10.37]),
            (10, [34.16, 19.10, 14.01, 10.73]),
        ];
        let sy_line = if k_endog == 1 {
            if let Some((_, cvs)) = sy_table.iter().find(|(lv, _)| *lv == l) {
                format!(
                "   Stock-Yogo (2005) — critical values for maximum TSLS bias (k_endog=1, L={}):\n   10%:{:.2}  15%:{:.2}  20%:{:.2}  25%:{:.2}\n",
                l, cvs[0], cvs[1], cvs[2], cvs[3]
            )
            } else {
                format!("   Stock-Yogo (2005): table available for L=1..10 (L={} out of range).\n   Rule of thumb (Staiger & Stock 1997): F > 10.\n", l)
            }
        } else {
            format!("   Stock-Yogo (2005): critical values for k_endog=1 only.\n   For k_endog={}, see tables in Andrews, Stock & Sun (2019).\n", k_endog)
        };

        let thick = "═".repeat(70);
        let thin = "─".repeat(70);
        let mut out = String::new();
        out.push_str(&format!("\n{thick}\n"));
        out.push_str(" Weak Instrument Test\n");
        out.push_str(&format!("{thick}\n"));
        out.push_str(&format!(
            " n={n}  k_endog={k_endog}  L={l} (excluded instruments)\n"
        ));
        out.push_str("\n── 1st Stage F (partial F on excluded instruments)\n");
        out.push_str(&first_stage_lines);
        out.push_str(&format!("\n── Cragg-Donald Wald F = {:.4}\n", cd_stat));
        out.push_str("   (λ_min of concentration kernel / L)\n");
        out.push_str(&format!("\n{sy_line}"));
        out.push_str(&format!("{thin}\n"));
        out.push_str(" Rule of thumb: F > 10 (Staiger & Stock 1997)\n");
        out.push_str(&format!("{thick}\n"));
        let mut fields = HashMap::new();
        fields.insert("test".into(), Value::Str("Weak Instrument Test".into()));
        fields.insert("n".into(), Value::Int(n as i64));
        fields.insert("k_endog".into(), Value::Int(k_endog as i64));
        fields.insert("n_instruments".into(), Value::Int(l as i64));
        fields.insert("df_first_stage".into(), Value::Int(df_fs as i64));
        fields.insert("cragg_donald_f".into(), Value::Float(cd_stat));
        fields.insert(
            "first_stage_names".into(),
            Value::List(Arc::new(
                first_stage_names.into_iter().map(Value::Str).collect(),
            )),
        );
        fields.insert(
            "first_stage_f".into(),
            Value::List(Arc::new(
                first_stage_f.into_iter().map(Value::Float).collect(),
            )),
        );
        fields.insert(
            "first_stage_p".into(),
            Value::List(Arc::new(
                first_stage_p.into_iter().map(Value::Float).collect(),
            )),
        );
        Ok(diag_with(out, fields))
    }

    #[cfg(all(feature = "greeners-diagnostics", feature = "greeners-ols"))]
    pub(super) fn estat_overid(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 3 {
            return Err(self.rt_err(
                "estat_overid(endog_formula, instrument_formula, df) requires 3 arguments",
            ));
        }
        let endog_ast = self.resolve_formula_allow_no_intercept(&args[0])?;
        let instr_ast = self.resolve_formula_allow_no_intercept(&args[1])?;
        let df_name = match &args[2] {
            Expr::Var(n) => n.clone(),
            _ => return Err(self.rt_err("third argument must be a DataFrame variable")),
        };
        let df = match self.env.get(&df_name) {
            Some(Value::DataFrame(df)) => df.clone(),
            _ => return Err(self.rt_err(format!("'{df_name}' is not a DataFrame"))),
        };
        let (df_endog, g_endog, _) = self.prepare_formula_allow_no_intercept(&endog_ast, &df)?;
        let g_instr = if instr_ast.lhs.is_empty() {
            let (_, g_i, _) = self.prepare_formula_allow_no_intercept(&instr_ast, &df)?;
            GFormula {
                dependent: String::new(),
                independents: g_i.independents,
                intercept: g_i.intercept,
            }
        } else {
            let (_, g_i, _) = self.prepare_formula_allow_no_intercept(&instr_ast, &df)?;
            g_i
        };
        // Build y, x, z
        let (y, x) = df_endog
            .to_design_matrix(&g_endog)
            .map_err(|e| HayashiError::Runtime(e.to_string()))?;
        let instr_formula = GFormula {
            dependent: g_endog.dependent.clone(),
            independents: g_instr.independents.clone(),
            intercept: g_instr.intercept,
        };
        let (_, z) = df_endog
            .to_design_matrix(&instr_formula)
            .map_err(|e| HayashiError::Runtime(e.to_string()))?;
        let helper = self.call_greeners_helper(
            "micro_diag",
            vec![
                Self::f64_value_list(&y.to_vec()),
                self.matrix_value_table("x", &x)?,
                self.matrix_value_table("z", &z)?,
            ],
            HashMap::from([("op".to_string(), Value::Str("sargan".into()))]),
        )?;
        print!("{}", Self::helper_str(&helper, "display")?);
        let mut map = HashMap::new();
        map.insert(
            "test".into(),
            Value::Str("Sargan / Hansen J Overidentification Test".into()),
        );
        map.insert(
            "j_stat".into(),
            Value::Float(Self::helper_f64(&helper, "j_stat")?),
        );
        map.insert("df".into(), Value::Int(Self::helper_i64(&helper, "df")?));
        map.insert(
            "p_value".into(),
            Value::Float(Self::helper_f64(&helper, "p_value")?),
        );
        map.insert(
            "n_instruments".into(),
            Value::Int(Self::helper_i64(&helper, "n_instruments")?),
        );
        map.insert(
            "n_regressors".into(),
            Value::Int(Self::helper_i64(&helper, "n_regressors")?),
        );
        Ok(Value::Dict(Arc::new(map)))
    }

    #[cfg(all(feature = "greeners-diagnostics", feature = "greeners-ols"))]
    pub(super) fn estat_endog(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 3 {
            return Err(self.rt_err(
                "estat_endog(endog_formula, instrument_formula, df) requires 3 arguments",
            ));
        }
        let endog_ast = self.resolve_formula_allow_no_intercept(&args[0])?;
        let instr_ast = self.resolve_formula_allow_no_intercept(&args[1])?;
        let df_name = match &args[2] {
            Expr::Var(n) => n.clone(),
            _ => return Err(self.rt_err("third argument must be a DataFrame variable")),
        };
        let df = match self.env.get(&df_name) {
            Some(Value::DataFrame(df)) => df.clone(),
            _ => return Err(self.rt_err(format!("'{df_name}' is not a DataFrame"))),
        };
        let (df_endog, g_endog, _) = self.prepare_formula_allow_no_intercept(&endog_ast, &df)?;

        // Identify endogenous variables (in endog but NOT in instr)
        let instr_vars: std::collections::HashSet<String> = instr_ast
            .rhs
            .iter()
            .filter_map(|t| t.as_var().map(|s| s.to_string()))
            .collect();
        let endog_var_names: Vec<String> = endog_ast
            .rhs
            .iter()
            .filter_map(|t| t.as_var().map(|s| s.to_string()))
            .filter(|v| !instr_vars.contains(v))
            .collect();

        if endog_var_names.is_empty() {
            return Err(self.rt_err(
            "estat_endog: no endogenous variable found (variables in endog formula not present in instrument formula)",
        ));
        }

        let g_instr = if instr_ast.lhs.is_empty() {
            let (_, g_i, _) = self.prepare_formula_allow_no_intercept(&instr_ast, &df)?;
            GFormula {
                dependent: String::new(),
                independents: g_i.independents,
                intercept: g_i.intercept,
            }
        } else {
            let (_, g_i, _) = self.prepare_formula_allow_no_intercept(&instr_ast, &df)?;
            g_i
        };

        // Build y, x, z
        let (y, x) = df_endog
            .to_design_matrix(&g_endog)
            .map_err(|e| HayashiError::Runtime(e.to_string()))?;
        let instr_formula = GFormula {
            dependent: g_endog.dependent.clone(),
            independents: g_instr.independents.clone(),
            intercept: g_instr.intercept,
        };
        let (_, z) = df_endog
            .to_design_matrix(&instr_formula)
            .map_err(|e| HayashiError::Runtime(e.to_string()))?;

        // Find column indices of endogenous variables in X
        // X columns come from g_endog.independents (+ intercept if present)
        let x_names = df_endog
            .formula_var_names(&g_endog)
            .map_err(|e| HayashiError::Runtime(e.to_string()))?;
        let endog_cols: Vec<usize> = x_names
            .iter()
            .enumerate()
            .filter(|(_, name)| endog_var_names.contains(name))
            .map(|(i, _)| i)
            .collect();

        let helper = self.call_greeners_helper(
            "micro_diag",
            vec![
                Self::f64_value_list(&y.to_vec()),
                self.matrix_value_table("x", &x)?,
                self.matrix_value_table("z", &z)?,
                Self::i64_list_value(&endog_cols.iter().map(|&c| c as i64).collect::<Vec<_>>()),
                Self::string_value_list(&endog_var_names),
            ],
            HashMap::from([("op".to_string(), Value::Str("endogeneity".into()))]),
        )?;
        print!("{}", Self::helper_str(&helper, "display")?);
        let p_value = Self::helper_f64(&helper, "p_value")?;
        let mut map = HashMap::new();
        map.insert(
            "test".into(),
            Value::Str("Durbin-Wu-Hausman Endogeneity Test".into()),
        );
        map.insert(
            "f_stat".into(),
            Value::Float(Self::helper_f64(&helper, "f_stat")?),
        );
        map.insert("df".into(), Value::Int(Self::helper_i64(&helper, "df")?));
        map.insert("p_value".into(), Value::Float(p_value));
        map.insert(
            "endogenous_vars".into(),
            Value::List(Arc::new(
                Self::helper_string_vec(&helper, "endogenous_vars")?
                    .into_iter()
                    .map(Value::Str)
                    .collect(),
            )),
        );
        let conclusion = if p_value < 0.05 {
            "reject H0 -> endogeneity present, IV/2SLS preferred"
        } else {
            "do not reject H0 -> OLS consistent"
        };
        map.insert("conclusion".into(), Value::Str(conclusion.into()));
        Ok(Value::Dict(Arc::new(map)))
    }

    #[cfg(all(feature = "greeners-diagnostics", feature = "greeners-glm"))]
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
        let probs = model.probabilities();
        let y_slice: Vec<f64> = model.y.to_vec();
        let probs_slice: Vec<f64> = probs.to_vec();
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

    #[cfg(all(feature = "greeners-diagnostics", feature = "greeners-glm"))]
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
        let probs = model.probabilities();
        let y_slice: Vec<f64> = model.y.to_vec();
        let probs_slice: Vec<f64> = probs.to_vec();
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

    #[cfg(all(feature = "greeners-diagnostics", feature = "greeners-glm"))]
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
        let probs = model.probabilities();
        let y_slice: Vec<f64> = model.y.to_vec();
        let probs_slice: Vec<f64> = probs.to_vec();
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

    #[cfg(all(feature = "greeners-diagnostics", feature = "greeners-glm"))]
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

    #[cfg(feature = "greeners-diagnostics")]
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
