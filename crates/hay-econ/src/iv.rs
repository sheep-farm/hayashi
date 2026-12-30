use hay_data::Formula as GFormula;
use hayashi_lang::lang::ast::Expr;
use hayashi_lang::lang::error::{HayashiError, Result};
use hayashi_lang::lang::host_extension::HostContext;
use hayashi_lang::lang::interpreter::value::Value;
use ndarray::Array2;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

pub(crate) fn weak_iv(host: &mut HostContext<'_>, args: &[Expr]) -> Result<Value> {
    if args.len() < 3 {
        return Err(HayashiError::Runtime(
            "weak_iv() requires (structural_formula, instrument_formula, df)".into(),
        ));
    }
    let endog_ast = host.resolve_formula_allow_no_intercept(&args[0])?;
    let instr_ast = host.resolve_formula_allow_no_intercept(&args[1])?;
    let df_name = match &args[2] {
        Expr::Var(n) => n.clone(),
        _ => {
            return Err(HayashiError::Type(
                "weak_iv(): third argument must be DataFrame".into(),
            ))
        }
    };
    let df = match host.get_value(&df_name) {
        Some(Value::DataFrame(df)) => df,
        _ => return Err(host.runtime_error(format!("weak_iv: '{df_name}' is not a DataFrame"))),
    };

    let endog_vars: HashSet<String> = endog_ast
        .rhs
        .iter()
        .filter_map(|t| t.as_var().map(|s| s.to_string()))
        .collect();
    let instr_vars: HashSet<String> = instr_ast
        .rhs
        .iter()
        .filter_map(|t| t.as_var().map(|s| s.to_string()))
        .collect();

    let x_endog_names: Vec<String> = endog_ast
        .rhs
        .iter()
        .filter_map(|t| t.as_var().map(|s| s.to_string()))
        .filter(|v| !instr_vars.contains(v))
        .collect();
    let z_excl_names: Vec<String> = instr_ast
        .rhs
        .iter()
        .filter_map(|t| t.as_var().map(|s| s.to_string()))
        .filter(|v| !endog_vars.contains(v))
        .collect();
    let x_exog_names: Vec<String> = instr_ast
        .rhs
        .iter()
        .filter_map(|t| t.as_var().map(|s| s.to_string()))
        .filter(|v| endog_vars.contains(v.as_str()))
        .collect();

    if x_endog_names.is_empty() {
        return Err(HayashiError::Runtime(
            "weak_iv: no endogenous variable identified (vars in endog but not in instr)".into(),
        ));
    }
    if z_excl_names.is_empty() {
        return Err(HayashiError::Runtime(
            "weak_iv: no excluded instrument identified (vars in instr but not in endog)".into(),
        ));
    }

    let n = df.n_rows();
    let k_endog = x_endog_names.len();
    let l = z_excl_names.len();
    let intercept_offset = usize::from(instr_ast.intercept);
    let k_exog = x_exog_names.len() + intercept_offset;
    let first_stage_regressors = k_exog + l;
    if n <= first_stage_regressors {
        return Err(HayashiError::Runtime(format!(
            "weak_iv: requires more observations than first-stage regressors (n={n}, regressors={first_stage_regressors})"
        )));
    }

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

    let mut z_excl = Array2::<f64>::zeros((n, l));
    for (j, col) in z_excl_names.iter().enumerate() {
        let v = df
            .get(col)
            .map_err(|e| HayashiError::Runtime(e.to_string()))?;
        for i in 0..n {
            z_excl[[i, j]] = v[i];
        }
    }

    let mut x_endog_mat = Array2::<f64>::zeros((n, k_endog));
    for (j, col) in x_endog_names.iter().enumerate() {
        let v = df
            .get(col)
            .map_err(|e| HayashiError::Runtime(e.to_string()))?;
        for i in 0..n {
            x_endog_mat[[i, j]] = v[i];
        }
    }

    let x_exog_value = if k_exog == 0 {
        Value::Nil
    } else {
        host.matrix_value_table("x", &x_exog)?
    };
    let helper = host.call_helper(
        "micro_diag",
        vec![
            x_exog_value,
            host.matrix_value_table("z", &z_excl)?,
            host.matrix_value_table("e", &x_endog_mat)?,
            Value::Int(n as i64),
            HostContext::string_value_list(&x_endog_names),
        ],
        HashMap::from([("op".to_string(), Value::Str("weak_iv".into()))]),
    )?;
    let first_stage_names = HostContext::helper_string_vec(&helper, "first_stage_names")?;
    let first_stage_f = HostContext::helper_vec_f64(&helper, "first_stage_f")?;
    let first_stage_p = HostContext::helper_vec_f64(&helper, "first_stage_p")?;
    let cd_stat = HostContext::helper_f64(&helper, "cragg_donald_f")?;
    let df_fs = HostContext::helper_i64(&helper, "df_first_stage")? as usize;
    let mut first_stage_lines = String::new();
    for j in 0..k_endog {
        first_stage_lines.push_str(&format!(
            "   {:<20} F({},{}) = {:>10.3}   p = {:.4}\n",
            first_stage_names[j], l, df_fs, first_stage_f[j], first_stage_p[j]
        ));
    }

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
    Ok(HostContext::diag_with(out, fields))
}

pub(crate) fn estat_overid(host: &mut HostContext<'_>, args: &[Expr]) -> Result<Value> {
    if args.len() < 3 {
        return Err(host.runtime_error(
            "estat_overid(endog_formula, instrument_formula, df) requires 3 arguments",
        ));
    }
    let endog_ast = host.resolve_formula_allow_no_intercept(&args[0])?;
    let instr_ast = host.resolve_formula_allow_no_intercept(&args[1])?;
    let df_name = match &args[2] {
        Expr::Var(n) => n.clone(),
        _ => return Err(host.runtime_error("third argument must be a DataFrame variable")),
    };
    let df = match host.get_value(&df_name) {
        Some(Value::DataFrame(df)) => df,
        _ => return Err(host.runtime_error(format!("'{df_name}' is not a DataFrame"))),
    };
    let (df_endog, g_endog, _) = host.prepare_formula_allow_no_intercept(&endog_ast, &df)?;
    let g_instr = if instr_ast.lhs.is_empty() {
        let (_, g_i, _) = host.prepare_formula_allow_no_intercept(&instr_ast, &df)?;
        GFormula {
            dependent: String::new(),
            independents: g_i.independents,
            intercept: g_i.intercept,
        }
    } else {
        let (_, g_i, _) = host.prepare_formula_allow_no_intercept(&instr_ast, &df)?;
        g_i
    };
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
    let helper = host.call_helper(
        "micro_diag",
        vec![
            HostContext::f64_value_list(&y.to_vec()),
            host.matrix_value_table("x", &x)?,
            host.matrix_value_table("z", &z)?,
        ],
        HashMap::from([("op".to_string(), Value::Str("sargan".into()))]),
    )?;
    host.print(&HostContext::helper_str(&helper, "display")?);
    let mut map = HashMap::new();
    map.insert(
        "test".into(),
        Value::Str("Sargan / Hansen J Overidentification Test".into()),
    );
    map.insert(
        "j_stat".into(),
        Value::Float(HostContext::helper_f64(&helper, "j_stat")?),
    );
    map.insert(
        "df".into(),
        Value::Int(HostContext::helper_i64(&helper, "df")?),
    );
    map.insert(
        "p_value".into(),
        Value::Float(HostContext::helper_f64(&helper, "p_value")?),
    );
    map.insert(
        "n_instruments".into(),
        Value::Int(HostContext::helper_i64(&helper, "n_instruments")?),
    );
    map.insert(
        "n_regressors".into(),
        Value::Int(HostContext::helper_i64(&helper, "n_regressors")?),
    );
    Ok(Value::Dict(Arc::new(map)))
}

pub(crate) fn estat_endog(host: &mut HostContext<'_>, args: &[Expr]) -> Result<Value> {
    if args.len() < 3 {
        return Err(host.runtime_error(
            "estat_endog(endog_formula, instrument_formula, df) requires 3 arguments",
        ));
    }
    let endog_ast = host.resolve_formula_allow_no_intercept(&args[0])?;
    let instr_ast = host.resolve_formula_allow_no_intercept(&args[1])?;
    let df_name = match &args[2] {
        Expr::Var(n) => n.clone(),
        _ => return Err(host.runtime_error("third argument must be a DataFrame variable")),
    };
    let df = match host.get_value(&df_name) {
        Some(Value::DataFrame(df)) => df,
        _ => return Err(host.runtime_error(format!("'{df_name}' is not a DataFrame"))),
    };
    let (df_endog, g_endog, _) = host.prepare_formula_allow_no_intercept(&endog_ast, &df)?;

    let instr_vars: HashSet<String> = instr_ast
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
        return Err(host.runtime_error(
            "estat_endog: no endogenous variable found (variables in endog formula not present in instrument formula)",
        ));
    }

    let g_instr = if instr_ast.lhs.is_empty() {
        let (_, g_i, _) = host.prepare_formula_allow_no_intercept(&instr_ast, &df)?;
        GFormula {
            dependent: String::new(),
            independents: g_i.independents,
            intercept: g_i.intercept,
        }
    } else {
        let (_, g_i, _) = host.prepare_formula_allow_no_intercept(&instr_ast, &df)?;
        g_i
    };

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

    let x_names = df_endog
        .formula_var_names(&g_endog)
        .map_err(|e| HayashiError::Runtime(e.to_string()))?;
    let endog_cols: Vec<usize> = x_names
        .iter()
        .enumerate()
        .filter(|(_, name)| endog_var_names.contains(name))
        .map(|(i, _)| i)
        .collect();

    let helper = host.call_helper(
        "micro_diag",
        vec![
            HostContext::f64_value_list(&y.to_vec()),
            host.matrix_value_table("x", &x)?,
            host.matrix_value_table("z", &z)?,
            HostContext::i64_list_value(&endog_cols.iter().map(|&c| c as i64).collect::<Vec<_>>()),
            HostContext::string_value_list(&endog_var_names),
        ],
        HashMap::from([("op".to_string(), Value::Str("endogeneity".into()))]),
    )?;
    host.print(&HostContext::helper_str(&helper, "display")?);
    let p_value = HostContext::helper_f64(&helper, "p_value")?;
    let mut map = HashMap::new();
    map.insert(
        "test".into(),
        Value::Str("Durbin-Wu-Hausman Endogeneity Test".into()),
    );
    map.insert(
        "f_stat".into(),
        Value::Float(HostContext::helper_f64(&helper, "f_stat")?),
    );
    map.insert(
        "df".into(),
        Value::Int(HostContext::helper_i64(&helper, "df")?),
    );
    map.insert("p_value".into(), Value::Float(p_value));
    map.insert(
        "endogenous_vars".into(),
        Value::List(Arc::new(
            HostContext::helper_string_vec(&helper, "endogenous_vars")?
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
