use super::*;

pub(super) fn handle_between(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["id", "intercept", "terms", "intercept_only"])?;

    let id_col = option_string(options, "id")?
        .ok_or_else(|| PluginError::new("be: id option is required"))?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "be: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("be: y column must be a string"))?;

    let (y, x, display_terms) = panel_terms_and_design(table, y_name, args.get(2), options, "be")?;

    let ids = entity_ids_i64(table, &id_col, "be")?;

    let entity_ids = Array1::from(ids);

    let result = greeners::BetweenEstimator::fit(&y, &x, &entity_ids)
        .map_err(|error| PluginError::new(format!("be failed: {error}")))?;

    let display = result.to_string();

    let summary = format!(
        "Between(k={}, entities={}), R2={:.4}",
        result.params.len(),
        result.n_entities,
        result.r_squared
    );

    let design_names = design_names_for(&display_terms, x.ncols());

    let mut model = PluginModel::new("BetweenResult", summary)
        .with_coefficients(
            display_terms,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display)
        .with_design_matrix(design_table(&x, &design_names)?);

    model.fit.insert("r2".into(), result.r_squared);

    model.fit.insert("r_squared".into(), result.r_squared);

    model
        .fit
        .insert("n_entities".into(), result.n_entities as f64);

    model.fit.insert("n_obs".into(), y.len() as f64);

    model.fit.insert("n".into(), y.len() as f64);

    model.extras.insert(
        "inference".into(),
        PluginValue::Text(format!("{:?}", result.inference_type)),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_ab(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &[
            "id",
            "time",
            "lags",
            "step",
            "intercept",
            "terms",
            "intercept_only",
        ],
    )?;

    let id_col = option_string(options, "id")?
        .ok_or_else(|| PluginError::new("ab: id option is required"))?;

    let time_col = option_string(options, "time")?
        .ok_or_else(|| PluginError::new("ab: time option is required"))?;

    let max_lags = match options.get("lags") {
        Some(PluginValue::Int(v)) => (*v).max(1) as usize,

        Some(PluginValue::Float(v)) => (*v as i64).max(1) as usize,

        Some(PluginValue::Nil) | None => 2,

        Some(_) => return Err(PluginError::new("ab: lags must be positive integer")),
    };

    let two_step = match options.get("step") {
        Some(PluginValue::Int(2)) => true,

        Some(PluginValue::Float(v)) if *v as i64 == 2 => true,

        Some(PluginValue::Int(_)) | Some(PluginValue::Float(_)) | Some(PluginValue::Nil) | None => {
            false
        }

        Some(_) => return Err(PluginError::new("ab: step must be 1 or 2")),
    };

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "ab: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("ab: y column must be a string"))?;

    let (y, x, terms) = panel_terms_and_design(table, y_name, args.get(2), options, "ab")?;

    let entity_ids = entity_ids_i64(table, &id_col, "ab")?;

    let time_ids = entity_ids_i64(table, &time_col, "ab")?;

    let result = greeners::ArellanoBond::fit(
        &y,
        &x,
        &entity_ids,
        &time_ids,
        max_lags,
        two_step,
        Some(terms.clone()),
    )
    .map_err(|error| PluginError::new(format!("ab failed: {error}")))?;

    let display = result.to_string();

    let summary = format!(
        "Arellano-Bond(k={}, n={}, entities={})",
        result.params.len(),
        result.n_obs,
        result.n_entities
    );

    let names = result
        .variable_names
        .clone()
        .unwrap_or_else(|| terms.clone());

    let design_names = design_names_for(&names, x.ncols());

    let mut model = PluginModel::new("AbResult", summary)
        .with_coefficients(
            names,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display)
        .with_design_matrix(design_table(&x, &design_names)?);

    for (key, value) in [
        ("n_obs", result.n_obs as f64),
        ("n", result.n_obs as f64),
        ("n_entities", result.n_entities as f64),
        ("sargan_stat", result.sargan_stat),
        ("sargan_pvalue", result.sargan_pvalue),
        ("sargan_df", result.sargan_df as f64),
        ("t_bar", result.t_bar),
        ("n_instruments", result.n_instruments as f64),
        ("max_lags", result.max_lags as f64),
        ("step", result.step as f64),
        ("m1_stat", result.m1_stat),
        ("m1_pval", result.m1_pval),
        ("m2_stat", result.m2_stat),
        ("m2_pval", result.m2_pval),
    ] {
        model.fit.insert(key.into(), value);
    }

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_sysgmm(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &[
            "id",
            "time",
            "lags",
            "step",
            "intercept",
            "terms",
            "intercept_only",
        ],
    )?;

    let id_col = option_string(options, "id")?
        .ok_or_else(|| PluginError::new("sysgmm: id option is required"))?;

    let time_col = option_string(options, "time")?
        .ok_or_else(|| PluginError::new("sysgmm: time option is required"))?;

    let max_lags = match options.get("lags") {
        Some(PluginValue::Int(v)) => (*v).max(1) as usize,

        Some(PluginValue::Float(v)) => (*v as i64).max(1) as usize,

        Some(PluginValue::Nil) | None => 2,

        Some(_) => return Err(PluginError::new("sysgmm: lags must be positive integer")),
    };

    let two_step = match options.get("step") {
        Some(PluginValue::Int(2)) => true,

        Some(PluginValue::Float(v)) if *v as i64 == 2 => true,

        Some(PluginValue::Int(_)) | Some(PluginValue::Float(_)) | Some(PluginValue::Nil) | None => {
            false
        }

        Some(_) => return Err(PluginError::new("sysgmm: step must be 1 or 2")),
    };

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "sysgmm: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("sysgmm: y column must be a string"))?;

    let (y, x, terms) = panel_terms_and_design(table, y_name, args.get(2), options, "sysgmm")?;

    let entity_ids = entity_ids_i64(table, &id_col, "sysgmm")?;

    let time_ids = entity_ids_i64(table, &time_col, "sysgmm")?;

    let result = greeners::dynamic_panel::SystemGmm::fit(
        &y,
        &x,
        &entity_ids,
        &time_ids,
        max_lags,
        two_step,
        Some(terms.clone()),
    )
    .map_err(|error| PluginError::new(format!("sysgmm failed: {error}")))?;

    let display = result.to_string();

    let summary = format!(
        "System GMM(k={}, n_fd={}, n_lev={})",
        result.params.len(),
        result.n_obs_fd,
        result.n_obs_lev
    );

    let names = result
        .variable_names
        .clone()
        .unwrap_or_else(|| terms.clone());

    let design_names = design_names_for(&names, x.ncols());

    let mut model = PluginModel::new("SysGmmResult", summary)
        .with_coefficients(
            names,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display)
        .with_design_matrix(design_table(&x, &design_names)?);

    for (key, value) in [
        ("n_obs", (result.n_obs_fd + result.n_obs_lev) as f64),
        ("n", (result.n_obs_fd + result.n_obs_lev) as f64),
        ("n_obs_fd", result.n_obs_fd as f64),
        ("n_obs_lev", result.n_obs_lev as f64),
        ("n_entities", result.n_entities as f64),
        ("sargan_stat", result.sargan_stat),
        ("sargan_pvalue", result.sargan_pvalue),
        ("sargan_df", result.sargan_df as f64),
        ("n_instruments", result.n_instruments as f64),
        ("max_lags", result.max_lags as f64),
        ("step", result.step as f64),
        ("m1_stat", result.m1_stat),
        ("m1_pval", result.m1_pval),
        ("m2_stat", result.m2_stat),
        ("m2_pval", result.m2_pval),
    ] {
        model.fit.insert(key.into(), value);
    }

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_feiv(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["id", "terms"])?;

    let id_col = option_string(options, "id")?
        .ok_or_else(|| PluginError::new("feiv: id option is required"))?;

    let table = match arg(args, 0, "outcome data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "feiv: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("feiv: y column must be a string"))?;

    let instr_table = match arg(args, 3, "instrument data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "feiv: instrument data must be a DataFrame/table",
            ))
        }
    };

    let mut out_opts = BTreeMap::new();

    out_opts.insert("intercept".into(), PluginValue::Bool(false));

    if let Some(value) = options.get("terms") {
        out_opts.insert("terms".into(), value.clone());
    }

    let (y, x, terms) =
        build_table_design(table, y_name, args.get(2), &out_opts, false, "", "feiv")?;

    let instr_names = string_list(args.get(4))?.unwrap_or_default();

    if instr_names.is_empty() {
        return Err(PluginError::new(
            "feiv: instrument formula must have at least one instrument",
        ));
    }

    let n = y.len();

    let mut z = Array2::<f64>::zeros((n, instr_names.len()));

    for (j, name) in instr_names.iter().enumerate() {
        let values = column_f64(instr_table, name)?;

        if values.len() != n {
            return Err(PluginError::new(format!(
                "feiv: instrument '{name}' length mismatch"
            )));
        }

        z.column_mut(j).assign(&Array1::from(values));
    }

    let entity_ids = entity_ids_i64(table, &id_col, "feiv")?;

    let result = greeners::panel::FE2SLS::fit(&y, &x, &z, &entity_ids, Some(terms.clone()))
        .map_err(|error| PluginError::new(format!("feiv failed: {error}")))?;

    let display = result.to_string();

    let summary = format!(
        "FE2SLS(k={}, n={}), R2={:.4}",
        result.params.len(),
        result.n_obs,
        result.r_squared
    );

    let names = result
        .variable_names
        .clone()
        .unwrap_or_else(|| terms.clone());

    let design_names = design_names_for(&names, x.ncols());

    let mut model = PluginModel::new("FE2SLSResult", summary)
        .with_coefficients(
            names,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display)
        .with_design_matrix(design_table(&x, &design_names)?);

    for (key, value) in [
        ("r2", result.r_squared),
        ("r_squared", result.r_squared),
        ("n_obs", result.n_obs as f64),
        ("n", result.n_obs as f64),
        ("n_entities", result.n_entities as f64),
        ("df_resid", result.df_resid as f64),
        ("sigma", result.sigma),
    ] {
        model.fit.insert(key.into(), value);
    }

    model.extras.insert(
        "inference".into(),
        PluginValue::Text(format!("{:?}", result.inference_type)),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_pcse(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &["id", "time", "intercept", "terms", "intercept_only"],
    )?;

    let (id_col, time_col) = resolve_panel_columns(options, "pcse")?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "pcse: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("pcse: y column must be a string"))?;

    let (y, x, terms) = panel_terms_and_design(table, y_name, args.get(2), options, "pcse")?;

    let entity_ids = entity_ids_i64(table, &id_col, "pcse")?;

    let time_ids = entity_ids_i64(table, &time_col, "pcse")?;

    let result = greeners::panel::PCSE::fit(&y, &x, &entity_ids, &time_ids, Some(terms.clone()))
        .map_err(|error| PluginError::new(format!("pcse failed: {error}")))?;

    let display = result.to_string();

    let summary = format!(
        "PCSE(k={}, n={}, entities={}), R2={:.4}",
        result.params.len(),
        result.n_obs,
        result.n_entities,
        result.r_squared
    );

    let names = result
        .variable_names
        .clone()
        .unwrap_or_else(|| terms.clone());

    let design_names = design_names_for(&names, x.ncols());

    let mut model = PluginModel::new("PcseResult", summary)
        .with_coefficients(
            names,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display)
        .with_design_matrix(design_table(&x, &design_names)?);

    for (key, value) in [
        ("r2", result.r_squared),
        ("r_squared", result.r_squared),
        ("n_obs", result.n_obs as f64),
        ("n", result.n_obs as f64),
        ("n_entities", result.n_entities as f64),
        ("t_periods", result.t_periods as f64),
        ("df_resid", result.df_resid as f64),
        ("sigma", result.sigma),
    ] {
        model.fit.insert(key.into(), value);
    }

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_xtgls(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &[
            "id",
            "time",
            "panels",
            "intercept",
            "terms",
            "intercept_only",
        ],
    )?;

    let (id_col, time_col) = resolve_panel_columns(options, "xtgls")?;

    let panels_name = option_string(options, "panels")?.unwrap_or_else(|| "hetero".to_string());

    let panels = match panels_name.as_str() {
        "corr" => greeners::panel::GlsPanels::Correlated,

        "hetero" | "heteroscedastic" => greeners::panel::GlsPanels::Hetero,

        _ => {
            return Err(PluginError::new(
                "xtgls: panels must be \"hetero\" or \"corr\"",
            ))
        }
    };

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "xtgls: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("xtgls: y column must be a string"))?;

    let (y, x, terms) = panel_terms_and_design(table, y_name, args.get(2), options, "xtgls")?;

    let entity_ids = entity_ids_i64(table, &id_col, "xtgls")?;

    let time_ids = entity_ids_i64(table, &time_col, "xtgls")?;

    let result =
        greeners::panel::PanelGLS::fit(&y, &x, &entity_ids, &time_ids, panels, Some(terms.clone()))
            .map_err(|error| PluginError::new(format!("xtgls failed: {error}")))?;

    let display = result.to_string();

    let summary = format!(
        "Panel GLS(k={}, n={}, entities={}), R2={:.4}",
        result.params.len(),
        result.n_obs,
        result.n_entities,
        result.r_squared
    );

    let names = result
        .variable_names
        .clone()
        .unwrap_or_else(|| terms.clone());

    let design_names = design_names_for(&names, x.ncols());

    let mut model = PluginModel::new("PanelGlsResult", summary)
        .with_coefficients(
            names,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display)
        .with_design_matrix(design_table(&x, &design_names)?);

    for (key, value) in [
        ("r2", result.r_squared),
        ("r_squared", result.r_squared),
        ("n_obs", result.n_obs as f64),
        ("n", result.n_obs as f64),
        ("n_entities", result.n_entities as f64),
        ("t_periods", result.t_periods as f64),
        ("df_resid", result.df_resid as f64),
        ("sigma", result.sigma),
    ] {
        model.fit.insert(key.into(), value);
    }

    model.extras.insert(
        "panels".into(),
        PluginValue::Text(format!("{:?}", result.panels)),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_pthresh(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &["q", "id", "intercept", "terms", "intercept_only"],
    )?;

    let q_name = option_string(options, "q")?
        .ok_or_else(|| PluginError::new("pthresh requires q=threshold_variable"))?;

    let id_name = option_string(options, "id")?
        .ok_or_else(|| PluginError::new("pthresh requires id=entity_column"))?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "pthresh: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("pthresh: y column must be a string"))?;

    let (y, x, terms) = panel_terms_and_design(table, y_name, args.get(2), options, "pthresh")?;

    let q = Array1::from(column_f64(table, &q_name)?);

    let ids = entity_ids_i64(table, &id_name, "pthresh")?;

    let entity_ids = Array1::from(ids);

    let result = greeners::PanelThreshold::fit(&y, &x, &q, &entity_ids)
        .map_err(|error| PluginError::new(format!("pthresh failed: {error}")))?;

    let display = result.to_string();

    let summary = format!(
        "Threshold(gamma={:.4}, n_search={}), R2={:.4}",
        result.threshold_gamma, result.n_search, result.r_squared
    );

    let mut names: Vec<String> = (0..result.params_regime1.len())
        .map(|i| format!("regime1_x{i}"))
        .collect();

    names.extend((0..result.params_regime2.len()).map(|i| format!("regime2_x{i}")));

    names.push("threshold".into());

    let mut params = result.params_regime1.to_vec();

    params.extend(result.params_regime2.iter().copied());

    params.push(result.threshold_gamma);

    let n = params.len();

    let zeros = vec![0.0; n];

    let mut model = PluginModel::new("ThresholdResult", summary)
        .with_coefficients(names, params, zeros, vec![0.0; n], vec![1.0; n])
        .with_display(display);

    model.fit.insert("threshold".into(), result.threshold_gamma);

    model
        .fit
        .insert("threshold_gamma".into(), result.threshold_gamma);

    model.fit.insert("r2".into(), result.r_squared);

    model.fit.insert("r_squared".into(), result.r_squared);

    model.fit.insert("ssr_min".into(), result.ssr_min);

    model.fit.insert("n_search".into(), result.n_search as f64);

    let r1_table = coef_table(
        &(0..result.params_regime1.len())
            .map(|i| format!("x{i}"))
            .collect::<Vec<_>>(),
        result.params_regime1.as_slice().unwrap_or(&[]),
        &vec![0.0; result.params_regime1.len()],
        &vec![0.0; result.params_regime1.len()],
        &vec![0.0; result.params_regime1.len()],
    )?;

    let r2_table = coef_table(
        &(0..result.params_regime2.len())
            .map(|i| format!("x{i}"))
            .collect::<Vec<_>>(),
        result.params_regime2.as_slice().unwrap_or(&[]),
        &vec![0.0; result.params_regime2.len()],
        &vec![0.0; result.params_regime2.len()],
        &vec![0.0; result.params_regime2.len()],
    )?;

    model
        .extras
        .insert("regime1".into(), PluginValue::Table(r1_table));

    model
        .extras
        .insert("regime2".into(), PluginValue::Table(r2_table));

    let _ = terms;

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_panel_diag(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    let op = option_string(options, "op")?
        .ok_or_else(|| PluginError::new("panel_diag: op option is required"))?;

    let dict = |entries: Vec<(&str, PluginValue)>| PluginValue::dict(entries);

    match op.as_str() {
        "bootstrap_stats" => {
            let table = match arg(args, 0, "boot")? {
                PluginValue::Table(table) => table,

                _ => {
                    return Err(PluginError::new(
                        "bootstrap_stats: first argument must be a table",
                    ))
                }
            };

            let alpha = match options.get("alpha") {
                Some(PluginValue::Float(value)) => *value,

                Some(PluginValue::Int(value)) => *value as f64,

                None | Some(PluginValue::Nil) => 0.05,

                _ => return Err(PluginError::new("bootstrap_stats: alpha must be numeric")),
            };

            let boot_coefs = table_all_f64_matrix(table, "bootstrap_stats")?;

            let se = greeners::Bootstrap::bootstrap_se(&boot_coefs);

            let (ci_low, ci_high) = greeners::Bootstrap::percentile_ci(&boot_coefs, alpha);

            Ok(dict(vec![
                ("se", PluginValue::float_array(se.to_vec())),
                ("ci_low", PluginValue::float_array(ci_low.to_vec())),
                ("ci_high", PluginValue::float_array(ci_high.to_vec())),
            ]))
        }

        "bootstrap_pairs" => {
            let y = Array1::from(plugin_value_f64_vec(arg(args, 0, "y")?, "y")?);

            let table = match arg(args, 1, "x")? {
                PluginValue::Table(table) => table,

                _ => {
                    return Err(PluginError::new(
                        "bootstrap_pairs: second argument must be a table",
                    ))
                }
            };

            let x = table_all_f64_matrix(table, "bootstrap_pairs")?;

            let n_boot = parse_nonneg_option(options, "n_boot", 1000, "bootstrap_pairs")?;

            let alpha = match options.get("alpha") {
                Some(PluginValue::Float(value)) => *value,

                Some(PluginValue::Int(value)) => *value as f64,

                None | Some(PluginValue::Nil) => 0.05,

                _ => return Err(PluginError::new("bootstrap_pairs: alpha must be numeric")),
            };

            let boot_coefs = greeners::Bootstrap::pairs_bootstrap(&y, &x, n_boot)
                .map_err(|error| PluginError::new(error.to_string()))?;

            let se = greeners::Bootstrap::bootstrap_se(&boot_coefs);

            let (ci_low, ci_high) = greeners::Bootstrap::percentile_ci(&boot_coefs, alpha);

            let replicates = PluginValue::List(
                boot_coefs
                    .columns()
                    .into_iter()
                    .map(|column| PluginValue::float_array(column.to_vec()))
                    .collect(),
            );

            Ok(dict(vec![
                ("se", PluginValue::float_array(se.to_vec())),
                ("ci_low", PluginValue::float_array(ci_low.to_vec())),
                ("ci_high", PluginValue::float_array(ci_high.to_vec())),
                ("replicates", replicates),
            ]))
        }

        "pooled_ols" => {
            let y = Array1::from(plugin_value_f64_vec(arg(args, 0, "y")?, "y")?);

            let table = match arg(args, 1, "x")? {
                PluginValue::Table(table) => table,

                _ => {
                    return Err(PluginError::new(
                        "pooled_ols: second argument must be a table",
                    ))
                }
            };

            let x = table_all_f64_matrix(table, "pooled_ols")?;

            let ols = greeners::OLS::fit(&y, &x, greeners::CovarianceType::NonRobust)
                .map_err(|error| PluginError::new(error.to_string()))?;

            let residuals = &y - &x.dot(&ols.params);

            Ok(dict(vec![
                ("params", PluginValue::float_array(ols.params.to_vec())),
                ("residuals", PluginValue::float_array(residuals.to_vec())),
                ("sigma", PluginValue::Float(ols.sigma)),
                ("df_resid", PluginValue::Int(ols.df_resid as i64)),
            ]))
        }

        "goldfeld_quandt" => {
            let residuals = Array1::from(plugin_value_f64_vec(
                arg(args, 0, "residuals")?,
                "residuals",
            )?);

            let split = match options.get("split") {
                Some(PluginValue::Float(value)) => *value,

                Some(PluginValue::Int(value)) => *value as f64,

                None | Some(PluginValue::Nil) => 0.2,

                _ => return Err(PluginError::new("goldfeld_quandt: split must be numeric")),
            };

            let (f, p, df1, df2) =
                greeners::SpecificationTests::goldfeld_quandt_test(&residuals, split)
                    .map_err(|error| PluginError::new(error.to_string()))?;

            Ok(dict(vec![
                ("f_stat", PluginValue::Float(f)),
                ("p_value", PluginValue::Float(p)),
                ("df1", PluginValue::Int(df1 as i64)),
                ("df2", PluginValue::Int(df2 as i64)),
            ]))
        }

        "breusch_pagan" => {
            let residuals = Array1::from(plugin_value_f64_vec(
                arg(args, 0, "residuals")?,
                "residuals",
            )?);

            let table = match arg(args, 1, "x")? {
                PluginValue::Table(table) => table,

                _ => {
                    return Err(PluginError::new(
                        "breusch_pagan: second argument must be a table",
                    ))
                }
            };

            let x = table_all_f64_matrix(table, "breusch_pagan")?;

            let (lm, p) = greeners::Diagnostics::breusch_pagan(&residuals, &x)
                .map_err(|error| PluginError::new(error.to_string()))?;

            Ok(dict(vec![
                ("lm_stat", PluginValue::Float(lm)),
                ("p_value", PluginValue::Float(p)),
            ]))
        }

        "bplm" => {
            let residuals = Array1::from(plugin_value_f64_vec(
                arg(args, 0, "residuals")?,
                "residuals",
            )?);

            let ids = plugin_value_i64_vec(arg(args, 1, "ids")?, "ids")?;

            let mut mapping = BTreeMap::new();

            let mut next = 0usize;

            let entity_ids: Vec<usize> = ids
                .into_iter()
                .map(|id| {
                    *mapping.entry(id).or_insert_with(|| {
                        let value = next;

                        next += 1;

                        value
                    })
                })
                .collect();

            let (lm, p) = greeners::PanelDiagnostics::breusch_pagan_lm(&residuals, &entity_ids)
                .map_err(|error| PluginError::new(error.to_string()))?;

            Ok(dict(vec![
                ("lm_stat", PluginValue::Float(lm)),
                ("p_value", PluginValue::Float(p)),
            ]))
        }

        "pesaran_cd" => {
            let residuals = Array1::from(plugin_value_f64_vec(
                arg(args, 0, "residuals")?,
                "residuals",
            )?);

            let ids = plugin_value_i64_vec(arg(args, 1, "ids")?, "ids")?;

            let mut mapping = BTreeMap::new();

            let mut next = 0usize;

            let entity_ids: Vec<usize> = ids
                .into_iter()
                .map(|id| {
                    *mapping.entry(id).or_insert_with(|| {
                        let value = next;

                        next += 1;

                        value
                    })
                })
                .collect();

            let (cd, p) = greeners::PanelDiagnostics::pesaran_cd(&residuals, &entity_ids)
                .map_err(|error| PluginError::new(error.to_string()))?;

            Ok(dict(vec![
                ("cd_stat", PluginValue::Float(cd)),
                ("p_value", PluginValue::Float(p)),
            ]))
        }

        "f_test_fe" => {
            let y = Array1::from(plugin_value_f64_vec(arg(args, 0, "y")?, "y")?);

            let table = match arg(args, 1, "x")? {
                PluginValue::Table(table) => table,

                _ => {
                    return Err(PluginError::new(
                        "f_test_fe: second argument must be a table",
                    ))
                }
            };

            let x = table_all_f64_matrix(table, "f_test_fe")?;

            let ssr_fe = arg(args, 2, "ssr_fe")?
                .as_f64()
                .ok_or_else(|| PluginError::new("f_test_fe: ssr_fe must be numeric"))?;

            let n = arg(args, 3, "n")?
                .as_i64()
                .ok_or_else(|| PluginError::new("f_test_fe: n must be integer"))?
                as usize;

            let n_entities = arg(args, 4, "n_entities")?
                .as_i64()
                .ok_or_else(|| PluginError::new("f_test_fe: n_entities must be integer"))?
                as usize;

            let k = arg(args, 5, "k")?
                .as_i64()
                .ok_or_else(|| PluginError::new("f_test_fe: k must be integer"))?
                as usize;

            let ols = greeners::OLS::fit(&y, &x, greeners::CovarianceType::NonRobust)
                .map_err(|error| PluginError::new(error.to_string()))?;

            let ssr_pooled = ols.sigma.powi(2) * ols.df_resid as f64;

            let (f, p) = greeners::PanelDiagnostics::f_test_fixed_effects(
                ssr_pooled, ssr_fe, n, n_entities, k,
            )
            .map_err(|error| PluginError::new(error.to_string()))?;

            Ok(dict(vec![
                ("f_stat", PluginValue::Float(f)),
                ("p_value", PluginValue::Float(p)),
                ("ssr_pooled", PluginValue::Float(ssr_pooled)),
            ]))
        }

        "chamberlain" => {
            let y = Array1::from(plugin_value_f64_vec(arg(args, 0, "y")?, "y")?);

            let table = match arg(args, 1, "x")? {
                PluginValue::Table(table) => table,

                _ => {
                    return Err(PluginError::new(
                        "chamberlain: second argument must be a table",
                    ))
                }
            };

            let x = table_all_f64_matrix(table, "chamberlain")?;

            let ids = plugin_value_i64_vec(arg(args, 2, "ids")?, "ids")?;

            let time = plugin_value_f64_vec(arg(args, 3, "time")?, "time")?;

            let (f_stat, p, k_active, df_denom, n_entities, t_count) =
                greeners::PanelDiagnostics::chamberlain(&y, &x, &ids, &time)
                    .map_err(|error| PluginError::new(error.to_string()))?;

            Ok(dict(vec![
                ("f_stat", PluginValue::Float(f_stat)),
                ("p_value", PluginValue::Float(p)),
                ("k_active", PluginValue::Int(k_active as i64)),
                ("df_denom", PluginValue::Int(df_denom as i64)),
                ("n_entities", PluginValue::Int(n_entities as i64)),
                ("t_count", PluginValue::Int(t_count as i64)),
            ]))
        }

        "ab_test" => {
            let y = Array1::from(plugin_value_f64_vec(arg(args, 0, "y")?, "y")?);

            let table = match arg(args, 1, "x")? {
                PluginValue::Table(table) => table,

                _ => return Err(PluginError::new("ab_test: second argument must be a table")),
            };

            let x = table_all_f64_matrix(table, "ab_test")?;

            let ids = plugin_value_i64_vec(arg(args, 2, "ids")?, "ids")?;

            let time = plugin_value_f64_vec(arg(args, 3, "time")?, "time")?;

            let (m1, p1, m2, p2) =
                greeners::PanelDiagnostics::arellano_bond_test(&y, &x, &ids, &time)
                    .map_err(|error| PluginError::new(error.to_string()))?;

            Ok(dict(vec![
                ("m1", PluginValue::Float(m1)),
                ("p1", PluginValue::Float(p1)),
                ("m2", PluginValue::Float(m2)),
                ("p2", PluginValue::Float(p2)),
            ]))
        }

        "mundlak" => {
            let y = Array1::from(plugin_value_f64_vec(arg(args, 0, "y")?, "y")?);

            let table = match arg(args, 1, "x")? {
                PluginValue::Table(table) => table,

                _ => return Err(PluginError::new("mundlak: second argument must be a table")),
            };

            let x = table_all_f64_matrix(table, "mundlak")?;

            let ids = plugin_value_i64_vec(arg(args, 2, "ids")?, "ids")?;

            let (f_stat, p, k, gamma, gamma_se) = greeners::PanelDiagnostics::mundlak(&y, &x, &ids)
                .map_err(|error| PluginError::new(error.to_string()))?;

            Ok(dict(vec![
                ("f_stat", PluginValue::Float(f_stat)),
                ("p_value", PluginValue::Float(p)),
                ("k", PluginValue::Int(k as i64)),
                ("gamma", PluginValue::float_array(gamma.to_vec())),
                ("gamma_se", PluginValue::float_array(gamma_se.to_vec())),
            ]))
        }

        "wooldridge" => {
            let y = Array1::from(plugin_value_f64_vec(arg(args, 0, "y")?, "y")?);

            let table = match arg(args, 1, "x")? {
                PluginValue::Table(table) => table,

                _ => {
                    return Err(PluginError::new(
                        "wooldridge: second argument must be a table",
                    ))
                }
            };

            let x = table_all_f64_matrix(table, "wooldridge")?;

            let ids = plugin_value_i64_vec(arg(args, 2, "ids")?, "ids")?;

            let time = plugin_value_f64_vec(arg(args, 3, "time")?, "time")?;

            let (rho, t_stat, p, n_pairs) =
                greeners::PanelDiagnostics::wooldridge_serial(&y, &x, &ids, &time)
                    .map_err(|error| PluginError::new(error.to_string()))?;

            Ok(dict(vec![
                ("rho", PluginValue::Float(rho)),
                ("t_stat", PluginValue::Float(t_stat)),
                ("p_value", PluginValue::Float(p)),
                ("n_pairs", PluginValue::Int(n_pairs as i64)),
            ]))
        }

        "lr_test" => {
            let ll_r = arg(args, 0, "ll_r")?
                .as_f64()
                .ok_or_else(|| PluginError::new("lr_test: ll_r must be numeric"))?;

            let ll_u = arg(args, 1, "ll_u")?
                .as_f64()
                .ok_or_else(|| PluginError::new("lr_test: ll_u must be numeric"))?;

            let k_r = arg(args, 2, "k_r")?
                .as_i64()
                .ok_or_else(|| PluginError::new("lr_test: k_r must be integer"))?
                as usize;

            let k_u = arg(args, 3, "k_u")?
                .as_i64()
                .ok_or_else(|| PluginError::new("lr_test: k_u must be integer"))?
                as usize;

            let result = greeners::ModelSelection::lr_test(ll_r, ll_u, k_r, k_u)
                .map_err(|error| PluginError::new(error.to_string()))?;

            Ok(dict(vec![
                ("display", PluginValue::Text(result.to_string())),
                ("lr_stat", PluginValue::Float(result.lr_stat)),
                ("df", PluginValue::Int(result.df as i64)),
                ("p_value", PluginValue::Float(result.p_value)),
                ("ll_restricted", PluginValue::Float(result.ll_restricted)),
                (
                    "ll_unrestricted",
                    PluginValue::Float(result.ll_unrestricted),
                ),
            ]))
        }

        "akaike_weights" => {
            let aics = plugin_value_f64_vec(arg(args, 0, "aics")?, "aics")?;

            let (deltas, weights) = greeners::ModelSelection::akaike_weights(&aics);

            Ok(dict(vec![
                ("deltas", PluginValue::float_array(deltas)),
                ("weights", PluginValue::float_array(weights)),
            ]))
        }

        "robust_hausman" => {
            let fe_beta = Array1::from(plugin_value_f64_vec(arg(args, 0, "fe_beta")?, "fe_beta")?);

            let re_beta = Array1::from(plugin_value_f64_vec(arg(args, 1, "re_beta")?, "re_beta")?);

            let fe_vcov = match arg(args, 2, "fe_vcov")? {
                PluginValue::Table(table) => table_all_f64_matrix(table, "robust_hausman")?,

                _ => return Err(PluginError::new("robust_hausman: fe_vcov must be a table")),
            };

            let re_vcov = match arg(args, 3, "re_vcov")? {
                PluginValue::Table(table) => table_all_f64_matrix(table, "robust_hausman")?,

                _ => return Err(PluginError::new("robust_hausman: re_vcov must be a table")),
            };

            let result = greeners::panel_robust::RobustHausman::compare_arrays(
                &fe_beta, &re_beta, &fe_vcov, &re_vcov, None,
            )
            .map_err(|error| PluginError::new(error.to_string()))?;

            Ok(dict(vec![(
                "display",
                PluginValue::Text(result.to_string()),
            )]))
        }

        "robust_ftest" => {
            let beta = Array1::from(plugin_value_f64_vec(arg(args, 0, "beta")?, "beta")?);

            let vcov = match arg(args, 1, "vcov")? {
                PluginValue::Table(table) => table_all_f64_matrix(table, "robust_ftest")?,

                _ => return Err(PluginError::new("robust_ftest: vcov must be a table")),
            };

            let indices = plugin_value_i64_vec(arg(args, 2, "indices")?, "indices")?
                .into_iter()
                .map(|value| value as usize)
                .collect::<Vec<_>>();

            let names = string_list(args.get(3))?;

            let n = arg(args, 4, "n")?
                .as_i64()
                .ok_or_else(|| PluginError::new("robust_ftest: n must be integer"))?
                as usize;

            let result = greeners::panel_robust::RobustFTest::test(
                &beta,
                &vcov,
                &indices,
                names.as_deref(),
                n,
            )
            .map_err(|error| PluginError::new(error.to_string()))?;

            Ok(dict(vec![(
                "display",
                PluginValue::Text(result.to_string()),
            )]))
        }

        other => Err(PluginError::new(format!(
            "panel_diag: unknown op '{other}'"
        ))),
    }
}

pub(super) fn handle_sur(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &[])?;

    let tables = match arg(args, 0, "equations")? {
        PluginValue::List(items) => items
            .iter()
            .map(|item| match item {
                PluginValue::Table(table) => Ok(table),

                _ => Err(PluginError::new("sur: equations must be tables")),
            })
            .collect::<Result<Vec<_>, _>>()?,

        _ => {
            return Err(PluginError::new(
                "sur: first argument must be equation tables",
            ))
        }
    };

    let names = string_list(args.get(1))?.unwrap_or_default();

    let eq_var_names = plugin_nested_string_lists(args.get(2))?;

    let mut equations = Vec::with_capacity(tables.len());

    for (index, table) in tables.iter().enumerate() {
        let (y, x) = equation_table_yx(table, "sur")?;

        let name = names
            .get(index)
            .cloned()
            .unwrap_or_else(|| format!("eq{index}"));

        equations.push(greeners::SurEquation { y, x, name });
    }

    let result =
        greeners::SUR::fit(&equations).map_err(|error| PluginError::new(error.to_string()))?;

    let thick = "═".repeat(78);

    let thin = "─".repeat(78);

    let mut display = String::new();

    display.push_str(&format!("\n{thick}\n"));

    display.push_str(&format!(
        "{:^78}\n",
        " Seemingly Unrelated Regressions (SUR) "
    ));

    display.push_str(&format!("{:^78}\n", "Zellner's Efficient Estimator"));

    display.push_str(&format!("{thin}\n"));

    display.push_str(" Cross-Equation Error Correlation (Σ):\n");

    for row in result.sigma_cross.rows() {
        display.push_str("  [");

        for v in row {
            display.push_str(&format!(" {:>8.4}", v));
        }

        display.push_str(" ]\n");
    }

    for (eq_index, eq) in result.equations.iter().enumerate() {
        display.push_str(&format!("\n{:-^78}\n", format!(" Equation: {} ", eq.name)));

        display.push_str(&format!(
            "{:<20} {:>10} {:>10} {:>8} {:>8}\n",
            "Variable", "Coef", "Std Err", "t", "P>|t|"
        ));

        display.push_str(&format!("{thin}\n"));

        let vnames = eq_var_names.get(eq_index);

        for i in 0..eq.params.len() {
            let vname = vnames
                .and_then(|names| names.get(i))
                .map(|s| s.as_str())
                .unwrap_or("?");

            display.push_str(&format!(
                "{:<20} {:>10.4} {:>10.4} {:>8.3} {:>8.3}\n",
                vname, eq.params[i], eq.std_errors[i], eq.t_values[i], eq.p_values[i]
            ));
        }

        display.push_str(&format!(" R² = {:.4}\n", eq.r_squared));
    }

    display.push_str(&format!("{thick}\n"));

    let n_eq = result.equations.len();

    let n_obs_approx = result
        .equations
        .first()
        .map(|eq| eq.params.len())
        .unwrap_or(0);

    let summary = format!(
        "SUR(equations={}, n≈{}), system-R2={:.4}",
        n_eq, n_obs_approx, result.system_r2
    );

    let mut flat_names = Vec::new();

    let mut params = Vec::new();

    let mut std_errors = Vec::new();

    let mut t_values = Vec::new();

    let mut p_values = Vec::new();

    for eq in &result.equations {
        for i in 0..eq.params.len() {
            flat_names.push(if i == 0 {
                format!("{}:_cons", eq.name)
            } else {
                format!("{}:x{i}", eq.name)
            });

            params.push(eq.params[i]);

            std_errors.push(eq.std_errors[i]);

            t_values.push(eq.t_values[i]);

            p_values.push(eq.p_values[i]);
        }
    }

    let coefficients = coef_table(&flat_names, &params, &std_errors, &t_values, &p_values)?;

    let mut model = PluginModel::new("SurResult", summary)
        .with_coefficients(flat_names, params, std_errors, t_values, p_values)
        .with_display(display);

    model.fit.insert("n_equations".into(), n_eq as f64);

    model.fit.insert("system_r2".into(), result.system_r2);

    model.extras.insert(
        "eq_var_names".into(),
        PluginValue::List(
            eq_var_names
                .into_iter()
                .map(|names| PluginValue::List(names.into_iter().map(PluginValue::Text).collect()))
                .collect(),
        ),
    );

    model
        .extras
        .insert("coefficients".into(), PluginValue::Table(coefficients));

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("n_equations", PluginValue::Int(n_eq as i64)),
            ("system_r2", PluginValue::Float(result.system_r2)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_threesl(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &[])?;

    let z_table = match arg(args, 0, "instruments")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "threesl: first argument must be instruments table",
            ))
        }
    };

    let z = table_all_f64_matrix(z_table, "threesl")?;

    let tables = match arg(args, 1, "equations")? {
        PluginValue::List(items) => items
            .iter()
            .map(|item| match item {
                PluginValue::Table(table) => Ok(table),

                _ => Err(PluginError::new("threesl: equations must be tables")),
            })
            .collect::<Result<Vec<_>, _>>()?,

        _ => {
            return Err(PluginError::new(
                "threesl: second argument must be equation tables",
            ))
        }
    };

    let names = string_list(args.get(2))?.unwrap_or_default();

    let eq_var_names = plugin_nested_string_lists(args.get(3))?;

    let mut equations = Vec::with_capacity(tables.len());

    for (index, table) in tables.iter().enumerate() {
        let (y, x) = equation_table_yx(table, "threesl")?;

        let name = names
            .get(index)
            .cloned()
            .unwrap_or_else(|| format!("eq{index}"));

        let var_names = eq_var_names.get(index).cloned().unwrap_or_default();

        equations.push(greeners::Equation {
            y,

            x,

            name,

            var_names,
        });
    }

    let result = greeners::ThreeSLS::fit(&equations, &z)
        .map_err(|error| PluginError::new(format!("threesl: {error}")))?;

    let n_eq = result.equations.len();

    let n_obs_approx = result
        .equations
        .first()
        .map(|eq| eq.params.len())
        .unwrap_or(0);

    let summary = format!(
        "3SLS(equations={}, n≈{}), system-R2={:.4}",
        n_eq, n_obs_approx, result.system_r2
    );

    let display = result.to_string();

    let mut flat_names = Vec::new();

    let mut params = Vec::new();

    let mut std_errors = Vec::new();

    let mut t_values = Vec::new();

    let mut p_values = Vec::new();

    for eq in &result.equations {
        for i in 0..eq.params.len() {
            let base = eq
                .var_names
                .get(i)
                .cloned()
                .unwrap_or_else(|| format!("x{i}"));

            flat_names.push(format!("{}:{}", eq.name, base));

            params.push(eq.params[i]);

            std_errors.push(eq.std_errors[i]);

            t_values.push(eq.t_values[i]);

            p_values.push(eq.p_values[i]);
        }
    }

    let coefficients = coef_table(&flat_names, &params, &std_errors, &t_values, &p_values)?;

    let mut model = PluginModel::new("ThreeSLSResult", summary)
        .with_coefficients(flat_names, params, std_errors, t_values, p_values)
        .with_display(display);

    model.fit.insert("n_equations".into(), n_eq as f64);

    model.fit.insert("system_r2".into(), result.system_r2);

    model.extras.insert(
        "eq_var_names".into(),
        PluginValue::List(
            eq_var_names
                .into_iter()
                .map(|names| PluginValue::List(names.into_iter().map(PluginValue::Text).collect()))
                .collect(),
        ),
    );

    model
        .extras
        .insert("coefficients".into(), PluginValue::Table(coefficients));

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("n_equations", PluginValue::Int(n_eq as i64)),
            ("system_r2", PluginValue::Float(result.system_r2)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_fmols(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["terms"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "fmols: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("fmols: y column must be a string"))?;

    let x_names = string_list(args.get(2))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("fmols: regressor list cannot be empty"))?;

    let mut design_options = BTreeMap::new();

    if let Some(terms) = options.get("terms") {
        design_options.insert("terms".to_string(), terms.clone());
    }

    let x_value = PluginValue::List(x_names.iter().cloned().map(PluginValue::Text).collect());

    let (y, x, _display_terms) = build_table_design(
        table,
        y_name,
        Some(&x_value),
        &design_options,
        true,
        "const",
        "fmols",
    )?;

    let result = greeners::fmols::FMOLS::fit(&y, &x, Some(x_names))
        .map_err(|error| PluginError::new(error.to_string()))?;

    let summary = format!(
        "FMOLS(k={}, n={}), R2={:.4}",
        result.n_regressors, result.n_obs, result.r_squared
    );

    let display = result.to_string();

    let coefficients = coef_table(
        &result.variable_names,
        result.beta.as_slice().unwrap_or(&[]),
        result.beta_se.as_slice().unwrap_or(&[]),
        result.beta_t.as_slice().unwrap_or(&[]),
        result.beta_p.as_slice().unwrap_or(&[]),
    )?;

    let omega = matrix_table_auto(&result.omega, "col")?;

    let mut model = PluginModel::new("FmolsResult", summary)
        .with_coefficients(
            result.variable_names.clone(),
            result.beta.to_vec(),
            result.beta_se.to_vec(),
            result.beta_t.to_vec(),
            result.beta_p.to_vec(),
        )
        .with_display(display);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model
        .fit
        .insert("n_regressors".into(), result.n_regressors as f64);

    model
        .fit
        .insert("bandwidth".into(), result.bandwidth as f64);

    model.fit.insert("r_squared".into(), result.r_squared);

    model.fit.insert("alpha".into(), result.alpha);

    model.fit.insert("alpha_se".into(), result.alpha_se);

    model
        .extras
        .insert("coefficients".into(), PluginValue::Table(coefficients));

    model
        .extras
        .insert("omega".into(), PluginValue::Table(omega));

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_regressors", PluginValue::Int(result.n_regressors as i64)),
            ("bandwidth", PluginValue::Int(result.bandwidth as i64)),
            ("r_squared", PluginValue::Float(result.r_squared)),
            ("alpha", PluginValue::Float(result.alpha)),
            ("alpha_se", PluginValue::Float(result.alpha_se)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_fcoef(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["z", "points", "terms"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "fcoef: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("fcoef: y column must be a string"))?;

    let x_names = string_list(args.get(2))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("fcoef: regressor list cannot be empty"))?;

    let mut design_options = BTreeMap::new();

    if let Some(terms) = options.get("terms") {
        design_options.insert("terms".to_string(), terms.clone());
    }

    let x_value = PluginValue::List(x_names.iter().cloned().map(PluginValue::Text).collect());

    let (y, x, _display_terms) = build_table_design(
        table,
        y_name,
        Some(&x_value),
        &design_options,
        true,
        "const",
        "fcoef",
    )?;

    let z_col = option_string(options, "z")?
        .ok_or_else(|| PluginError::new("fcoef() requires z=\"moderator\" option"))?;

    let n_points = match options.get("points") {
        Some(PluginValue::Int(value)) if *value >= 0 => *value as usize,

        Some(PluginValue::Float(value)) if *value >= 0.0 => *value as usize,

        None | Some(PluginValue::Nil) => 20,

        _ => {
            return Err(PluginError::new(
                "fcoef: points must be a non-negative integer",
            ))
        }
    };

    let z = Array1::from(
        column_f64(table, &z_col)
            .map_err(|error| PluginError::new(format!("fcoef: moderator '{z_col}': {error}")))?,
    );

    let result = greeners::functional_coef::FunctionalCoef::fit(
        &y,
        &x,
        &z,
        None,
        n_points,
        Some(x_names),
        Some(z_col),
    )
    .map_err(|error| PluginError::new(error.to_string()))?;

    let mut coef_col_names = vec!["const".to_string()];

    coef_col_names.extend(result.variable_names.iter().cloned());

    let summary = format!(
        "FunctionalCoef(n_points={}, k={}, n={}), R2={:.4}",
        result.n_points, result.n_regressors, result.n_obs, result.r_squared
    );

    let display = result.to_string();

    let coefficients = matrix_table(&result.coefficients, &coef_col_names)?;

    let std_errors = matrix_table(&result.std_errors, &coef_col_names)?;

    let mut model = PluginModel::new("FunctionalCoefResult", summary).with_display(display);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model.fit.insert("n_points".into(), result.n_points as f64);

    model
        .fit
        .insert("n_regressors".into(), result.n_regressors as f64);

    model.fit.insert("bandwidth".into(), result.bandwidth);

    model.fit.insert("r_squared".into(), result.r_squared);

    model
        .extras
        .insert("coefficients".into(), PluginValue::Table(coefficients));

    model
        .extras
        .insert("std_errors".into(), PluginValue::Table(std_errors));

    model.extras.insert(
        "z_points".into(),
        PluginValue::float_array(result.z_points.to_vec()),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_points", PluginValue::Int(result.n_points as i64)),
            ("n_regressors", PluginValue::Int(result.n_regressors as i64)),
            ("bandwidth", PluginValue::Float(result.bandwidth)),
            ("r_squared", PluginValue::Float(result.r_squared)),
            ("kernel", PluginValue::Text(format!("{:?}", result.kernel))),
            (
                "moderator_name",
                PluginValue::Text(result.moderator_name.clone()),
            ),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_mfvar(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["agg", "lags"])?;

    let low_table = match arg(args, 0, "low frequency data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "mfvar: first argument must be a DataFrame/table",
            ))
        }
    };

    let low_vars = string_list(args.get(1))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("mfvar: low frequency variable list is empty"))?;

    let high_table = match arg(args, 2, "high frequency data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "mfvar: third argument must be a DataFrame/table",
            ))
        }
    };

    let high_vars = string_list(args.get(3))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("mfvar: high frequency variable list is empty"))?;

    let agg_ratio = match options.get("agg") {
        Some(PluginValue::Int(value)) if *value >= 0 => *value as usize,

        Some(PluginValue::Float(value)) if *value >= 0.0 => *value as usize,

        None | Some(PluginValue::Nil) => 3,

        _ => {
            return Err(PluginError::new(
                "mfvar: agg must be a non-negative integer",
            ))
        }
    };

    let lags = match options.get("lags") {
        Some(PluginValue::Int(value)) if *value >= 0 => *value as usize,

        Some(PluginValue::Float(value)) if *value >= 0.0 => *value as usize,

        None | Some(PluginValue::Nil) => 1,

        _ => {
            return Err(PluginError::new(
                "mfvar: lags must be a non-negative integer",
            ))
        }
    };

    let y_low = table_column_matrix(low_table, &low_vars, "mfvar")?;

    let y_high = table_column_matrix(high_table, &high_vars, "mfvar")?;

    let result = greeners::mfvar::MFVAR::fit(
        &y_low,
        &y_high,
        agg_ratio,
        lags,
        Some(low_vars),
        Some(high_vars),
    )
    .map_err(|error| PluginError::new(error.to_string()))?;

    let lag_names: Vec<String> = (1..=result.lags)
        .flat_map(|lag| {
            result
                .var_names
                .iter()
                .map(move |name| format!("L{lag}.{name}"))
        })
        .collect();

    let summary = format!(
        "MfVar(k={}, n={}, lags={}), AIC={:.4}",
        result.n_vars, result.n_obs, result.lags, result.aic
    );

    let display = result.to_string();

    let coefficients = matrix_table(&result.coeffs, &lag_names)?;

    let std_errors = matrix_table(&result.std_errors, &lag_names)?;

    let t_values = matrix_table(&result.t_values, &lag_names)?;

    let p_values = matrix_table(&result.p_values, &lag_names)?;

    let aggregated = matrix_table_auto(&result.aggregated, "col")?;

    let resid_cov = matrix_table(&result.resid_cov, &result.var_names)?;

    let mut model = PluginModel::new("MfVarResult", summary).with_display(display);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model.fit.insert("n_vars".into(), result.n_vars as f64);

    model.fit.insert("lags".into(), result.lags as f64);

    model
        .fit
        .insert("agg_ratio".into(), result.agg_ratio as f64);

    model.fit.insert("aic".into(), result.aic);

    model.fit.insert("bic".into(), result.bic);

    model
        .extras
        .insert("coefficients".into(), PluginValue::Table(coefficients));

    model
        .extras
        .insert("std_errors".into(), PluginValue::Table(std_errors));

    model
        .extras
        .insert("t_values".into(), PluginValue::Table(t_values));

    model
        .extras
        .insert("p_values".into(), PluginValue::Table(p_values));

    model.extras.insert(
        "midas_weights".into(),
        PluginValue::float_array(result.midas_weights.to_vec()),
    );

    model.extras.insert(
        "midas_theta".into(),
        PluginValue::float_array(result.midas_theta.to_vec()),
    );

    model
        .extras
        .insert("aggregated".into(), PluginValue::Table(aggregated));

    model
        .extras
        .insert("resid_cov".into(), PluginValue::Table(resid_cov));

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_vars", PluginValue::Int(result.n_vars as i64)),
            ("lags", PluginValue::Int(result.lags as i64)),
            ("agg_ratio", PluginValue::Int(result.agg_ratio as i64)),
            ("aic", PluginValue::Float(result.aic)),
            ("bic", PluginValue::Float(result.bic)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_fapanel(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["id", "period", "factors", "terms"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "fapanel: first argument must be a DataFrame/table",
            ))
        }
    };

    let aux_table = match arg(args, 1, "aux data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "fapanel: second argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 2, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("fapanel: y column must be a string"))?;

    let x_names = string_list(args.get(3))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("fapanel: regressor list cannot be empty"))?;

    let mut design_options = BTreeMap::new();

    if let Some(terms) = options.get("terms") {
        design_options.insert("terms".to_string(), terms.clone());
    }

    let x_value = PluginValue::List(x_names.iter().cloned().map(PluginValue::Text).collect());

    let (y, x, _display_terms) = build_table_design(
        table,
        y_name,
        Some(&x_value),
        &design_options,
        true,
        "const",
        "fapanel",
    )?;

    let aux_col_names: Vec<String> = aux_table
        .columns
        .iter()
        .map(|(name, _)| name.clone())
        .collect();

    let aux_mat = table_column_matrix(aux_table, &aux_col_names, "fapanel")?;

    let id_col = option_string(options, "id")?
        .ok_or_else(|| PluginError::new("fapanel() requires id=\"column\" option"))?;

    let period_col = option_string(options, "period")?
        .ok_or_else(|| PluginError::new("fapanel() requires period=\"column\" option"))?;

    let n_factors = match options.get("factors") {
        Some(PluginValue::Int(value)) if *value >= 0 => *value as usize,

        Some(PluginValue::Float(value)) if *value >= 0.0 => *value as usize,

        None | Some(PluginValue::Nil) => 2,

        _ => return Err(PluginError::new("fapanel: factors must be an integer")),
    };

    let entity_ids = entity_ids_i64(table, &id_col, "fapanel")?;

    let period_ids = entity_ids_i64(table, &period_col, "fapanel")?;

    let result = greeners::fa_panel::FAPanel::fit(
        &y,
        &x,
        &aux_mat,
        &entity_ids,
        &period_ids,
        n_factors,
        Some(x_names),
    )
    .map_err(|error| PluginError::new(error.to_string()))?;

    let summary = format!(
        "FaPanel(k={}, factors={}, n={}), R2={:.4}",
        result.n_regressors, result.n_factors, result.n_obs, result.r_squared
    );

    let display = result.to_string();

    let regressor_table = coef_table(
        &result.regressor_names,
        result.beta.as_slice().unwrap_or(&[]),
        result.beta_se.as_slice().unwrap_or(&[]),
        result.beta_t.as_slice().unwrap_or(&[]),
        result.beta_p.as_slice().unwrap_or(&[]),
    )?;

    let factor_table = coef_table(
        &result.factor_names,
        result.gamma.as_slice().unwrap_or(&[]),
        result.gamma_se.as_slice().unwrap_or(&[]),
        result.gamma_t.as_slice().unwrap_or(&[]),
        result.gamma_p.as_slice().unwrap_or(&[]),
    )?;

    let factors = matrix_table(&result.factors, &result.factor_names)?;

    let mut model = PluginModel::new("FaPanelResult", summary)
        .with_coefficients(
            result.regressor_names.clone(),
            result.beta.to_vec(),
            result.beta_se.to_vec(),
            result.beta_t.to_vec(),
            result.beta_p.to_vec(),
        )
        .with_display(display);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model
        .fit
        .insert("n_entities".into(), result.n_entities as f64);

    model
        .fit
        .insert("n_regressors".into(), result.n_regressors as f64);

    model
        .fit
        .insert("n_factors".into(), result.n_factors as f64);

    model.fit.insert("r_squared".into(), result.r_squared);

    model.extras.insert(
        "regressor_coefficients".into(),
        PluginValue::Table(regressor_table),
    );

    model.extras.insert(
        "factor_coefficients".into(),
        PluginValue::Table(factor_table),
    );

    model
        .extras
        .insert("factors".into(), PluginValue::Table(factors));

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_entities", PluginValue::Int(result.n_entities as i64)),
            ("n_regressors", PluginValue::Int(result.n_regressors as i64)),
            ("n_factors", PluginValue::Int(result.n_factors as i64)),
            ("r_squared", PluginValue::Float(result.r_squared)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_panel_tobit(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["id", "censor", "terms", "intercept"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "panel_tobit: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("panel_tobit: y column must be a string"))?;

    let (y, x, names) = build_table_design(
        table,
        y_name,
        args.get(2),
        options,
        true,
        "const",
        "panel_tobit",
    )?;

    let id_col = option_string(options, "id")?
        .ok_or_else(|| PluginError::new("panel_tobit() requires id=\"column\" option"))?;

    let panel_ids = entity_ids_i64(table, &id_col, "panel_tobit")?;

    let censor = match options.get("censor") {
        Some(PluginValue::Float(value)) => *value,

        Some(PluginValue::Int(value)) => *value as f64,

        None | Some(PluginValue::Nil) => 0.0,

        _ => 0.0,
    };

    let result =
        greeners::panel_tobit::PanelTobit::fit(&y, &x, &panel_ids, censor, Some(names.clone()))
            .map_err(|error| PluginError::new(error.to_string()))?;

    let terms = result.variable_names.clone().unwrap_or(names);

    let summary = format!(
        "PanelTobit(k={}, n={}, panels={}), logLik={:.4}",
        result.beta.len(),
        result.n_obs,
        result.n_panels,
        result.log_likelihood
    );

    let display = result.to_string();

    let coefficients = coef_table(
        &terms,
        result.beta.as_slice().unwrap_or(&[]),
        result.std_errors.as_slice().unwrap_or(&[]),
        result.t_values.as_slice().unwrap_or(&[]),
        result.p_values.as_slice().unwrap_or(&[]),
    )?;

    let mut model = PluginModel::new("PanelTobitResult", summary)
        .with_coefficients(
            terms,
            result.beta.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model.fit.insert("n_panels".into(), result.n_panels as f64);

    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);

    model.fit.insert("log_lik".into(), result.log_likelihood);

    model.fit.insert("sigma_alpha".into(), result.sigma_alpha);

    model
        .fit
        .insert("sigma_epsilon".into(), result.sigma_epsilon);

    model.fit.insert("rho".into(), result.rho);

    model.fit.insert("censor_left".into(), result.censor_left);

    model
        .extras
        .insert("coefficients".into(), PluginValue::Table(coefficients));

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_panels", PluginValue::Int(result.n_panels as i64)),
            ("log_likelihood", PluginValue::Float(result.log_likelihood)),
            ("sigma_alpha", PluginValue::Float(result.sigma_alpha)),
            ("sigma_epsilon", PluginValue::Float(result.sigma_epsilon)),
            ("rho", PluginValue::Float(result.rho)),
            ("censor_left", PluginValue::Float(result.censor_left)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_panel_heckman(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &[
            "id",
            "outcome_y",
            "outcome_x",
            "selection_z",
            "selection_w",
            "outcome_terms",
            "selection_terms",
        ],
    )?;

    let table = match arg(args, 0, "outcome data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "panel_heckman: first argument must be a DataFrame/table",
            ))
        }
    };

    let selection_table = match arg(args, 1, "selection data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "panel_heckman: second argument must be a DataFrame/table",
            ))
        }
    };

    let outcome_y = option_string(options, "outcome_y")?
        .ok_or_else(|| PluginError::new("panel_heckman: outcome_y is required"))?;

    let selection_z = option_string(options, "selection_z")?
        .ok_or_else(|| PluginError::new("panel_heckman: selection_z is required"))?;

    let outcome_x = string_list(options.get("outcome_x"))?.unwrap_or_default();

    let selection_w = string_list(options.get("selection_w"))?.unwrap_or_default();

    let mut outcome_options = BTreeMap::new();

    if let Some(terms) = options.get("outcome_terms") {
        outcome_options.insert("terms".to_string(), terms.clone());
    }

    let mut selection_options = BTreeMap::new();

    if let Some(terms) = options.get("selection_terms") {
        selection_options.insert("terms".to_string(), terms.clone());
    }

    let outcome_x_value =
        PluginValue::List(outcome_x.iter().cloned().map(PluginValue::Text).collect());

    let selection_w_value =
        PluginValue::List(selection_w.iter().cloned().map(PluginValue::Text).collect());

    let (y, x, _out_terms) = build_table_design(
        table,
        &outcome_y,
        Some(&outcome_x_value),
        &outcome_options,
        true,
        "const",
        "panel_heckman",
    )?;

    let (_z_dummy, w, _sel_terms) = build_table_design(
        selection_table,
        &selection_z,
        Some(&selection_w_value),
        &selection_options,
        true,
        "const",
        "panel_heckman",
    )?;

    let z_vec = column_bool_like(selection_table, &selection_z, "panel_heckman")?;

    let id_col = option_string(options, "id")?
        .ok_or_else(|| PluginError::new("panel_heckman() requires id=\"column\" option"))?;

    let panel_ids = entity_ids_i64(table, &id_col, "panel_heckman")?;

    let result = greeners::panel_heckman::PanelHeckman::fit(
        &z_vec,
        &y,
        &w,
        &x,
        &panel_ids,
        Some(selection_w.clone()),
        Some(outcome_x.clone()),
    )
    .map_err(|error| PluginError::new(error.to_string()))?;

    let sel_names: Vec<String> = std::iter::once("const".to_string())
        .chain(result.sel_names.clone().unwrap_or_default())
        .collect();

    let out_names: Vec<String> = std::iter::once("const".to_string())
        .chain(result.out_names.clone().unwrap_or_default())
        .collect();

    let summary = format!(
        "PanelHeckman(k_out={}, k_sel={}, n={}), rho={:.4}",
        result.beta.len(),
        result.gamma.len(),
        result.n_obs,
        result.rho
    );

    let display = result.to_string();

    let selection_table = coef_table(
        &sel_names,
        result.gamma.as_slice().unwrap_or(&[]),
        result.gamma_se.as_slice().unwrap_or(&[]),
        result.gamma_t.as_slice().unwrap_or(&[]),
        result.gamma_p.as_slice().unwrap_or(&[]),
    )?;

    let outcome_table = coef_table(
        &out_names,
        result.beta.as_slice().unwrap_or(&[]),
        result.beta_se.as_slice().unwrap_or(&[]),
        result.beta_t.as_slice().unwrap_or(&[]),
        result.beta_p.as_slice().unwrap_or(&[]),
    )?;

    let mut model = PluginModel::new("PanelHeckmanResult", summary)
        .with_coefficients(
            out_names,
            result.beta.to_vec(),
            result.beta_se.to_vec(),
            result.beta_t.to_vec(),
            result.beta_p.to_vec(),
        )
        .with_display(display);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model
        .fit
        .insert("n_selected".into(), result.n_selected as f64);

    model.fit.insert("n_panels".into(), result.n_panels as f64);

    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);

    model.fit.insert("log_lik".into(), result.log_likelihood);

    model.fit.insert("rho".into(), result.rho);

    model.fit.insert("sigma".into(), result.sigma);

    model.fit.insert("sigma_alpha".into(), result.sigma_alpha);

    model.fit.insert("sigma_nu".into(), result.sigma_nu);

    model.fit.insert("imr_mean".into(), result.imr_mean);

    model.fit.insert("imr_coef".into(), result.imr_coef);

    model.extras.insert(
        "selection_coefficients".into(),
        PluginValue::Table(selection_table),
    );

    model.extras.insert(
        "outcome_coefficients".into(),
        PluginValue::Table(outcome_table),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_selected", PluginValue::Int(result.n_selected as i64)),
            ("n_panels", PluginValue::Int(result.n_panels as i64)),
            ("log_likelihood", PluginValue::Float(result.log_likelihood)),
            ("rho", PluginValue::Float(result.rho)),
            ("sigma", PluginValue::Float(result.sigma)),
            ("sigma_alpha", PluginValue::Float(result.sigma_alpha)),
            ("sigma_nu", PluginValue::Float(result.sigma_nu)),
            ("imr_mean", PluginValue::Float(result.imr_mean)),
            ("imr_coef", PluginValue::Float(result.imr_coef)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_panel_qreg(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["id", "tau", "terms"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "panel_qreg: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("panel_qreg: y column must be a string"))?;

    let x_names = string_list(args.get(2))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("panel_qreg: regressor list cannot be empty"))?;

    let mut design_options = BTreeMap::new();

    if let Some(terms) = options.get("terms") {
        design_options.insert("terms".to_string(), terms.clone());
    }

    let x_value = PluginValue::List(x_names.iter().cloned().map(PluginValue::Text).collect());

    let (y, x, _display_terms) = build_table_design(
        table,
        y_name,
        Some(&x_value),
        &design_options,
        false,
        "",
        "panel_qreg",
    )?;

    let id_col = option_string(options, "id")?
        .ok_or_else(|| PluginError::new("panel_qreg() requires id=\"column\" option"))?;

    let tau = match options.get("tau") {
        Some(PluginValue::Float(value)) => *value,

        Some(PluginValue::Int(value)) => *value as f64,

        None | Some(PluginValue::Nil) => 0.5,

        _ => 0.5,
    };

    let entity_ids = entity_ids_i64(table, &id_col, "panel_qreg")?;

    let result = greeners::panel_quantile::PanelQuantile::fit(
        &y,
        &x,
        &entity_ids,
        tau,
        Some(x_names.clone()),
    )
    .map_err(|error| PluginError::new(error.to_string()))?;

    let terms = result.variable_names.clone().unwrap_or(x_names);

    let summary = format!(
        "PanelQuantile(tau={:.2}, k={}, n={}), pseudoR2={:.4}",
        result.tau,
        result.beta.len(),
        result.n_obs,
        result.pseudo_r2
    );

    let display = result.to_string();

    let coefficients = coef_table(
        &terms,
        result.beta.as_slice().unwrap_or(&[]),
        result.std_errors.as_slice().unwrap_or(&[]),
        result.t_values.as_slice().unwrap_or(&[]),
        result.p_values.as_slice().unwrap_or(&[]),
    )?;

    let mut model = PluginModel::new("PanelQuantileResult", summary)
        .with_coefficients(
            terms,
            result.beta.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model
        .fit
        .insert("n_entities".into(), result.n_entities as f64);

    model.fit.insert("tau".into(), result.tau);

    model.fit.insert("pseudo_r2".into(), result.pseudo_r2);

    model
        .extras
        .insert("coefficients".into(), PluginValue::Table(coefficients));

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_entities", PluginValue::Int(result.n_entities as i64)),
            ("tau", PluginValue::Float(result.tau)),
            ("pseudo_r2", PluginValue::Float(result.pseudo_r2)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_pstr(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["id", "q", "terms"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "pstr: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("pstr: y column must be a string"))?;

    let x_names = string_list(args.get(2))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("pstr: regressor list cannot be empty"))?;

    let mut design_options = BTreeMap::new();

    if let Some(terms) = options.get("terms") {
        design_options.insert("terms".to_string(), terms.clone());
    }

    let x_value = PluginValue::List(x_names.iter().cloned().map(PluginValue::Text).collect());

    let (y, x, _display_terms) = build_table_design(
        table,
        y_name,
        Some(&x_value),
        &design_options,
        true,
        "const",
        "pstr",
    )?;

    let id_col = option_string(options, "id")?
        .ok_or_else(|| PluginError::new("pstr() requires id=\"column\" option"))?;

    let q_col = option_string(options, "q")?
        .ok_or_else(|| PluginError::new("pstr() requires q=\"transition_var\" option"))?;

    let q = Array1::from(column_f64(table, &q_col).map_err(|error| {
        PluginError::new(format!("pstr: transition variable '{q_col}': {error}"))
    })?);

    let entity_ids = entity_ids_i64(table, &id_col, "pstr")?;

    let result = greeners::pstr::PSTR::fit(&y, &x, &q, &entity_ids, Some(x_names.clone()))
        .map_err(|error| PluginError::new(error.to_string()))?;

    let summary = format!(
        "PSTR(k={}, n={}), gamma={:.4}, c={:.4}",
        result.n_regressors, result.n_obs, result.gamma, result.c
    );

    let display = result.to_string();

    let regime0 = coef_table(
        &result.variable_names,
        result.beta0.as_slice().unwrap_or(&[]),
        result.beta0_se.as_slice().unwrap_or(&[]),
        result.beta0_t.as_slice().unwrap_or(&[]),
        result.beta0_p.as_slice().unwrap_or(&[]),
    )?;

    let regime1 = coef_table(
        &result.variable_names,
        result.beta1.as_slice().unwrap_or(&[]),
        result.beta1_se.as_slice().unwrap_or(&[]),
        result.beta1_t.as_slice().unwrap_or(&[]),
        result.beta1_p.as_slice().unwrap_or(&[]),
    )?;

    let mut model = PluginModel::new("PstrResult", summary)
        .with_coefficients(
            result.variable_names.clone(),
            result.beta0.to_vec(),
            result.beta0_se.to_vec(),
            result.beta0_t.to_vec(),
            result.beta0_p.to_vec(),
        )
        .with_display(display);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model
        .fit
        .insert("n_entities".into(), result.n_entities as f64);

    model
        .fit
        .insert("n_regressors".into(), result.n_regressors as f64);

    model.fit.insert("gamma".into(), result.gamma);

    model.fit.insert("c".into(), result.c);

    model.fit.insert("r_squared".into(), result.r_squared);

    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);

    model.fit.insert("log_lik".into(), result.log_likelihood);

    model
        .extras
        .insert("regime0".into(), PluginValue::Table(regime0));

    model
        .extras
        .insert("regime1".into(), PluginValue::Table(regime1));

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_entities", PluginValue::Int(result.n_entities as i64)),
            ("n_regressors", PluginValue::Int(result.n_regressors as i64)),
            ("gamma", PluginValue::Float(result.gamma)),
            ("c", PluginValue::Float(result.c)),
            ("r_squared", PluginValue::Float(result.r_squared)),
            ("log_likelihood", PluginValue::Float(result.log_likelihood)),
            (
                "transition_var",
                PluginValue::Text(result.transition_var.clone()),
            ),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_pvar(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["id", "lags"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "pvar: first argument must be a DataFrame/table",
            ))
        }
    };

    let dependent = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("pvar: dependent column must be a string"))?;

    let independents = string_list(args.get(2))?.unwrap_or_default();

    let mut all_cols = vec![dependent.to_string()];

    all_cols.extend(independents);

    let y_mat = table_column_matrix(table, &all_cols, "pvar")?;

    let id_col = option_string(options, "id")?
        .ok_or_else(|| PluginError::new("pvar() requires id=\"column\" option"))?;

    let lags = match options.get("lags") {
        Some(PluginValue::Int(value)) if *value >= 0 => *value as usize,

        Some(PluginValue::Float(value)) if *value >= 0.0 => *value as usize,

        None | Some(PluginValue::Nil) => 1,

        _ => {
            return Err(PluginError::new(
                "pvar: lags must be a non-negative integer",
            ))
        }
    };

    let entity_ids = entity_ids_i64(table, &id_col, "pvar")?;

    let result = greeners::panel_var::PanelVAR::fit(&y_mat, &entity_ids, lags, Some(all_cols))
        .map_err(|error| PluginError::new(error.to_string()))?;

    let lag_names: Vec<String> = (1..=result.lags)
        .flat_map(|lag| {
            result
                .var_names
                .iter()
                .map(move |name| format!("L{lag}.{name}"))
        })
        .collect();

    let summary = format!(
        "PanelVAR(lags={}, k={}, n={}), J={:.4}",
        result.lags, result.n_vars, result.n_obs, result.j_stat
    );

    let display = result.to_string();

    let coefficients = matrix_table(&result.coeffs, &lag_names)?;

    let std_errors = matrix_table(&result.std_errors, &lag_names)?;

    let t_values = matrix_table(&result.t_values, &lag_names)?;

    let p_values = matrix_table(&result.p_values, &lag_names)?;

    let mut model = PluginModel::new("PanelVarResult", summary).with_display(display);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model
        .fit
        .insert("n_entities".into(), result.n_entities as f64);

    model.fit.insert("n_vars".into(), result.n_vars as f64);

    model.fit.insert("lags".into(), result.lags as f64);

    model
        .fit
        .insert("n_instruments".into(), result.n_instruments as f64);

    model.fit.insert("j_stat".into(), result.j_stat);

    model.fit.insert("j_p".into(), result.j_p);

    model
        .extras
        .insert("coefficients".into(), PluginValue::Table(coefficients));

    model
        .extras
        .insert("std_errors".into(), PluginValue::Table(std_errors));

    model
        .extras
        .insert("t_values".into(), PluginValue::Table(t_values));

    model
        .extras
        .insert("p_values".into(), PluginValue::Table(p_values));

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_entities", PluginValue::Int(result.n_entities as i64)),
            ("n_vars", PluginValue::Int(result.n_vars as i64)),
            ("lags", PluginValue::Int(result.lags as i64)),
            (
                "n_instruments",
                PluginValue::Int(result.n_instruments as i64),
            ),
            ("j_stat", PluginValue::Float(result.j_stat)),
            ("j_p", PluginValue::Float(result.j_p)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_lpdid(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &[
            "first_treat",
            "treatment",
            "covariates",
            "estimand",
            "base_period",
            "clean_control",
            "nonabsorbing",
            "effect_stabilization",
            "anticipation",
            "include_lagged_outcome_change",
            "n_lagged_outcome_changes",
            "lag_covariates",
            "fixed_composition",
            "control_pool",
            "switch_in",
            "max_pre",
            "max_post",
            "alpha",
            "inference",
            "n_bootstrap",
            "seed",
        ],
    )?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "lpdid: first argument must be a DataFrame/table",
            ))
        }
    };

    let outcome = arg(args, 1, "outcome")?
        .as_str()
        .ok_or_else(|| PluginError::new("lpdid: outcome must be a string"))?;

    let unit = arg(args, 2, "unit")?
        .as_str()
        .ok_or_else(|| PluginError::new("lpdid: unit column must be a string"))?;

    let time = arg(args, 3, "time")?
        .as_str()
        .ok_or_else(|| PluginError::new("lpdid: time column must be a string"))?;

    let first_treat = option_string(options, "first_treat")?;

    let treatment = option_string(options, "treatment")?;

    let covariates = string_list(options.get("covariates"))?.unwrap_or_default();

    let mut estimator = greeners::lp_did::LpDid::new();

    if let Some(estimand) = option_string(options, "estimand")? {
        estimator = estimator.with_target_estimand(&estimand);
    }

    if let Some(base) = options.get("base_period") {
        estimator = match base {
            PluginValue::Int(value) => estimator.with_base_period_int(*value),

            PluginValue::Float(value) if value.fract() == 0.0 && *value < 0.0 => {
                estimator.with_base_period_int(*value as i64)
            }

            PluginValue::Float(value) if value.fract() != 0.0 || *value >= 0.0 => {
                return Err(PluginError::new(
                    "lpdid: base_period float must be a negative integer",
                ))
            }

            PluginValue::List(items) => {
                let mut values = Vec::with_capacity(items.len());

                for item in items {
                    match item {
                        PluginValue::Int(value) if *value < 0 => values.push(*value),

                        PluginValue::Float(value) if value.fract() == 0.0 && *value < 0.0 => {
                            values.push(*value as i64)
                        }

                        _ => {
                            return Err(PluginError::new(
                                "lpdid: base_period list must contain negative integers",
                            ))
                        }
                    }
                }

                estimator.with_base_period_list(&values)
            }

            PluginValue::Text(text) if text == "all_pre" => estimator.with_base_period_all_pre(),

            _ => return Err(PluginError::new(
                "lpdid: base_period must be a negative int, a list of negative ints, or 'all_pre'",
            )),
        };
    }

    if let Some(clean_control) = option_string(options, "clean_control")? {
        estimator = estimator.with_clean_control(&clean_control);
    }

    if options.contains_key("nonabsorbing") {
        estimator = estimator.with_nonabsorbing(parse_bool_option(options, "nonabsorbing", false)?);
    }

    if let Some(value) = options.get("effect_stabilization") {
        estimator = estimator
            .with_effect_stabilization(Some(parse_nonneg_usize(value, "effect_stabilization")?));
    }

    if let Some(value) = options.get("anticipation") {
        estimator = estimator.with_anticipation(parse_nonneg_usize(value, "anticipation")?);
    }

    if options.contains_key("include_lagged_outcome_change") {
        estimator = estimator.with_include_lagged_outcome_change(parse_bool_option(
            options,
            "include_lagged_outcome_change",
            false,
        )?);
    }

    if let Some(value) = options.get("n_lagged_outcome_changes") {
        estimator = estimator
            .with_n_lagged_outcome_changes(parse_nonneg_usize(value, "n_lagged_outcome_changes")?);
    }

    if options.contains_key("lag_covariates") {
        estimator =
            estimator.with_lag_covariates(parse_bool_option(options, "lag_covariates", false)?);
    }

    if options.contains_key("fixed_composition") {
        estimator = estimator.with_fixed_composition(parse_bool_option(
            options,
            "fixed_composition",
            false,
        )?);
    }

    if let Some(control_pool) = option_string(options, "control_pool")? {
        estimator = estimator.with_control_pool(&control_pool);
    }

    if let Some(switch_in) = option_string(options, "switch_in")? {
        estimator = estimator.with_switch_in(&switch_in);
    }

    if let Some(value) = options.get("max_pre") {
        estimator = estimator.with_max_pre(Some(parse_nonneg_usize(value, "max_pre")?));
    }

    if let Some(value) = options.get("max_post") {
        estimator = estimator.with_max_post(Some(parse_nonneg_usize(value, "max_post")?));
    }

    if let Some(value) = options.get("alpha") {
        let alpha = value
            .as_f64()
            .ok_or_else(|| PluginError::new("lpdid: alpha must be numeric"))?;

        estimator = estimator.with_alpha(alpha);
    }

    if let Some(inference) = option_string(options, "inference")? {
        estimator = estimator.with_inference(&inference);
    }

    if let Some(value) = options.get("n_bootstrap") {
        estimator = estimator.with_n_bootstrap(parse_nonneg_usize(value, "n_bootstrap")?);
    }

    if let Some(value) = options.get("seed") {
        let seed = match value {
            PluginValue::Int(value) if *value >= 0 => *value as u64,

            PluginValue::Float(value) if *value >= 0.0 => *value as u64,

            _ => {
                return Err(PluginError::new(
                    "lpdid: seed must be a non-negative integer",
                ))
            }
        };

        estimator = estimator.with_seed(seed);
    }

    let gdf = plugin_table_to_greeners_df(table)?;

    let result = estimator
        .fit(
            &gdf,
            outcome,
            unit,
            time,
            first_treat.as_deref(),
            treatment.as_deref(),
            if covariates.is_empty() {
                None
            } else {
                Some(&covariates)
            },
        )
        .map_err(|error| PluginError::new(format!("lpdid: {error}")))?;

    let horizons_str: Vec<String> = result.horizons.iter().map(|h| format!("h={h}")).collect();

    let event_coef = coef_table_with_ci(
        &horizons_str,
        result.estimates.as_slice().unwrap_or(&[]),
        result.standard_errors.as_slice().unwrap_or(&[]),
        result.t_values.as_slice().unwrap_or(&[]),
        result.p_values.as_slice().unwrap_or(&[]),
        result.conf_lower.as_slice().unwrap_or(&[]),
        result.conf_upper.as_slice().unwrap_or(&[]),
    )?;

    let scalar_coef = coef_table_with_ci(
        &result.scalar_terms,
        result.scalar_estimates.as_slice().unwrap_or(&[]),
        result.scalar_standard_errors.as_slice().unwrap_or(&[]),
        result.scalar_t_values.as_slice().unwrap_or(&[]),
        result.scalar_p_values.as_slice().unwrap_or(&[]),
        result.scalar_conf_lower.as_slice().unwrap_or(&[]),
        result.scalar_conf_upper.as_slice().unwrap_or(&[]),
    )?;

    let n_pre = result.horizons.iter().filter(|&&h| h < 0).count() as i64;

    let n_post = result.horizons.iter().filter(|&&h| h >= 0).count() as i64;

    let summary = format!(
        "LpDid(base={}, pre={}, post={}, n={})",
        result.base_period, n_pre, n_post, result.n_obs
    );

    let display = result.to_string();

    let mut model = PluginModel::new("LpDidResult", summary)
        .with_coefficients(
            horizons_str,
            result.estimates.to_vec(),
            result.standard_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display);

    model.conf_lower = Some(result.conf_lower.to_vec());

    model.conf_upper = Some(result.conf_upper.to_vec());

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model
        .fit
        .insert("n_treated_units".into(), result.n_treated_units as f64);

    model
        .fit
        .insert("n_control_units".into(), result.n_control_units as f64);

    model
        .fit
        .insert("n_cohorts".into(), result.n_cohorts as f64);

    model
        .fit
        .insert("n_periods".into(), result.n_periods as f64);

    model.fit.insert("max_pre".into(), result.max_pre as f64);

    model.fit.insert("max_post".into(), result.max_post as f64);

    model
        .fit
        .insert("n_horizons".into(), result.horizons.len() as f64);

    model.fit.insert("n_pre".into(), n_pre as f64);

    model.fit.insert("n_post".into(), n_post as f64);

    model
        .extras
        .insert("event_coefficients".into(), PluginValue::Table(event_coef));

    model.extras.insert(
        "scalar_coefficients".into(),
        PluginValue::Table(scalar_coef),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("base_period", PluginValue::Text(result.base_period)),
            ("max_pre", PluginValue::Int(result.max_pre as i64)),
            ("max_post", PluginValue::Int(result.max_post as i64)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            (
                "n_treated_units",
                PluginValue::Int(result.n_treated_units as i64),
            ),
            (
                "n_control_units",
                PluginValue::Int(result.n_control_units as i64),
            ),
            ("n_cohorts", PluginValue::Int(result.n_cohorts as i64)),
            ("n_periods", PluginValue::Int(result.n_periods as i64)),
            ("n_horizons", PluginValue::Int(result.horizons.len() as i64)),
            ("n_pre", PluginValue::Int(n_pre)),
            ("n_post", PluginValue::Int(n_post)),
            ("clean_control", PluginValue::Text(result.clean_control)),
            ("estimand", PluginValue::Text(result.estimand)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_rolling(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &["window", "date", "intercept", "terms", "intercept_only"],
    )?;

    let intercept = parse_bool_option(options, "intercept", true)?;

    let window = match options.get("window") {
        Some(PluginValue::Int(v)) if *v > 0 => *v as usize,

        Some(PluginValue::Float(v)) if *v > 0.0 => *v as usize,

        _ => return Err(PluginError::new("rolling: window option is required")),
    };

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "rolling: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("rolling: y column must be a string"))?;

    let (y, x, terms) = build_table_design(
        table,
        y_name,
        args.get(2),
        options,
        intercept,
        "const",
        "rolling",
    )?;

    let dates: Option<Vec<String>> = match option_string(options, "date")? {
        Some(col) => {
            let array = table.column(&col).ok_or_else(|| {
                PluginError::new(format!("rolling: date column '{col}' not found"))
            })?;

            if let Some(values) = array.as_any().downcast_ref::<StringArray>() {
                Some(values.iter().map(|v| v.unwrap_or("").to_string()).collect())
            } else {
                return Err(PluginError::new(format!(
                    "rolling: date column '{col}' must be string"
                )));
            }
        }

        None => None,
    };

    let result = greeners::RollingOLS::fit(&y, &x, window, dates.as_deref(), Some(terms.clone()))
        .map_err(|error| PluginError::new(format!("rolling failed: {error}")))?;

    let display = result.to_string();

    let k = result.params_history.ncols();

    let names = result
        .variable_names
        .clone()
        .unwrap_or_else(|| terms.clone());

    let final_params = if result.n_obs > 0 {
        result.params_history.row(result.n_obs - 1).to_owned()
    } else {
        Array1::zeros(k)
    };

    let summary = format!(
        "Rolling OLS(k={}, window={}, n={})",
        k, result.window, result.n_obs
    );

    let mut model = PluginModel::new("RollingResult", summary)
        .with_coefficients(
            names.clone(),
            final_params.to_vec(),
            vec![f64::NAN; k],
            vec![f64::NAN; k],
            vec![f64::NAN; k],
        )
        .with_display(display);

    model.residuals = Some(result.residuals.to_vec());

    model.fit.insert("window".into(), result.window as f64);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model.fit.insert("n".into(), result.n_obs as f64);

    model
        .extras
        .insert("window".into(), PluginValue::Int(result.window as i64));

    model
        .extras
        .insert("n_obs".into(), PluginValue::Int(result.n_obs as i64));

    model.extras.insert(
        "dates".into(),
        PluginValue::List(
            result
                .dates
                .iter()
                .cloned()
                .map(PluginValue::Text)
                .collect(),
        ),
    );

    model.extras.insert(
        "params".into(),
        PluginValue::float_array(final_params.to_vec()),
    );

    model.extras.insert(
        "params_history".into(),
        PluginValue::Table(matrix_table(&result.params_history, &names)?),
    );

    model.extras.insert(
        "r_squared_history".into(),
        PluginValue::float_array(result.r_squared_history.to_vec()),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_recursive(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["intercept", "terms", "intercept_only"])?;

    let intercept = parse_bool_option(options, "intercept", true)?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "recursive: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("recursive: y column must be a string"))?;

    let (y, x, _terms) = build_table_design(
        table,
        y_name,
        args.get(2),
        options,
        intercept,
        "_cons",
        "recursive",
    )?;

    let result = greeners::RecursiveLS::fit(&y, &x)
        .map_err(|error| PluginError::new(format!("recursive failed: {error}")))?;

    let display = result.to_string();

    let k = result.params.len();

    let names: Vec<String> = (0..k).map(|i| format!("beta{i}")).collect();

    let summary = format!("Recursive LS(k={}, n={})", k, result.n_obs);

    let mut model = PluginModel::new("RecursiveLSResult", summary)
        .with_coefficients(
            names.clone(),
            result.params.to_vec(),
            vec![0.0; k],
            vec![0.0; k],
            vec![1.0; k],
        )
        .with_display(display);

    model.residuals = Some(result.residuals.to_vec());

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model.fit.insert("n".into(), result.n_obs as f64);

    model.extras.insert(
        "params_history".into(),
        PluginValue::Table(matrix_table(&result.params_history, &names)?),
    );

    model.extras.insert(
        "params".into(),
        PluginValue::float_array(result.params.to_vec()),
    );

    model.extras.insert(
        "cusum".into(),
        PluginValue::float_array(result.cusum.to_vec()),
    );

    model.extras.insert(
        "cusum_squares".into(),
        PluginValue::float_array(result.cusum_squares.to_vec()),
    );

    Ok(PluginValue::Model(model))
}
