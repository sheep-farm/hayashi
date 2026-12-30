use super::*;

pub(super) fn handle_ols(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &[
            "cov",
            "cov_type",
            "intercept",
            "terms",
            "intercept_only",
            "cluster",
            "cluster2",
            "nw",
            "nw_lags",
        ],
    )?;

    let intercept = parse_bool_option(options, "intercept", true)?;

    let intercept_only = parse_bool_option(options, "intercept_only", false)?;

    let terms_option = string_list(options.get("terms"))?;

    let cov_option = options.get("cov").or_else(|| options.get("cov_type"));

    let cluster_option = option_string(options, "cluster")?;

    let cluster2_option = option_string(options, "cluster2")?;

    if cluster2_option.is_some() && cluster_option.is_none() {
        return Err(PluginError::new("ols: cluster2 requires cluster"));
    }

    let nw_option = options.get("nw").or_else(|| options.get("nw_lags"));

    let (y_values, regressors, base_terms, table_ref, positional_cov) = match arg(args, 0, "data")?
    {
        PluginValue::Table(table) => {
            let y_name = arg(args, 1, "y")?
                .as_str()
                .ok_or_else(|| PluginError::new("ols: y column must be a string"))?;

            let y_values = column_f64(table, y_name)?;

            let requested = string_list(args.get(2))?;

            let requested = requested.filter(|names| !names.is_empty());

            let mut regressors = Vec::new();

            let mut terms = Vec::new();

            if !intercept_only {
                if let Some(names) = requested {
                    if let Some(provided) = terms_option.as_ref() {
                        if provided.len() != names.len() {
                            return Err(PluginError::new(format!(
                                "ols: terms has {} names but there are {} regressor terms",
                                provided.len(),
                                names.len()
                            )));
                        }
                    }

                    for (index, name) in names.iter().enumerate() {
                        let expanded = expand_regressor(table, name)?;

                        let multiple = expanded.len() > 1;

                        for (expanded_name, values) in expanded {
                            let term_name = if multiple {
                                expanded_name.clone()
                            } else if let Some(provided) = terms_option.as_ref() {
                                provided[index].clone()
                            } else {
                                expanded_name.clone()
                            };

                            regressors.push((expanded_name, values));

                            terms.push(term_name);
                        }
                    }
                } else {
                    for (name, values) in numeric_columns(table)? {
                        if name != y_name {
                            regressors.push((name.clone(), values));

                            terms.push(name);
                        }
                    }

                    if let Some(provided) = terms_option.as_ref() {
                        if provided.len() != terms.len() {
                            return Err(PluginError::new(format!(
                                "ols: terms has {} names but there are {} numeric regressors",
                                provided.len(),
                                terms.len()
                            )));
                        }

                        terms = provided.clone();
                    }
                }
            }

            (y_values, regressors, terms, Some(table), args.get(3))
        }

        PluginValue::Array(_) | PluginValue::List(_) => {
            let y_values = args
                .first()
                .ok_or_else(|| PluginError::new("ols: missing y"))?
                .to_f64_vec()
                .map_err(|error| PluginError::new(format!("ols: y: {error}")))?;

            let matrix_value = arg(args, 1, "x")?;

            let regressors = match matrix_value {
                PluginValue::Table(table) => numeric_columns(table)?,

                PluginValue::List(items) => {
                    let mut cols = Vec::new();

                    for (index, item) in items.iter().enumerate() {
                        let values = item
                            .to_f64_vec()
                            .map_err(|error| PluginError::new(format!("ols: x: {error}")))?;

                        cols.push((format!("x{}", index + 1), values));
                    }

                    cols
                }

                _ => {
                    return Err(PluginError::new(
                        "ols: x must be a numeric table or list of numeric columns",
                    ))
                }
            };

            let terms = match terms_option.as_ref() {
                Some(provided) => {
                    if provided.len() != regressors.len() {
                        return Err(PluginError::new(format!(
                            "ols: terms has {} names but there are {} regressors",
                            provided.len(),
                            regressors.len()
                        )));
                    }

                    provided.clone()
                }

                None => regressors.iter().map(|(name, _)| name.clone()).collect(),
            };

            (y_values, regressors, terms, None, args.get(2))
        }

        _ => {
            return Err(PluginError::new(
                "ols expects (DataFrame, y_col [, x_cols [, cov_type]]) or (y, x [, cov_type])",
            ))
        }
    };

    if regressors.is_empty() && !intercept {
        return Err(PluginError::new(
            "ols: no regressors and no intercept requested",
        ));
    }

    let cov_type = if let Some(cluster) = cluster_option {
        let table = table_ref.ok_or_else(|| {
            PluginError::new("ols: cluster covariance requires a DataFrame/table input")
        })?;

        let ids = cluster_ids(table, &cluster)?;

        if let Some(cluster2) = cluster2_option {
            let ids2 = cluster_ids(table, &cluster2)?;

            CovarianceType::ClusteredTwoWay(ids, ids2)
        } else {
            CovarianceType::Clustered(ids)
        }
    } else if let Some(nw_value) = nw_option {
        let rows = table_ref
            .map(|table| table.num_rows())
            .or_else(|| regressors.first().map(|(_, values)| values.len()))
            .unwrap_or(0);

        CovarianceType::NeweyWest(parse_nw_lags(nw_value, rows)?)
    } else {
        parse_cov_type(cov_option.or(positional_cov))?
    };

    let x = if regressors.is_empty() {
        Array2::<f64>::ones((y_values.len(), 1))
    } else {
        build_design(intercept, &regressors).1
    };

    let display_terms: Vec<String> = if intercept {
        std::iter::once("_cons".to_string())
            .chain(base_terms)
            .collect()
    } else {
        base_terms
    };

    let y = Array1::from_vec(y_values);

    if x.nrows() != y.len() || x.ncols() == 0 {
        return Err(PluginError::new(format!(
            "ols: y has {} observations but design matrix is {}x{}",
            y.len(),
            x.nrows(),
            x.ncols()
        )));
    }

    let result = OLS::fit_with_names(&y, &x, cov_type, Some(display_terms.clone()))
        .map_err(|error| PluginError::new(format!("OLS failed: {error}")))?;

    let x_used = result.x_clean.clone().unwrap_or_else(|| x.clone());

    let fitted = x_used.dot(&result.params);

    let residuals: Vec<f64> = y
        .iter()
        .zip(fitted.iter())
        .map(|(&yi, &fi)| yi - fi)
        .collect();

    ols_model_from_result(result, x_used, residuals, display_terms)
}

pub(super) fn handle_ordered(
    kind: &str,

    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["terms"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(format!(
                "{kind}: first argument must be a DataFrame/table"
            )))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new(format!("{kind}: y column must be a string")))?;

    let (y, x, display_terms) =
        build_table_design(table, y_name, args.get(2), options, false, "", kind)?;

    let result = if kind == "ologit" {
        OrderedLogit::fit_with_names(&y, &x, Some(display_terms.clone()))
    } else {
        OrderedProbit::fit_with_names(&y, &x, Some(display_terms.clone()))
    }
    .map_err(|error| PluginError::new(format!("{kind} failed: {error}")))?;

    let display = result.to_string();

    let summary = format!(
        "{}(k={}, n={}), pseudo-R2={:.4}",
        result.model_name,
        result.params.len(),
        result.n_obs,
        result.pseudo_r2
    );

    let slope_names = result
        .variable_names
        .clone()
        .unwrap_or_else(|| display_terms.clone());

    let mut terms = slope_names.clone();

    for index in 0..result.thresholds.len() {
        terms.push(format!("_cut{}", index + 1));
    }

    let mut params = result.params.to_vec();

    params.extend(result.thresholds.iter().copied());

    let mut std_errors = result.std_errors.to_vec();

    std_errors.extend(result.threshold_std_errors.iter().copied());

    let mut test_values = result.z_values.to_vec();

    test_values.resize(params.len(), f64::NAN);

    let mut p_values = result.p_values.to_vec();

    p_values.resize(params.len(), f64::NAN);

    let design_names: Vec<String> = if slope_names.len() == x.ncols() {
        slope_names.clone()
    } else {
        (0..x.ncols()).map(|i| format!("x{i}")).collect()
    };

    let mut model = PluginModel::new("OrderedResult", summary)
        .with_coefficients(terms, params, std_errors, test_values, p_values)
        .with_display(display)
        .with_design_matrix(design_table(&x, &design_names)?);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);

    model.fit.insert("aic".into(), result.aic);

    model.fit.insert("bic".into(), result.bic);

    model.fit.insert("pseudo_r2".into(), result.pseudo_r2);

    model
        .fit
        .insert("n_categories".into(), result.n_categories as f64);

    model.extras.insert(
        "model_name".into(),
        PluginValue::Text(result.model_name.clone()),
    );

    model.extras.insert(
        "n_categories".into(),
        PluginValue::Int(result.n_categories as i64),
    );

    model.extras.insert(
        "slope_names".into(),
        PluginValue::List(slope_names.into_iter().map(PluginValue::Text).collect()),
    );

    model.extras.insert(
        "thresholds".into(),
        PluginValue::float_array(result.thresholds.clone()),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_mnlogit(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["intercept", "terms", "intercept_only"])?;

    let intercept = parse_bool_option(options, "intercept", true)?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "mlogit: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("mlogit: y column must be a string"))?;

    let (y, x, display_terms) = build_table_design(
        table,
        y_name,
        args.get(2),
        options,
        intercept,
        "const",
        "mlogit",
    )?;

    let result = MNLogit::fit_with_names(&y, &x, Some(display_terms.clone()))
        .map_err(|error| PluginError::new(format!("mlogit failed: {error}")))?;

    let display = result.to_string();

    let summary = format!(
        "MNLogit(k={}, n={}), pseudo-R2={:.4}",
        result.params.nrows(),
        result.n_obs,
        result.pseudo_r2
    );

    let slope_names = result
        .variable_names
        .clone()
        .unwrap_or_else(|| display_terms.clone());

    let outcomes: Vec<String> = (0..result.params.ncols())
        .map(|col| {
            result
                .category_labels
                .get(col)
                .map(|value| format!("{value:.0}"))
                .unwrap_or_else(|| format!("cat{col}"))
        })
        .collect();

    let mut terms = Vec::with_capacity(result.params.len());

    let mut params = Vec::with_capacity(result.params.len());

    let mut std_errors = Vec::with_capacity(result.params.len());

    let mut test_values = Vec::with_capacity(result.params.len());

    let mut p_values = Vec::with_capacity(result.params.len());

    let mut outcome_tables = Vec::new();

    for (col, outcome) in outcomes.iter().enumerate() {
        let cat_params = result.params.column(col).to_vec();

        let cat_se = result.std_errors.column(col).to_vec();

        let cat_z = result.z_values.column(col).to_vec();

        let cat_p = result.p_values.column(col).to_vec();

        for row in 0..result.params.nrows() {
            let term = slope_names
                .get(row)
                .cloned()
                .unwrap_or_else(|| format!("x{row}"));

            terms.push(format!("{term}:{outcome}"));

            params.push(cat_params[row]);

            std_errors.push(cat_se[row]);

            test_values.push(cat_z[row]);

            p_values.push(cat_p[row]);
        }

        outcome_tables.push((
            format!("category_{outcome}"),
            coef_table(&slope_names, &cat_params, &cat_se, &cat_z, &cat_p)?,
        ));
    }

    let design_names: Vec<String> = if slope_names.len() == x.ncols() {
        slope_names.clone()
    } else {
        (0..x.ncols()).map(|i| format!("x{i}")).collect()
    };

    let mut model = PluginModel::new("MNLogitResult", summary)
        .with_coefficients(terms, params, std_errors, test_values, p_values)
        .with_display(display)
        .with_design_matrix(design_table(&x, &design_names)?);

    model.fit.insert("log_lik".into(), result.log_likelihood);

    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);

    model.fit.insert("pseudo_r2".into(), result.pseudo_r2);

    model.fit.insert("aic".into(), result.aic);

    model.fit.insert("bic".into(), result.bic);

    model.fit.insert("n".into(), result.n_obs as f64);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model
        .fit
        .insert("n_categories".into(), result.n_categories as f64);

    model.extras.insert(
        "slope_names".into(),
        PluginValue::List(slope_names.into_iter().map(PluginValue::Text).collect()),
    );

    model.extras.insert(
        "outcome_labels".into(),
        PluginValue::List(outcomes.into_iter().map(PluginValue::Text).collect()),
    );

    for (name, table) in outcome_tables {
        model.extras.insert(name, PluginValue::Table(table));
    }

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_zero_inflated(
    kind: &str,

    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &["inflate", "intercept", "terms", "intercept_only"],
    )?;

    let intercept = parse_bool_option(options, "intercept", true)?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(format!(
                "{kind}: first argument must be a DataFrame/table"
            )))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new(format!("{kind}: y column must be a string")))?;

    let (y, x_count, count_terms) = build_table_design(
        table,
        y_name,
        args.get(2),
        options,
        intercept,
        "const",
        kind,
    )?;

    let inflate_requested = match options.get("inflate") {
        Some(PluginValue::List(items)) => Some(
            items
                .iter()
                .map(|item| {
                    item.as_str().map(str::to_string).ok_or_else(|| {
                        PluginError::new(format!("{kind}: inflate must be a list of column names"))
                    })
                })
                .collect::<Result<Vec<_>, _>>()?,
        ),

        Some(PluginValue::Nil) | None => None,

        Some(_) => {
            return Err(PluginError::new(format!(
                "{kind}: inflate must be a list of column names"
            )))
        }
    };

    let (x_inflate, inflate_terms) = match inflate_requested {
        Some(names) => {
            let mut regressors = Vec::with_capacity(names.len());

            for name in &names {
                regressors.push((name.clone(), column_f64(table, name)?));
            }

            let x = if regressors.is_empty() {
                Array2::<f64>::ones((y.len(), 1))
            } else {
                build_design(true, &regressors).1
            };

            let terms = std::iter::once("const".to_string())
                .chain(names)
                .collect::<Vec<_>>();

            (x, terms)
        }

        None => (x_count.clone(), count_terms.clone()),
    };

    let result = if kind == "zinb" {
        ZINB::fit_with_names(
            &y,
            &x_count,
            Some(&x_inflate),
            Some(count_terms.clone()),
            Some(inflate_terms.clone()),
        )
    } else {
        ZIP::fit_with_names(
            &y,
            &x_count,
            Some(&x_inflate),
            Some(count_terms.clone()),
            Some(inflate_terms.clone()),
        )
    }
    .map_err(|error| PluginError::new(format!("{kind} failed: {error}")))?;

    let display = result.to_string();

    let summary = format!(
        "{}(count={}, inflate={}, n={}), logLik={:.4}",
        result.model_name,
        result.count_params.len(),
        result.inflate_params.len(),
        result.n_obs,
        result.log_likelihood
    );

    let mut terms = Vec::new();

    for name in count_terms.iter() {
        terms.push(format!("count_{name}"));
    }

    for name in inflate_terms.iter() {
        terms.push(format!("inflate_{name}"));
    }

    let mut params = result.count_params.to_vec();

    params.extend(result.inflate_params.iter().copied());

    let mut std_errors = result.count_std_errors.to_vec();

    std_errors.extend(result.inflate_std_errors.iter().copied());

    let mut test_values = result.count_z_values.to_vec();

    test_values.extend(result.inflate_z_values.iter().copied());

    let mut p_values = result.count_p_values.to_vec();

    p_values.extend(result.inflate_p_values.iter().copied());

    let count_table = coef_table(
        &count_terms,
        result.count_params.as_slice().unwrap_or(&[]),
        result.count_std_errors.as_slice().unwrap_or(&[]),
        result.count_z_values.as_slice().unwrap_or(&[]),
        result.count_p_values.as_slice().unwrap_or(&[]),
    )?;

    let inflate_table = coef_table(
        &inflate_terms,
        result.inflate_params.as_slice().unwrap_or(&[]),
        result.inflate_std_errors.as_slice().unwrap_or(&[]),
        result.inflate_z_values.as_slice().unwrap_or(&[]),
        result.inflate_p_values.as_slice().unwrap_or(&[]),
    )?;

    let design_names: Vec<String> = if count_terms.len() == x_count.ncols() {
        count_terms.clone()
    } else {
        (0..x_count.ncols()).map(|i| format!("x{i}")).collect()
    };

    let mut model = PluginModel::new("ZeroInflatedResult", summary)
        .with_coefficients(terms, params, std_errors, test_values, p_values)
        .with_display(display)
        .with_design_matrix(design_table(&x_count, &design_names)?);

    model.fit.insert("log_lik".into(), result.log_likelihood);

    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);

    model.fit.insert("aic".into(), result.aic);

    model.fit.insert("bic".into(), result.bic);

    model.fit.insert("n".into(), result.n_obs as f64);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    if let Some(alpha) = result.alpha {
        model.fit.insert("alpha".into(), alpha);
    }

    model.extras.insert(
        "model_name".into(),
        PluginValue::Text(result.model_name.clone()),
    );

    model.extras.insert(
        "count_names".into(),
        PluginValue::List(count_terms.into_iter().map(PluginValue::Text).collect()),
    );

    model.extras.insert(
        "inflate_names".into(),
        PluginValue::List(inflate_terms.into_iter().map(PluginValue::Text).collect()),
    );

    model.extras.insert(
        "count_params".into(),
        PluginValue::float_array(result.count_params.to_vec()),
    );

    model.extras.insert(
        "inflate_params".into(),
        PluginValue::float_array(result.inflate_params.to_vec()),
    );

    model
        .extras
        .insert("count_coefficients".into(), PluginValue::Table(count_table));

    model.extras.insert(
        "inflate_coefficients".into(),
        PluginValue::Table(inflate_table),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_rlm(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &[
            "norm",
            "cov",
            "cov_type",
            "cluster",
            "cluster2",
            "nw",
            "nw_lags",
            "intercept",
            "terms",
            "intercept_only",
        ],
    )?;

    let intercept = parse_bool_option(options, "intercept", true)?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "rlm: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("rlm: y column must be a string"))?;

    let (y, x, display_terms) = build_table_design(
        table,
        y_name,
        args.get(2),
        options,
        intercept,
        "_cons",
        "rlm",
    )?;

    let norm_name = option_string(options, "norm")?.unwrap_or_else(|| "huber".to_string());

    let norm = match norm_name.as_str() {
        "huber" => RobustNorm::Huber(1.345),

        "tukey" | "bisquare" => RobustNorm::Tukey(4.685),

        "andrews" | "wave" => RobustNorm::AndrewWave(std::f64::consts::PI),

        "hampel" => RobustNorm::Hampel(2.0, 4.0, 8.0),

        "ols" | "leastsq" => RobustNorm::LeastSquares,

        other => {
            return Err(PluginError::new(format!(
                "norm='{other}' unknown — use: huber, tukey, andrews, hampel, ols"
            )))
        }
    };

    let cov_type = table_cov_type(table, options)?;

    let result = RLM::fit_with_names(&y, &x, &norm, cov_type, Some(display_terms.clone()))
        .map_err(|error| PluginError::new(format!("rlm failed: {error}")))?;

    let display = result.to_string();

    let summary = format!(
        "Robust Linear Model(k={}, n={})",
        result.params.len(),
        result.n_obs
    );

    let terms = result
        .variable_names
        .clone()
        .unwrap_or_else(|| display_terms.clone());

    let design_names: Vec<String> = if terms.len() == x.ncols() {
        terms.clone()
    } else {
        (0..x.ncols()).map(|i| format!("x{i}")).collect()
    };

    let fitted = result.fitted_values(&x);

    let mut model = PluginModel::new("RlmResult", summary)
        .with_coefficients(
            terms,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display)
        .with_design_matrix(design_table(&x, &design_names)?);

    model.conf_lower = Some(result.conf_lower.to_vec());

    model.conf_upper = Some(result.conf_upper.to_vec());

    model.fitted_values = Some(fitted.to_vec());

    model.residuals = Some(y.iter().zip(fitted.iter()).map(|(a, b)| a - b).collect());

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model.fit.insert("n".into(), result.n_obs as f64);

    model.fit.insert("scale".into(), result.scale);

    model.fit.insert("iterations".into(), result.n_iter as f64);

    model
        .fit
        .insert("converged".into(), if result.converged { 1.0 } else { 0.0 });

    model
        .extras
        .insert("converged".into(), PluginValue::Bool(result.converged));

    model
        .extras
        .insert("converged_flag".into(), PluginValue::Bool(result.converged));

    model
        .extras
        .insert("norm".into(), PluginValue::Text(norm_name));

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_betareg(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["link", "intercept", "terms", "intercept_only"])?;

    let intercept = parse_bool_option(options, "intercept", true)?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "betareg: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("betareg: y column must be a string"))?;

    let (y, x, display_terms) = build_table_design(
        table,
        y_name,
        args.get(2),
        options,
        intercept,
        "_cons",
        "betareg",
    )?;

    let link_name = option_string(options, "link")?.unwrap_or_else(|| "logit".to_string());

    let (link, link_label) = match link_name.as_str() {
        "logit" => (BetaLink::Logit, "logit"),

        "probit" => (BetaLink::Probit, "probit"),

        "cloglog" => (BetaLink::CLogLog, "cloglog"),

        other => {
            return Err(PluginError::new(format!(
                "betareg: link='{other}' unknown — use: logit, probit, cloglog"
            )))
        }
    };

    let result = BetaModel::fit_with_names(&y, &x, &link, Some(display_terms.clone()))
        .map_err(|error| PluginError::new(format!("betareg failed: {error}")))?;

    let display = result.to_string();

    let summary = format!(
        "Beta Regression(k={}, n={}), pseudo-R2={:.4}",
        result.params.len(),
        result.n_obs,
        result.pseudo_r2
    );

    let terms = result
        .variable_names
        .clone()
        .unwrap_or_else(|| display_terms.clone());

    let design_names: Vec<String> = if terms.len() == x.ncols() {
        terms.clone()
    } else {
        (0..x.ncols()).map(|i| format!("x{i}")).collect()
    };

    let fitted = result.predict(&x, &link);

    let mut model = PluginModel::new("BetaResult", summary)
        .with_coefficients(
            terms,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.z_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display)
        .with_design_matrix(design_table(&x, &design_names)?);

    model.fitted_values = Some(fitted.to_vec());

    model.fit.insert("log_lik".into(), result.log_likelihood);

    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);

    model.fit.insert("aic".into(), result.aic);

    model.fit.insert("bic".into(), result.bic);

    model.fit.insert("pseudo_r2".into(), result.pseudo_r2);

    model.fit.insert("precision".into(), result.precision_param);

    model
        .fit
        .insert("precision_param".into(), result.precision_param);

    model.fit.insert("n".into(), result.n_obs as f64);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model.fit.insert("iterations".into(), result.n_iter as f64);

    model
        .fit
        .insert("converged".into(), if result.converged { 1.0 } else { 0.0 });

    model
        .extras
        .insert("link".into(), PluginValue::Text(link_label.to_string()));

    model
        .extras
        .insert("converged".into(), PluginValue::Bool(result.converged));

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_glsar(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &["ar", "lags", "iter", "intercept", "terms", "intercept_only"],
    )?;

    let intercept = parse_bool_option(options, "intercept", true)?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "glsar: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("glsar: y column must be a string"))?;

    let (y, x, display_terms) = build_table_design(
        table,
        y_name,
        args.get(2),
        options,
        intercept,
        "_cons",
        "glsar",
    )?;

    let ar_order = match options.get("ar").or_else(|| options.get("lags")) {
        Some(PluginValue::Int(value)) if *value >= 0 => *value as usize,

        Some(PluginValue::Float(value)) if *value >= 0.0 => *value as usize,

        Some(PluginValue::Nil) | None => 1,

        Some(_) => return Err(PluginError::new("glsar: ar must be a non-negative integer")),
    };

    let max_iter = match options.get("iter") {
        Some(PluginValue::Int(value)) if *value > 0 => *value as usize,

        Some(PluginValue::Float(value)) if *value > 0.0 => *value as usize,

        Some(PluginValue::Nil) | None => 50,

        Some(_) => return Err(PluginError::new("glsar: iter must be a positive integer")),
    };

    let result = GLSAR::fit_with_names(&y, &x, ar_order, max_iter, Some(display_terms.clone()))
        .map_err(|error| PluginError::new(format!("glsar failed: {error}")))?;

    let display = result.to_string();

    let summary = format!(
        "GLS-AR(rho_len={}, n={}), R2={:.4}",
        result.rho.len(),
        result.n_obs,
        result.r_squared
    );

    let terms = result
        .variable_names
        .clone()
        .unwrap_or_else(|| display_terms.clone());

    let design_names: Vec<String> = if terms.len() == x.ncols() {
        terms.clone()
    } else {
        (0..x.ncols()).map(|i| format!("x{i}")).collect()
    };

    let fitted = result.fitted_values(&x);

    let mut model = PluginModel::new("GlsarResult", summary)
        .with_coefficients(
            terms,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display)
        .with_design_matrix(design_table(&x, &design_names)?);

    model.fitted_values = Some(fitted.to_vec());

    model.residuals = Some(result.residuals(&y, &x).to_vec());

    model.fit.insert("r2".into(), result.r_squared);

    model.fit.insert("r_squared".into(), result.r_squared);

    model.fit.insert("n".into(), result.n_obs as f64);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model.fit.insert("df_resid".into(), result.df_resid as f64);

    model.fit.insert("iterations".into(), result.n_iter as f64);

    model
        .fit
        .insert("converged".into(), if result.converged { 1.0 } else { 0.0 });

    model
        .extras
        .insert("rho".into(), PluginValue::float_array(result.rho.to_vec()));

    model
        .extras
        .insert("converged".into(), PluginValue::Bool(result.converged));

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_tobit(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["ll", "intercept", "terms", "intercept_only"])?;

    let intercept = parse_bool_option(options, "intercept", true)?;

    let ll = match options.get("ll") {
        None | Some(PluginValue::Nil) => 0.0,

        Some(PluginValue::Float(value)) => *value,

        Some(PluginValue::Int(value)) => *value as f64,

        Some(_) => return Err(PluginError::new("tobit: ll must be numeric")),
    };

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "tobit: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("tobit: y column must be a string"))?;

    let (y, x, display_terms) = build_table_design(
        table,
        y_name,
        args.get(2),
        options,
        intercept,
        "_cons",
        "tobit",
    )?;

    let result = greeners::tobit::Tobit::fit(&y, &x, ll, Some(display_terms.clone()))
        .map_err(|error| PluginError::new(format!("tobit failed: {error}")))?;

    let display = result.to_string();

    let summary = format!(
        "Tobit(k={}, n={}), sigma={:.4}",
        result.params.len(),
        result.n_obs,
        result.sigma
    );

    let terms = result
        .variable_names
        .clone()
        .unwrap_or_else(|| display_terms.clone());

    let design_names: Vec<String> = if terms.len() == x.ncols() {
        terms.clone()
    } else {
        (0..x.ncols()).map(|i| format!("x{i}")).collect()
    };

    let mut model = PluginModel::new("TobitResult", summary)
        .with_coefficients(
            terms,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display)
        .with_design_matrix(design_table(&x, &design_names)?);

    model.fit.insert("sigma".into(), result.sigma);

    model.fit.insert("log_lik".into(), result.log_likelihood);

    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);

    model.fit.insert("n".into(), result.n_obs as f64);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model
        .fit
        .insert("n_censored".into(), result.n_censored as f64);

    model.fit.insert("df_resid".into(), result.df_resid as f64);

    model
        .fit
        .insert("iterations".into(), result.iterations as f64);

    model.fit.insert("ll".into(), result.ll);

    model
        .extras
        .insert("sigma".into(), PluginValue::Float(result.sigma));

    model.extras.insert(
        "n_censored".into(),
        PluginValue::Int(result.n_censored as i64),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_heckman(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &[
            "intercept_out",
            "intercept_sel",
            "intercept_only_out",
            "intercept_only_sel",
            "terms_out",
            "terms_sel",
        ],
    )?;

    let intercept_out = parse_bool_option(options, "intercept_out", true)?;

    let intercept_sel = parse_bool_option(options, "intercept_sel", true)?;

    let out_table = match arg(args, 0, "outcome data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "heckman: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("heckman: outcome column must be a string"))?;

    let sel_table = match arg(args, 3, "selection data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "heckman: selection data must be a DataFrame/table",
            ))
        }
    };

    let z_name = arg(args, 4, "selection")?
        .as_str()
        .ok_or_else(|| PluginError::new("heckman: selection column must be a string"))?;

    let mut out_opts = BTreeMap::new();

    out_opts.insert("intercept".into(), PluginValue::Bool(intercept_out));

    if let Some(value) = options.get("intercept_only_out") {
        out_opts.insert("intercept_only".into(), value.clone());
    }

    if let Some(value) = options.get("terms_out") {
        out_opts.insert("terms".into(), value.clone());
    }

    let (mut y, mut x_out, out_terms) = build_table_design(
        out_table,
        y_name,
        args.get(2),
        &out_opts,
        intercept_out,
        "_cons",
        "heckman",
    )?;

    let mut sel_opts = BTreeMap::new();

    sel_opts.insert("intercept".into(), PluginValue::Bool(intercept_sel));

    if let Some(value) = options.get("intercept_only_sel") {
        sel_opts.insert("intercept_only".into(), value.clone());
    }

    if let Some(value) = options.get("terms_sel") {
        sel_opts.insert("terms".into(), value.clone());
    }

    let (z, x_sel, sel_terms) = build_table_design(
        sel_table,
        z_name,
        args.get(5),
        &sel_opts,
        intercept_sel,
        "_cons",
        "heckman",
    )?;

    if y.len() != z.len() {
        return Err(PluginError::new(
            "heckman: outcome and selection data must have the same number of rows",
        ));
    }

    y.mapv_inplace(|value| if value.is_finite() { value } else { 0.0 });

    x_out.mapv_inplace(|value| if value.is_finite() { value } else { 0.0 });

    let result = greeners::heckman::Heckman::fit(
        &y,
        &x_out,
        &z,
        &x_sel,
        Some(out_terms.clone()),
        Some(sel_terms.clone()),
    )
    .map_err(|error| PluginError::new(format!("heckman failed: {error}")))?;

    let display = result.to_string();

    let summary = format!(
        "Heckman(n={}, selected={}), rho={:.4}",
        result.n_obs, result.n_selected, result.rho
    );

    let outcome_terms = result
        .variable_names
        .clone()
        .unwrap_or_else(|| out_terms.clone());

    let selection_terms = result
        .select_names
        .clone()
        .unwrap_or_else(|| sel_terms.clone());

    let outcome_table = coef_table(
        &outcome_terms,
        result.params.as_slice().unwrap_or(&[]),
        result.std_errors.as_slice().unwrap_or(&[]),
        result.t_values.as_slice().unwrap_or(&[]),
        result.p_values.as_slice().unwrap_or(&[]),
    )?;

    let select_zeros = vec![0.0; result.select_params.len()];

    let selection_table = coef_table(
        &selection_terms,
        result.select_params.as_slice().unwrap_or(&[]),
        result.select_se.as_slice().unwrap_or(&[]),
        &select_zeros,
        &select_zeros,
    )?;

    let design_names: Vec<String> = if outcome_terms.len() == x_out.ncols() {
        outcome_terms.clone()
    } else {
        (0..x_out.ncols()).map(|i| format!("x{i}")).collect()
    };

    let mut model = PluginModel::new("HeckmanResult", summary)
        .with_coefficients(
            outcome_terms,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display)
        .with_design_matrix(design_table(&x_out, &design_names)?);

    model.fit.insert("rho".into(), result.rho);

    model.fit.insert("delta".into(), result.delta);

    model.fit.insert("delta_se".into(), result.delta_se);

    model.fit.insert("sigma".into(), result.sigma);

    model.fit.insert("n".into(), result.n_obs as f64);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model
        .fit
        .insert("n_selected".into(), result.n_selected as f64);

    model
        .extras
        .insert("delta".into(), PluginValue::Float(result.delta));

    model
        .extras
        .insert("delta_se".into(), PluginValue::Float(result.delta_se));

    model
        .extras
        .insert("rho".into(), PluginValue::Float(result.rho));

    model
        .extras
        .insert("sigma".into(), PluginValue::Float(result.sigma));

    model.extras.insert(
        "n_selected".into(),
        PluginValue::Int(result.n_selected as i64),
    );

    model.extras.insert(
        "outcome_coefficients".into(),
        PluginValue::Table(outcome_table),
    );

    model.extras.insert(
        "selection_coefficients".into(),
        PluginValue::Table(selection_table),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_mixed(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &["id", "re", "intercept", "terms", "intercept_only"],
    )?;

    let intercept = parse_bool_option(options, "intercept", true)?;

    let id_col = option_string(options, "id")?
        .ok_or_else(|| PluginError::new("mixed: id option is required"))?;

    let re_vars = string_list(options.get("re"))?.unwrap_or_default();

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "mixed: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("mixed: y column must be a string"))?;

    let (y, x_fixed, display_terms) = build_table_design(
        table,
        y_name,
        args.get(2),
        options,
        intercept,
        "_cons",
        "mixed",
    )?;

    let id_values = column_f64(table, &id_col)?;

    if id_values.len() != y.len() {
        return Err(PluginError::new(
            "mixed: id column length does not match data",
        ));
    }

    let mut id_map = std::collections::HashMap::new();

    let mut next_id = 0usize;

    let groups: Array1<usize> = id_values
        .iter()
        .map(|&value| {
            let key = value as i64;

            *id_map.entry(key).or_insert_with(|| {
                let id = next_id;

                next_id += 1;

                id
            })
        })
        .collect();

    let n = y.len();

    let q = re_vars.len() + 1;

    let mut x_random = Array2::<f64>::ones((n, q));

    for (j, name) in re_vars.iter().enumerate() {
        let values = column_f64(table, name)?;

        if values.len() != n {
            return Err(PluginError::new(format!(
                "mixed: random-effect column '{name}' length mismatch"
            )));
        }

        x_random.column_mut(j + 1).assign(&Array1::from(values));
    }

    let result = greeners::MixedLM::fit_with_names(
        &y,
        &x_fixed,
        &groups,
        &x_random,
        Some(display_terms.clone()),
    )
    .map_err(|error| PluginError::new(format!("mixed failed: {error}")))?;

    let display = result.to_string();

    let summary = format!(
        "Mixed LM(k={}, n={}, groups={})",
        result.fixed_effects.len(),
        result.n_obs,
        result.n_groups
    );

    let terms = result
        .variable_names
        .clone()
        .unwrap_or_else(|| display_terms.clone());

    let design_names: Vec<String> = if terms.len() == x_fixed.ncols() {
        terms.clone()
    } else {
        (0..x_fixed.ncols()).map(|i| format!("x{i}")).collect()
    };

    let mut model = PluginModel::new("MixedResult", summary)
        .with_coefficients(
            terms,
            result.fixed_effects.to_vec(),
            result.fixed_se.to_vec(),
            result.z_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display)
        .with_design_matrix(design_table(&x_fixed, &design_names)?);

    let fitted = x_fixed.dot(&result.fixed_effects);

    model.fitted_values = Some(fitted.to_vec());

    model.fit.insert("log_lik".into(), result.log_likelihood);

    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);

    model.fit.insert("aic".into(), result.aic);

    model.fit.insert("bic".into(), result.bic);

    model.fit.insert("n".into(), result.n_obs as f64);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model.fit.insert("n_groups".into(), result.n_groups as f64);

    model.fit.insert("var_resid".into(), result.var_resid);

    model.fit.insert("iterations".into(), result.n_iter as f64);

    model
        .fit
        .insert("converged".into(), if result.converged { 1.0 } else { 0.0 });

    let mut re_columns = Vec::new();

    for (group, values) in &result.random_effects {
        let array: ArrayRef = Arc::new(Float64Array::from(values.to_vec()));

        re_columns.push((format!("group_{group}"), array));
    }

    if !re_columns.is_empty() {
        let re_table = PluginTable::try_new(re_columns)?;

        model
            .extras
            .insert("random_effects".into(), PluginValue::Table(re_table));
    }

    model
        .extras
        .insert("converged".into(), PluginValue::Bool(result.converged));

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_conditional(
    kind: &str,

    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["group", "alts", "terms", "intercept"])?;

    let intercept = parse_bool_option(options, "intercept", false)?;

    let group_col = option_string(options, "group")?
        .ok_or_else(|| PluginError::new(format!("{kind}: group option is required")))?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(format!(
                "{kind}: first argument must be a DataFrame/table"
            )))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new(format!("{kind}: y column must be a string")))?;

    let mut design_opts = BTreeMap::new();

    design_opts.insert("intercept".into(), PluginValue::Bool(intercept));

    if let Some(terms) = options.get("terms") {
        design_opts.insert("terms".into(), terms.clone());
    }

    let (y, x, terms) = build_table_design(
        table,
        y_name,
        args.get(2),
        &design_opts,
        intercept,
        "_cons",
        kind,
    )?;

    let group_values = column_f64(table, &group_col)?;

    if group_values.len() != y.len() {
        return Err(PluginError::new(format!(
            "{kind}: group column length does not match data"
        )));
    }

    let mut gmap = std::collections::HashMap::new();

    let mut next = 0usize;

    let groups: Vec<usize> = group_values
        .iter()
        .map(|&value| {
            let key = value as i64;

            *gmap.entry(key).or_insert_with(|| {
                let id = next;

                next += 1;

                id
            })
        })
        .collect();

    let result = match kind {
        "clogit" => {
            greeners::ConditionalLogit::fit_with_names(&y, &x, &groups, Some(terms.clone()))
        }

        "cpoisson" => {
            greeners::ConditionalPoisson::fit_with_names(&y, &x, &groups, Some(terms.clone()))
        }

        _ => {
            let n_alts = match options.get("alts") {
                Some(PluginValue::Int(value)) if *value > 0 => *value as usize,

                Some(PluginValue::Float(value)) if *value > 0.0 => *value as usize,

                _ => {
                    return Err(PluginError::new(
                        "cmnlogit: alts option is required and must be positive",
                    ))
                }
            };

            greeners::ConditionalMNLogit::fit_with_names(
                &y,
                &x,
                &groups,
                n_alts,
                Some(terms.clone()),
            )
        }
    }
    .map_err(|error| PluginError::new(format!("{kind} failed: {error}")))?;

    let display = result.to_string();

    let summary = format!(
        "{}(k={}, n={}, groups={})",
        result.model_name,
        result.params.len(),
        result.n_obs,
        result.n_groups
    );

    let names = result
        .variable_names
        .clone()
        .unwrap_or_else(|| terms.clone());

    let design_names = design_names_for(&names, x.ncols());

    let mut model = PluginModel::new("ConditionalResult", summary)
        .with_coefficients(
            names,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.z_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display)
        .with_design_matrix(design_table(&x, &design_names)?);

    for (key, value) in [
        ("log_lik", result.log_likelihood),
        ("log_likelihood", result.log_likelihood),
        ("aic", result.aic),
        ("bic", result.bic),
        ("n", result.n_obs as f64),
        ("n_obs", result.n_obs as f64),
        ("n_groups", result.n_groups as f64),
        ("iterations", result.iterations as f64),
        ("converged", if result.converged { 1.0 } else { 0.0 }),
    ] {
        model.fit.insert(key.into(), value);
    }

    model.extras.insert(
        "model_name".into(),
        PluginValue::Text(result.model_name.clone()),
    );

    model
        .extras
        .insert("converged".into(), PluginValue::Bool(result.converged));

    model.extras.insert(
        "inference".into(),
        PluginValue::Text(format!("{:?}", result.inference_type)),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_gmm(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &[
            "intercept_out",
            "intercept_z",
            "terms_out",
            "intercept_only_out",
        ],
    )?;

    let intercept_out = parse_bool_option(options, "intercept_out", true)?;

    let intercept_z = parse_bool_option(options, "intercept_z", true)?;

    let table = match arg(args, 0, "outcome data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "gmm: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("gmm: y column must be a string"))?;

    let instr_table = match arg(args, 3, "instrument data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "gmm: instrument data must be a DataFrame/table",
            ))
        }
    };

    let mut out_opts = BTreeMap::new();

    out_opts.insert("intercept".into(), PluginValue::Bool(intercept_out));

    if let Some(value) = options.get("intercept_only_out") {
        out_opts.insert("intercept_only".into(), value.clone());
    }

    if let Some(value) = options.get("terms_out") {
        out_opts.insert("terms".into(), value.clone());
    }

    let (y, x, terms) = build_table_design(
        table,
        y_name,
        args.get(2),
        &out_opts,
        intercept_out,
        "_cons",
        "gmm",
    )?;

    let z_names = string_list(args.get(4))?.unwrap_or_default();

    let n = y.len();

    let n_cols = z_names.len() + usize::from(intercept_z);

    let mut z = Array2::<f64>::zeros((n, n_cols));

    let mut col_idx = 0usize;

    if intercept_z {
        for i in 0..n {
            z[[i, 0]] = 1.0;
        }

        col_idx = 1;
    }

    for (j, name) in z_names.iter().enumerate() {
        let values = column_f64(instr_table, name)?;

        if values.len() != n {
            return Err(PluginError::new(format!(
                "gmm: instrument '{name}' length mismatch"
            )));
        }

        z.column_mut(col_idx + j).assign(&Array1::from(values));
    }

    let result = greeners::GMM::fit(&y, &x, &z)
        .map_err(|error| PluginError::new(format!("gmm failed: {error}")))?;

    let display = result.to_string();

    let summary = format!(
        "GMM(k={}, n={}), J={:.4}",
        result.params.len(),
        result.n_obs,
        result.j_stat
    );

    let design_names = design_names_for(&terms, x.ncols());

    let mut model = PluginModel::new("GmmResult", summary)
        .with_coefficients(
            terms,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display)
        .with_design_matrix(design_table(&x, &design_names)?);

    for (key, value) in [
        ("j_stat", result.j_stat),
        ("j_p_value", result.j_p_value),
        ("n_obs", result.n_obs as f64),
        ("n", result.n_obs as f64),
        ("df_model", result.df_model as f64),
        ("df_overid", result.df_overid as f64),
    ] {
        model.fit.insert(key.into(), value);
    }

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_nls(
    kind: &str,

    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["start", "max_iter", "tol"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(format!(
                "{kind}: first argument must be a DataFrame/table"
            )))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new(format!("{kind}: y column must be a string")))?;

    let x_names = string_list(args.get(2))?.unwrap_or_default();

    let n_x = x_names.len();

    let x = if x_names.is_empty() {
        Array2::zeros((table.num_rows(), 0))
    } else {
        table_column_matrix(table, &x_names, kind)?
    };

    let y = Array1::from(column_f64(table, y_name)?);

    let start: Vec<f64> = match options.get("start") {
        Some(PluginValue::List(items)) => items.iter().filter_map(|item| item.as_f64()).collect(),

        Some(PluginValue::Array(array)) => {
            if let Some(values) = array.as_any().downcast_ref::<Float64Array>() {
                values.iter().flatten().collect()
            } else if let Some(values) = array.as_any().downcast_ref::<Int64Array>() {
                values
                    .iter()
                    .filter_map(|value| value.map(|v| v as f64))
                    .collect()
            } else {
                Vec::new()
            }
        }

        _ => {
            return Err(PluginError::new(format!(
                "{kind}() requires start=[v1, v2, ...] option with starting values"
            )))
        }
    };

    let max_iter = parse_nonneg_option(options, "max_iter", 200, kind)?;

    let tol = match options.get("tol") {
        Some(PluginValue::Float(value)) => *value,

        Some(PluginValue::Int(value)) => *value as f64,

        None | Some(PluginValue::Nil) => 1e-8,

        _ => return Err(PluginError::new(format!("{kind}: tol must be numeric"))),
    };

    #[allow(clippy::type_complexity)]
    let (predict_fn, param_names): (&dyn Fn(&[f64], &[f64]) -> f64, Vec<String>) = match kind {
        "nls_exp" => (&greeners::nls::predict_exp, vec!["a".into(), "b".into()]),

        "nls_power" => (&greeners::nls::predict_power, vec!["a".into(), "b".into()]),

        "nls_logistic" => (
            &greeners::nls::predict_logistic,
            vec!["a".into(), "b".into(), "c".into()],
        ),

        "nls_cobb_douglas" => {
            let mut names = vec!["a".into()];

            for i in 0..n_x {
                names.push(format!("b{i}"));
            }

            (&greeners::nls::predict_cobb_douglas, names)
        }

        "nls_ces" => (
            &greeners::nls::predict_ces,
            vec!["a".into(), "b1".into(), "rho".into()],
        ),

        _ => return Err(PluginError::new(format!("unknown NLS variant '{kind}'"))),
    };

    if start.len() != param_names.len() {
        return Err(PluginError::new(format!(
            "{kind}() requires {} starting values, got {}",
            param_names.len(),
            start.len()
        )));
    }

    let result =
        greeners::nls::NLS::fit_with_names(&y, &x, predict_fn, &start, param_names, max_iter, tol)
            .map_err(|error| PluginError::new(error.to_string()))?;

    let summary = format!(
        "NLS(k={}, n={}), R2={:.4}, converged={}",
        result.n_params, result.n_obs, result.r_squared, result.converged
    );

    let display = result.to_string();

    let names = result.param_names.clone().unwrap_or_default();

    let coefficients = coef_table(
        &names,
        result.params.as_slice().unwrap_or(&[]),
        result.std_errors.as_slice().unwrap_or(&[]),
        result.t_values.as_slice().unwrap_or(&[]),
        result.p_values.as_slice().unwrap_or(&[]),
    )?;

    let mut model = PluginModel::new("NlsResult", summary)
        .with_coefficients(
            names,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display);

    model.residuals = Some(result.residuals.to_vec());

    model.fitted_values = Some(result.fitted.to_vec());

    model.fit.insert("rss".into(), result.rss);

    model.fit.insert("r_squared".into(), result.r_squared);

    model.fit.insert("r2".into(), result.r_squared);

    model
        .fit
        .insert("adj_r_squared".into(), result.adj_r_squared);

    model.fit.insert("sigma".into(), result.sigma);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model.fit.insert("df_resid".into(), result.df_resid as f64);

    model.fit.insert("n_params".into(), result.n_params as f64);

    model.fit.insert("n_iter".into(), result.n_iter as f64);

    model
        .extras
        .insert("converged".into(), PluginValue::Bool(result.converged));

    model
        .extras
        .insert("coefficients".into(), PluginValue::Table(coefficients));

    model.extras.insert(
        "residuals".into(),
        PluginValue::float_array(result.residuals.to_vec()),
    );

    model.extras.insert(
        "fitted".into(),
        PluginValue::float_array(result.fitted.to_vec()),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("rss", PluginValue::Float(result.rss)),
            ("r_squared", PluginValue::Float(result.r_squared)),
            ("adj_r_squared", PluginValue::Float(result.adj_r_squared)),
            ("sigma", PluginValue::Float(result.sigma)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("df_resid", PluginValue::Int(result.df_resid as i64)),
            ("n_params", PluginValue::Int(result.n_params as i64)),
            ("n_iter", PluginValue::Int(result.n_iter as i64)),
            ("converged", PluginValue::Bool(result.converged)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_sfa(
    kind: &str,

    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["terms"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "sfa_production: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("sfa_production: y column must be a string"))?;

    let x_names = string_list(args.get(2))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("sfa_production: regressor list is empty"))?;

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
        "sfa_production",
    )?;

    let result = if kind == "production" {
        greeners::stochastic_frontier::StochasticFrontier::fit_production(&y, &x, Some(x_names))
    } else {
        greeners::stochastic_frontier::StochasticFrontier::fit_cost(&y, &x, Some(x_names))
    }
    .map_err(|error| PluginError::new(error.to_string()))?;

    let names: Vec<String> = std::iter::once("const".to_string())
        .chain(result.variable_names.clone().unwrap_or_default())
        .collect();

    let summary = format!(
        "SFA({}), n={}, lambda={:.4}, gamma={:.4}",
        result.model_type, result.n_obs, result.lambda, result.gamma
    );

    let display = result.to_string();

    let coefficients = coef_table(
        &names,
        result.beta.as_slice().unwrap_or(&[]),
        result.std_errors.as_slice().unwrap_or(&[]),
        result.t_values.as_slice().unwrap_or(&[]),
        result.p_values.as_slice().unwrap_or(&[]),
    )?;

    let mut model = PluginModel::new("SfaResult", summary)
        .with_coefficients(
            names,
            result.beta.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display);

    model.fit.insert("sigma_v".into(), result.sigma_v);

    model.fit.insert("sigma_u".into(), result.sigma_u);

    model.fit.insert("sigma".into(), result.sigma);

    model.fit.insert("lambda".into(), result.lambda);

    model.fit.insert("gamma".into(), result.gamma);

    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);

    model.fit.insert("log_lik".into(), result.log_likelihood);

    model
        .fit
        .insert("mean_efficiency".into(), result.mean_efficiency);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model
        .extras
        .insert("coefficients".into(), PluginValue::Table(coefficients));

    model.extras.insert(
        "efficiency".into(),
        PluginValue::float_array(result.efficiency.to_vec()),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("model_type", PluginValue::Text(result.model_type.clone())),
            ("sigma_v", PluginValue::Float(result.sigma_v)),
            ("sigma_u", PluginValue::Float(result.sigma_u)),
            ("sigma", PluginValue::Float(result.sigma)),
            ("lambda", PluginValue::Float(result.lambda)),
            ("gamma", PluginValue::Float(result.gamma)),
            ("log_likelihood", PluginValue::Float(result.log_likelihood)),
            (
                "mean_efficiency",
                PluginValue::Float(result.mean_efficiency),
            ),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_bayes_sfa(
    kind: &str,

    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["burn", "draws", "terms"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "bayes_sfa_production: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("bayes_sfa_production: y column must be a string"))?;

    let x_names = string_list(args.get(2))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("bayes_sfa_production: regressor list is empty"))?;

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
        "bayes_sfa_production",
    )?;

    let n_burn = parse_nonneg_option(options, "burn", 1000, "bayes_sfa_production")?;

    let n_draws = parse_nonneg_option(options, "draws", 2000, "bayes_sfa_production")?;

    let result = if kind == "production" {
        greeners::bayesian_sfa::BayesianSFA::fit_production(&y, &x, Some(x_names), n_burn, n_draws)
    } else {
        greeners::bayesian_sfa::BayesianSFA::fit_cost(&y, &x, Some(x_names), n_burn, n_draws)
    }
    .map_err(|error| PluginError::new(error.to_string()))?;

    let names: Vec<String> = std::iter::once("const".to_string())
        .chain(result.variable_names.clone().unwrap_or_default())
        .collect();

    let summary = format!(
        "BayesSFA({}), n={}, mean_eff={:.4}",
        result.model_type, result.n_obs, result.mean_efficiency
    );

    let display = result.to_string();

    let coefficients = posterior_coef_table(
        &names,
        result.beta.as_slice().unwrap_or(&[]),
        result.beta_sd.as_slice().unwrap_or(&[]),
        result.beta_ci_low.as_slice().unwrap_or(&[]),
        result.beta_ci_high.as_slice().unwrap_or(&[]),
        result.beta.as_slice().unwrap_or(&[]),
    )?;

    let mut model = PluginModel::new("BayesianSfaResult", summary).with_display(display);

    model.fit.insert("sigma_v".into(), result.sigma_v);

    model.fit.insert("sigma_u".into(), result.sigma_u);

    model.fit.insert("lambda".into(), result.lambda);

    model.fit.insert("gamma".into(), result.gamma);

    model
        .fit
        .insert("mean_efficiency".into(), result.mean_efficiency);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model.fit.insert("n_draws".into(), result.n_draws as f64);

    model
        .extras
        .insert("coefficients".into(), PluginValue::Table(coefficients));

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("model_type", PluginValue::Text(result.model_type.clone())),
            ("sigma_v", PluginValue::Float(result.sigma_v)),
            ("sigma_u", PluginValue::Float(result.sigma_u)),
            ("lambda", PluginValue::Float(result.lambda)),
            ("gamma", PluginValue::Float(result.gamma)),
            (
                "mean_efficiency",
                PluginValue::Float(result.mean_efficiency),
            ),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_draws", PluginValue::Int(result.n_draws as i64)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_bayes_lm(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["terms"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "bayes_lm: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("bayes_lm: y column must be a string"))?;

    let x_names = string_list(args.get(2))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("bayes_lm: regressor list is empty"))?;

    let mut design_options = BTreeMap::new();

    if let Some(terms) = options.get("terms") {
        design_options.insert("terms".to_string(), terms.clone());
    }

    let x_value = PluginValue::List(x_names.iter().cloned().map(PluginValue::Text).collect());

    // BayesianLinear adds its own intercept, so the design must exclude it.
    let (y, x, predictor_names) = build_table_design(
        table,
        y_name,
        Some(&x_value),
        &design_options,
        false,
        "const",
        "bayes_lm",
    )?;

    let result = greeners::bayesian_linear::BayesianLinear::fit(&y, &x, Some(predictor_names))
        .map_err(|error| PluginError::new(error.to_string()))?;

    let mut names = result.variable_names.clone();
    if let Some(first) = names.first_mut() {
        if first == "Intercept" {
            *first = "const".to_string();
        }
    }

    let ci_low = result.beta_ci.column(0).to_owned();

    let ci_high = result.beta_ci.column(1).to_owned();

    let sd = result.beta_cov.diag().mapv(f64::sqrt);

    let summary = format!(
        "BayesLM(sigma2={:.4}, R2={:.4}), n={}, pred={}",
        result.sigma2, result.r_squared, result.n_obs, result.n_pred
    );

    let display = result.to_string();

    let coefficients = posterior_coef_table(
        &names,
        result.beta.as_slice().unwrap_or(&[]),
        sd.as_slice().unwrap_or(&[]),
        ci_low.as_slice().unwrap_or(&[]),
        ci_high.as_slice().unwrap_or(&[]),
        result.p_positive.as_slice().unwrap_or(&[]),
    )?;

    let beta_cov = matrix_table(&result.beta_cov, &names)?;

    let mut model = PluginModel::new("BayesianLinearResult", summary).with_display(display);

    model.fit.insert("sigma2".into(), result.sigma2);

    model.fit.insert("sigma2_shape".into(), result.sigma2_shape);

    model.fit.insert("sigma2_scale".into(), result.sigma2_scale);

    model.fit.insert("a_prior".into(), result.a_prior);

    model.fit.insert("b_prior".into(), result.b_prior);

    model.fit.insert("log_marginal".into(), result.log_marginal);

    model.fit.insert("r_squared".into(), result.r_squared);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model.fit.insert("n_pred".into(), result.n_pred as f64);

    model
        .extras
        .insert("coefficients".into(), PluginValue::Table(coefficients));

    model
        .extras
        .insert("beta_cov".into(), PluginValue::Table(beta_cov));

    model.extras.insert(
        "fitted".into(),
        PluginValue::float_array(result.fitted.to_vec()),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("sigma2", PluginValue::Float(result.sigma2)),
            ("sigma2_shape", PluginValue::Float(result.sigma2_shape)),
            ("sigma2_scale", PluginValue::Float(result.sigma2_scale)),
            ("a_prior", PluginValue::Float(result.a_prior)),
            ("b_prior", PluginValue::Float(result.b_prior)),
            ("log_marginal", PluginValue::Float(result.log_marginal)),
            ("r_squared", PluginValue::Float(result.r_squared)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_pred", PluginValue::Int(result.n_pred as i64)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_count(
    kind: &str,

    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &[
            "cov",
            "cov_type",
            "intercept",
            "intercept_only",
            "terms",
            "cluster",
            "cluster2",
            "nw",
            "nw_lags",
        ],
    )?;

    let intercept = parse_bool_option(options, "intercept", true)?;

    let cov_option = options.get("cov").or_else(|| options.get("cov_type"));

    let cluster_option = option_string(options, "cluster")?;

    let cluster2_option = option_string(options, "cluster2")?;

    if cluster2_option.is_some() && cluster_option.is_none() {
        return Err(PluginError::new(format!(
            "{kind}: cluster2 requires cluster"
        )));
    }

    let nw_option = options.get("nw").or_else(|| options.get("nw_lags"));

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(format!(
                "{kind}: first argument must be a DataFrame/table"
            )))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new(format!("{kind}: y column must be a string")))?;

    let (y, x, display_terms) = build_table_design(
        table,
        y_name,
        args.get(2),
        options,
        intercept,
        "_cons",
        kind,
    )?;

    let cov_type = if let Some(cluster) = cluster_option {
        let ids = cluster_ids(table, &cluster)?;

        if let Some(cluster2) = cluster2_option {
            let ids2 = cluster_ids(table, &cluster2)?;

            CovarianceType::ClusteredTwoWay(ids, ids2)
        } else {
            CovarianceType::Clustered(ids)
        }
    } else if let Some(nw_value) = nw_option {
        CovarianceType::NeweyWest(parse_nw_lags(nw_value, table.num_rows())?)
    } else {
        parse_cov_type(cov_option)?
    };

    if kind == "poisson" {
        let result = Poisson::fit_with_names(&y, &x, cov_type, Some(display_terms.clone()))
            .map_err(|error| PluginError::new(format!("Poisson failed: {error}")))?;

        let display = result.to_string();

        let summary = format!(
            "Poisson(k={}, n={}), pseudo-R2={:.4}",
            result.params.len(),
            result.n_obs,
            result.pseudo_r2
        );

        let terms = result
            .variable_names
            .clone()
            .unwrap_or_else(|| display_terms.clone());

        let design_names: Vec<String> = if terms.len() == x.ncols() {
            terms.clone()
        } else {
            (0..x.ncols()).map(|i| format!("x{i}")).collect()
        };

        let fitted = result.fitted_values();

        let mut model = PluginModel::new("PoissonResult", summary)
            .with_coefficients(
                terms,
                result.params.to_vec(),
                result.std_errors.to_vec(),
                result.z_values.to_vec(),
                result.p_values.to_vec(),
            )
            .with_display(display)
            .with_design_matrix(design_table(&x, &design_names)?);

        model.conf_lower = Some(result.conf_lower.to_vec());

        model.conf_upper = Some(result.conf_upper.to_vec());

        model.fitted_values = Some(fitted.to_vec());

        model.fit.insert("n_obs".into(), result.n_obs as f64);

        model
            .fit
            .insert("log_likelihood".into(), result.log_likelihood);

        model.fit.insert("aic".into(), result.aic);

        model.fit.insert("bic".into(), result.bic);

        model.fit.insert("pseudo_r2".into(), result.pseudo_r2);

        model.fit.insert("deviance".into(), result.deviance);

        model.fit.insert("df_resid".into(), result.df_resid as f64);

        model.fit.insert("df_model".into(), result.df_model as f64);

        model
            .extras
            .insert("y".into(), PluginValue::float_array(y.to_vec()));

        Ok(PluginValue::Model(model))
    } else {
        let result = NegBin::fit_with_names(&y, &x, cov_type, Some(display_terms.clone()))
            .map_err(|error| PluginError::new(format!("NegBin failed: {error}")))?;

        let display = result.to_string();

        let summary = format!(
            "Negative Binomial(k={}, n={}), alpha={:.4}",
            result.params.len(),
            result.n_obs,
            result.alpha
        );

        let terms = result
            .variable_names
            .clone()
            .unwrap_or_else(|| display_terms.clone());

        let design_names: Vec<String> = if terms.len() == x.ncols() {
            terms.clone()
        } else {
            (0..x.ncols()).map(|i| format!("x{i}")).collect()
        };

        let fitted = result.fitted_values();

        let mut model = PluginModel::new("NegBinResult", summary)
            .with_coefficients(
                terms,
                result.params.to_vec(),
                result.std_errors.to_vec(),
                result.z_values.to_vec(),
                result.p_values.to_vec(),
            )
            .with_display(display)
            .with_design_matrix(design_table(&x, &design_names)?);

        model.conf_lower = Some(result.conf_lower.to_vec());

        model.conf_upper = Some(result.conf_upper.to_vec());

        model.fitted_values = Some(fitted.to_vec());

        model.fit.insert("n_obs".into(), result.n_obs as f64);

        model
            .fit
            .insert("log_likelihood".into(), result.log_likelihood);

        model.fit.insert("aic".into(), result.aic);

        model.fit.insert("bic".into(), result.bic);

        model.fit.insert("pseudo_r2".into(), result.pseudo_r2);

        model.fit.insert("alpha".into(), result.alpha);

        model.fit.insert("deviance".into(), result.deviance);

        model.fit.insert("df_resid".into(), result.df_resid as f64);

        model.fit.insert("df_model".into(), result.df_model as f64);

        model
            .extras
            .insert("y".into(), PluginValue::float_array(y.to_vec()));

        Ok(PluginValue::Model(model))
    }
}

pub(super) fn handle_glm(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &[
            "family",
            "link",
            "alpha",
            "power",
            "cov",
            "cov_type",
            "intercept",
            "intercept_only",
            "terms",
            "cluster",
            "cluster2",
            "nw",
            "nw_lags",
        ],
    )?;

    let intercept = parse_bool_option(options, "intercept", true)?;

    let alpha = match options.get("alpha") {
        Some(PluginValue::Float(value)) => Some(*value),

        Some(PluginValue::Int(value)) => Some(*value as f64),

        _ => None,
    };

    let power = match options.get("power") {
        Some(PluginValue::Float(value)) => Some(*value),

        Some(PluginValue::Int(value)) => Some(*value as f64),

        _ => None,
    };

    let alpha_val = alpha.unwrap_or(1.0);

    let power_val = power.unwrap_or(1.5);

    let family = match option_string(options, "family")?.as_deref() {

        None | Some("gaussian") | Some("normal") => Family::Gaussian,

        Some("binomial") | Some("logistic") => Family::Binomial,

        Some("poisson") => Family::Poisson,

        Some("gamma") => Family::Gamma,

        Some("inverse_gaussian") | Some("inversegaussian") => Family::InverseGaussian,

        Some("negbin") | Some("negative_binomial") => Family::NegativeBinomial(alpha_val),

        Some("tweedie") => Family::Tweedie(power_val),

        Some(other) => {

            return Err(PluginError::new(format!(

                "glm: family='{other}' unknown — use: gaussian, binomial, poisson, gamma, inverse_gaussian, negbin, tweedie"

            )))

        }

    };

    let link = match option_string(options, "link")?.as_deref() {
        None => None,

        Some("identity") => Some(Link::Identity),

        Some("log") => Some(Link::Log),

        Some("logit") => Some(Link::Logit),

        Some("probit") => Some(Link::Probit),

        Some("inverse") => Some(Link::InversePower),

        Some("cloglog") => Some(Link::CLogLog),

        Some(other) => {
            return Err(PluginError::new(format!(
                "glm: link='{other}' unknown — use: identity, log, logit, probit, inverse, cloglog"
            )))
        }
    };

    let cov_option = options.get("cov").or_else(|| options.get("cov_type"));

    let cluster_option = option_string(options, "cluster")?;

    let cluster2_option = option_string(options, "cluster2")?;

    if cluster2_option.is_some() && cluster_option.is_none() {
        return Err(PluginError::new("glm: cluster2 requires cluster"));
    }

    let nw_option = options.get("nw").or_else(|| options.get("nw_lags"));

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "glm: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("glm: y column must be a string"))?;

    let (y, x, display_terms) = build_table_design(
        table,
        y_name,
        args.get(2),
        options,
        intercept,
        "_cons",
        "glm",
    )?;

    let cov_type = if let Some(cluster) = cluster_option {
        let ids = cluster_ids(table, &cluster)?;

        if let Some(cluster2) = cluster2_option {
            let ids2 = cluster_ids(table, &cluster2)?;

            CovarianceType::ClusteredTwoWay(ids, ids2)
        } else {
            CovarianceType::Clustered(ids)
        }
    } else if let Some(nw_value) = nw_option {
        CovarianceType::NeweyWest(parse_nw_lags(nw_value, table.num_rows())?)
    } else {
        parse_cov_type(cov_option)?
    };

    let result = match link {
        None => GLM::fit_with_names(&y, &x, family, cov_type, Some(display_terms.clone())),

        Some(link) => {
            let mut result = GLM::fit_with_link(&y, &x, family, link, cov_type);

            if let Ok(ref mut fitted) = result {
                fitted.variable_names = Some(display_terms.clone());
            }

            result
        }
    }
    .map_err(|error| PluginError::new(format!("GLM failed: {error}")))?;

    let display = result.to_string();

    let summary = format!(
        "GLM(k={}, n={}), pseudo-R2={:.4}",
        result.params.len(),
        result.n_obs,
        result.pseudo_r2
    );

    let terms = result
        .variable_names
        .clone()
        .unwrap_or_else(|| display_terms.clone());

    let design_names: Vec<String> = if terms.len() == x.ncols() {
        terms.clone()
    } else {
        (0..x.ncols()).map(|i| format!("x{i}")).collect()
    };

    let fitted = result.predict_mean(&x);

    let residuals = result.residuals();

    let pearson = result.pearson_residuals();

    let working = result.working_residuals();

    let mut model = PluginModel::new("GlmResult", summary)
        .with_coefficients(
            terms,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.z_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display)
        .with_design_matrix(design_table(&x, &design_names)?);

    model.conf_lower = Some(result.conf_lower.to_vec());

    model.conf_upper = Some(result.conf_upper.to_vec());

    model.fitted_values = Some(fitted.to_vec());

    model.residuals = Some(residuals.to_vec());

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);

    model.fit.insert("aic".into(), result.aic);

    model.fit.insert("bic".into(), result.bic);

    model.fit.insert("pseudo_r2".into(), result.pseudo_r2);

    model.fit.insert("deviance".into(), result.deviance);

    model.fit.insert("dispersion".into(), result.dispersion);

    model.extras.insert(
        "family".into(),
        PluginValue::Text(format!("{:?}", result.family)),
    );

    model.extras.insert(
        "link".into(),
        PluginValue::Text(format!("{:?}", result.link)),
    );

    model
        .extras
        .insert("pearson".into(), PluginValue::float_array(pearson.to_vec()));

    model
        .extras
        .insert("working".into(), PluginValue::float_array(working.to_vec()));

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_gam(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &[
            "smooth",
            "spline_df",
            "degree",
            "alpha",
            "power",
            "family",
            "link",
            "intercept",
            "intercept_only",
            "terms",
        ],
    )?;

    let intercept = parse_bool_option(options, "intercept", true)?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "gam: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("gam: y column must be a string"))?;

    let (y, x_linear, linear_names) = build_table_design(
        table,
        y_name,
        args.get(2),
        options,
        intercept,
        "const",
        "gam",
    )?;

    let smooth_names: Vec<String> = match options.get("smooth") {
        None => Vec::new(),

        Some(PluginValue::Text(name)) => vec![name.clone()],

        Some(PluginValue::List(items)) => items
            .iter()
            .map(|item| {
                item.as_str().map(str::to_string).ok_or_else(|| {
                    PluginError::new("gam: smooth= must be string or list of strings")
                })
            })
            .collect::<Result<_, _>>()?,

        _ => {
            return Err(PluginError::new(
                "gam: smooth= must be string or list of strings",
            ))
        }
    };

    let spline_df = match options.get("spline_df") {
        Some(PluginValue::Int(value)) if *value > 0 => *value as usize,

        Some(PluginValue::Float(value)) if *value > 0.0 => *value as usize,

        Some(PluginValue::Int(value)) => *value as usize,

        Some(PluginValue::Float(value)) => *value as usize,

        None => 10,

        _ => return Err(PluginError::new("gam: spline_df must be an integer")),
    };

    let degree = match options.get("degree") {
        Some(PluginValue::Int(value)) => *value as usize,

        Some(PluginValue::Float(value)) => *value as usize,

        None => 3,

        _ => return Err(PluginError::new("gam: degree must be an integer")),
    };

    let alpha_option = match options.get("alpha") {
        Some(PluginValue::Float(value)) => Some(*value),

        Some(PluginValue::Int(value)) => Some(*value as f64),

        None => None,

        _ => return Err(PluginError::new("gam: alpha must be numeric")),
    };

    let spline_alpha = alpha_option.unwrap_or(0.1);

    let power_val = match options.get("power") {
        Some(PluginValue::Float(value)) => *value,

        Some(PluginValue::Int(value)) => *value as f64,

        None => 1.5,

        _ => return Err(PluginError::new("gam: power must be numeric")),
    };

    let family_alpha = alpha_option.unwrap_or(1.0);

    let family = match option_string(options, "family")?.as_deref() {
        None | Some("gaussian") | Some("normal") => Family::Gaussian,

        Some("binomial") | Some("logistic") => Family::Binomial,

        Some("poisson") => Family::Poisson,

        Some("gamma") => Family::Gamma,

        Some("inverse_gaussian") | Some("inversegaussian") => Family::InverseGaussian,

        Some("negbin") | Some("negative_binomial") => Family::NegativeBinomial(family_alpha),

        Some("tweedie") => Family::Tweedie(power_val),

        Some(other) => {
            return Err(PluginError::new(format!(
                "gam: family='{other}' unknown — use: gaussian, binomial, poisson, gamma, negbin"
            )))
        }
    };

    let link = match option_string(options, "link")?.as_deref() {
        None | Some("identity") => Link::Identity,

        Some("log") => Link::Log,

        Some("logit") => Link::Logit,

        Some("probit") => Link::Probit,

        Some("inverse") => Link::InversePower,

        Some("cloglog") => Link::CLogLog,

        Some(other) => {
            return Err(PluginError::new(format!(
                "gam: link='{other}' unknown — use: identity, log, logit, probit, inverse, cloglog"
            )))
        }
    };

    if smooth_names.is_empty() && x_linear.ncols() == 0 {
        return Err(PluginError::new(
            "gam: specify linear terms (formula) and/or smooth=",
        ));
    }

    let n = y.len();

    let q_total = spline_df * smooth_names.len();

    let (x_smooth_ref, alpha_pen_used) = if smooth_names.is_empty() {
        (Array2::<f64>::zeros((n, 1)), 0.0)
    } else {
        let mut x_smooth = Array2::<f64>::zeros((n, q_total));

        for (k, sname) in smooth_names.iter().enumerate() {
            let values = column_f64(table, sname)
                .map_err(|error| PluginError::new(format!("gam spline ({sname}): {error}")))?;

            let col = Array1::from(values);

            let basis = greeners::BSplineBasis::generate(&col, spline_df, degree)
                .map_err(|error| PluginError::new(format!("gam spline ({sname}): {error}")))?;

            for i in 0..n {
                for j in 0..spline_df {
                    x_smooth[[i, k * spline_df + j]] = basis[[i, j]];
                }
            }
        }

        (x_smooth, spline_alpha)
    };

    let result = greeners::GLMGam::fit_with_names(
        &y,
        &x_linear,
        &x_smooth_ref,
        &family,
        &link,
        alpha_pen_used,
        Some(linear_names.clone()),
    )
    .map_err(|error| PluginError::new(format!("gam: {error}")))?;

    let display = result.to_string();

    let summary = format!(
        "GAM(k={}, n={}), GCV={:.4}",
        result.params.len(),
        result.n_obs,
        result.gcv_score
    );

    let terms = result
        .variable_names
        .clone()
        .unwrap_or_else(|| linear_names.clone());

    let mut model = PluginModel::new("GamResult", summary)
        .with_coefficients(
            terms,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.z_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model.fit.insert("n".into(), result.n_obs as f64);

    model.fit.insert("n_linear".into(), result.n_linear as f64);

    model.fit.insert("n_smooth".into(), result.n_smooth as f64);

    model.fit.insert("edf".into(), result.edf);

    model.fit.insert("gcv_score".into(), result.gcv_score);

    model.fit.insert("gcv".into(), result.gcv_score);

    model.fit.insert("scale".into(), result.scale);

    model.fit.insert("n_iter".into(), result.n_iter as f64);

    model
        .extras
        .insert("converged".into(), PluginValue::Bool(result.converged));

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_gee(
    kind: &str,

    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &[
            "id",
            "family",
            "corr",
            "terms",
            "intercept",
            "intercept_only",
        ],
    )?;

    let intercept = parse_bool_option(options, "intercept", true)?;

    let id_col = option_string(options, "id")?
        .ok_or_else(|| PluginError::new(format!("{kind}: id option is required")))?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(format!(
                "{kind}: first argument must be a DataFrame/table"
            )))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new(format!("{kind}: y column must be a string")))?;

    let (y, x, display_terms) = build_table_design(
        table,
        y_name,
        args.get(2),
        options,
        intercept,
        "_cons",
        kind,
    )?;

    let (family, link) = match kind {
        "xtlogit" => (Family::Binomial, Link::Logit),

        "xtprobit" => (Family::Binomial, Link::Probit),

        "xtpoisson" => (Family::Poisson, Link::Log),

        "gee" => {
            let family_str =
                option_string(options, "family")?.unwrap_or_else(|| "gaussian".to_string());

            match family_str.as_str() {
                "gaussian" | "normal" => (Family::Gaussian, Link::Identity),

                "binomial" | "logistic" | "logit" => (Family::Binomial, Link::Logit),

                "poisson" => (Family::Poisson, Link::Log),

                other => {
                    return Err(PluginError::new(format!(
                        "gee: family='{other}' unknown — use: gaussian, binomial, poisson"
                    )))
                }
            }
        }

        _ => {
            let family_str =
                option_string(options, "family")?.unwrap_or_else(|| "gaussian".to_string());

            match family_str.as_str() {
                "binomial" | "logit" => (Family::Binomial, Link::Logit),

                "poisson" => (Family::Poisson, Link::Log),

                _ => (Family::Gaussian, Link::Identity),
            }
        }
    };

    let default_corr = if kind == "gee" {
        "independence"
    } else {
        "exchangeable"
    };

    let corr_str = option_string(options, "corr")?.unwrap_or_else(|| default_corr.to_string());

    let corr = match corr_str.as_str() {
        "independence" | "ind" => CorrStructure::Independence,

        "exchangeable" | "exch" => CorrStructure::Exchangeable,

        "ar1" | "ar(1)" => CorrStructure::AR1,

        "unstructured" | "uns" => CorrStructure::Unstructured,

        other => {
            return Err(PluginError::new(format!(
                "corr='{other}' unknown — use: independence, exchangeable, ar1, unstructured"
            )))
        }
    };

    let ids = entity_ids_i64(table, &id_col, kind)?;

    let mut id_map = BTreeMap::new();

    let mut next_id = 0usize;

    let groups = Array1::from(
        ids.iter()
            .map(|&value| {
                *id_map.entry(value).or_insert_with(|| {
                    let id = next_id;

                    next_id += 1;

                    id
                })
            })
            .collect::<Vec<_>>(),
    );

    let result = GEE::fit_with_names(
        &y,
        &x,
        &groups,
        &family,
        &link,
        &corr,
        Some(display_terms.clone()),
    )
    .map_err(|error| PluginError::new(format!("GEE failed: {error}")))?;

    let display = result.to_string();

    let summary = format!(
        "GEE(k={}, n={}, groups={})",
        result.params.len(),
        result.n_obs,
        result.n_groups
    );

    let terms = result
        .variable_names
        .clone()
        .unwrap_or_else(|| display_terms.clone());

    let mut model = PluginModel::new("GeeResult", summary)
        .with_coefficients(
            terms,
            result.params.to_vec(),
            result.robust_se.to_vec(),
            result.z_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model.fit.insert("n_groups".into(), result.n_groups as f64);

    model.fit.insert("scale".into(), result.scale);

    model.fit.insert("qic".into(), result.qic);

    model
        .extras
        .insert("n_iter".into(), PluginValue::Int(result.n_iter as i64));

    model
        .extras
        .insert("converged".into(), PluginValue::Bool(result.converged));

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_fe(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &[
            "id", "terms", "cov", "cov_type", "cluster", "cluster2", "nw", "nw_lags",
        ],
    )?;

    let id_col = option_string(options, "id")?
        .ok_or_else(|| PluginError::new("fe: id option is required"))?;

    let cov_option = options.get("cov").or_else(|| options.get("cov_type"));

    let cluster_option = option_string(options, "cluster")?;

    let cluster2_option = option_string(options, "cluster2")?;

    if cluster2_option.is_some() && cluster_option.is_none() {
        return Err(PluginError::new("fe: cluster2 requires cluster"));
    }

    let nw_option = options.get("nw").or_else(|| options.get("nw_lags"));

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "fe: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("fe: y column must be a string"))?;

    let (y, x, display_terms) =
        build_table_design(table, y_name, args.get(2), options, false, "", "fe")?;

    let cov_type = if let Some(cluster) = cluster_option {
        let ids = cluster_ids(table, &cluster)?;

        if let Some(cluster2) = cluster2_option {
            let ids2 = cluster_ids(table, &cluster2)?;

            CovarianceType::ClusteredTwoWay(ids, ids2)
        } else {
            CovarianceType::Clustered(ids)
        }
    } else if let Some(nw_value) = nw_option {
        CovarianceType::NeweyWest(parse_nw_lags(nw_value, table.num_rows())?)
    } else {
        parse_cov_type(cov_option)?
    };

    let id_array = table
        .column(&id_col)
        .ok_or_else(|| PluginError::new(format!("fe: DataFrame has no column '{id_col}'")))?;

    let result = if id_array.as_any().is::<StringArray>() {
        let ids: Vec<String> = id_array
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("checked StringArray")
            .iter()
            .map(|value| value.unwrap_or("").to_string())
            .collect();

        FixedEffects::fit_with_names(&y, &x, &ids, Some(display_terms.clone()), cov_type)
    } else {
        let ids = entity_ids_i64(table, &id_col, "fe")?;

        FixedEffects::fit_with_names(&y, &x, &ids, Some(display_terms.clone()), cov_type)
    }
    .map_err(|error| PluginError::new(format!("FE failed: {error}")))?;

    let display = result.to_string();

    let summary = format!(
        "Fixed Effects(k={}, n={}, panels={}), R2={:.4}",
        result.params.len(),
        result.n_obs,
        result.n_entities,
        result.r_squared
    );

    let terms = result
        .variable_names
        .clone()
        .unwrap_or_else(|| display_terms.clone());

    let mut model = PluginModel::new("PanelResult", summary)
        .with_coefficients(
            terms,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model
        .fit
        .insert("n_entities".into(), result.n_entities as f64);

    model.fit.insert("r_squared".into(), result.r_squared);

    model.fit.insert("df_resid".into(), result.df_resid as f64);

    model.fit.insert("sigma".into(), result.sigma);

    model.extras.insert(
        "inference_type".into(),
        PluginValue::Text(format!("{:?}", result.inference_type)),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_re(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["id", "terms", "intercept", "intercept_only"])?;

    let intercept = parse_bool_option(options, "intercept", true)?;

    let id_col = option_string(options, "id")?
        .ok_or_else(|| PluginError::new("re: id option is required"))?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "re: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("re: y column must be a string"))?;

    let (y, x, display_terms) = build_table_design(
        table,
        y_name,
        args.get(2),
        options,
        intercept,
        "const",
        "re",
    )?;

    let mut ids = entity_ids_i64(table, &id_col, "re")?;

    let entity_ids = Array1::from_vec(std::mem::take(&mut ids));

    let mut result = RandomEffects::fit(&y, &x, &entity_ids)
        .map_err(|error| PluginError::new(format!("RE failed: {error}")))?;

    result.variable_names = Some(display_terms);

    let display = result.to_string();

    let summary = format!(
        "Random Effects(k={}), R2={:.4}",
        result.params.len(),
        result.r_squared_overall
    );

    let terms = result.variable_names.clone().unwrap_or_default();

    let mut model = PluginModel::new("ReResult", summary)
        .with_coefficients(
            terms,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display);

    model
        .fit
        .insert("r_squared_overall".into(), result.r_squared_overall);

    model.fit.insert("sigma_u".into(), result.sigma_u);

    model.fit.insert("sigma_e".into(), result.sigma_e);

    model.fit.insert("theta".into(), result.theta);

    model.extras.insert(
        "inference_type".into(),
        PluginValue::Text(format!("{:?}", result.inference_type)),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_qreg(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &["intercept", "terms", "intercept_only", "tau", "boot"],
    )?;

    let intercept = parse_bool_option(options, "intercept", true)?;

    let intercept_only = parse_bool_option(options, "intercept_only", false)?;

    let terms_option = string_list(options.get("terms"))?;

    let tau = match options.get("tau") {
        None | Some(PluginValue::Nil) => 0.5,

        Some(PluginValue::Float(value)) => *value,

        Some(PluginValue::Int(value)) => *value as f64,

        Some(_) => return Err(PluginError::new("qreg: tau must be numeric")),
    };

    let n_boot = match options.get("boot") {
        None | Some(PluginValue::Nil) => 200,

        Some(value) => parse_nonneg_usize(value, "boot")?,
    };

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "qreg: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("qreg: y column must be a string"))?;

    let y_values = column_f64(table, y_name)?;

    let requested = string_list(args.get(2))?.filter(|names| !names.is_empty());

    let mut regressors = Vec::new();

    let mut base_terms = Vec::new();

    if !intercept_only {
        if let Some(names) = requested {
            if let Some(provided) = terms_option.as_ref() {
                if provided.len() != names.len() {
                    return Err(PluginError::new(format!(
                        "qreg: terms has {} names but there are {} regressor terms",
                        provided.len(),
                        names.len()
                    )));
                }
            }

            for (index, name) in names.iter().enumerate() {
                let expanded = expand_regressor(table, name)?;

                let multiple = expanded.len() > 1;

                for (expanded_name, values) in expanded {
                    let term_name = if multiple {
                        expanded_name.clone()
                    } else if let Some(provided) = terms_option.as_ref() {
                        provided[index].clone()
                    } else {
                        expanded_name.clone()
                    };

                    regressors.push((expanded_name, values));

                    base_terms.push(term_name);
                }
            }
        } else {
            for (name, values) in numeric_columns(table)? {
                if name != y_name {
                    regressors.push((name.clone(), values));

                    base_terms.push(name);
                }
            }
        }
    }

    if regressors.is_empty() && !intercept {
        return Err(PluginError::new(
            "qreg: no regressors and no intercept requested",
        ));
    }

    let x = if regressors.is_empty() {
        Array2::<f64>::ones((y_values.len(), 1))
    } else {
        build_design(intercept, &regressors).1
    };

    let display_terms: Vec<String> = if intercept {
        std::iter::once("_cons".to_string())
            .chain(base_terms)
            .collect()
    } else {
        base_terms
    };

    let y = Array1::from_vec(y_values);

    let result =
        greeners::QuantileReg::fit_with_names(&y, &x, tau, n_boot, Some(display_terms.clone()))
            .map_err(|error| PluginError::new(format!("QREG failed: {error}")))?;

    let display = result.to_string();

    let summary = format!(
        "Quantile Regression(tau={:.2}, k={})",
        result.tau,
        result.params.len()
    );

    let terms = result
        .variable_names
        .clone()
        .unwrap_or_else(|| display_terms.clone());

    let design_names: Vec<String> = if terms.len() == x.ncols() {
        terms.clone()
    } else {
        (0..x.ncols()).map(|i| format!("x{i}")).collect()
    };

    let mut model = PluginModel::new("QuantileResult", summary)
        .with_coefficients(
            terms,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display)
        .with_design_matrix(design_table(&x, &design_names)?);

    model.fit.insert("tau".into(), result.tau);

    model.fit.insert("r_squared".into(), result.r_squared);

    model.fit.insert("pseudo_r2".into(), result.r_squared);

    model
        .fit
        .insert("iterations".into(), result.iterations as f64);

    model.fit.insert("n_obs".into(), x.nrows() as f64);

    model.fit.insert("n".into(), x.nrows() as f64);

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_wls(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &[
            "cov",
            "cov_type",
            "intercept",
            "terms",
            "intercept_only",
            "weights",
            "cluster",
            "cluster2",
            "nw",
            "nw_lags",
        ],
    )?;

    let intercept = parse_bool_option(options, "intercept", true)?;

    let intercept_only = parse_bool_option(options, "intercept_only", false)?;

    let terms_option = string_list(options.get("terms"))?;

    let cov_option = options.get("cov").or_else(|| options.get("cov_type"));

    let cluster_option = option_string(options, "cluster")?;

    let cluster2_option = option_string(options, "cluster2")?;

    if cluster2_option.is_some() && cluster_option.is_none() {
        return Err(PluginError::new("wls: cluster2 requires cluster"));
    }

    let nw_option = options.get("nw").or_else(|| options.get("nw_lags"));

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "wls: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("wls: y column must be a string"))?;

    let y_values = column_f64(table, y_name)?;

    let weights_col = match option_string(options, "weights")? {
        Some(weights) => weights,

        None => arg(args, 4, "weights")?
            .as_str()
            .ok_or_else(|| PluginError::new("wls: weights column must be a string"))?
            .to_string(),
    };

    let weights = column_f64(table, &weights_col)?;

    let requested = string_list(args.get(2))?.filter(|names| !names.is_empty());

    let mut regressors = Vec::new();

    let mut base_terms = Vec::new();

    if !intercept_only {
        if let Some(names) = requested {
            if let Some(provided) = terms_option.as_ref() {
                if provided.len() != names.len() {
                    return Err(PluginError::new(format!(
                        "wls: terms has {} names but there are {} regressor terms",
                        provided.len(),
                        names.len()
                    )));
                }
            }

            for (index, name) in names.iter().enumerate() {
                let expanded = expand_regressor(table, name)?;

                let multiple = expanded.len() > 1;

                for (expanded_name, values) in expanded {
                    let term_name = if multiple {
                        expanded_name.clone()
                    } else if let Some(provided) = terms_option.as_ref() {
                        provided[index].clone()
                    } else {
                        expanded_name.clone()
                    };

                    regressors.push((expanded_name, values));

                    base_terms.push(term_name);
                }
            }
        } else {
            for (name, values) in numeric_columns(table)? {
                if name != y_name {
                    regressors.push((name.clone(), values));

                    base_terms.push(name);
                }
            }
        }
    }

    if regressors.is_empty() && !intercept {
        return Err(PluginError::new(
            "wls: no regressors and no intercept requested",
        ));
    }

    let cov_type = if let Some(cluster) = cluster_option {
        let ids = cluster_ids(table, &cluster)?;

        if let Some(cluster2) = cluster2_option {
            let ids2 = cluster_ids(table, &cluster2)?;

            CovarianceType::ClusteredTwoWay(ids, ids2)
        } else {
            CovarianceType::Clustered(ids)
        }
    } else if let Some(nw_value) = nw_option {
        CovarianceType::NeweyWest(parse_nw_lags(nw_value, table.num_rows())?)
    } else {
        parse_cov_type(cov_option.or(args.get(3)))?
    };

    let x = if regressors.is_empty() {
        Array2::<f64>::ones((y_values.len(), 1))
    } else {
        build_design(intercept, &regressors).1
    };

    let display_terms: Vec<String> = if intercept {
        std::iter::once("_cons".to_string())
            .chain(base_terms)
            .collect()
    } else {
        base_terms
    };

    let weights_len = weights.len();

    let weights = Array1::from_vec(weights);

    let y = Array1::from_vec(y_values);

    if x.nrows() != y.len() || weights.len() != y.len() || x.ncols() == 0 {
        return Err(PluginError::new(format!(
            "wls: dimension mismatch y={} X={}x{} weights={}",
            y.len(),
            x.nrows(),
            x.ncols(),
            weights_len
        )));
    }

    let result =
        greeners::WLS::fit_with_names(&y, &x, &weights, cov_type, Some(display_terms.clone()))
            .map_err(|error| PluginError::new(format!("WLS failed: {error}")))?;

    let x_used = result.x_clean.clone().unwrap_or(x);

    let fitted = x_used.dot(&result.params);

    let residuals: Vec<f64> = y
        .iter()
        .zip(fitted.iter())
        .map(|(&yi, &fi)| yi - fi)
        .collect();

    ols_model_from_result(result, x_used, residuals, display_terms)
}

pub(super) fn handle_binary(
    kind: &str,

    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["intercept", "terms", "intercept_only"])?;

    let intercept = parse_bool_option(options, "intercept", true)?;

    let intercept_only = parse_bool_option(options, "intercept_only", false)?;

    let terms_option = string_list(options.get("terms"))?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(format!(
                "{kind}: first argument must be a DataFrame/table"
            )))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new(format!("{kind}: y column must be a string")))?;

    let y_values = column_f64(table, y_name)?;

    let requested = string_list(args.get(2))?.filter(|names| !names.is_empty());

    let mut regressors = Vec::new();

    let mut base_terms = Vec::new();

    if !intercept_only {
        if let Some(names) = requested {
            if let Some(provided) = terms_option.as_ref() {
                if provided.len() != names.len() {
                    return Err(PluginError::new(format!(
                        "{kind}: terms has {} names but there are {} regressor terms",
                        provided.len(),
                        names.len()
                    )));
                }
            }

            for (index, name) in names.iter().enumerate() {
                let expanded = expand_regressor(table, name)?;

                let multiple = expanded.len() > 1;

                for (expanded_name, values) in expanded {
                    let term_name = if multiple {
                        expanded_name.clone()
                    } else if let Some(provided) = terms_option.as_ref() {
                        provided[index].clone()
                    } else {
                        expanded_name.clone()
                    };

                    regressors.push((expanded_name, values));

                    base_terms.push(term_name);
                }
            }
        } else {
            for (name, values) in numeric_columns(table)? {
                if name != y_name {
                    regressors.push((name.clone(), values));

                    base_terms.push(name);
                }
            }
        }
    }

    if regressors.is_empty() && !intercept {
        return Err(PluginError::new(format!(
            "{kind}: no regressors and no intercept requested"
        )));
    }

    let x = if regressors.is_empty() {
        Array2::<f64>::ones((y_values.len(), 1))
    } else {
        build_design(intercept, &regressors).1
    };

    let display_terms: Vec<String> = if intercept {
        std::iter::once("_cons".to_string())
            .chain(base_terms)
            .collect()
    } else {
        base_terms
    };

    let y = Array1::from_vec(y_values);

    let result = if kind == "logit" {
        Logit::fit_with_names(&y, &x, Some(display_terms.clone()))
    } else {
        Probit::fit_with_names(&y, &x, Some(display_terms.clone()))
    }
    .map_err(|error| PluginError::new(format!("{kind} failed: {error}")))?;

    let display = result.to_string();

    let summary = format!(
        "{}(k={}), pseudo-R2={:.4}",
        result.model_name,
        result.params.len(),
        result.pseudo_r2
    );

    let terms = result
        .variable_names
        .clone()
        .unwrap_or_else(|| display_terms.clone());

    let design_names: Vec<String> = if terms.len() == x.ncols() {
        terms.clone()
    } else {
        (0..x.ncols()).map(|i| format!("x{i}")).collect()
    };

    let probabilities = result.predict_proba(&x);

    let mut model = PluginModel::new("BinaryResult", summary)
        .with_coefficients(
            terms,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.z_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display)
        .with_design_matrix(design_table(&x, &design_names)?);

    model.fitted_values = Some(probabilities.to_vec());

    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);

    model.fit.insert("log_lik".into(), result.log_likelihood);

    model.fit.insert("pseudo_r2".into(), result.pseudo_r2);

    model.fit.insert("n".into(), x.nrows() as f64);

    model.fit.insert("n_obs".into(), x.nrows() as f64);

    model
        .extras
        .insert("kind".into(), PluginValue::Text(kind.to_string()));

    model
        .extras
        .insert("y".into(), PluginValue::float_array(y.to_vec()));

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_iv(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &[
            "cov",
            "cov_type",
            "intercept",
            "instr_intercept",
            "cluster",
            "cluster2",
            "nw",
            "nw_lags",
        ],
    )?;

    let intercept = parse_bool_option(options, "intercept", true)?;

    let instr_intercept = parse_bool_option(options, "instr_intercept", true)?;

    let cov_option = options.get("cov").or_else(|| options.get("cov_type"));

    let cluster_option = option_string(options, "cluster")?;

    let cluster2_option = option_string(options, "cluster2")?;

    if cluster2_option.is_some() && cluster_option.is_none() {
        return Err(PluginError::new("iv: cluster2 requires cluster"));
    }

    let nw_option = options.get("nw").or_else(|| options.get("nw_lags"));

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "iv: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("iv: y column must be a string"))?
        .to_string();

    if table.column(&y_name).is_none() {
        return Err(PluginError::new(format!(
            "iv: DataFrame has no column '{y_name}'"
        )));
    }

    let x_names = string_list(args.get(2))?.unwrap_or_default();

    for name in &x_names {
        if table.column(name).is_none() {
            return Err(PluginError::new(format!(
                "iv: DataFrame has no column '{name}'"
            )));
        }
    }

    let instrument_names = string_list(args.get(3))?.unwrap_or_default();

    for name in &instrument_names {
        if table.column(name).is_none() {
            return Err(PluginError::new(format!(
                "iv: DataFrame has no instrument column '{name}'"
            )));
        }
    }

    let cov_type = if let Some(cluster) = cluster_option {
        let ids = cluster_ids(table, &cluster)?;

        if let Some(cluster2) = cluster2_option {
            let ids2 = cluster_ids(table, &cluster2)?;

            CovarianceType::ClusteredTwoWay(ids, ids2)
        } else {
            CovarianceType::Clustered(ids)
        }
    } else if let Some(nw_value) = nw_option {
        CovarianceType::NeweyWest(parse_nw_lags(nw_value, table.num_rows())?)
    } else {
        parse_cov_type(cov_option.or(args.get(4)))?
    };

    let df = plugin_table_to_dataframe(table)?;

    let endog_formula = Formula {
        dependent: y_name,

        independents: x_names,

        intercept,
    };

    let instrument_formula = Formula {
        dependent: String::new(),

        independents: instrument_names,

        intercept: instr_intercept,
    };

    let result = IV::from_formula(&endog_formula, &instrument_formula, &df, cov_type)
        .map_err(|error| PluginError::new(format!("IV failed: {error}")))?;

    let display = result.to_string();

    let summary = format!(
        "IV/2SLS(k={}, n={}), R2={:.4}",
        result.params.len(),
        result.n_obs,
        result.r_squared
    );

    let terms = result.variable_names.clone().unwrap_or_else(|| {
        (0..result.params.len())
            .map(|index| format!("x{index}"))
            .collect()
    });

    let cov_label = cov_type_label(&result.cov_type);

    let mut model = PluginModel::new("IvResult", summary)
        .with_coefficients(
            terms,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display);

    model.fit.insert("r2".into(), result.r_squared);

    model.fit.insert("r_squared".into(), result.r_squared);

    model.fit.insert("n".into(), result.n_obs as f64);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model.fit.insert("df_resid".into(), result.df_resid as f64);

    model.fit.insert("sigma".into(), result.sigma);

    model
        .extras
        .insert("cov_type".into(), PluginValue::Text(cov_label.into()));

    model.extras.insert(
        "inference_type".into(),
        PluginValue::Text(format!("{:?}", result.inference_type)),
    );

    if let CovarianceType::NeweyWest(lags) = &result.cov_type {
        model
            .extras
            .insert("nw_lags".into(), PluginValue::Int(*lags as i64));
    }

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_fmb(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["time", "nw", "nw_lags"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "fmb: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("fmb: y column must be a string"))?;

    if table.column(y_name).is_none() {
        return Err(PluginError::new(format!(
            "fmb: DataFrame has no column '{y_name}'"
        )));
    }

    let x_names = string_list(args.get(2))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("fmb: regressor column list cannot be empty"))?;

    for name in &x_names {
        if table.column(name).is_none() {
            return Err(PluginError::new(format!(
                "fmb: DataFrame has no column '{name}'"
            )));
        }
    }

    let time_col = match option_string(options, "time")? {
        Some(time_col) => time_col,

        None => arg(args, 3, "time")?
            .as_str()
            .ok_or_else(|| PluginError::new("fmb: time column must be a string"))?
            .to_string(),
    };

    if table.column(&time_col).is_none() {
        return Err(PluginError::new(format!(
            "fmb: DataFrame has no time column '{time_col}'"
        )));
    }

    let nw_lags = if let Some(value) = options.get("nw").or_else(|| options.get("nw_lags")) {
        parse_nonneg_usize(value, "nw_lags")?
    } else if let Some(value) = args.get(4) {
        parse_nonneg_usize(value, "nw_lags")?
    } else {
        0usize
    };

    let formula_text = format!("{} ~ {}", y_name, x_names.join(" + "));

    let formula = Formula::parse(&formula_text)
        .map_err(|error| PluginError::new(format!("fmb: formula error: {error}")))?;

    let df = plugin_table_to_dataframe(table)?;

    let result = greeners::fama_macbeth::FamaMacBeth::fit(&formula, &df, &time_col, nw_lags)
        .map_err(|error| PluginError::new(format!("Fama-MacBeth failed: {error}")))?;

    let summary = format!(
        "FamaMacBeth(k={}, n_periods={}, n_obs_total={}), NWlags={}",
        result.params.len(),
        result.n_periods,
        result.n_obs_total,
        result.nw_lags
    );

    let display = result.to_string();

    let coefficients = coef_table(
        &result.variable_names,
        result.params.as_slice().unwrap_or(&[]),
        result.std_errors.as_slice().unwrap_or(&[]),
        result.t_values.as_slice().unwrap_or(&[]),
        result.p_values.as_slice().unwrap_or(&[]),
    )?;

    let mut model = PluginModel::new("FamaMacBethResult", summary)
        .with_coefficients(
            result.variable_names,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display);

    model
        .fit
        .insert("n_periods".into(), result.n_periods as f64);

    model
        .fit
        .insert("n_obs_total".into(), result.n_obs_total as f64);

    model.fit.insert("nw_lags".into(), result.nw_lags as f64);

    model
        .extras
        .insert("coefficients".into(), PluginValue::Table(coefficients));

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("n_periods", PluginValue::Int(result.n_periods as i64)),
            ("n_obs_total", PluginValue::Int(result.n_obs_total as i64)),
            ("nw_lags", PluginValue::Int(result.nw_lags as i64)),
        ]),
    );

    Ok(PluginValue::Model(model))
}
