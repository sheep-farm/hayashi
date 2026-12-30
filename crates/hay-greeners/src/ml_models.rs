use super::*;

pub(super) fn handle_mice_chained(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["m", "iter"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "mice_chained: first argument must be a DataFrame/table",
            ))
        }
    };

    let var_names = string_list(args.get(1))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("mice_chained: vars list is empty"))?;

    let m = optional_usize_option(options, "m", "mice_chained")?;

    let max_iter = optional_usize_option(options, "iter", "mice_chained")?;

    let data_mat = table_column_matrix(table, &var_names, "mice_chained")?;

    let result = greeners::mice::MiceChained::fit(&data_mat, m, max_iter, Some(var_names))
        .map_err(|error| PluginError::new(error.to_string()))?;

    let summary = format!(
        "MICE(m={}, iter={}), n={}, missing={}",
        result.n_imputations, result.n_iterations, result.n_obs, result.n_missing
    );

    let display = result.to_string();

    let mut model = PluginModel::new("MiceResult", summary).with_display(display);

    model
        .fit
        .insert("n_imputations".into(), result.n_imputations as f64);

    model
        .fit
        .insert("n_iterations".into(), result.n_iterations as f64);

    model
        .fit
        .insert("n_missing".into(), result.n_missing as f64);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model.fit.insert("n_vars".into(), result.n_vars as f64);

    model.extras.insert(
        "imputed_data".into(),
        PluginValue::Table(matrix_table(&result.imputed_data, &result.variable_names)?),
    );

    model.extras.insert(
        "missing_per_var".into(),
        PluginValue::int_array(
            result
                .missing_per_var
                .iter()
                .map(|value| *value as i64)
                .collect(),
        ),
    );

    model.extras.insert(
        "pooled_mean".into(),
        PluginValue::float_array(result.pooled_mean.to_vec()),
    );

    model.extras.insert(
        "pooled_variance".into(),
        PluginValue::float_array(result.pooled_variance.to_vec()),
    );

    model.extras.insert(
        "within_variance".into(),
        PluginValue::float_array(result.within_variance.to_vec()),
    );

    model.extras.insert(
        "between_variance".into(),
        PluginValue::float_array(result.between_variance.to_vec()),
    );

    model.extras.insert(
        "missing_info_rate".into(),
        PluginValue::float_array(result.missing_info_rate.to_vec()),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            (
                "n_imputations",
                PluginValue::Int(result.n_imputations as i64),
            ),
            ("n_iterations", PluginValue::Int(result.n_iterations as i64)),
            ("n_missing", PluginValue::Int(result.n_missing as i64)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_vars", PluginValue::Int(result.n_vars as i64)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_reg_path(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["type", "alpha", "nlambda", "terms"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "reg_path: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("reg_path: y column must be a string"))?;

    let x_names = string_list(args.get(2))?.unwrap_or_default();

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
        "reg_path",
    )?;

    let reg_type = option_string(options, "type")?.unwrap_or_else(|| "lasso".to_string());

    let alpha = optional_f64_option(options, "alpha", "reg_path")?;

    let n_lam = optional_usize_option(options, "nlambda", "reg_path")?;

    let result = greeners::reg_path::RegPath::fit(&y, &x, &reg_type, alpha, n_lam, Some(x_names))
        .map_err(|error| PluginError::new(error.to_string()))?;

    let summary = format!(
        "RegPath({}), alpha={:.2}, n={}",
        result.reg_type, result.alpha, result.n_obs
    );

    let display = result.to_string();

    let mut model = PluginModel::new("RegPathResult", summary).with_display(display);

    model
        .fit
        .insert("optimal_lambda".into(), result.optimal_lambda);

    model
        .fit
        .insert("optimal_intercept".into(), result.optimal_intercept);

    model.fit.insert("alpha".into(), result.alpha);

    model
        .fit
        .insert("n_lambdas".into(), result.n_lambdas as f64);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model.fit.insert("n_pred".into(), result.n_pred as f64);

    model.extras.insert(
        "lambdas".into(),
        PluginValue::float_array(result.lambdas.to_vec()),
    );

    model.extras.insert(
        "intercept_path".into(),
        PluginValue::float_array(result.intercept_path.to_vec()),
    );

    model.extras.insert(
        "bic_path".into(),
        PluginValue::float_array(result.bic_path.to_vec()),
    );

    model.extras.insert(
        "coef_path".into(),
        PluginValue::Table(matrix_table(&result.coef_path, &result.variable_names)?),
    );

    model.extras.insert(
        "optimal_coefs".into(),
        PluginValue::Table(coefficients_table_plugin(
            &result.variable_names,
            result.optimal_coefs.as_slice().unwrap_or(&[]),
        )?),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("optimal_lambda", PluginValue::Float(result.optimal_lambda)),
            (
                "optimal_intercept",
                PluginValue::Float(result.optimal_intercept),
            ),
            ("reg_type", PluginValue::Text(result.reg_type.clone())),
            ("alpha", PluginValue::Float(result.alpha)),
            ("n_lambdas", PluginValue::Int(result.n_lambdas as i64)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_pred", PluginValue::Int(result.n_pred as i64)),
            (
                "selected_vars",
                PluginValue::List(
                    result
                        .selected_vars
                        .iter()
                        .cloned()
                        .map(PluginValue::Text)
                        .collect(),
                ),
            ),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_qrf_inf(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["q", "boot", "trees", "depth", "conf", "terms"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "qrf_inf: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("qrf_inf: y column must be a string"))?;

    let x_names = string_list(args.get(2))?.unwrap_or_default();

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
        "qrf_inf",
    )?;

    let q_str = option_string(options, "q")?.unwrap_or_else(|| "0.1,0.5,0.9".to_string());

    let quantiles: Vec<f64> = q_str
        .split(',')
        .map(|s| s.trim().parse::<f64>().unwrap_or(0.5))
        .collect();

    let n_boot = optional_usize_option(options, "boot", "qrf_inf")?;

    let n_trees = optional_usize_option(options, "trees", "qrf_inf")?;

    let max_depth = optional_usize_option(options, "depth", "qrf_inf")?;

    let conf = optional_f64_option(options, "conf", "qrf_inf")?;

    let result = greeners::qrf_inference::QrfInference::fit(
        &y,
        &x,
        quantiles,
        n_boot,
        n_trees,
        max_depth,
        conf,
        Some(x_names),
    )
    .map_err(|error| PluginError::new(error.to_string()))?;

    let quantile_names: Vec<String> = result.quantiles.iter().map(|&q| format!("q_{q}")).collect();

    let summary = format!(
        "QRFInference(n={}, cov={:.4}, conf={:.4}), boot={}",
        result.n_obs, result.coverage, result.confidence, result.n_bootstrap
    );

    let display = result.to_string();

    let mut model = PluginModel::new("QrfInferenceResult", summary).with_display(display);

    model.fit.insert("coverage".into(), result.coverage);

    model.fit.insert("confidence".into(), result.confidence);

    model
        .fit
        .insert("n_bootstrap".into(), result.n_bootstrap as f64);

    model.fit.insert("n_trees".into(), result.n_trees as f64);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model
        .fit
        .insert("n_features".into(), result.n_features as f64);

    model
        .fit
        .insert("oob_r_squared".into(), result.oob_r_squared);

    model.extras.insert(
        "point_estimates".into(),
        PluginValue::Table(matrix_table(&result.point_estimates, &quantile_names)?),
    );

    model.extras.insert(
        "lower".into(),
        PluginValue::Table(matrix_table(&result.lower, &quantile_names)?),
    );

    model.extras.insert(
        "upper".into(),
        PluginValue::Table(matrix_table(&result.upper, &quantile_names)?),
    );

    model.extras.insert(
        "feature_importance".into(),
        PluginValue::Table(feature_importance_table(
            &result.variable_names,
            result.feature_importance.as_slice().unwrap_or(&[]),
        )?),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            (
                "quantiles",
                PluginValue::List(
                    result
                        .quantiles
                        .iter()
                        .map(|&q| PluginValue::Float(q))
                        .collect(),
                ),
            ),
            ("coverage", PluginValue::Float(result.coverage)),
            ("confidence", PluginValue::Float(result.confidence)),
            ("n_bootstrap", PluginValue::Int(result.n_bootstrap as i64)),
            ("n_trees", PluginValue::Int(result.n_trees as i64)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_features", PluginValue::Int(result.n_features as i64)),
            ("oob_r_squared", PluginValue::Float(result.oob_r_squared)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_tsne(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["x", "perplexity", "iter", "lr"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "tsne: first argument must be a DataFrame/table",
            ))
        }
    };

    let x_vars = split_feature_list(options, "x", "tsne")?;

    let x_mat = table_column_matrix(table, &x_vars, "tsne")?;

    let perplexity = optional_f64_option(options, "perplexity", "tsne")?;

    let max_iter = optional_usize_option(options, "iter", "tsne")?;

    let lr = optional_f64_option(options, "lr", "tsne")?;

    let result = greeners::tsne::TSNE::fit(&x_mat, perplexity, None, max_iter, lr)
        .map_err(|error| PluginError::new(error.to_string()))?;

    let dim_names = vec!["dim0".to_string(), "dim1".to_string()];

    let summary = format!(
        "t-SNE(kl={:.4}, iter={}), n={}",
        result.kl_divergence, result.n_iter, result.n_obs
    );

    let display = result.to_string();

    let mut model = PluginModel::new("TsneResult", summary).with_display(display);

    model
        .fit
        .insert("kl_divergence".into(), result.kl_divergence);

    model.fit.insert("n_iter".into(), result.n_iter as f64);

    model.fit.insert("perplexity".into(), result.perplexity);

    model
        .fit
        .insert("learning_rate".into(), result.learning_rate);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model
        .fit
        .insert("n_features".into(), result.n_features as f64);

    model
        .fit
        .insert("n_components".into(), result.n_components as f64);

    model.extras.insert(
        "embedding".into(),
        PluginValue::Table(matrix_table(&result.embedding, &dim_names)?),
    );

    model.extras.insert(
        "costs".into(),
        PluginValue::float_array(result.costs.clone()),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("kl_divergence", PluginValue::Float(result.kl_divergence)),
            ("n_iter", PluginValue::Int(result.n_iter as i64)),
            ("perplexity", PluginValue::Float(result.perplexity)),
            ("learning_rate", PluginValue::Float(result.learning_rate)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_features", PluginValue::Int(result.n_features as i64)),
            ("n_components", PluginValue::Int(result.n_components as i64)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_umap(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["x", "neighbors", "iter"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "umap: first argument must be a DataFrame/table",
            ))
        }
    };

    let x_vars = split_feature_list(options, "x", "umap")?;

    let x_mat = table_column_matrix(table, &x_vars, "umap")?;

    let n_neighbors = optional_usize_option(options, "neighbors", "umap")?;

    let max_iter = optional_usize_option(options, "iter", "umap")?;

    let result = greeners::umap::UMAP::fit(&x_mat, n_neighbors, None, None, max_iter)
        .map_err(|error| PluginError::new(error.to_string()))?;

    let dim_names = vec!["dim0".to_string(), "dim1".to_string()];

    let summary = format!(
        "UMAP(loss={:.4}, iter={}), n={}",
        result.loss, result.n_iter, result.n_obs
    );

    let display = result.to_string();

    let mut model = PluginModel::new("UmapResult", summary).with_display(display);

    model.fit.insert("loss".into(), result.loss);

    model.fit.insert("n_iter".into(), result.n_iter as f64);

    model
        .fit
        .insert("n_neighbors".into(), result.n_neighbors as f64);

    model.fit.insert("min_dist".into(), result.min_dist);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model
        .fit
        .insert("n_features".into(), result.n_features as f64);

    model
        .fit
        .insert("n_components".into(), result.n_components as f64);

    model.extras.insert(
        "embedding".into(),
        PluginValue::Table(matrix_table(&result.embedding, &dim_names)?),
    );

    model.extras.insert(
        "losses".into(),
        PluginValue::float_array(result.losses.clone()),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("loss", PluginValue::Float(result.loss)),
            ("n_iter", PluginValue::Int(result.n_iter as i64)),
            ("n_neighbors", PluginValue::Int(result.n_neighbors as i64)),
            ("min_dist", PluginValue::Float(result.min_dist)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_features", PluginValue::Int(result.n_features as i64)),
            ("n_components", PluginValue::Int(result.n_components as i64)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_biplot(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["x", "type"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "biplot: first argument must be a DataFrame/table",
            ))
        }
    };

    let x_vars = split_feature_list(options, "x", "biplot")?;

    let bp_type = match option_string(options, "type")?.as_deref() {
        Some("form") => greeners::biplot::BiplotType::Form,

        Some("covariance") => greeners::biplot::BiplotType::Covariance,

        _ => greeners::biplot::BiplotType::Symmetric,
    };

    let x_mat = table_column_matrix(table, &x_vars, "biplot")?;

    let result = greeners::biplot::Biplot::fit(&x_mat, bp_type, Some(x_vars))
        .map_err(|error| PluginError::new(error.to_string()))?;

    let dim_names = vec!["dim0".to_string(), "dim1".to_string()];

    let summary = format!(
        "Biplot(type={:?}), n={}, vars={}",
        result.biplot_type, result.n_obs, result.n_vars
    );

    let display = result.to_string();

    let mut model = PluginModel::new("BiplotResult", summary).with_display(display);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model.fit.insert("n_vars".into(), result.n_vars as f64);

    model.extras.insert(
        "scores".into(),
        PluginValue::Table(matrix_table(&result.scores, &dim_names)?),
    );

    model.extras.insert(
        "loadings".into(),
        PluginValue::Table(matrix_table(&result.loadings, &result.variable_names)?),
    );

    model.extras.insert(
        "explained_variance_ratio".into(),
        PluginValue::float_array(result.explained_variance_ratio.to_vec()),
    );

    model.extras.insert(
        "cumulative_variance".into(),
        PluginValue::float_array(result.cumulative_variance.to_vec()),
    );

    model.extras.insert(
        "ascii_biplot".into(),
        PluginValue::Text(result.ascii_biplot.clone()),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            (
                "biplot_type",
                PluginValue::Text(format!("{:?}", result.biplot_type)),
            ),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_vars", PluginValue::Int(result.n_vars as i64)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_pca(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["n"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "pca: first argument must be a DataFrame/table",
            ))
        }
    };

    let var_names = string_list(args.get(1))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("pca: variable list is empty"))?;

    let n = table.num_rows();

    let k = var_names.len();

    let requested = optional_usize_option(options, "n", "pca")?;

    let n_components = match requested {
        Some(value) => value.min(k).min(n - 1),

        None => k.min(n - 1),
    };

    let data = table_column_matrix(table, &var_names, "pca")?;

    let result = greeners::PCA::fit(&data, n_components)
        .map_err(|error| PluginError::new(error.to_string()))?;

    let pc_names: Vec<String> = (0..result.n_components)
        .map(|i| format!("PC{}", i + 1))
        .collect();

    let thick = "═".repeat(62);

    let thin = "─".repeat(62);

    let mut display = String::new();

    display.push_str(&format!("\n{thick}\n"));

    display.push_str(&format!("{:^62}\n", " Principal Component Analysis "));

    display.push_str(&format!("{thin}\n"));

    display.push_str(&format!(" {:>20}  {:>10}\n", "Observations:", result.n_obs));

    display.push_str(&format!(
        " {:>20}  {:>10}\n",
        "Components:", result.n_components
    ));

    display.push_str(&format!(" {:>20}  {:>10}\n", "Variables:", var_names.len()));

    display.push_str(&format!(
        "\n{:^12} {:>12} {:>12} {:>10}\n",
        "Component", "Var Expl.", "% Cum.", "Eigenvalue"
    ));

    display.push_str(&format!("{thin}\n"));

    let mut cum = 0.0;

    for i in 0..result.n_components {
        cum += result.explained_variance_ratio[i];

        display.push_str(&format!(
            " PC{:<9} {:>12.4} {:>12.4} {:>10.4}\n",
            i + 1,
            result.explained_variance_ratio[i],
            cum,
            result.explained_variance[i]
        ));
    }

    display.push_str(&format!("\n{:^62}\n", " Loadings "));

    display.push_str(&format!("{thin}\n"));

    let hdr: String = (0..result.n_components)
        .map(|i| format!(" {:>8}", format!("PC{}", i + 1)))
        .collect();

    display.push_str(&format!("{:<18}{hdr}\n", "Variable"));

    for (j, vname) in var_names.iter().enumerate() {
        let row: String = (0..result.n_components)
            .map(|i| format!(" {:>8.4}", result.loadings[[j, i]]))
            .collect();

        display.push_str(&format!("{:<18}{row}\n", vname));
    }

    display.push_str(&format!("{thick}\n"));

    let summary = format!(
        "PCA(components={}, variables={}, n={})",
        result.n_components,
        var_names.len(),
        result.n_obs
    );

    let mut model = PluginModel::new("PcaResult", summary)
        .with_coefficients(
            pc_names.clone(),
            vec![0.0; result.n_components],
            vec![0.0; result.n_components],
            vec![0.0; result.n_components],
            vec![1.0; result.n_components],
        )
        .with_display(display);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model
        .fit
        .insert("n_components".into(), result.n_components as f64);

    model.extras.insert(
        "var_names".into(),
        PluginValue::List(var_names.iter().cloned().map(PluginValue::Text).collect()),
    );

    model.extras.insert(
        "explained_variance".into(),
        PluginValue::float_array(result.explained_variance.to_vec()),
    );

    model.extras.insert(
        "explained_variance_ratio".into(),
        PluginValue::float_array(result.explained_variance_ratio.to_vec()),
    );

    model.extras.insert(
        "loadings".into(),
        PluginValue::Table(matrix_table(&result.loadings, &pc_names)?),
    );

    model.extras.insert(
        "scores".into(),
        PluginValue::List(
            result
                .scores
                .columns()
                .into_iter()
                .map(|column| PluginValue::float_array(column.to_vec()))
                .collect(),
        ),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_components", PluginValue::Int(result.n_components as i64)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_factor(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["n", "rotation"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "factor: first argument must be a DataFrame/table",
            ))
        }
    };

    let var_names = string_list(args.get(1))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("factor: variable list is empty"))?;

    let k = var_names.len();

    let requested = optional_usize_option(options, "n", "factor")?;

    let n_factors = match requested {
        Some(value) => value.min(k),

        None => k.min(2),
    };

    let rotation = match option_string(options, "rotation")?.as_deref() {
        None | Some("none") => greeners::Rotation::None,

        Some("varimax") => greeners::Rotation::Varimax,

        Some(other) => {
            return Err(PluginError::new(format!(
                "factor: rotation='{other}' unknown — use: none, varimax"
            )))
        }
    };

    let data = table_column_matrix(table, &var_names, "factor")?;

    let result = greeners::FactorAnalysis::fit(&data, n_factors, rotation)
        .map_err(|error| PluginError::new(error.to_string()))?;

    let factor_names: Vec<String> = (0..result.n_factors)
        .map(|i| format!("F{}", i + 1))
        .collect();

    let thick = "═".repeat(62);

    let thin = "─".repeat(62);

    let mut display = String::new();

    display.push_str(&format!("\n{thick}\n"));

    display.push_str(&format!("{:^62}\n", " Factor Analysis (Principal Axis) "));

    display.push_str(&format!("{thin}\n"));

    display.push_str(&format!(" {:>20}  {:>10}\n", "Observations:", result.n_obs));

    display.push_str(&format!(" {:>20}  {:>10}\n", "Factors:", result.n_factors));

    display.push_str(&format!("\n{:^62}\n", " Factor Loadings "));

    display.push_str(&format!("{thin}\n"));

    let hdr: String = (0..result.n_factors)
        .map(|i| format!(" {:>8}", format!("F{}", i + 1)))
        .collect();

    display.push_str(&format!("{:<18}{hdr}  {:>10}\n", "Variable", "Communality"));

    for (j, vname) in var_names.iter().enumerate() {
        let row: String = (0..result.n_factors)
            .map(|i| format!(" {:>8.4}", result.loadings[[j, i]]))
            .collect();

        display.push_str(&format!(
            "{:<18}{row}  {:>10.4}\n",
            vname, result.communalities[j]
        ));
    }

    display.push_str(&format!("\n{:<12} {:>10}\n", "Eigenvalues:", ""));

    for (i, &ev) in result.eigenvalues.iter().enumerate() {
        display.push_str(&format!("  F{:<10} {:>10.4}\n", i + 1, ev));
    }

    display.push_str(&format!("{thick}\n"));

    let summary = format!(
        "Factor Analysis(factors={}, variables={}, n={})",
        result.n_factors,
        var_names.len(),
        result.n_obs
    );

    let mut model = PluginModel::new("FactorResult", summary)
        .with_coefficients(
            factor_names.clone(),
            vec![0.0; result.n_factors],
            vec![0.0; result.n_factors],
            vec![0.0; result.n_factors],
            vec![1.0; result.n_factors],
        )
        .with_display(display);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model
        .fit
        .insert("n_factors".into(), result.n_factors as f64);

    model.extras.insert(
        "var_names".into(),
        PluginValue::List(var_names.iter().cloned().map(PluginValue::Text).collect()),
    );

    model.extras.insert(
        "eigenvalues".into(),
        PluginValue::float_array(result.eigenvalues.to_vec()),
    );

    model.extras.insert(
        "loadings".into(),
        PluginValue::Table(matrix_table(&result.loadings, &factor_names)?),
    );

    model.extras.insert(
        "communalities".into(),
        PluginValue::float_array(result.communalities.to_vec()),
    );

    model.extras.insert(
        "uniquenesses".into(),
        PluginValue::float_array(result.uniquenesses.to_vec()),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_factors", PluginValue::Int(result.n_factors as i64)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_lstm(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["hidden", "seqlen", "lr", "epochs", "forecast"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "lstm: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "var")?
        .as_str()
        .ok_or_else(|| PluginError::new("lstm: variable name must be a string"))?;

    let n_hidden = optional_usize_option(options, "hidden", "lstm")?;

    let seq_len = optional_usize_option(options, "seqlen", "lstm")?;

    let lr = optional_f64_option(options, "lr", "lstm")?;

    let n_epochs = optional_usize_option(options, "epochs", "lstm")?;

    let n_forecast = optional_usize_option(options, "forecast", "lstm")?;

    let y = Array1::from(column_f64(table, y_name)?);

    let result = greeners::lstm::LSTM::fit(&y, n_hidden, seq_len, lr, n_epochs, n_forecast)
        .map_err(|error| PluginError::new(error.to_string()))?;

    let summary = format!(
        "LSTM(hidden={}, seqlen={}, epochs={}), n={}, R2={:.4}",
        result.n_hidden, result.seq_len, result.n_epochs, result.n_obs, result.r_squared
    );

    let display = result.to_string();

    let mut model = PluginModel::new("LstmResult", summary).with_display(display);

    model.fit.insert("final_hidden".into(), result.final_hidden);

    model.fit.insert("final_cell".into(), result.final_cell);

    model.fit.insert("n_hidden".into(), result.n_hidden as f64);

    model.fit.insert("seq_len".into(), result.seq_len as f64);

    model
        .fit
        .insert("learning_rate".into(), result.learning_rate);

    model.fit.insert("n_epochs".into(), result.n_epochs as f64);

    model.fit.insert("mse".into(), result.mse);

    model.fit.insert("r_squared".into(), result.r_squared);

    model
        .fit
        .insert("n_samples".into(), result.n_samples as f64);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model.extras.insert(
        "fitted".into(),
        PluginValue::float_array(result.fitted.to_vec()),
    );

    model.extras.insert(
        "forecast".into(),
        PluginValue::float_array(result.forecast.to_vec()),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("final_hidden", PluginValue::Float(result.final_hidden)),
            ("final_cell", PluginValue::Float(result.final_cell)),
            ("n_hidden", PluginValue::Int(result.n_hidden as i64)),
            ("seq_len", PluginValue::Int(result.seq_len as i64)),
            ("learning_rate", PluginValue::Float(result.learning_rate)),
            ("n_epochs", PluginValue::Int(result.n_epochs as i64)),
            ("mse", PluginValue::Float(result.mse)),
            ("r_squared", PluginValue::Float(result.r_squared)),
            ("n_samples", PluginValue::Int(result.n_samples as i64)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_causalforest(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["trees", "depth"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "causalforest: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("causalforest: y column must be a string"))?;

    let t_name = arg(args, 2, "treatment")?
        .as_str()
        .ok_or_else(|| PluginError::new("causalforest: treatment column must be a string"))?;

    let x_names = string_list(args.get(3))?.unwrap_or_default();

    let n_trees = optional_usize_option(options, "trees", "causalforest")?;

    let max_depth = optional_usize_option(options, "depth", "causalforest")?;

    let y = Array1::from(column_f64(table, y_name)?);

    let t = column_bool_like(table, t_name, "causalforest")?;

    let x = table_column_matrix(table, &x_names, "causalforest")?;

    let result =
        greeners::causal_forest::CausalForest::fit(&y, &t, &x, n_trees, max_depth, Some(x_names))
            .map_err(|error| PluginError::new(error.to_string()))?;

    let summary = format!(
        "CausalForest(ate={:.4}, se={:.4}), n={}",
        result.ate, result.ate_se, result.n_obs
    );

    let display = result.to_string();

    let mut model = PluginModel::new("CausalForestResult", summary).with_display(display);

    model.fit.insert("ate".into(), result.ate);

    model.fit.insert("ate_se".into(), result.ate_se);

    model
        .fit
        .insert("heterogeneity".into(), result.heterogeneity);

    model.fit.insert("n_trees".into(), result.n_trees as f64);

    model
        .fit
        .insert("max_depth".into(), result.max_depth as f64);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model
        .fit
        .insert("n_features".into(), result.n_features as f64);

    model.extras.insert(
        "treatment_effects".into(),
        PluginValue::float_array(result.treatment_effects.to_vec()),
    );

    model.extras.insert(
        "feature_importance".into(),
        PluginValue::Table(feature_importance_table(
            &result.variable_names,
            result.feature_importance.as_slice().unwrap_or(&[]),
        )?),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("ate", PluginValue::Float(result.ate)),
            ("ate_se", PluginValue::Float(result.ate_se)),
            (
                "ate_ci",
                PluginValue::List(vec![
                    PluginValue::Float(result.ate_ci[0]),
                    PluginValue::Float(result.ate_ci[1]),
                ]),
            ),
            ("heterogeneity", PluginValue::Float(result.heterogeneity)),
            ("n_trees", PluginValue::Int(result.n_trees as i64)),
            ("max_depth", PluginValue::Int(result.max_depth as i64)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_features", PluginValue::Int(result.n_features as i64)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_grf(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["trees", "depth"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "grf: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("grf: y column must be a string"))?;

    let t_name = arg(args, 2, "treatment")?
        .as_str()
        .ok_or_else(|| PluginError::new("grf: treatment column must be a string"))?;

    let x_names = string_list(args.get(3))?.unwrap_or_default();

    let n_trees = optional_usize_option(options, "trees", "grf")?;

    let max_depth = optional_usize_option(options, "depth", "grf")?;

    let y = Array1::from(column_f64(table, y_name)?);

    let t = column_bool_like(table, t_name, "grf")?;

    let x = table_column_matrix(table, &x_names, "grf")?;

    let result = greeners::grf::GRF::fit(&y, &t, &x, n_trees, max_depth, Some(x_names))
        .map_err(|error| PluginError::new(error.to_string()))?;

    let summary = format!(
        "GRF(ate={:.4}, se={:.4}), n={}",
        result.ate, result.ate_se, result.n_obs
    );

    let display = result.to_string();

    let mut model = PluginModel::new("GrfResult", summary).with_display(display);

    model.fit.insert("ate".into(), result.ate);

    model.fit.insert("ate_se".into(), result.ate_se);

    model
        .fit
        .insert("heterogeneity".into(), result.heterogeneity);

    model.fit.insert("n_trees".into(), result.n_trees as f64);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model
        .fit
        .insert("n_features".into(), result.n_features as f64);

    model.extras.insert(
        "cate".into(),
        PluginValue::float_array(result.cate.to_vec()),
    );

    model.extras.insert(
        "propensity".into(),
        PluginValue::float_array(result.propensity.to_vec()),
    );

    model.extras.insert(
        "outcome_reg".into(),
        PluginValue::float_array(result.outcome_reg.to_vec()),
    );

    model.extras.insert(
        "feature_importance".into(),
        PluginValue::Table(feature_importance_table(
            &result.variable_names,
            result.feature_importance.as_slice().unwrap_or(&[]),
        )?),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("ate", PluginValue::Float(result.ate)),
            ("ate_se", PluginValue::Float(result.ate_se)),
            (
                "ate_ci",
                PluginValue::List(vec![
                    PluginValue::Float(result.ate_ci[0]),
                    PluginValue::Float(result.ate_ci[1]),
                ]),
            ),
            ("heterogeneity", PluginValue::Float(result.heterogeneity)),
            ("n_trees", PluginValue::Int(result.n_trees as i64)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_features", PluginValue::Int(result.n_features as i64)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_conformal(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["alpha", "calib", "terms"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "conformal: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("conformal: y column must be a string"))?;

    let x_names = string_list(args.get(2))?.unwrap_or_default();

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
        "conformal",
    )?;

    let alpha = optional_f64_option(options, "alpha", "conformal")?;

    let calib_frac = optional_f64_option(options, "calib", "conformal")?;

    let result =
        greeners::conformal::ConformalPrediction::fit(&y, &x, &x, alpha, calib_frac, Some(x_names))
            .map_err(|error| PluginError::new(error.to_string()))?;

    let summary = format!(
        "Conformal(alpha={:.4}, coverage={:.4}), n={}",
        result.alpha, result.coverage, result.n_test
    );

    let display = result.to_string();

    let mut model = PluginModel::new("ConformalResult", summary).with_display(display);

    model.fit.insert("quantile".into(), result.quantile);

    model.fit.insert("alpha".into(), result.alpha);

    model.fit.insert("coverage".into(), result.coverage);

    model.fit.insert("n_train".into(), result.n_train as f64);

    model.fit.insert("n_calib".into(), result.n_calib as f64);

    model.fit.insert("n_test".into(), result.n_test as f64);

    model
        .fit
        .insert("empirical_coverage".into(), result.empirical_coverage);

    model.extras.insert(
        "predictions".into(),
        PluginValue::float_array(result.predictions.to_vec()),
    );

    model.extras.insert(
        "lower".into(),
        PluginValue::float_array(result.lower.to_vec()),
    );

    model.extras.insert(
        "upper".into(),
        PluginValue::float_array(result.upper.to_vec()),
    );

    model.extras.insert(
        "scores".into(),
        PluginValue::float_array(result.scores.clone()),
    );

    model.extras.insert(
        "coefficients".into(),
        PluginValue::Table(coefficients_table_plugin(
            &result.variable_names,
            result.coefficients.as_slice().unwrap_or(&[]),
        )?),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("quantile", PluginValue::Float(result.quantile)),
            ("alpha", PluginValue::Float(result.alpha)),
            ("coverage", PluginValue::Float(result.coverage)),
            ("n_train", PluginValue::Int(result.n_train as i64)),
            ("n_calib", PluginValue::Int(result.n_calib as i64)),
            ("n_test", PluginValue::Int(result.n_test as i64)),
            (
                "empirical_coverage",
                PluginValue::Float(result.empirical_coverage),
            ),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_transformer(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["d_model", "seqlen", "lr", "epochs", "forecast"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "transformer: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "var")?
        .as_str()
        .ok_or_else(|| PluginError::new("transformer: variable name must be a string"))?;

    let d_model = optional_usize_option(options, "d_model", "transformer")?;

    let seq_len = optional_usize_option(options, "seqlen", "transformer")?;

    let lr = optional_f64_option(options, "lr", "transformer")?;

    let n_epochs = optional_usize_option(options, "epochs", "transformer")?;

    let n_forecast = optional_usize_option(options, "forecast", "transformer")?;

    let y = Array1::from(column_f64(table, y_name)?);

    let result =
        greeners::transformer::Transformer::fit(&y, d_model, seq_len, lr, n_epochs, n_forecast)
            .map_err(|error| PluginError::new(error.to_string()))?;

    let summary = format!(
        "Transformer(d_model={}, seqlen={}, epochs={}), n={}, R2={:.4}",
        result.d_model, result.seq_len, result.n_epochs, result.n_obs, result.r_squared
    );

    let display = result.to_string();

    let mut model = PluginModel::new("TransformerResult", summary).with_display(display);

    model.fit.insert("n_heads".into(), result.n_heads as f64);

    model.fit.insert("d_model".into(), result.d_model as f64);

    model.fit.insert("seq_len".into(), result.seq_len as f64);

    model
        .fit
        .insert("learning_rate".into(), result.learning_rate);

    model.fit.insert("n_epochs".into(), result.n_epochs as f64);

    model.fit.insert("mse".into(), result.mse);

    model.fit.insert("r_squared".into(), result.r_squared);

    model
        .fit
        .insert("n_samples".into(), result.n_samples as f64);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model.extras.insert(
        "fitted".into(),
        PluginValue::float_array(result.fitted.to_vec()),
    );

    model.extras.insert(
        "forecast".into(),
        PluginValue::float_array(result.forecast.to_vec()),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("n_heads", PluginValue::Int(result.n_heads as i64)),
            ("d_model", PluginValue::Int(result.d_model as i64)),
            ("seq_len", PluginValue::Int(result.seq_len as i64)),
            ("learning_rate", PluginValue::Float(result.learning_rate)),
            ("n_epochs", PluginValue::Int(result.n_epochs as i64)),
            ("mse", PluginValue::Float(result.mse)),
            ("r_squared", PluginValue::Float(result.r_squared)),
            ("n_samples", PluginValue::Int(result.n_samples as i64)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_dr_learner(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["folds"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "dr_learner: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("dr_learner: y column must be a string"))?;

    let t_name = arg(args, 2, "treatment")?
        .as_str()
        .ok_or_else(|| PluginError::new("dr_learner: treatment column must be a string"))?;

    let x_names = string_list(args.get(3))?.unwrap_or_default();

    let n_folds = optional_usize_option(options, "folds", "dr_learner")?;

    let y = Array1::from(column_f64(table, y_name)?);

    let t = column_bool_like(table, t_name, "dr_learner")?;

    let x = table_column_matrix(table, &x_names, "dr_learner")?;

    let result = greeners::dr_learner::DRLearner::fit(&y, &t, &x, n_folds, Some(x_names))
        .map_err(|error| PluginError::new(error.to_string()))?;

    let summary = format!(
        "DRLearner(ate={:.4}, se={:.4}), n={}",
        result.ate, result.ate_se, result.n_obs
    );

    let display = result.to_string();

    let mut model = PluginModel::new("DrLearnerResult", summary).with_display(display);

    model.fit.insert("ate".into(), result.ate);

    model.fit.insert("ate_se".into(), result.ate_se);

    model.fit.insert("n_folds".into(), result.n_folds as f64);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model
        .fit
        .insert("n_features".into(), result.n_features as f64);

    model.extras.insert(
        "cate".into(),
        PluginValue::float_array(result.cate.to_vec()),
    );

    model.extras.insert(
        "propensity".into(),
        PluginValue::float_array(result.propensity.to_vec()),
    );

    model.extras.insert(
        "outcome_reg".into(),
        PluginValue::float_array(result.outcome_reg.to_vec()),
    );

    model.extras.insert(
        "cate_coefficients".into(),
        PluginValue::Table(coefficients_table_plugin(
            &result.variable_names,
            result.cate_coefficients.as_slice().unwrap_or(&[]),
        )?),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("ate", PluginValue::Float(result.ate)),
            ("ate_se", PluginValue::Float(result.ate_se)),
            (
                "ate_ci",
                PluginValue::List(vec![
                    PluginValue::Float(result.ate_ci[0]),
                    PluginValue::Float(result.ate_ci[1]),
                ]),
            ),
            ("n_folds", PluginValue::Int(result.n_folds as i64)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_features", PluginValue::Int(result.n_features as i64)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_tmle(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &[])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "tmle: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("tmle: y column must be a string"))?;

    let t_name = arg(args, 2, "treatment")?
        .as_str()
        .ok_or_else(|| PluginError::new("tmle: treatment column must be a string"))?;

    let w_names = string_list(args.get(3))?.unwrap_or_default();

    let y = Array1::from(column_f64(table, y_name)?);

    let t = column_bool_like(table, t_name, "tmle")?;

    let w = table_column_matrix(table, &w_names, "tmle")?;

    let result = greeners::tmle::TMLE::fit(&y, &t, &w)
        .map_err(|error| PluginError::new(error.to_string()))?;

    let summary = format!(
        "TMLE(ate={:.4}, se={:.4}, p={:.4}), n={}",
        result.ate, result.se, result.p_value, result.n_obs
    );

    let display = result.to_string();

    let mut model = PluginModel::new("TmleResult", summary).with_display(display);

    model.fit.insert("ate".into(), result.ate);

    model.fit.insert("se".into(), result.se);

    model.fit.insert("t_stat".into(), result.t_stat);

    model.fit.insert("p_value".into(), result.p_value);

    model.fit.insert("epsilon".into(), result.epsilon);

    model.fit.insert("initial_ate".into(), result.initial_ate);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model
        .fit
        .insert("n_confounders".into(), result.n_confounders as f64);

    model.extras.insert(
        "propensity".into(),
        PluginValue::float_array(result.propensity.to_vec()),
    );

    model.extras.insert(
        "initial_q".into(),
        PluginValue::float_array(result.initial_q.to_vec()),
    );

    model.extras.insert(
        "targeted_q".into(),
        PluginValue::float_array(result.targeted_q.to_vec()),
    );

    model.extras.insert(
        "clever_covariate".into(),
        PluginValue::float_array(result.clever_covariate.to_vec()),
    );

    model
        .extras
        .insert("eif".into(), PluginValue::float_array(result.eif.to_vec()));

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("ate", PluginValue::Float(result.ate)),
            ("se", PluginValue::Float(result.se)),
            ("t_stat", PluginValue::Float(result.t_stat)),
            ("p_value", PluginValue::Float(result.p_value)),
            (
                "ci",
                PluginValue::List(vec![
                    PluginValue::Float(result.ci[0]),
                    PluginValue::Float(result.ci[1]),
                ]),
            ),
            ("epsilon", PluginValue::Float(result.epsilon)),
            ("initial_ate", PluginValue::Float(result.initial_ate)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            (
                "n_confounders",
                PluginValue::Int(result.n_confounders as i64),
            ),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_orf(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["trees", "depth"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "orf: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("orf: y column must be a string"))?;

    let t_name = arg(args, 2, "treatment")?
        .as_str()
        .ok_or_else(|| PluginError::new("orf: treatment column must be a string"))?;

    let x_names = string_list(args.get(3))?.unwrap_or_default();

    let w_names = string_list(args.get(4))?.unwrap_or_default();

    let n_trees = optional_usize_option(options, "trees", "orf")?;

    let max_depth = optional_usize_option(options, "depth", "orf")?;

    let y = Array1::from(column_f64(table, y_name)?);

    let t = column_bool_like(table, t_name, "orf")?;

    let x = table_column_matrix(table, &x_names, "orf")?;

    let w = table_column_matrix(table, &w_names, "orf")?;

    let result = greeners::orthogonal_forest::OrthogonalForest::fit(
        &y,
        &t,
        &x,
        &w,
        n_trees,
        max_depth,
        Some(x_names),
    )
    .map_err(|error| PluginError::new(error.to_string()))?;

    let summary = format!(
        "ORF(ate={:.4}, se={:.4}), n={}",
        result.ate, result.ate_se, result.n_obs
    );

    let display = result.to_string();

    let mut model = PluginModel::new("OrfResult", summary).with_display(display);

    model.fit.insert("ate".into(), result.ate);

    model.fit.insert("ate_se".into(), result.ate_se);

    model.fit.insert("n_trees".into(), result.n_trees as f64);

    model
        .fit
        .insert("max_depth".into(), result.max_depth as f64);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model
        .fit
        .insert("n_features".into(), result.n_features as f64);

    model.extras.insert(
        "cate".into(),
        PluginValue::float_array(result.cate.to_vec()),
    );

    model.extras.insert(
        "feature_importance".into(),
        PluginValue::Table(feature_importance_table(
            &result.feature_names,
            result.feature_importance.as_slice().unwrap_or(&[]),
        )?),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("ate", PluginValue::Float(result.ate)),
            ("ate_se", PluginValue::Float(result.ate_se)),
            (
                "ate_ci",
                PluginValue::List(vec![
                    PluginValue::Float(result.ate_ci[0]),
                    PluginValue::Float(result.ate_ci[1]),
                ]),
            ),
            ("n_trees", PluginValue::Int(result.n_trees as i64)),
            ("max_depth", PluginValue::Int(result.max_depth as i64)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_features", PluginValue::Int(result.n_features as i64)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_rf(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["trees", "depth", "terms"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "rf: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("rf: y column must be a string"))?;

    let x_names = string_list(args.get(2))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("rf: regressor list is empty"))?;

    let n_trees = parse_nonneg_option(options, "trees", 100, "rf")?;

    let max_depth = parse_nonneg_option(options, "depth", 10, "rf")?;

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
        "rf",
    )?;

    let result =
        greeners::random_forest::RandomForest::fit(&y, &x, n_trees, max_depth, Some(x_names))
            .map_err(|error| PluginError::new(error.to_string()))?;

    let summary = format!(
        "RandomForest(trees={}, depth={}), n={}, R2={:.4}",
        result.n_trees, result.max_depth, result.n_obs, result.r_squared
    );

    let display = result.to_string();

    let mut model = PluginModel::new("RandomForestResult", summary).with_display(display);

    model
        .fit
        .insert("oob_r_squared".into(), result.oob_r_squared);

    model.fit.insert("r_squared".into(), result.r_squared);

    model.fit.insert("mse".into(), result.mse);

    model.fit.insert("n_trees".into(), result.n_trees as f64);

    model
        .fit
        .insert("max_depth".into(), result.max_depth as f64);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model
        .fit
        .insert("n_features".into(), result.n_features as f64);

    model.extras.insert(
        "fitted".into(),
        PluginValue::float_array(result.fitted.to_vec()),
    );

    model.extras.insert(
        "oob_predictions".into(),
        PluginValue::float_array(result.oob_predictions.to_vec()),
    );

    model.extras.insert(
        "feature_importance".into(),
        PluginValue::Table(feature_importance_table(
            &result.variable_names,
            result.feature_importance.as_slice().unwrap_or(&[]),
        )?),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("oob_r_squared", PluginValue::Float(result.oob_r_squared)),
            ("r_squared", PluginValue::Float(result.r_squared)),
            ("mse", PluginValue::Float(result.mse)),
            ("n_trees", PluginValue::Int(result.n_trees as i64)),
            ("max_depth", PluginValue::Int(result.max_depth as i64)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_features", PluginValue::Int(result.n_features as i64)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_gbm(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["trees", "lr", "depth", "subsample", "terms"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "gbm: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("gbm: y column must be a string"))?;

    let x_names = string_list(args.get(2))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("gbm: regressor list is empty"))?;

    let n_trees = parse_nonneg_option(options, "trees", 100, "gbm")?;

    let lr = optional_f64_option(options, "lr", "gbm")?;

    let max_depth = optional_usize_option(options, "depth", "gbm")?;

    let subsample = optional_f64_option(options, "subsample", "gbm")?;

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
        "gbm",
    )?;

    let result = greeners::gradient_boosting::GradientBoosting::fit(
        &y,
        &x,
        n_trees,
        lr,
        max_depth,
        subsample,
        Some(x_names),
    )
    .map_err(|error| PluginError::new(error.to_string()))?;

    let summary = format!(
        "GradientBoosting(trees={}, depth={}), n={}, R2={:.4}",
        result.n_trees, result.max_depth, result.n_obs, result.r_squared
    );

    let display = result.to_string();

    let mut model = PluginModel::new("GradientBoostingResult", summary).with_display(display);

    model.fit.insert("init_value".into(), result.init_value);

    model
        .fit
        .insert("learning_rate".into(), result.learning_rate);

    model.fit.insert("r_squared".into(), result.r_squared);

    model.fit.insert("mse".into(), result.mse);

    model.fit.insert("n_trees".into(), result.n_trees as f64);

    model
        .fit
        .insert("max_depth".into(), result.max_depth as f64);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model
        .fit
        .insert("n_features".into(), result.n_features as f64);

    model.extras.insert(
        "fitted".into(),
        PluginValue::float_array(result.fitted.to_vec()),
    );

    model.extras.insert(
        "feature_importance".into(),
        PluginValue::Table(feature_importance_table(
            &result.variable_names,
            result.feature_importance.as_slice().unwrap_or(&[]),
        )?),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("init_value", PluginValue::Float(result.init_value)),
            ("learning_rate", PluginValue::Float(result.learning_rate)),
            ("r_squared", PluginValue::Float(result.r_squared)),
            ("mse", PluginValue::Float(result.mse)),
            ("n_trees", PluginValue::Int(result.n_trees as i64)),
            ("max_depth", PluginValue::Int(result.max_depth as i64)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_features", PluginValue::Int(result.n_features as i64)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_mlp(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["hidden", "lr", "epochs", "terms"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "mlp: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("mlp: y column must be a string"))?;

    let x_names = string_list(args.get(2))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("mlp: regressor list is empty"))?;

    let n_hidden = parse_nonneg_option(options, "hidden", 10, "mlp")?;

    let lr = optional_f64_option(options, "lr", "mlp")?;

    let n_epochs = optional_usize_option(options, "epochs", "mlp")?;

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
        "mlp",
    )?;

    let result = greeners::mlp::MLP::fit(&y, &x, n_hidden, lr, n_epochs, Some(x_names))
        .map_err(|error| PluginError::new(error.to_string()))?;

    let summary = format!(
        "MLP(hidden={}, epochs={}), n={}, R2={:.4}",
        result.n_hidden, result.n_epochs, result.n_obs, result.r_squared
    );

    let display = result.to_string();

    let mut model = PluginModel::new("MlpResult", summary).with_display(display);

    model.fit.insert("b2".into(), result.b2);

    model.fit.insert("n_hidden".into(), result.n_hidden as f64);

    model
        .fit
        .insert("learning_rate".into(), result.learning_rate);

    model.fit.insert("n_epochs".into(), result.n_epochs as f64);

    model.fit.insert("final_mse".into(), result.final_mse);

    model.fit.insert("r_squared".into(), result.r_squared);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model
        .fit
        .insert("n_features".into(), result.n_features as f64);

    model.extras.insert(
        "fitted".into(),
        PluginValue::float_array(result.fitted.to_vec()),
    );

    model.extras.insert(
        "w1".into(),
        PluginValue::Table(matrix_table_auto(&result.w1, "col")?),
    );

    model
        .extras
        .insert("b1".into(), PluginValue::float_array(result.b1.to_vec()));

    model.extras.insert(
        "w2".into(),
        PluginValue::Table(matrix_table_auto(&result.w2, "col")?),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("b2", PluginValue::Float(result.b2)),
            ("n_hidden", PluginValue::Int(result.n_hidden as i64)),
            ("learning_rate", PluginValue::Float(result.learning_rate)),
            ("n_epochs", PluginValue::Int(result.n_epochs as i64)),
            ("final_mse", PluginValue::Float(result.final_mse)),
            ("r_squared", PluginValue::Float(result.r_squared)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_features", PluginValue::Int(result.n_features as i64)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_qrf(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["quantiles", "trees", "depth", "terms"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "qrf: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("qrf: y column must be a string"))?;

    let x_names = string_list(args.get(2))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("qrf: regressor list is empty"))?;

    let quantiles_str =
        option_string(options, "quantiles")?.unwrap_or_else(|| "0.1,0.5,0.9".to_string());

    let quantiles: Vec<f64> = quantiles_str
        .split(',')
        .filter_map(|s| s.trim().parse::<f64>().ok())
        .filter(|q| *q > 0.0 && *q < 1.0)
        .collect();

    if quantiles.is_empty() {
        return Err(PluginError::new(
            "qrf: quantiles must be comma-separated values in (0,1)",
        ));
    }

    let n_trees = parse_nonneg_option(options, "trees", 100, "qrf")?;

    let max_depth = parse_nonneg_option(options, "depth", 10, "qrf")?;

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
        "qrf",
    )?;

    let result = greeners::qrf::QRF::fit(&y, &x, quantiles, n_trees, max_depth, Some(x_names))
        .map_err(|error| PluginError::new(error.to_string()))?;

    let quantile_names: Vec<String> = result.quantiles.iter().map(|&q| format!("q_{q}")).collect();

    let summary = format!(
        "QRF(trees={}, depth={}), n={}, oob_R2={:.4}",
        result.n_trees, result.max_depth, result.n_obs, result.oob_r_squared
    );

    let display = result.to_string();

    let mut model = PluginModel::new("QrfResult", summary).with_display(display);

    model
        .fit
        .insert("oob_r_squared".into(), result.oob_r_squared);

    model.fit.insert("n_trees".into(), result.n_trees as f64);

    model
        .fit
        .insert("max_depth".into(), result.max_depth as f64);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model
        .fit
        .insert("n_features".into(), result.n_features as f64);

    model.extras.insert(
        "quantile_predictions".into(),
        PluginValue::Table(matrix_table(&result.quantile_predictions, &quantile_names)?),
    );

    model.extras.insert(
        "feature_importance".into(),
        PluginValue::Table(feature_importance_table(
            &result.variable_names,
            result.feature_importance.as_slice().unwrap_or(&[]),
        )?),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            (
                "quantiles",
                PluginValue::List(
                    result
                        .quantiles
                        .iter()
                        .map(|&q| PluginValue::Float(q))
                        .collect(),
                ),
            ),
            ("oob_r_squared", PluginValue::Float(result.oob_r_squared)),
            ("n_trees", PluginValue::Int(result.n_trees as i64)),
            ("max_depth", PluginValue::Int(result.max_depth as i64)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_features", PluginValue::Int(result.n_features as i64)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_xgboost(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &[
            "trees",
            "lr",
            "depth",
            "lambda",
            "alpha",
            "gamma",
            "subsample",
            "colsample",
            "terms",
        ],
    )?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "xgboost: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("xgboost: y column must be a string"))?;

    let x_names = string_list(args.get(2))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("xgboost: regressor list is empty"))?;

    let n_trees = parse_nonneg_option(options, "trees", 100, "xgboost")?;

    let lr = optional_f64_option(options, "lr", "xgboost")?;

    let max_depth = optional_usize_option(options, "depth", "xgboost")?;

    let lambda = optional_f64_option(options, "lambda", "xgboost")?;

    let alpha = optional_f64_option(options, "alpha", "xgboost")?;

    let gamma = optional_f64_option(options, "gamma", "xgboost")?;

    let subsample = optional_f64_option(options, "subsample", "xgboost")?;

    let colsample = optional_f64_option(options, "colsample", "xgboost")?;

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
        "xgboost",
    )?;

    let result = greeners::xgboost::XGBoost::fit(
        &y,
        &x,
        n_trees,
        lr,
        max_depth,
        lambda,
        alpha,
        gamma,
        subsample,
        colsample,
        Some(x_names),
    )
    .map_err(|error| PluginError::new(error.to_string()))?;

    let summary = format!(
        "XGBoost(trees={}, depth={}), n={}, R2={:.4}",
        result.n_trees, result.max_depth, result.n_obs, result.r_squared
    );

    let display = result.to_string();

    let mut model = PluginModel::new("XgboostResult", summary).with_display(display);

    model.fit.insert("init_value".into(), result.init_value);

    model
        .fit
        .insert("learning_rate".into(), result.learning_rate);

    model.fit.insert("lambda".into(), result.lambda);

    model.fit.insert("alpha".into(), result.alpha);

    model.fit.insert("gamma".into(), result.gamma);

    model.fit.insert("r_squared".into(), result.r_squared);

    model.fit.insert("mse".into(), result.mse);

    model.fit.insert("n_trees".into(), result.n_trees as f64);

    model
        .fit
        .insert("max_depth".into(), result.max_depth as f64);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model
        .fit
        .insert("n_features".into(), result.n_features as f64);

    model.extras.insert(
        "fitted".into(),
        PluginValue::float_array(result.fitted.to_vec()),
    );

    model.extras.insert(
        "feature_importance".into(),
        PluginValue::Table(feature_importance_table(
            &result.variable_names,
            result.feature_importance.as_slice().unwrap_or(&[]),
        )?),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("init_value", PluginValue::Float(result.init_value)),
            ("learning_rate", PluginValue::Float(result.learning_rate)),
            ("lambda", PluginValue::Float(result.lambda)),
            ("alpha", PluginValue::Float(result.alpha)),
            ("gamma", PluginValue::Float(result.gamma)),
            ("r_squared", PluginValue::Float(result.r_squared)),
            ("mse", PluginValue::Float(result.mse)),
            ("n_trees", PluginValue::Int(result.n_trees as i64)),
            ("max_depth", PluginValue::Int(result.max_depth as i64)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_features", PluginValue::Int(result.n_features as i64)),
        ]),
    );

    Ok(PluginValue::Model(model))
}
