use super::*;

pub(super) fn handle_kmeans(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["x", "k", "iter", "tol"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "kmeans: first argument must be a DataFrame/table",
            ))
        }
    };

    let (x, feature_names) = x_option_matrix(table, options, "kmeans")?;

    let k = match options.get("k") {
        Some(PluginValue::Int(v)) if *v > 0 => *v as usize,

        Some(PluginValue::Float(v)) if *v > 0.0 => *v as usize,

        _ => return Err(PluginError::new("kmeans: k option is required")),
    };

    let result = greeners::kmeans::KMeans::fit(&x, k, None, None)
        .map_err(|error| PluginError::new(format!("kmeans failed: {error}")))?;

    let display = result.to_string();

    let pct = if result.total_ss > 1e-15 {
        result.between_ss / result.total_ss * 100.0
    } else {
        0.0
    };

    let summary = format!(
        "KMeans(n={}, k={}), inertia={:.4}",
        result.n_obs, result.n_clusters, result.inertia
    );

    let mut model = PluginModel::new("KmeansResult", summary).with_display(display);

    for (key, value) in [
        ("n_obs", result.n_obs as f64),
        ("n", result.n_obs as f64),
        ("n_features", result.n_features as f64),
        ("n_clusters", result.n_clusters as f64),
        ("n_iter", result.n_iter as f64),
        ("inertia", result.inertia),
        ("between_ss", result.between_ss),
        ("total_ss", result.total_ss),
        ("pct_explained", pct),
    ] {
        model.fit.insert(key.into(), value);
    }

    model.extras.insert(
        "labels".into(),
        PluginValue::int_array(result.labels.iter().map(|&l| l as i64).collect()),
    );

    let centroid_names: Vec<String> = feature_names
        .iter()
        .enumerate()
        .map(|(i, name)| {
            if name.is_empty() {
                format!("x{i}")
            } else {
                name.clone()
            }
        })
        .collect();

    model.extras.insert(
        "centroids".into(),
        PluginValue::Table(matrix_table(&result.centroids, &centroid_names)?),
    );

    model.extras.insert(
        "cluster_sizes".into(),
        PluginValue::int_array(result.cluster_sizes.iter().map(|&s| s as i64).collect()),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_dbscan(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["x", "eps", "minpts"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "dbscan: first argument must be a DataFrame/table",
            ))
        }
    };

    let (x, _) = x_option_matrix(table, options, "dbscan")?;

    let eps = match options.get("eps") {
        Some(PluginValue::Float(v)) => *v,

        Some(PluginValue::Int(v)) => *v as f64,

        _ => return Err(PluginError::new("dbscan: eps option is required")),
    };

    let min_pts = match options.get("minpts") {
        Some(PluginValue::Int(v)) if *v > 0 => *v as usize,

        Some(PluginValue::Float(v)) if *v > 0.0 => *v as usize,

        _ => return Err(PluginError::new("dbscan: minpts option is required")),
    };

    let result = greeners::dbscan::DBSCAN::fit(&x, eps, min_pts)
        .map_err(|error| PluginError::new(format!("dbscan failed: {error}")))?;

    let display = result.to_string();

    let summary = format!(
        "DBSCAN(n={}, clusters={}, noise={})",
        result.n_obs, result.n_clusters, result.n_noise
    );

    let mut model = PluginModel::new("DbscanResult", summary).with_display(display);

    for (key, value) in [
        ("n_obs", result.n_obs as f64),
        ("n", result.n_obs as f64),
        ("n_features", result.n_features as f64),
        ("n_clusters", result.n_clusters as f64),
        ("n_noise", result.n_noise as f64),
        ("n_core", result.n_core as f64),
        ("eps", result.eps),
        ("min_pts", result.min_pts as f64),
    ] {
        model.fit.insert(key.into(), value);
    }

    model.extras.insert(
        "labels".into(),
        PluginValue::int_array(result.labels.to_vec()),
    );

    model.extras.insert(
        "cluster_sizes".into(),
        PluginValue::int_array(result.cluster_sizes.iter().map(|&s| s as i64).collect()),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_gmm_clustering(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["x", "k", "iter", "tol"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "gmm_clust: first argument must be a DataFrame/table",
            ))
        }
    };

    let (x, feature_names) = x_option_matrix(table, options, "gmm_clust")?;

    let k = match options.get("k") {
        Some(PluginValue::Int(v)) if *v > 0 => *v as usize,

        Some(PluginValue::Float(v)) if *v > 0.0 => *v as usize,

        _ => return Err(PluginError::new("gmm_clust: k option is required")),
    };

    let max_iter = match options.get("iter") {
        Some(PluginValue::Int(v)) if *v > 0 => Some(*v as usize),

        Some(PluginValue::Float(v)) if *v > 0.0 => Some(*v as usize),

        Some(PluginValue::Nil) | None => None,

        Some(_) => return Err(PluginError::new("gmm_clust: iter must be integer")),
    };

    let tol = match options.get("tol") {
        Some(PluginValue::Float(v)) => Some(*v),

        Some(PluginValue::Int(v)) => Some(*v as f64),

        Some(PluginValue::Nil) | None => None,

        Some(_) => return Err(PluginError::new("gmm_clust: tol must be numeric")),
    };

    let result = greeners::gmm_clustering::GmmClustering::fit(&x, k, max_iter, tol)
        .map_err(|error| PluginError::new(format!("gmm_clust failed: {error}")))?;

    let display = result.to_string();

    let summary = format!(
        "GaussianMixture(n={}, k={}), BIC={:.4}",
        result.n_obs, result.n_clusters, result.bic
    );

    let mut model = PluginModel::new("GmmClusteringResult", summary).with_display(display);

    for (key, value) in [
        ("n_obs", result.n_obs as f64),
        ("n", result.n_obs as f64),
        ("n_features", result.n_features as f64),
        ("n_clusters", result.n_clusters as f64),
        ("n_iter", result.n_iter as f64),
        ("converged", if result.converged { 1.0 } else { 0.0 }),
        ("log_likelihood", result.log_likelihood),
        ("log_lik", result.log_likelihood),
        ("aic", result.aic),
        ("bic", result.bic),
    ] {
        model.fit.insert(key.into(), value);
    }

    model
        .extras
        .insert("converged".into(), PluginValue::Bool(result.converged));

    model.extras.insert(
        "labels".into(),
        PluginValue::int_array(result.labels.iter().map(|&l| l as i64).collect()),
    );

    let feature_cols: Vec<String> = (0..result.means.ncols())
        .map(|i| {
            feature_names
                .get(i)
                .cloned()
                .unwrap_or_else(|| format!("x{i}"))
        })
        .collect();

    model.extras.insert(
        "means".into(),
        PluginValue::Table(matrix_table(&result.means, &feature_cols)?),
    );

    let mut covariance_tables = Vec::new();

    for matrix in &result.covariances {
        covariance_tables.push(PluginValue::Table(matrix_table(matrix, &feature_cols)?));
    }

    model
        .extras
        .insert("covariances".into(), PluginValue::List(covariance_tables));

    model.extras.insert(
        "weights".into(),
        PluginValue::float_array(result.weights.to_vec()),
    );

    let cluster_names: Vec<String> = (0..result.responsibilities.ncols())
        .map(|i| format!("cluster_{i}"))
        .collect();

    model.extras.insert(
        "responsibilities".into(),
        PluginValue::Table(matrix_table(&result.responsibilities, &cluster_names)?),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_kde(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["bw", "kernel"])?;

    let (data, _) = series_arg(args, 1, "kde")?;

    let bw_opt = match options.get("bw") {
        Some(PluginValue::Float(v)) => Some(*v),

        Some(PluginValue::Int(v)) => Some(*v as f64),

        Some(PluginValue::Nil) | None => None,

        Some(_) => return Err(PluginError::new("kde: bw must be numeric")),
    };

    let kernel_name = option_string(options, "kernel")?.unwrap_or_else(|| "gaussian".to_string());

    let kernel = match kernel_name.as_str() {
        "gaussian" | "normal" => greeners::Kernel::Gaussian,

        "epanechnikov" => greeners::Kernel::Epanechnikov,

        "triangular" => greeners::Kernel::Triangular,

        "uniform" => greeners::Kernel::Uniform,

        other => {
            return Err(PluginError::new(format!(
                "kde: kernel='{other}' unknown — use: gaussian, epanechnikov, triangular, uniform"
            )))
        }
    };

    let result = greeners::KDEUnivariate::fit(&data, bw_opt, kernel)
        .map_err(|error| PluginError::new(format!("kde failed: {error}")))?;

    let display = result.to_string();

    let support_min = result.support.iter().cloned().fold(f64::INFINITY, f64::min);

    let support_max = result
        .support
        .iter()
        .cloned()
        .fold(f64::NEG_INFINITY, f64::max);

    let (peak_idx, peak_density) = result
        .density
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, &v)| (i, v))
        .unwrap_or((0, 0.0));

    let peak_x = result.support.get(peak_idx).copied().unwrap_or(0.0);

    let summary = format!(
        "KDE(n={}, bw={:.4}), peak={:.4}",
        result.n_obs, result.bandwidth, peak_density
    );

    let mut model = PluginModel::new("KdeResult", summary).with_display(display);

    for (key, value) in [
        ("n_obs", result.n_obs as f64),
        ("n", result.n_obs as f64),
        ("bandwidth", result.bandwidth),
        ("n_points", result.support.len() as f64),
        ("support_min", support_min),
        ("support_max", support_max),
        ("peak_density", peak_density),
        ("peak_x", peak_x),
    ] {
        model.fit.insert(key.into(), value);
    }

    model.extras.insert(
        "support".into(),
        PluginValue::float_array(result.support.to_vec()),
    );

    model.extras.insert(
        "density".into(),
        PluginValue::float_array(result.density.to_vec()),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_isotonic(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["decreasing"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "isotonic: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("isotonic: y column must be a string"))?;

    let x_name = arg(args, 2, "x")?
        .as_str()
        .ok_or_else(|| PluginError::new("isotonic: x column must be a string"))?;

    let decreasing = parse_bool_option(options, "decreasing", false)?;

    let y = Array1::from(column_f64(table, y_name)?);

    let x = Array1::from(column_f64(table, x_name)?);

    let result = greeners::isotonic::IsotonicRegression::fit(&x, &y, !decreasing, None)
        .map_err(|error| PluginError::new(format!("isotonic failed: {error}")))?;

    let display = result.to_string();

    let summary = format!(
        "Isotonic(n={}, blocks={}), R2={:.4}",
        result.n_obs, result.n_blocks, result.r_squared
    );

    let mut model = PluginModel::new("IsotonicResult", summary).with_display(display);

    for (key, value) in [
        ("n_obs", result.n_obs as f64),
        ("n", result.n_obs as f64),
        ("n_blocks", result.n_blocks as f64),
        ("increasing", if result.increasing { 1.0 } else { 0.0 }),
        ("r_squared", result.r_squared),
        ("mse", result.mse),
    ] {
        model.fit.insert(key.into(), value);
    }

    model
        .extras
        .insert("increasing".into(), PluginValue::Bool(result.increasing));

    for (key, values) in [
        ("x", result.x.to_vec()),
        ("y", result.y.to_vec()),
        ("weights", result.weights.to_vec()),
        ("fitted", result.fitted.to_vec()),
        ("x_steps", result.x_steps.clone()),
        ("y_steps", result.y_steps.clone()),
    ] {
        model
            .extras
            .insert(key.into(), PluginValue::float_array(values));
    }

    model.fitted_values = Some(result.fitted.to_vec());

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_bart(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &[
            "trees",
            "depth",
            "iter",
            "burnin",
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
                "bart: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("bart: y column must be a string"))?;

    let (y, x, _) = build_table_design(
        table,
        y_name,
        args.get(2),
        options,
        intercept,
        "_cons",
        "bart",
    )?;

    let n_trees = match options.get("trees") {
        Some(PluginValue::Int(v)) => Some(*v as usize),

        Some(PluginValue::Float(v)) => Some(*v as usize),

        Some(PluginValue::Nil) | None => None,

        Some(_) => return Err(PluginError::new("bart: trees must be integer")),
    };

    let max_depth = match options.get("depth") {
        Some(PluginValue::Int(v)) => Some(*v as usize),

        Some(PluginValue::Float(v)) => Some(*v as usize),

        Some(PluginValue::Nil) | None => None,

        Some(_) => return Err(PluginError::new("bart: depth must be integer")),
    };

    let n_iter = match options.get("iter") {
        Some(PluginValue::Int(v)) => Some(*v as usize),

        Some(PluginValue::Float(v)) => Some(*v as usize),

        Some(PluginValue::Nil) | None => None,

        Some(_) => return Err(PluginError::new("bart: iter must be integer")),
    };

    let burn_in = match options.get("burnin") {
        Some(PluginValue::Int(v)) => Some(*v as usize),

        Some(PluginValue::Float(v)) => Some(*v as usize),

        Some(PluginValue::Nil) | None => None,

        Some(_) => return Err(PluginError::new("bart: burnin must be integer")),
    };

    let var_names = string_list(args.get(2))?.unwrap_or_default();

    let result =
        greeners::bart::BART::fit(&y, &x, n_trees, max_depth, n_iter, burn_in, Some(var_names))
            .map_err(|error| PluginError::new(format!("bart failed: {error}")))?;

    let display = result.to_string();

    let summary = format!(
        "BART(n={}, trees={}), R2={:.4}",
        result.n_obs, result.n_trees, result.r_squared
    );

    let mut model = PluginModel::new("BartResult", summary).with_display(display);

    model.fitted_values = Some(result.fitted.to_vec());

    for (key, value) in [
        ("n_obs", result.n_obs as f64),
        ("n", result.n_obs as f64),
        ("n_features", result.n_features as f64),
        ("n_trees", result.n_trees as f64),
        ("max_depth", result.max_depth as f64),
        ("n_iter", result.n_iter as f64),
        ("burn_in", result.burn_in as f64),
        ("sigma2", result.sigma2),
        ("r_squared", result.r_squared),
        ("mse", result.mse),
    ] {
        model.fit.insert(key.into(), value);
    }

    let names: Vec<String> = (0..result.variable_inclusion.len())
        .map(|i| {
            result
                .variable_names
                .get(i)
                .cloned()
                .unwrap_or_else(|| format!("x{i}"))
        })
        .collect();

    let var_col: ArrayRef = Arc::new(StringArray::from(names));

    let incl_col: ArrayRef = Arc::new(Float64Array::from(result.variable_inclusion.to_vec()));

    let inclusion_table = PluginTable::try_new(vec![
        ("variable".to_string(), var_col),
        ("inclusion".to_string(), incl_col),
    ])?;

    model.extras.insert(
        "fitted".into(),
        PluginValue::float_array(result.fitted.to_vec()),
    );

    model.extras.insert(
        "variable_inclusion".into(),
        PluginValue::Table(inclusion_table),
    );

    model.extras.insert(
        "sigma2_samples".into(),
        PluginValue::float_array(result.sigma2_samples.clone()),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_gp(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["intercept", "terms", "intercept_only"])?;

    let intercept = parse_bool_option(options, "intercept", true)?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "gp: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("gp: y column must be a string"))?;

    let (y, x, _) = build_table_design(
        table,
        y_name,
        args.get(2),
        options,
        intercept,
        "_cons",
        "gp",
    )?;

    let var_names = string_list(args.get(2))?.unwrap_or_default();

    let result = greeners::gp::GaussianProcess::fit(&y, &x, Some(var_names))
        .map_err(|error| PluginError::new(format!("gp failed: {error}")))?;

    let display = result.to_string();

    let summary = format!("GP(n={}), R2={:.4}", result.n_obs, result.r_squared);

    let mut model = PluginModel::new("GpResult", summary).with_display(display);

    model.fitted_values = Some(result.fitted.to_vec());

    for (key, value) in [
        ("n_obs", result.n_obs as f64),
        ("n", result.n_obs as f64),
        ("n_features", result.n_features as f64),
        ("length_scale", result.length_scale),
        ("signal_variance", result.signal_variance),
        ("noise_variance", result.noise_variance),
        ("log_marginal", result.log_marginal),
        ("r_squared", result.r_squared),
        ("mse", result.mse),
    ] {
        model.fit.insert(key.into(), value);
    }

    model.extras.insert(
        "fitted".into(),
        PluginValue::float_array(result.fitted.to_vec()),
    );

    model.extras.insert(
        "fitted_sd".into(),
        PluginValue::float_array(result.fitted_sd.to_vec()),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_hclust(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["x", "linkage", "cut"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "hclust: first argument must be a DataFrame/table",
            ))
        }
    };

    let (x, _) = x_option_matrix(table, options, "hclust")?;

    let linkage_name = option_string(options, "linkage")?.unwrap_or_else(|| "ward".to_string());

    let linkage = match linkage_name.as_str() {
        "ward" => greeners::hierarchical::Linkage::Ward,

        "single" => greeners::hierarchical::Linkage::Single,

        "complete" => greeners::hierarchical::Linkage::Complete,

        "average" => greeners::hierarchical::Linkage::Average,

        _ => greeners::hierarchical::Linkage::Ward,
    };

    let cut_height = match options.get("cut") {
        Some(PluginValue::Float(v)) => Some(*v),

        Some(PluginValue::Int(v)) => Some(*v as f64),

        Some(PluginValue::Nil) | None => None,

        Some(_) => return Err(PluginError::new("hclust: cut must be numeric")),
    };

    let result = greeners::hierarchical::HierarchicalClustering::fit(&x, linkage, cut_height)
        .map_err(|error| PluginError::new(format!("hclust failed: {error}")))?;

    let display = result.to_string();

    let summary = format!(
        "Hierarchical(n={}, clusters={}), cut={:.4}",
        result.n_obs, result.n_clusters, result.cut_height
    );

    let mut model = PluginModel::new("HierarchicalResult", summary).with_display(display);

    for (key, value) in [
        ("n_obs", result.n_obs as f64),
        ("n", result.n_obs as f64),
        ("n_features", result.n_features as f64),
        ("n_clusters", result.n_clusters as f64),
        ("cut_height", result.cut_height),
        ("cophenetic_corr", result.cophenetic_corr),
    ] {
        model.fit.insert(key.into(), value);
    }

    model.extras.insert(
        "linkage".into(),
        PluginValue::Text(format!("{:?}", result.linkage)),
    );

    let cluster_a: ArrayRef = Arc::new(Int64Array::from(
        result
            .merges
            .iter()
            .map(|m| m.cluster_a as i64)
            .collect::<Vec<_>>(),
    ));

    let cluster_b: ArrayRef = Arc::new(Int64Array::from(
        result
            .merges
            .iter()
            .map(|m| m.cluster_b as i64)
            .collect::<Vec<_>>(),
    ));

    let distance: ArrayRef = Arc::new(Float64Array::from(
        result.merges.iter().map(|m| m.distance).collect::<Vec<_>>(),
    ));

    let size: ArrayRef = Arc::new(Int64Array::from(
        result
            .merges
            .iter()
            .map(|m| m.size as i64)
            .collect::<Vec<_>>(),
    ));

    let merges_table = PluginTable::try_new(vec![
        ("cluster_a".to_string(), cluster_a),
        ("cluster_b".to_string(), cluster_b),
        ("distance".to_string(), distance),
        ("size".to_string(), size),
    ])?;

    model
        .extras
        .insert("merges".into(), PluginValue::Table(merges_table));

    model.extras.insert(
        "labels".into(),
        PluginValue::int_array(result.labels.iter().map(|&l| l as i64).collect()),
    );

    model.extras.insert(
        "cluster_sizes".into(),
        PluginValue::int_array(result.cluster_sizes.iter().map(|&s| s as i64).collect()),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_spectral(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["x", "k", "sigma"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "spectral: first argument must be a DataFrame/table",
            ))
        }
    };

    let (x, _) = x_option_matrix(table, options, "spectral")?;

    let k = match options.get("k") {
        Some(PluginValue::Int(v)) if *v > 0 => *v as usize,

        Some(PluginValue::Float(v)) if *v > 0.0 => *v as usize,

        _ => return Err(PluginError::new("spectral: k option is required")),
    };

    let sigma = match options.get("sigma") {
        Some(PluginValue::Float(v)) => Some(*v),

        Some(PluginValue::Int(v)) => Some(*v as f64),

        Some(PluginValue::Nil) | None => None,

        Some(_) => return Err(PluginError::new("spectral: sigma must be numeric")),
    };

    let result = greeners::spectral::SpectralClustering::fit(&x, k, sigma, None)
        .map_err(|error| PluginError::new(format!("spectral failed: {error}")))?;

    let display = result.to_string();

    let summary = format!(
        "Spectral(n={}, clusters={}), inertia={:.4}",
        result.n_obs, result.n_clusters, result.inertia
    );

    let mut model = PluginModel::new("SpectralResult", summary).with_display(display);

    for (key, value) in [
        ("n_obs", result.n_obs as f64),
        ("n", result.n_obs as f64),
        ("n_features", result.n_features as f64),
        ("n_clusters", result.n_clusters as f64),
        ("sigma", result.sigma),
        ("inertia", result.inertia),
    ] {
        model.fit.insert(key.into(), value);
    }

    model.extras.insert(
        "labels".into(),
        PluginValue::int_array(result.labels.iter().map(|&l| l as i64).collect()),
    );

    let names_n: Vec<String> = (0..result.affinity.ncols())
        .map(|i| format!("x{i}"))
        .collect();

    let names_k: Vec<String> = (0..result.eigenvectors.ncols())
        .map(|i| format!("x{i}"))
        .collect();

    let names_c: Vec<String> = (0..result.centroids.ncols())
        .map(|i| format!("x{i}"))
        .collect();

    model.extras.insert(
        "affinity".into(),
        PluginValue::Table(matrix_table(&result.affinity, &names_n)?),
    );

    model.extras.insert(
        "eigenvalues".into(),
        PluginValue::float_array(result.eigenvalues.to_vec()),
    );

    model.extras.insert(
        "eigenvectors".into(),
        PluginValue::Table(matrix_table(&result.eigenvectors, &names_k)?),
    );

    model.extras.insert(
        "centroids".into(),
        PluginValue::Table(matrix_table(&result.centroids, &names_c)?),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_lowess(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["frac", "it"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "lowess: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("lowess: y column must be a string"))?;

    let x_name = arg(args, 2, "x")?
        .as_str()
        .ok_or_else(|| PluginError::new("lowess: x column must be a string"))?;

    let frac = match options.get("frac") {
        Some(PluginValue::Float(v)) => *v,

        Some(PluginValue::Int(v)) => *v as f64,

        Some(PluginValue::Nil) | None => 0.6667,

        Some(_) => return Err(PluginError::new("lowess: frac must be numeric")),
    };

    let it = match options.get("it") {
        Some(PluginValue::Int(v)) if *v >= 0 => *v as usize,

        Some(PluginValue::Float(v)) if *v >= 0.0 => *v as usize,

        Some(PluginValue::Nil) | None => 3,

        Some(_) => return Err(PluginError::new("lowess: it must be integer")),
    };

    let y = Array1::from(column_f64(table, y_name)?);

    let x = Array1::from(column_f64(table, x_name)?);

    let result = greeners::Lowess::fit(&y, &x, frac, it)
        .map_err(|error| PluginError::new(format!("lowess failed: {error}")))?;

    let display = result.to_string();

    let summary = format!("LOWESS(n={}, frac={:.4})", result.n_obs, result.frac);

    let mut model = PluginModel::new("LowessResult", summary).with_display(display);

    model.residuals = Some(result.residuals.to_vec());

    model.fitted_values = Some(result.smoothed.to_vec());

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model.fit.insert("n".into(), result.n_obs as f64);

    model.fit.insert("frac".into(), result.frac);

    model.extras.insert(
        "smoothed".into(),
        PluginValue::float_array(result.smoothed.to_vec()),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_mice(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["m", "iter"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "mice: first argument must be a DataFrame/table",
            ))
        }
    };

    let var_names = string_list(args.get(1))?.unwrap_or_default();

    if var_names.is_empty() {
        return Err(PluginError::new("mice: at least one variable is required"));
    }

    let m = match options.get("m") {
        Some(PluginValue::Int(v)) if *v > 0 => *v as usize,

        Some(PluginValue::Float(v)) if *v > 0.0 => *v as usize,

        Some(PluginValue::Nil) | None => 5,

        Some(_) => return Err(PluginError::new("mice: m must be positive integer")),
    };

    let iter = match options.get("iter") {
        Some(PluginValue::Int(v)) if *v >= 0 => *v as usize,

        Some(PluginValue::Float(v)) if *v >= 0.0 => *v as usize,

        Some(PluginValue::Nil) | None => 10,

        Some(_) => return Err(PluginError::new("mice: iter must be non-negative integer")),
    };

    let mut data: IndexMap<String, Array1<f64>> = IndexMap::new();

    for name in &var_names {
        data.insert(name.clone(), Array1::from(column_f64(table, name)?));
    }

    let result = greeners::MICE::impute(&data, m, iter)
        .map_err(|error| PluginError::new(format!("mice failed: {error}")))?;

    let display = result.to_string();

    let summary = format!(
        "MICE(n={}, vars={}, m={})",
        result.n_obs, result.n_vars, result.n_imputations
    );

    let mut model = PluginModel::new("MiceResult", summary).with_display(display);

    for (key, value) in [
        ("n_imputations", result.n_imputations as f64),
        ("n_iter", result.n_iter as f64),
        ("n_obs", result.n_obs as f64),
        ("n", result.n_obs as f64),
        ("n_vars", result.n_vars as f64),
    ] {
        model.fit.insert(key.into(), value);
    }

    let mut imputations = BTreeMap::new();

    for (i, dataset) in result.datasets.iter().enumerate() {
        let mut columns = Vec::with_capacity(dataset.len());

        for (name, values) in dataset {
            let array: ArrayRef = Arc::new(Float64Array::from(values.to_vec()));

            columns.push((name.clone(), array));
        }

        imputations.insert(
            format!("imputation_{i}"),
            PluginValue::Table(PluginTable::try_new(columns)?),
        );
    }

    model
        .extras
        .insert("imputations".into(), PluginValue::Dict(imputations));

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_rd(
    fuzzy: bool,

    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    let kind = if fuzzy { "fuzzy_rd" } else { "rd" };

    reject_unknown_options(options, &["bw", "poly", "kernel"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(format!(
                "{kind}: first argument must be a DataFrame/table"
            )))
        }
    };

    let outcome_name = arg(args, 1, "outcome")?
        .as_str()
        .ok_or_else(|| PluginError::new(format!("{kind}: outcome column must be a string")))?;

    let running_name = arg(args, 2, "running")?
        .as_str()
        .ok_or_else(|| PluginError::new(format!("{kind}: running column must be a string")))?;

    let (treatment_name, cutoff_arg_index) = if fuzzy {
        let treatment = arg(args, 3, "treatment")?
            .as_str()
            .ok_or_else(|| PluginError::new("fuzzy_rd: treatment column must be a string"))?
            .to_string();

        (Some(treatment), 4usize)
    } else {
        (None, 3usize)
    };

    let cutoff = match arg(args, cutoff_arg_index, "cutoff")? {
        PluginValue::Float(v) => *v,

        PluginValue::Int(v) => *v as f64,

        _ => return Err(PluginError::new(format!("{kind}: cutoff must be numeric"))),
    };

    let y = Array1::from(column_f64(table, outcome_name)?);

    let x = Array1::from(column_f64(table, running_name)?);

    let bw = match options.get("bw") {
        Some(PluginValue::Float(v)) => Some(*v),

        Some(PluginValue::Int(v)) => Some(*v as f64),

        Some(PluginValue::Nil) | None => None,

        Some(_) => return Err(PluginError::new(format!("{kind}: bw must be numeric"))),
    };

    let poly = match options.get("poly") {
        Some(PluginValue::Int(v)) if *v >= 0 => *v as usize,

        Some(PluginValue::Float(v)) if *v >= 0.0 => *v as usize,

        Some(PluginValue::Nil) | None => 1,

        Some(_) => return Err(PluginError::new(format!("{kind}: poly must be integer"))),
    };

    let kernel_name = option_string(options, "kernel")?.unwrap_or_else(|| "triangular".to_string());

    let kernel = match kernel_name.as_str() {
        "triangular" | "tri" => greeners::rd::RdKernel::Triangular,

        "uniform" | "uni" => greeners::rd::RdKernel::Uniform,

        "epanechnikov" | "epa" => greeners::rd::RdKernel::Epanechnikov,

        other => {
            return Err(PluginError::new(format!(
                "kernel '{other}' unknown (triangular|uniform|epanechnikov)"
            )))
        }
    };

    let result = if let Some(treatment_name) = &treatment_name {
        let d = Array1::from(column_f64(table, treatment_name)?);

        greeners::rd::RD::fit_fuzzy(
            &y,
            &d,
            &x,
            cutoff,
            bw,
            poly,
            kernel,
            Some((
                outcome_name.to_string(),
                running_name.to_string(),
                treatment_name.clone(),
            )),
        )
    } else {
        greeners::rd::RD::fit(
            &y,
            &x,
            cutoff,
            bw,
            poly,
            kernel,
            Some((outcome_name.to_string(), running_name.to_string())),
        )
    }
    .map_err(|error| PluginError::new(format!("{kind} failed: {error}")))?;

    let display = result.to_string();

    let summary = format!(
        "RD(tau={:.4}, n={}), bw={:.4}",
        result.tau, result.n_total, result.bandwidth
    );

    let mut names = vec!["tau".to_string()];

    let mut params = vec![result.tau];

    let mut ses = vec![result.se];

    let mut zs = vec![result.z];

    let mut ps = vec![result.p_value];

    let mut cls = vec![result.ci_lower];

    let mut cus = vec![result.ci_upper];

    if result.is_fuzzy {
        if let Some(tau) = result.first_stage_tau {
            names.push("first_stage_tau".into());

            params.push(tau);

            ses.push(result.first_stage_se.unwrap_or(f64::NAN));

            zs.push(f64::NAN);

            ps.push(f64::NAN);

            cls.push(f64::NAN);

            cus.push(f64::NAN);
        }
    }

    let mut model = PluginModel::new("RdResult", summary)
        .with_coefficients(names, params, ses, zs, ps)
        .with_display(display);

    model.conf_lower = Some(cls);

    model.conf_upper = Some(cus);

    for (key, value) in [
        ("tau", result.tau),
        ("se", result.se),
        ("z", result.z),
        ("p_value", result.p_value),
        ("ci_lower", result.ci_lower),
        ("ci_upper", result.ci_upper),
        ("bandwidth", result.bandwidth),
        ("poly_order", result.poly_order as f64),
        ("cutoff", result.cutoff),
        ("n_left", result.n_left as f64),
        ("n_right", result.n_right as f64),
        ("n_total", result.n_total as f64),
        ("n", result.n_total as f64),
        ("is_fuzzy", if result.is_fuzzy { 1.0 } else { 0.0 }),
    ] {
        model.fit.insert(key.into(), value);
    }

    model
        .extras
        .insert("is_fuzzy".into(), PluginValue::Bool(result.is_fuzzy));

    if let Some(tau) = result.first_stage_tau {
        model
            .extras
            .insert("first_stage_tau".into(), PluginValue::Float(tau));
    }

    if let Some(se) = result.first_stage_se {
        model
            .extras
            .insert("first_stage_se".into(), PluginValue::Float(se));
    }

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_psm(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["k", "caliper", "replace", "boot"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "psm: first argument must be a DataFrame/table",
            ))
        }
    };

    let outcome_name = arg(args, 1, "outcome")?
        .as_str()
        .ok_or_else(|| PluginError::new("psm: outcome column must be a string"))?
        .to_string();

    let treatment_name = arg(args, 2, "treatment")?
        .as_str()
        .ok_or_else(|| PluginError::new("psm: treatment column must be a string"))?
        .to_string();

    let cov_names = string_list(args.get(3))?.unwrap_or_default();

    if cov_names.is_empty() {
        return Err(PluginError::new(
            "psm: provide at least one covariate: outcome ~ treatment + cov1 + ...",
        ));
    }

    let y = Array1::from(column_f64(table, &outcome_name)?);

    let d = Array1::from(column_f64(table, &treatment_name)?);

    let n = y.len();

    let mut x = Array2::<f64>::zeros((n, cov_names.len()));

    for (j, name) in cov_names.iter().enumerate() {
        x.column_mut(j)
            .assign(&Array1::from(column_f64(table, name)?));
    }

    let k = match options.get("k") {
        Some(PluginValue::Int(v)) if *v > 0 => *v as usize,

        Some(PluginValue::Float(v)) if *v > 0.0 => *v as usize,

        Some(PluginValue::Nil) | None => 1,

        Some(_) => return Err(PluginError::new("psm: k must be integer")),
    };

    let caliper = match options.get("caliper") {
        Some(PluginValue::Float(v)) => Some(*v),

        Some(PluginValue::Int(v)) => Some(*v as f64),

        Some(PluginValue::Nil) | None => None,

        Some(_) => return Err(PluginError::new("psm: caliper must be numeric")),
    };

    let with_replacement = parse_bool_option(options, "replace", false)?;

    let n_boot = match options.get("boot") {
        Some(PluginValue::Int(v)) if *v >= 0 => *v as usize,

        Some(PluginValue::Float(v)) if *v >= 0.0 => *v as usize,

        Some(PluginValue::Nil) | None => 200,

        Some(_) => return Err(PluginError::new("psm: boot must be integer")),
    };

    let result = greeners::psm::PSM::fit(
        &y,
        &d,
        &x,
        k,
        caliper,
        with_replacement,
        n_boot,
        Some((outcome_name, treatment_name, cov_names)),
    )
    .map_err(|error| PluginError::new(format!("psm failed: {error}")))?;

    let display = result.to_string();

    let summary = format!(
        "PSM(ATT={:.4}, n_treat={}, n_matched={})",
        result.att, result.n_treated, result.n_matched_treated
    );

    let mut model = PluginModel::new("PsmResult", summary).with_display(display);

    for (key, value) in [
        ("att", result.att),
        ("se", result.se),
        ("z", result.z),
        ("p_value", result.p_value),
        ("ci_lower", result.ci_lower),
        ("ci_upper", result.ci_upper),
        ("n_treated", result.n_treated as f64),
        ("n_control", result.n_control as f64),
        ("n_matched_treated", result.n_matched_treated as f64),
        ("k", result.k as f64),
        ("n_boot", result.n_boot as f64),
    ] {
        model.fit.insert(key.into(), value);
    }

    if let Some(caliper) = result.caliper {
        model.fit.insert("caliper".into(), caliper);

        model
            .extras
            .insert("caliper".into(), PluginValue::Float(caliper));
    }

    model.extras.insert(
        "propensity_scores".into(),
        PluginValue::float_array(result.propensity_scores.to_vec()),
    );

    let cov_col: ArrayRef = Arc::new(StringArray::from(
        result
            .balance
            .iter()
            .map(|b| Some(b.covariate.clone()))
            .collect::<Vec<_>>(),
    ));

    let float_col = |values: Vec<f64>| -> ArrayRef { Arc::new(Float64Array::from(values)) };

    let balance_table = PluginTable::try_new(vec![
        ("covariate".to_string(), cov_col),
        (
            "mean_treated".to_string(),
            float_col(result.balance.iter().map(|b| b.mean_treated).collect()),
        ),
        (
            "mean_control_raw".to_string(),
            float_col(result.balance.iter().map(|b| b.mean_control_raw).collect()),
        ),
        (
            "mean_control_matched".to_string(),
            float_col(
                result
                    .balance
                    .iter()
                    .map(|b| b.mean_control_matched)
                    .collect(),
            ),
        ),
        (
            "smd_before".to_string(),
            float_col(result.balance.iter().map(|b| b.smd_before).collect()),
        ),
        (
            "smd_after".to_string(),
            float_col(result.balance.iter().map(|b| b.smd_after).collect()),
        ),
    ])?;

    model
        .extras
        .insert("balance".into(), PluginValue::Table(balance_table));

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_synth(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["id", "time", "covs"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "synth: first argument must be a DataFrame/table",
            ))
        }
    };

    let outcome_col = arg(args, 1, "outcome")?
        .as_str()
        .ok_or_else(|| PluginError::new("synth: outcome column must be a string"))?;

    let treated_unit = arg(args, 2, "treated unit")?
        .as_str()
        .ok_or_else(|| PluginError::new("synth: treated unit must be a string"))?;

    let t0 = match arg(args, 3, "t0")? {
        PluginValue::Float(v) => *v,

        PluginValue::Int(v) => *v as f64,

        _ => return Err(PluginError::new("synth: t0 must be numeric")),
    };

    let id_col = option_string(options, "id")?
        .ok_or_else(|| PluginError::new("synth: id option is required"))?;

    let time_col = option_string(options, "time")?
        .ok_or_else(|| PluginError::new("synth: time option is required"))?;

    let cov_cols = string_list(options.get("covs"))?;

    let gdf = plugin_table_to_greeners_df(table)?;

    let result = greeners::synth::SyntheticControl::fit(
        outcome_col,
        treated_unit,
        t0,
        &gdf,
        &id_col,
        &time_col,
        cov_cols.as_deref(),
    )
    .map_err(|error| PluginError::new(format!("synth failed: {error}")))?;

    let display = result.to_string();

    let summary = format!(
        "Synth(unit={}, donors={}), T_pre={}, T_post={}",
        result.treated_unit, result.n_donors, result.t_pre, result.t_post
    );

    let mut params = Vec::new();

    let mut names = Vec::new();

    let mut weights_map = BTreeMap::new();

    for (unit, weight) in &result.weights {
        params.push(*weight);

        names.push(unit.clone());

        weights_map.insert(unit.clone(), PluginValue::Float(*weight));
    }

    let n = params.len();

    let mut model = PluginModel::new("SynthResult", summary)
        .with_coefficients(
            names,
            params,
            vec![f64::NAN; n],
            vec![f64::NAN; n],
            vec![f64::NAN; n],
        )
        .with_display(display);

    for (key, value) in [
        ("t0", result.t0),
        ("rmspe_pre", result.rmspe_pre),
        ("n_donors", result.n_donors as f64),
        ("t_pre", result.t_pre as f64),
        ("t_post", result.t_post as f64),
    ] {
        model.fit.insert(key.into(), value);
    }

    if let Some(rp) = result.rmspe_post {
        model.fit.insert("rmspe_post".into(), rp);

        model
            .extras
            .insert("rmspe_post".into(), PluginValue::Float(rp));
    }

    model.extras.insert(
        "treated_unit".into(),
        PluginValue::Text(result.treated_unit.clone()),
    );

    model.extras.insert(
        "outcome_name".into(),
        PluginValue::Text(result.outcome_name.clone()),
    );

    model
        .extras
        .insert("weights".into(), PluginValue::Dict(weights_map));

    model.extras.insert(
        "synthetic_series".into(),
        PluginValue::float_array(result.synthetic_series.clone()),
    );

    model.extras.insert(
        "actual_series".into(),
        PluginValue::float_array(result.actual_series.clone()),
    );

    model.extras.insert(
        "time_index".into(),
        PluginValue::float_array(result.time_index.clone()),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_did(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &["cov", "cov_type", "cluster", "cluster2", "nw", "nw_lags"],
    )?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "did: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("did: outcome column must be a string"))?;

    let treated_name = arg(args, 2, "treated")?
        .as_str()
        .ok_or_else(|| PluginError::new("did: treated column must be a string"))?;

    let post_name = arg(args, 3, "post")?
        .as_str()
        .ok_or_else(|| PluginError::new("did: post column must be a string"))?;

    let y = Array1::from(column_f64(table, y_name)?);

    let treated = Array1::from(column_f64(table, treated_name)?);

    let post = Array1::from(column_f64(table, post_name)?);

    let cov = table_cov_type(table, options)?;

    let result = greeners::DiffInDiff::fit(&y, &treated, &post, cov)
        .map_err(|error| PluginError::new(format!("did failed: {error}")))?;

    let display = result.to_string();

    let summary = format!("DiD(ATT={:.4}, n={})", result.att, result.n_obs);

    let mut model = PluginModel::new("DidResult", summary)
        .with_coefficients(
            result.variable_names.clone(),
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display);

    for (key, value) in [
        ("att", result.att),
        ("std_error", result.std_error),
        ("t_stat", result.t_stat),
        ("p_value", result.p_value),
        ("r2", result.r_squared),
        ("r_squared", result.r_squared),
        ("n_obs", result.n_obs as f64),
        ("n", result.n_obs as f64),
        ("control_pre_mean", result.control_pre_mean),
        ("control_post_mean", result.control_post_mean),
        ("treated_pre_mean", result.treated_pre_mean),
        ("treated_post_mean", result.treated_post_mean),
    ] {
        model.fit.insert(key.into(), value);
    }

    model.extras.insert(
        "cov_type".into(),
        PluginValue::Text(format!("{:?}", result.cov_type)),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_km(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &[])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "km: first argument must be a DataFrame/table",
            ))
        }
    };

    let time_name = arg(args, 1, "time")?
        .as_str()
        .ok_or_else(|| PluginError::new("km: time column must be a string"))?;

    let event_name = arg(args, 2, "event")?
        .as_str()
        .ok_or_else(|| PluginError::new("km: event column must be a string"))?;

    let times = Array1::from(column_f64(table, time_name)?);

    let events = Array1::from(
        column_f64(table, event_name)?
            .iter()
            .map(|&v| v as u8)
            .collect::<Vec<_>>(),
    );

    let result = greeners::KaplanMeier::fit(&times, &events)
        .map_err(|error| PluginError::new(format!("km failed: {error}")))?;

    let display = result.to_string();

    let summary = format!(
        "KM(n={}, events={}), median={:.4}",
        result.n_obs, result.n_events, result.median_survival
    );

    let mut model = PluginModel::new("KMResult", summary).with_display(display);

    for (key, value) in [
        ("median_survival", result.median_survival),
        ("n_obs", result.n_obs as f64),
        ("n", result.n_obs as f64),
        ("n_events", result.n_events as f64),
    ] {
        model.fit.insert(key.into(), value);
    }

    model.extras.insert(
        "times".into(),
        PluginValue::float_array(result.times.to_vec()),
    );

    model.extras.insert(
        "survival_probs".into(),
        PluginValue::float_array(result.survival_probs.to_vec()),
    );

    model.extras.insert(
        "std_errors".into(),
        PluginValue::float_array(result.std_errors.to_vec()),
    );

    model.extras.insert(
        "conf_lower".into(),
        PluginValue::float_array(result.conf_lower.to_vec()),
    );

    model.extras.insert(
        "conf_upper".into(),
        PluginValue::float_array(result.conf_upper.to_vec()),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_cox(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &[])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "cox: first argument must be a DataFrame/table",
            ))
        }
    };

    let time_name = arg(args, 1, "time")?
        .as_str()
        .ok_or_else(|| PluginError::new("cox: time column must be a string"))?;

    let event_name = arg(args, 2, "event")?
        .as_str()
        .ok_or_else(|| PluginError::new("cox: event column must be a string"))?;

    let cov_names = string_list(args.get(3))?.unwrap_or_default();

    if cov_names.is_empty() {
        return Err(PluginError::new(
            "cox: formula needs at least one covariate on RHS",
        ));
    }

    let times = Array1::from(column_f64(table, time_name)?);

    let events = Array1::from(
        column_f64(table, event_name)?
            .iter()
            .map(|&v| v as u8)
            .collect::<Vec<_>>(),
    );

    let n = times.len();

    let mut x = Array2::<f64>::zeros((n, cov_names.len()));

    for (j, name) in cov_names.iter().enumerate() {
        x.column_mut(j)
            .assign(&Array1::from(column_f64(table, name)?));
    }

    let result = greeners::CoxPH::fit_with_names(&times, &events, &x, Some(cov_names.clone()))
        .map_err(|error| PluginError::new(format!("cox failed: {error}")))?;

    let display = result.to_string();

    let summary = format!(
        "Cox PH(k={}, n={}, events={}), C={:.4}",
        result.params.len(),
        result.n_obs,
        result.n_events,
        result.concordance
    );

    let terms = result
        .variable_names
        .clone()
        .unwrap_or_else(|| cov_names.clone());

    let design_names = design_names_for(&terms, x.ncols());

    let mut model = PluginModel::new("CoxResult", summary)
        .with_coefficients(
            terms,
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
        ("concordance", result.concordance),
        ("n_obs", result.n_obs as f64),
        ("n", result.n_obs as f64),
        ("n_events", result.n_events as f64),
        ("n_iter", result.n_iter as f64),
        ("converged", if result.converged { 1.0 } else { 0.0 }),
    ] {
        model.fit.insert(key.into(), value);
    }

    model.extras.insert(
        "hazard_ratios".into(),
        PluginValue::float_array(result.hazard_ratios.to_vec()),
    );

    model
        .extras
        .insert("converged".into(), PluginValue::Bool(result.converged));

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_eventstudy(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(
        options,
        &[
            "ref", "min", "max", "cov", "cov_type", "cluster", "cluster2", "nw", "nw_lags",
        ],
    )?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "eventstudy: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("eventstudy: y column must be a string"))?;

    let event_col = arg(args, 2, "event")?
        .as_str()
        .ok_or_else(|| PluginError::new("eventstudy: event column must be a string"))?;

    let controls = string_list(args.get(3))?.unwrap_or_default();

    let y = Array1::from(column_f64(table, y_name)?);

    let event_time: Vec<i64> = column_f64(table, event_col)?
        .into_iter()
        .map(|value| value as i64)
        .collect();

    let n = y.len();

    let x_controls = if controls.is_empty() {
        Array2::zeros((n, 0))
    } else {
        table_column_matrix(table, &controls, "eventstudy")?
    };

    let int_option = |key: &str, default: i64| -> Result<i64, PluginError> {
        match options.get(key) {
            Some(PluginValue::Int(value)) => Ok(*value),

            Some(PluginValue::Float(value)) => Ok(*value as i64),

            None | Some(PluginValue::Nil) => Ok(default),

            _ => Err(PluginError::new(format!(
                "eventstudy: {key} must be an integer"
            ))),
        }
    };

    let reference = int_option("ref", -1)?;

    let min_t = int_option("min", -5)?;

    let max_t = int_option("max", 5)?;

    let cov = table_cov_type(table, options)?;

    let result = greeners::event_study::EventStudy::fit(
        &y,
        &event_time,
        &x_controls,
        reference,
        min_t,
        max_t,
        cov,
    )
    .map_err(|error| PluginError::new(error.to_string()))?;

    let event_names: Vec<String> = result
        .event_times
        .iter()
        .map(|&t| format!("t={t}"))
        .collect();

    let mut ols_names = vec!["const".to_string()];

    ols_names.extend(event_names.clone());

    ols_names.extend(controls.iter().cloned());

    let event_coef = coef_table(
        &event_names,
        result.event_coefs.as_slice().unwrap_or(&[]),
        result.event_se.as_slice().unwrap_or(&[]),
        result.event_t.as_slice().unwrap_or(&[]),
        result.event_p.as_slice().unwrap_or(&[]),
    )?;

    let full_ols_coef = coef_table(
        &ols_names,
        result.ols.params.as_slice().unwrap_or(&[]),
        result.ols.std_errors.as_slice().unwrap_or(&[]),
        result.ols.t_values.as_slice().unwrap_or(&[]),
        result.ols.p_values.as_slice().unwrap_or(&[]),
    )?;

    let summary = format!(
        "EventStudy(ref={}, k={}, n={})",
        result.reference,
        result.event_coefs.len(),
        result.ols.n_obs
    );

    let display = result.to_string();

    let mut model = PluginModel::new("EventStudyResult", summary).with_display(display);

    model.fit.insert("n_obs".into(), result.ols.n_obs as f64);

    model.fit.insert("r2".into(), result.ols.r_squared);

    model.fit.insert("r_squared".into(), result.ols.r_squared);

    model.fit.insert("adj_r2".into(), result.ols.adj_r_squared);

    model.fit.insert("sigma".into(), result.ols.sigma);

    model
        .fit
        .insert("df_resid".into(), result.ols.df_resid as f64);

    model
        .fit
        .insert("df_model".into(), result.ols.df_model as f64);

    model.fit.insert("f_stat".into(), result.ols.f_statistic);

    model
        .fit
        .insert("log_likelihood".into(), result.ols.log_likelihood);

    model
        .fit
        .insert("log_lik".into(), result.ols.log_likelihood);

    model.fit.insert("aic".into(), result.ols.aic);

    model.fit.insert("bic".into(), result.ols.bic);

    model
        .extras
        .insert("event_coefficients".into(), PluginValue::Table(event_coef));

    model.extras.insert(
        "full_coefficients".into(),
        PluginValue::Table(full_ols_coef),
    );

    model.extras.insert(
        "event_col_indices".into(),
        PluginValue::int_array(
            result
                .event_col_indices
                .iter()
                .map(|value| *value as i64)
                .collect(),
        ),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("reference", PluginValue::Int(result.reference)),
            ("n_obs", PluginValue::Int(result.ols.n_obs as i64)),
            ("r2", PluginValue::Float(result.ols.r_squared)),
            ("adj_r2", PluginValue::Float(result.ols.adj_r_squared)),
            ("sigma", PluginValue::Float(result.ols.sigma)),
            ("df_resid", PluginValue::Int(result.ols.df_resid as i64)),
            ("df_model", PluginValue::Int(result.ols.df_model as i64)),
            ("f_statistic", PluginValue::Float(result.ols.f_statistic)),
            (
                "log_likelihood",
                PluginValue::Float(result.ols.log_likelihood),
            ),
            ("aic", PluginValue::Float(result.ols.aic)),
            ("bic", PluginValue::Float(result.ols.bic)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_double_ml(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["folds", "poly"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "double_ml: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("double_ml: y column must be a string"))?;

    let d_name = arg(args, 2, "d")?
        .as_str()
        .ok_or_else(|| PluginError::new("double_ml: treatment column must be a string"))?;

    let x_names = string_list(args.get(3))?.unwrap_or_default();

    let y = Array1::from(column_f64(table, y_name)?);

    let d = Array1::from(column_f64(table, d_name)?);

    let x = table_column_matrix(table, &x_names, "double_ml")?;

    let n_folds = parse_nonneg_option(options, "folds", 5, "double_ml")?;

    let poly_degree = parse_nonneg_option(options, "poly", 2, "double_ml")?;

    let result = greeners::double_ml::DoubleML::fit_plr(&y, &d, &x, n_folds, poly_degree)
        .map_err(|error| PluginError::new(error.to_string()))?;

    let theta_names = vec!["theta".to_string()];

    let coefficients = coef_table(
        &theta_names,
        &[result.theta],
        &[result.std_error],
        &[result.t_value],
        &[result.p_value],
    )?;

    let summary = format!("DoubleML(theta={:.4}, n={})", result.theta, result.n_obs);

    let display = result.to_string();

    let mut model = PluginModel::new("DoubleMLResult", summary).with_display(display);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model.fit.insert("n_folds".into(), result.n_folds as f64);

    model.fit.insert("theta".into(), result.theta);

    model.fit.insert("std_error".into(), result.std_error);

    model.fit.insert("t_value".into(), result.t_value);

    model.fit.insert("p_value".into(), result.p_value);

    model.fit.insert("ci_low".into(), result.ci_low);

    model.fit.insert("ci_high".into(), result.ci_high);

    model
        .extras
        .insert("coefficients".into(), PluginValue::Table(coefficients));

    model.extras.insert(
        "y_tilde".into(),
        PluginValue::float_array(result.y_tilde.to_vec()),
    );

    model.extras.insert(
        "d_tilde".into(),
        PluginValue::float_array(result.d_tilde.to_vec()),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_folds", PluginValue::Int(result.n_folds as i64)),
            ("theta", PluginValue::Float(result.theta)),
            ("std_error", PluginValue::Float(result.std_error)),
            ("t_value", PluginValue::Float(result.t_value)),
            ("p_value", PluginValue::Float(result.p_value)),
            ("ci_low", PluginValue::Float(result.ci_low)),
            ("ci_high", PluginValue::Float(result.ci_high)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_synthdid(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["unit", "period"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "synthdid: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("synthdid: y_var must be a string"))?;

    let treated_name = arg(args, 2, "treated")?
        .as_str()
        .ok_or_else(|| PluginError::new("synthdid: treated_var must be a string"))?;

    let treatment_period = match arg(args, 3, "period")? {
        PluginValue::Int(value) if *value >= 0 => *value as usize,

        PluginValue::Float(value) if *value >= 0.0 => *value as usize,

        _ => {
            return Err(PluginError::new(
                "synthdid: treatment_period must be integer",
            ))
        }
    };

    let unit_col = option_string(options, "unit")?
        .ok_or_else(|| PluginError::new("synthdid() requires unit=\"column\" option"))?;

    let period_col = option_string(options, "period")?
        .ok_or_else(|| PluginError::new("synthdid() requires period=\"column\" option"))?;

    let units = entity_ids_i64(table, &unit_col, "synthdid")?;

    let periods = entity_ids_i64(table, &period_col, "synthdid")?;

    let y_vals = column_f64(table, y_name)?;

    let treated_vals = column_bool_like(table, treated_name, "synthdid")?;

    let unique_units: BTreeSet<i64> = units.iter().copied().collect();

    let unique_periods: BTreeSet<i64> = periods.iter().copied().collect();

    let unique_units: Vec<i64> = unique_units.into_iter().collect();

    let unique_periods: Vec<i64> = unique_periods.into_iter().collect();

    let n_units = unique_units.len();

    let n_periods = unique_periods.len();

    let unit_to_idx: BTreeMap<i64, usize> = unique_units
        .iter()
        .enumerate()
        .map(|(i, &value)| (value, i))
        .collect();

    let period_to_idx: BTreeMap<i64, usize> = unique_periods
        .iter()
        .enumerate()
        .map(|(i, &value)| (value, i))
        .collect();

    let mut y_mat = Array2::<f64>::zeros((n_units, n_periods));

    let mut treated_vec = vec![false; n_units];

    for row in 0..y_vals.len() {
        let ui = unit_to_idx[&units[row]];

        let pi = period_to_idx[&periods[row]];

        y_mat[(ui, pi)] = y_vals[row];

        if treated_vals[row] {
            treated_vec[ui] = true;
        }
    }

    let result = greeners::synth_did::SyntheticDiD::fit(&y_mat, &treated_vec, treatment_period)
        .map_err(|error| PluginError::new(error.to_string()))?;

    let att_names = vec!["ATT".to_string()];

    let coefficients = coef_table(
        &att_names,
        &[result.att],
        &[result.se],
        &[result.t_stat],
        &[result.p_value],
    )?;

    let gap: Vec<f64> = result
        .treated_avg
        .iter()
        .zip(result.synthetic_control.iter())
        .map(|(a, b)| a - b)
        .collect();

    let summary = format!(
        "SyntheticDiD(att={:.4}, n_pre={}, n_post={})",
        result.att, result.n_pre, result.n_post
    );

    let display = result.to_string();

    let mut model = PluginModel::new("SyntheticDidResult", summary).with_display(display);

    model.fit.insert("att".into(), result.att);

    model.fit.insert("se".into(), result.se);

    model.fit.insert("t_stat".into(), result.t_stat);

    model.fit.insert("p_value".into(), result.p_value);

    model
        .fit
        .insert("n_treated".into(), result.n_treated as f64);

    model
        .fit
        .insert("n_control".into(), result.n_control as f64);

    model.fit.insert("n_pre".into(), result.n_pre as f64);

    model.fit.insert("n_post".into(), result.n_post as f64);

    model
        .fit
        .insert("n_periods".into(), result.n_periods as f64);

    model
        .extras
        .insert("coefficients".into(), PluginValue::Table(coefficients));

    model.extras.insert(
        "unit_weights".into(),
        PluginValue::float_array(result.unit_weights.to_vec()),
    );

    model.extras.insert(
        "time_weights".into(),
        PluginValue::float_array(result.time_weights.to_vec()),
    );

    model.extras.insert(
        "treated_avg".into(),
        PluginValue::float_array(result.treated_avg.to_vec()),
    );

    model.extras.insert(
        "synthetic_control".into(),
        PluginValue::float_array(result.synthetic_control.to_vec()),
    );

    model
        .extras
        .insert("gap".into(), PluginValue::float_array(gap));

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("att", PluginValue::Float(result.att)),
            ("se", PluginValue::Float(result.se)),
            ("t_stat", PluginValue::Float(result.t_stat)),
            ("p_value", PluginValue::Float(result.p_value)),
            ("n_treated", PluginValue::Int(result.n_treated as i64)),
            ("n_control", PluginValue::Int(result.n_control as i64)),
            ("n_pre", PluginValue::Int(result.n_pre as i64)),
            ("n_post", PluginValue::Int(result.n_post as i64)),
            ("n_periods", PluginValue::Int(result.n_periods as i64)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_cuped(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &[])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "cuped: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("cuped: y column must be a string"))?;

    let x_name = arg(args, 2, "x")?
        .as_str()
        .ok_or_else(|| PluginError::new("cuped: covariate column must be a string"))?;

    let treated_name = arg(args, 3, "treated")?
        .as_str()
        .ok_or_else(|| PluginError::new("cuped: treated column must be a string"))?;

    let y = Array1::from(column_f64(table, y_name)?);

    let x = Array1::from(column_f64(table, x_name)?);

    let treated = column_bool_like(table, treated_name, "cuped")?;

    let result = greeners::cuped::CUPED::fit(&y, &x, &treated)
        .map_err(|error| PluginError::new(error.to_string()))?;

    let effect_names = vec!["treatment".to_string()];

    let coefficients = coef_table(
        &effect_names,
        &[result.treatment_effect],
        &[result.se],
        &[result.t_stat],
        &[result.p_value],
    )?;

    let summary = format!(
        "CUPED(effect={:.4}, n={})",
        result.treatment_effect, result.n_obs
    );

    let display = result.to_string();

    let mut model = PluginModel::new("CupedResult", summary).with_display(display);

    model
        .fit
        .insert("treatment_effect".into(), result.treatment_effect);

    model.fit.insert("se".into(), result.se);

    model.fit.insert("t_stat".into(), result.t_stat);

    model.fit.insert("p_value".into(), result.p_value);

    model.fit.insert("ci_low".into(), result.ci[0]);

    model.fit.insert("ci_high".into(), result.ci[1]);

    model.fit.insert("theta".into(), result.theta);

    model
        .fit
        .insert("unadjusted_effect".into(), result.unadjusted_effect);

    model
        .fit
        .insert("unadjusted_se".into(), result.unadjusted_se);

    model
        .fit
        .insert("variance_reduction".into(), result.variance_reduction);

    model
        .fit
        .insert("adjusted_variance".into(), result.adjusted_variance);

    model
        .fit
        .insert("unadjusted_variance".into(), result.unadjusted_variance);

    model
        .fit
        .insert("n_treatment".into(), result.n_treatment as f64);

    model
        .fit
        .insert("n_control".into(), result.n_control as f64);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model
        .extras
        .insert("coefficients".into(), PluginValue::Table(coefficients));

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            (
                "treatment_effect",
                PluginValue::Float(result.treatment_effect),
            ),
            ("se", PluginValue::Float(result.se)),
            ("t_stat", PluginValue::Float(result.t_stat)),
            ("p_value", PluginValue::Float(result.p_value)),
            ("ci_low", PluginValue::Float(result.ci[0])),
            ("ci_high", PluginValue::Float(result.ci[1])),
            ("theta", PluginValue::Float(result.theta)),
            (
                "unadjusted_effect",
                PluginValue::Float(result.unadjusted_effect),
            ),
            ("unadjusted_se", PluginValue::Float(result.unadjusted_se)),
            (
                "variance_reduction",
                PluginValue::Float(result.variance_reduction),
            ),
            (
                "adjusted_variance",
                PluginValue::Float(result.adjusted_variance),
            ),
            (
                "unadjusted_variance",
                PluginValue::Float(result.unadjusted_variance),
            ),
            ("n_treatment", PluginValue::Int(result.n_treatment as i64)),
            ("n_control", PluginValue::Int(result.n_control as i64)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_dml_crossfit(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["folds"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "dml_crossfit: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("dml_crossfit: y column must be a string"))?;

    let d_name = arg(args, 2, "d")?
        .as_str()
        .ok_or_else(|| PluginError::new("dml_crossfit: treatment column must be a string"))?;

    let x_names = string_list(args.get(3))?.unwrap_or_default();

    let y = Array1::from(column_f64(table, y_name)?);

    let d = Array1::from(column_f64(table, d_name)?);

    let x = table_column_matrix(table, &x_names, "dml_crossfit")?;

    let n_folds = match options.get("folds") {
        Some(PluginValue::Int(value)) => Some(*value as usize),

        Some(PluginValue::Float(value)) => Some(*value as usize),

        None | Some(PluginValue::Nil) => None,

        _ => return Err(PluginError::new("dml_crossfit: folds must be an integer")),
    };

    let result = greeners::dml_crossfit::DML::fit(&y, &d, &x, n_folds)
        .map_err(|error| PluginError::new(error.to_string()))?;

    let theta_names = vec!["theta".to_string()];

    let coefficients = coef_table(
        &theta_names,
        &[result.theta],
        &[result.se],
        &[result.t_stat],
        &[result.p_value],
    )?;

    let summary = format!("DMLCrossfit(theta={:.4}, n={})", result.theta, result.n_obs);

    let display = result.to_string();

    let mut model = PluginModel::new("DmlResult", summary).with_display(display);

    model.fit.insert("theta".into(), result.theta);

    model.fit.insert("se".into(), result.se);

    model.fit.insert("t_stat".into(), result.t_stat);

    model.fit.insert("p_value".into(), result.p_value);

    model.fit.insert("ci_low".into(), result.ci[0]);

    model.fit.insert("ci_high".into(), result.ci[1]);

    model.fit.insert("n_folds".into(), result.n_folds as f64);

    model.fit.insert("g_mse".into(), result.g_mse);

    model.fit.insert("m_mse".into(), result.m_mse);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model
        .fit
        .insert("n_confounders".into(), result.n_confounders as f64);

    model
        .extras
        .insert("coefficients".into(), PluginValue::Table(coefficients));

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("theta", PluginValue::Float(result.theta)),
            ("se", PluginValue::Float(result.se)),
            ("t_stat", PluginValue::Float(result.t_stat)),
            ("p_value", PluginValue::Float(result.p_value)),
            ("ci_low", PluginValue::Float(result.ci[0])),
            ("ci_high", PluginValue::Float(result.ci[1])),
            ("n_folds", PluginValue::Int(result.n_folds as i64)),
            ("g_mse", PluginValue::Float(result.g_mse)),
            ("m_mse", PluginValue::Float(result.m_mse)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            (
                "n_confounders",
                PluginValue::Int(result.n_confounders as i64),
            ),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_bsc(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["prior"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "bsc: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("bsc: y_var must be a string"))?;

    let control_names = string_list(args.get(2))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("bsc: control_vars must be non-empty"))?;

    let treatment_period = match arg(args, 3, "period")? {
        PluginValue::Int(value) if *value >= 0 => *value as usize,

        PluginValue::Float(value) if *value >= 0.0 => *value as usize,

        _ => return Err(PluginError::new("bsc: treatment_period must be integer")),
    };

    let prior = match options.get("prior") {
        Some(PluginValue::Float(value)) => Some(*value),

        Some(PluginValue::Int(value)) => Some(*value as f64),

        None | Some(PluginValue::Nil) => None,

        _ => return Err(PluginError::new("bsc: prior must be numeric")),
    };

    let y = Array1::from(column_f64(table, y_name)?);

    let controls = table_column_matrix(table, &control_names, "bsc")?;

    let result = greeners::bayesian_sc::BayesianSC::fit(&y, &controls, treatment_period, prior)
        .map_err(|error| PluginError::new(error.to_string()))?;

    let tau_names = vec!["tau".to_string()];

    let coefficients = coef_table(
        &tau_names,
        &[result.tau],
        &[result.tau_sd],
        &[result.t_stat],
        &[result.p_value],
    )?;

    let effect: Vec<f64> = result
        .observed
        .iter()
        .zip(result.counterfactual.iter())
        .map(|(a, b)| a - b)
        .collect();

    let summary = format!(
        "BayesianSC(tau={:.4}, n_controls={}, n_pre={})",
        result.tau, result.n_controls, result.n_pre
    );

    let display = result.to_string();

    let mut model = PluginModel::new("BayesianScResult", summary).with_display(display);

    model.fit.insert("tau".into(), result.tau);

    model.fit.insert("tau_sd".into(), result.tau_sd);

    model.fit.insert("sigma2".into(), result.sigma2);

    model.fit.insert("p_value".into(), result.p_value);

    model.fit.insert("t_stat".into(), result.t_stat);

    model.fit.insert("log_marginal".into(), result.log_marginal);

    model
        .fit
        .insert("cumulative_effect".into(), result.cumulative_effect);

    model.fit.insert("tau_ci_low".into(), result.tau_ci[0]);

    model.fit.insert("tau_ci_high".into(), result.tau_ci[1]);

    model
        .fit
        .insert("n_controls".into(), result.n_controls as f64);

    model.fit.insert("n_pre".into(), result.n_pre as f64);

    model.fit.insert("n_post".into(), result.n_post as f64);

    model
        .fit
        .insert("prior_precision".into(), result.prior_precision);

    model
        .extras
        .insert("coefficients".into(), PluginValue::Table(coefficients));

    model.extras.insert(
        "weights".into(),
        PluginValue::float_array(result.weights.to_vec()),
    );

    model.extras.insert(
        "observed".into(),
        PluginValue::float_array(result.observed.to_vec()),
    );

    model.extras.insert(
        "counterfactual".into(),
        PluginValue::float_array(result.counterfactual.to_vec()),
    );

    model
        .extras
        .insert("effect".into(), PluginValue::float_array(effect));

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("tau", PluginValue::Float(result.tau)),
            ("tau_sd", PluginValue::Float(result.tau_sd)),
            ("sigma2", PluginValue::Float(result.sigma2)),
            ("p_value", PluginValue::Float(result.p_value)),
            ("t_stat", PluginValue::Float(result.t_stat)),
            ("log_marginal", PluginValue::Float(result.log_marginal)),
            (
                "cumulative_effect",
                PluginValue::Float(result.cumulative_effect),
            ),
            ("tau_ci_low", PluginValue::Float(result.tau_ci[0])),
            ("tau_ci_high", PluginValue::Float(result.tau_ci[1])),
            ("n_controls", PluginValue::Int(result.n_controls as i64)),
            ("n_pre", PluginValue::Int(result.n_pre as i64)),
            ("n_post", PluginValue::Int(result.n_post as i64)),
            (
                "prior_precision",
                PluginValue::Float(result.prior_precision),
            ),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_causal_impact(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["period"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "causal_impact: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("causal_impact: y column must be a string"))?;

    let control_names = string_list(args.get(2))?.unwrap_or_default();

    let treatment_period = match options.get("period") {
        Some(PluginValue::Int(value)) if *value >= 0 => *value as usize,

        Some(PluginValue::Float(value)) if *value >= 0.0 => *value as usize,

        _ => {
            return Err(PluginError::new(
                "causal_impact() requires period=N option (treatment start index)",
            ))
        }
    };

    let y = Array1::from(column_f64(table, y_name)?);

    let controls = table_column_matrix(table, &control_names, "causal_impact")?;

    let result = greeners::causal_impact::CausalImpact::fit(
        &y,
        &controls,
        treatment_period,
        Some(control_names),
    )
    .map_err(|error| PluginError::new(error.to_string()))?;

    let mut coef_names = vec!["const".to_string()];

    coef_names.extend(result.control_names.clone());

    let control_coef =
        coefficients_table_plugin(&coef_names, result.coefficients.as_slice().unwrap_or(&[]))?;

    let avg_names = vec!["avg_effect".to_string()];

    let avg_effect = posterior_coef_table(
        &avg_names,
        &[result.avg_effect],
        &[result.avg_effect_sd],
        &[result.avg_effect_ci[0]],
        &[result.avg_effect_ci[1]],
        &[result.p_effect_positive],
    )?;

    let summary = format!(
        "CausalImpact(avg_effect={:.4}, n_pre={}, n_post={})",
        result.avg_effect, result.n_pre, result.n_post
    );

    let display = result.to_string();

    let mut model = PluginModel::new("CausalImpactResult", summary).with_display(display);

    model.fit.insert("avg_effect".into(), result.avg_effect);

    model
        .fit
        .insert("avg_effect_sd".into(), result.avg_effect_sd);

    model
        .fit
        .insert("p_effect_positive".into(), result.p_effect_positive);

    model.fit.insert("total_effect".into(), result.total_effect);

    model
        .fit
        .insert("total_effect_sd".into(), result.total_effect_sd);

    model
        .fit
        .insert("total_effect_ci_low".into(), result.total_effect_ci[0]);

    model
        .fit
        .insert("total_effect_ci_high".into(), result.total_effect_ci[1]);

    model
        .fit
        .insert("pre_r_squared".into(), result.pre_r_squared);

    model.fit.insert("n_pre".into(), result.n_pre as f64);

    model.fit.insert("n_post".into(), result.n_post as f64);

    model.extras.insert(
        "control_coefficients".into(),
        PluginValue::Table(control_coef),
    );

    model
        .extras
        .insert("avg_effect".into(), PluginValue::Table(avg_effect));

    model
        .extras
        .insert("y".into(), PluginValue::float_array(result.y.to_vec()));

    model.extras.insert(
        "counterfactual".into(),
        PluginValue::float_array(result.counterfactual.to_vec()),
    );

    model.extras.insert(
        "counterfactual_sd".into(),
        PluginValue::float_array(result.counterfactual_sd.to_vec()),
    );

    model.extras.insert(
        "pointwise_effect".into(),
        PluginValue::float_array(result.pointwise_effect.to_vec()),
    );

    model.extras.insert(
        "cumulative_effect".into(),
        PluginValue::float_array(result.cumulative_effect.to_vec()),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("avg_effect", PluginValue::Float(result.avg_effect)),
            ("avg_effect_sd", PluginValue::Float(result.avg_effect_sd)),
            (
                "p_effect_positive",
                PluginValue::Float(result.p_effect_positive),
            ),
            ("total_effect", PluginValue::Float(result.total_effect)),
            (
                "total_effect_sd",
                PluginValue::Float(result.total_effect_sd),
            ),
            (
                "total_effect_ci_low",
                PluginValue::Float(result.total_effect_ci[0]),
            ),
            (
                "total_effect_ci_high",
                PluginValue::Float(result.total_effect_ci[1]),
            ),
            ("pre_r_squared", PluginValue::Float(result.pre_r_squared)),
            ("n_pre", PluginValue::Int(result.n_pre as i64)),
            ("n_post", PluginValue::Int(result.n_post as i64)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_spatial_panel(
    kind: &str,

    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    let context = format!("spatial_panel_{kind}");

    reject_unknown_options(options, &["id", "w", "terms"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(format!(
                "{context}: first argument must be a DataFrame/table"
            )))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new(format!("{context}: y column must be a string")))?;

    let x_names = string_list(args.get(2))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new(format!("{context}: regressor list is empty")))?;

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
        &context,
    )?;

    let id_col = option_string(options, "id")?
        .ok_or_else(|| PluginError::new(format!("{context}() requires id=\"column\" option")))?;

    let entity_ids = entity_ids_i64(table, &id_col, &context)?;

    let w = plugin_weight_matrix(
        options.get("w").ok_or_else(|| {
            PluginError::new(format!(
                "{context}() requires w=W option with a spatial weights matrix (list of lists)"
            ))
        })?,
        &context,
    )?;

    let result = if kind == "sar" {
        greeners::spatial_panel::SpatialPanel::fit_sar(&y, &x, &w, &entity_ids, Some(x_names))
    } else {
        greeners::spatial_panel::SpatialPanel::fit_sem(&y, &x, &w, &entity_ids, Some(x_names))
    }
    .map_err(|error| PluginError::new(error.to_string()))?;

    let result_names = result.variable_names.clone().unwrap_or_default();

    let summary = format!(
        "SpatialPanel{}(k={}, n={}, N={}), R2={:.4}",
        if result.model_type == "sar" {
            "SAR"
        } else {
            "SEM"
        },
        result.beta.len(),
        result.n_obs,
        result.n_entities,
        result.r_squared
    );

    let display = result.to_string();

    let coefficients = coef_table(
        &result_names,
        result.beta.as_slice().unwrap_or(&[]),
        result.std_errors.as_slice().unwrap_or(&[]),
        result.t_values.as_slice().unwrap_or(&[]),
        result.p_values.as_slice().unwrap_or(&[]),
    )?;

    let mut model = PluginModel::new("SpatialPanelResult", summary)
        .with_coefficients(
            result_names,
            result.beta.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display);

    model
        .fit
        .insert("spatial_param".into(), result.spatial_param);

    model.fit.insert("spatial_se".into(), result.spatial_se);

    model.fit.insert("spatial_t".into(), result.spatial_t);

    model.fit.insert("spatial_p".into(), result.spatial_p);

    model.fit.insert("r_squared".into(), result.r_squared);

    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);

    model.fit.insert("sigma".into(), result.sigma);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model
        .fit
        .insert("n_entities".into(), result.n_entities as f64);

    model
        .fit
        .insert("n_periods".into(), result.n_periods as f64);

    model
        .extras
        .insert("coefficients".into(), PluginValue::Table(coefficients));

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("model_type", PluginValue::Text(result.model_type.clone())),
            ("spatial_param", PluginValue::Float(result.spatial_param)),
            ("spatial_se", PluginValue::Float(result.spatial_se)),
            ("spatial_t", PluginValue::Float(result.spatial_t)),
            ("spatial_p", PluginValue::Float(result.spatial_p)),
            ("r_squared", PluginValue::Float(result.r_squared)),
            ("log_likelihood", PluginValue::Float(result.log_likelihood)),
            ("sigma", PluginValue::Float(result.sigma)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_entities", PluginValue::Int(result.n_entities as i64)),
            ("n_periods", PluginValue::Int(result.n_periods as i64)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_spatial_durbin(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["id", "w", "terms"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "spatial_durbin: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("spatial_durbin: y column must be a string"))?;

    let x_names = string_list(args.get(2))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("spatial_durbin: regressor list is empty"))?;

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
        "spatial_durbin",
    )?;

    let id_col = option_string(options, "id")?
        .ok_or_else(|| PluginError::new("spatial_durbin() requires id=\"column\" option"))?;

    let entity_ids = entity_ids_i64(table, &id_col, "spatial_durbin")?;

    let w = plugin_weight_matrix(

        options.get("w").ok_or_else(|| {

            PluginError::new(

                "spatial_durbin() requires w=W option with a spatial weights matrix (list of lists)",

            )

        })?,

        "spatial_durbin",

    )?;

    let result =
        greeners::spatial_durbin::SpatialDurbin::fit(&y, &x, &w, &entity_ids, Some(x_names))
            .map_err(|error| PluginError::new(error.to_string()))?;

    let result_names = result.variable_names.clone();

    let summary = format!(
        "SpatialDurbin(k={}, n={}, N={}), rho={:.4}",
        result.beta.len(),
        result.n_obs,
        result.n_entities,
        result.rho
    );

    let display = result.to_string();

    let direct = coef_table(
        &result_names,
        result.beta.as_slice().unwrap_or(&[]),
        result.beta_se.as_slice().unwrap_or(&[]),
        result.beta_t.as_slice().unwrap_or(&[]),
        result.beta_p.as_slice().unwrap_or(&[]),
    )?;

    let indirect = coef_table(
        &result_names,
        result.theta.as_slice().unwrap_or(&[]),
        result.theta_se.as_slice().unwrap_or(&[]),
        result.theta_t.as_slice().unwrap_or(&[]),
        result.theta_p.as_slice().unwrap_or(&[]),
    )?;

    let mut model = PluginModel::new("SpatialDurbinResult", summary)
        .with_coefficients(
            result_names,
            result.beta.to_vec(),
            result.beta_se.to_vec(),
            result.beta_t.to_vec(),
            result.beta_p.to_vec(),
        )
        .with_display(display);

    model.fit.insert("rho".into(), result.rho);

    model.fit.insert("r_squared".into(), result.r_squared);

    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model
        .fit
        .insert("n_entities".into(), result.n_entities as f64);

    model
        .fit
        .insert("n_regressors".into(), result.n_regressors as f64);

    model
        .extras
        .insert("direct_effects".into(), PluginValue::Table(direct));

    model
        .extras
        .insert("indirect_effects".into(), PluginValue::Table(indirect));

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("rho", PluginValue::Float(result.rho)),
            ("r_squared", PluginValue::Float(result.r_squared)),
            ("log_likelihood", PluginValue::Float(result.log_likelihood)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_entities", PluginValue::Int(result.n_entities as i64)),
            ("n_regressors", PluginValue::Int(result.n_regressors as i64)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_spatial_durbin_error(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["id", "w", "terms"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "spatial_durbin_error: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("spatial_durbin_error: y column must be a string"))?;

    let x_names = string_list(args.get(2))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("spatial_durbin_error: regressor list is empty"))?;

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
        "spatial_durbin_error",
    )?;

    let id_col = option_string(options, "id")?
        .ok_or_else(|| PluginError::new("spatial_durbin_error() requires id=\"column\" option"))?;

    let entity_ids = entity_ids_i64(table, &id_col, "spatial_durbin_error")?;

    let w = plugin_weight_matrix(

        options.get("w").ok_or_else(|| {

            PluginError::new(

                "spatial_durbin_error() requires w=W option with a spatial weights matrix (list of lists)",

            )

        })?,

        "spatial_durbin_error",

    )?;

    let result = greeners::spatial_durbin_error::SpatialDurbinError::fit(
        &y,
        &x,
        &w,
        &entity_ids,
        Some(x_names),
    )
    .map_err(|error| PluginError::new(error.to_string()))?;

    let result_names = result.variable_names.clone();

    let summary = format!(
        "SpatialDurbinError(k={}, n={}, N={}), lambda={:.4}",
        result.beta.len(),
        result.n_obs,
        result.n_entities,
        result.lambda
    );

    let display = result.to_string();

    let direct = coef_table(
        &result_names,
        result.beta.as_slice().unwrap_or(&[]),
        result.beta_se.as_slice().unwrap_or(&[]),
        result.beta_t.as_slice().unwrap_or(&[]),
        result.beta_p.as_slice().unwrap_or(&[]),
    )?;

    let indirect = coef_table(
        &result_names,
        result.theta.as_slice().unwrap_or(&[]),
        result.theta_se.as_slice().unwrap_or(&[]),
        result.theta_t.as_slice().unwrap_or(&[]),
        result.theta_p.as_slice().unwrap_or(&[]),
    )?;

    let mut model = PluginModel::new("SpatialDurbinErrorResult", summary)
        .with_coefficients(
            result_names,
            result.beta.to_vec(),
            result.beta_se.to_vec(),
            result.beta_t.to_vec(),
            result.beta_p.to_vec(),
        )
        .with_display(display);

    model.fit.insert("lambda".into(), result.lambda);

    model.fit.insert("r_squared".into(), result.r_squared);

    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model
        .fit
        .insert("n_entities".into(), result.n_entities as f64);

    model
        .fit
        .insert("n_regressors".into(), result.n_regressors as f64);

    model
        .extras
        .insert("direct_effects".into(), PluginValue::Table(direct));

    model
        .extras
        .insert("indirect_effects".into(), PluginValue::Table(indirect));

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("lambda", PluginValue::Float(result.lambda)),
            ("r_squared", PluginValue::Float(result.r_squared)),
            ("log_likelihood", PluginValue::Float(result.log_likelihood)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_entities", PluginValue::Int(result.n_entities as i64)),
            ("n_regressors", PluginValue::Int(result.n_regressors as i64)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_spatial(
    kind: &str,

    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    let context = format!("spatial_{kind}");

    reject_unknown_options(options, &["w", "terms"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(format!(
                "{context}: first argument must be a DataFrame/table"
            )))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new(format!("{context}: y column must be a string")))?;

    let x_names = string_list(args.get(2))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new(format!("{context}: regressor list is empty")))?;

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
        &context,
    )?;

    let w = plugin_weight_matrix(
        options.get("w").ok_or_else(|| {
            PluginError::new(format!(
                "{context}() requires w=W option with a spatial weights matrix (list of lists)"
            ))
        })?,
        &context,
    )?;

    let mut var_names = x_names;

    var_names.insert(0, "_cons".into());

    let result = if kind == "sar" {
        greeners::spatial::Spatial::fit_sar(&y, &x, &w, Some(var_names))
    } else {
        greeners::spatial::Spatial::fit_sem(&y, &x, &w, Some(var_names))
    }
    .map_err(|error| PluginError::new(error.to_string()))?;

    let mut coef_names = vec![if result.model_type == "sar" {
        "rho".to_string()
    } else {
        "lambda".to_string()
    }];

    coef_names.extend(result.variable_names.clone().unwrap_or_default());

    let summary = format!(
        "Spatial{}(k={}, n={}), R2={:.4}",
        if result.model_type == "sar" {
            "SAR"
        } else {
            "SEM"
        },
        result.params.len(),
        result.n_obs,
        result.r_squared
    );

    let display = result.to_string();

    let coefficients = coef_table(
        &coef_names,
        result.params.as_slice().unwrap_or(&[]),
        result.std_errors.as_slice().unwrap_or(&[]),
        result.t_values.as_slice().unwrap_or(&[]),
        result.p_values.as_slice().unwrap_or(&[]),
    )?;

    let mut model = PluginModel::new("SpatialResult", summary)
        .with_coefficients(
            coef_names,
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display);

    model
        .fit
        .insert("spatial_param".into(), result.spatial_param);

    model.fit.insert("spatial_se".into(), result.spatial_se);

    model.fit.insert("spatial_t".into(), result.spatial_t);

    model.fit.insert("spatial_p".into(), result.spatial_p);

    model.fit.insert("r_squared".into(), result.r_squared);

    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model
        .extras
        .insert("converged".into(), PluginValue::Bool(result.converged));

    model
        .extras
        .insert("coefficients".into(), PluginValue::Table(coefficients));

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("model_type", PluginValue::Text(result.model_type.clone())),
            ("spatial_param", PluginValue::Float(result.spatial_param)),
            ("spatial_se", PluginValue::Float(result.spatial_se)),
            ("spatial_t", PluginValue::Float(result.spatial_t)),
            ("spatial_p", PluginValue::Float(result.spatial_p)),
            ("r_squared", PluginValue::Float(result.r_squared)),
            ("log_likelihood", PluginValue::Float(result.log_likelihood)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("converged", PluginValue::Bool(result.converged)),
        ]),
    );

    Ok(PluginValue::Model(model))
}
