use super::*;

#[cfg(feature = "greeners-ols")]
#[cfg(feature = "greeners-ols")]
#[cfg(feature = "greeners-imputation")]
pub fn mice_children(r: &greeners::imputation::MICEResult) -> Vec<(String, Value)> {
    let mut vars = Vec::new();
    let mut imputations = Vec::new();
    for (i, ds) in r.datasets.iter().enumerate() {
        let mut columns: IndexMap<String, hay_data::Column> = IndexMap::new();
        for (name, arr) in ds {
            let col: Vec<f64> = arr.iter().copied().collect();
            columns.insert(name.clone(), hay_data::Column::Float(Array1::from(col)));
        }
        let df = Value::DataFrame(Arc::new(
            hay_data::DataFrame::from_columns(columns)
                .unwrap_or_else(|_| hay_data::DataFrame::from_columns(IndexMap::new()).unwrap()),
        ));
        imputations.push((format!("imputation_{i}"), df));
    }
    vars.push((
        "imputations".into(),
        Value::Dict(Arc::new(HashMap::from_iter(imputations))),
    ));
    vars.push(("fit".into(), mice_fit_dict(r)));
    vars
}
#[cfg(feature = "greeners-imputation")]
pub fn mice_fit_dict(r: &greeners::imputation::MICEResult) -> Value {
    fit_dict(&[
        ("n_imputations", Value::Int(r.n_imputations as i64)),
        ("n_iter", Value::Int(r.n_iter as i64)),
        ("n_obs", Value::Int(r.n_obs as i64)),
        ("n_vars", Value::Int(r.n_vars as i64)),
    ])
}
#[cfg(feature = "greeners-glm")]
pub fn gam_children(r: &greeners::glmgam::GamResult) -> Vec<(String, Value)> {
    let mut vars = Vec::new();
    let names = r.variable_names.clone().unwrap_or_default();
    let coef = coef_dataframe(
        &names,
        &r.params,
        &r.std_errors,
        &r.z_values,
        &r.p_values,
        None,
        None,
    );
    vars.push(("coefficients".into(), coef));
    vars.push(("fit".into(), gam_fit_dict(r)));
    vars
}
#[cfg(feature = "greeners-glm")]
pub fn gam_fit_dict(r: &greeners::glmgam::GamResult) -> Value {
    fit_dict(&[
        ("n_linear", Value::Int(r.n_linear as i64)),
        ("n_smooth", Value::Int(r.n_smooth as i64)),
        ("edf", Value::Float(r.edf)),
        ("gcv_score", Value::Float(r.gcv_score)),
        ("scale", Value::Float(r.scale)),
        ("n_obs", Value::Int(r.n_obs as i64)),
        ("n_iter", Value::Int(r.n_iter as i64)),
        ("converged", Value::Bool(r.converged)),
    ])
}
#[cfg(feature = "greeners-ml")]
pub fn bart_children(r: &greeners::bart::BartResult) -> Vec<(String, Value)> {
    let mut vars = Vec::new();
    vars.push(("fitted".into(), array1_to_series("fitted", &r.fitted)));

    let mut columns: IndexMap<String, hay_data::Column> = IndexMap::new();
    let names = r.variable_names.clone();
    let var_col: Vec<String> = (0..r.variable_inclusion.len())
        .map(|i| names.get(i).cloned().unwrap_or_else(|| format!("x{i}")))
        .collect();
    columns.insert(
        "variable".into(),
        hay_data::Column::String(ndarray::Array1::from(var_col)),
    );
    let incl_col: Vec<f64> = r.variable_inclusion.iter().copied().collect();
    columns.insert(
        "inclusion".into(),
        hay_data::Column::Float(ndarray::Array1::from(incl_col)),
    );
    let var_df = Value::DataFrame(Arc::new(
        hay_data::DataFrame::from_columns(columns)
            .unwrap_or_else(|_| hay_data::DataFrame::from_columns(IndexMap::new()).unwrap()),
    ));
    vars.push(("variable_inclusion".into(), var_df));

    let samples: Vec<Value> = r.sigma2_samples.iter().map(|&v| Value::Float(v)).collect();
    vars.push((
        "sigma2_samples".into(),
        Value::Series(Arc::new(Series::new("sigma2_samples", samples))),
    ));
    vars.push(("fit".into(), bart_fit_dict(r)));
    vars
}
#[cfg(feature = "greeners-ml")]
pub fn bart_fit_dict(r: &greeners::bart::BartResult) -> Value {
    fit_dict(&[
        ("n_obs", Value::Int(r.n_obs as i64)),
        ("n_features", Value::Int(r.n_features as i64)),
        ("n_trees", Value::Int(r.n_trees as i64)),
        ("max_depth", Value::Int(r.max_depth as i64)),
        ("n_iter", Value::Int(r.n_iter as i64)),
        ("burn_in", Value::Int(r.burn_in as i64)),
        ("sigma2", Value::Float(r.sigma2)),
        ("r_squared", Value::Float(r.r_squared)),
        ("mse", Value::Float(r.mse)),
    ])
}
#[cfg(feature = "greeners-ml")]
pub fn gp_children(r: &greeners::gp::GpResult) -> Vec<(String, Value)> {
    vec![
        ("fitted".into(), array1_to_series("fitted", &r.fitted)),
        (
            "fitted_sd".into(),
            array1_to_series("fitted_sd", &r.fitted_sd),
        ),
        ("fit".into(), gp_fit_dict(r)),
    ]
}
#[cfg(feature = "greeners-ml")]
pub fn gp_fit_dict(r: &greeners::gp::GpResult) -> Value {
    fit_dict(&[
        ("n_obs", Value::Int(r.n_obs as i64)),
        ("n_features", Value::Int(r.n_features as i64)),
        ("length_scale", Value::Float(r.length_scale)),
        ("signal_variance", Value::Float(r.signal_variance)),
        ("noise_variance", Value::Float(r.noise_variance)),
        ("log_marginal", Value::Float(r.log_marginal)),
        ("r_squared", Value::Float(r.r_squared)),
        ("mse", Value::Float(r.mse)),
    ])
}

#[cfg(feature = "greeners-ml")]
pub fn hierarchical_children(
    r: &greeners::hierarchical::HierarchicalResult,
) -> Vec<(String, Value)> {
    let mut columns: IndexMap<String, hay_data::Column> = IndexMap::new();
    let cluster_a: Vec<i64> = r.merges.iter().map(|m| m.cluster_a as i64).collect();
    let cluster_b: Vec<i64> = r.merges.iter().map(|m| m.cluster_b as i64).collect();
    let distance: Vec<f64> = r.merges.iter().map(|m| m.distance).collect();
    let size: Vec<i64> = r.merges.iter().map(|m| m.size as i64).collect();
    columns.insert(
        "cluster_a".into(),
        hay_data::Column::Int(ndarray::Array1::from(cluster_a)),
    );
    columns.insert(
        "cluster_b".into(),
        hay_data::Column::Int(ndarray::Array1::from(cluster_b)),
    );
    columns.insert(
        "distance".into(),
        hay_data::Column::Float(ndarray::Array1::from(distance)),
    );
    columns.insert(
        "size".into(),
        hay_data::Column::Int(ndarray::Array1::from(size)),
    );
    let merges_df = Value::DataFrame(Arc::new(
        hay_data::DataFrame::from_columns(columns)
            .unwrap_or_else(|_| hay_data::DataFrame::from_columns(IndexMap::new()).unwrap()),
    ));

    let mut vars = Vec::new();
    vars.push(("merges".into(), merges_df));
    let labels: Vec<Value> = r.labels.iter().map(|&l| Value::Int(l as i64)).collect();
    vars.push((
        "labels".into(),
        Value::Series(Arc::new(Series::new("labels", labels))),
    ));
    let sizes: Vec<Value> = r
        .cluster_sizes
        .iter()
        .map(|&s| Value::Int(s as i64))
        .collect();
    vars.push((
        "cluster_sizes".into(),
        Value::Series(Arc::new(Series::new("cluster_sizes", sizes))),
    ));
    vars.push(("fit".into(), hierarchical_fit_dict(r)));
    vars
}
#[cfg(feature = "greeners-ml")]
pub fn hierarchical_fit_dict(r: &greeners::hierarchical::HierarchicalResult) -> Value {
    fit_dict(&[
        ("n_obs", Value::Int(r.n_obs as i64)),
        ("n_features", Value::Int(r.n_features as i64)),
        ("n_clusters", Value::Int(r.n_clusters as i64)),
        ("cut_height", Value::Float(r.cut_height)),
        ("linkage", Value::Str(format!("{:?}", r.linkage))),
        ("cophenetic_corr", Value::Float(r.cophenetic_corr)),
    ])
}
#[cfg(feature = "greeners-timeseries")]
#[cfg(feature = "experimental")]
pub fn spectral_children(r: &greeners::spectral::SpectralResult) -> Vec<(String, Value)> {
    let mut vars = Vec::new();
    let labels: Vec<Value> = r.labels.iter().map(|&l| Value::Int(l as i64)).collect();
    vars.push((
        "labels".into(),
        Value::Series(Arc::new(Series::new("labels", labels))),
    ));
    vars.push((
        "affinity".into(),
        array2_to_dataframe("affinity", &r.affinity),
    ));
    vars.push((
        "eigenvalues".into(),
        array1_to_series("eigenvalues", &r.eigenvalues),
    ));
    vars.push((
        "eigenvectors".into(),
        array2_to_dataframe("eigenvectors", &r.eigenvectors),
    ));
    vars.push((
        "centroids".into(),
        array2_to_dataframe("centroids", &r.centroids),
    ));
    vars.push(("fit".into(), spectral_fit_dict(r)));
    vars
}
#[cfg(feature = "greeners-timeseries")]
#[cfg(feature = "experimental")]
pub fn spectral_fit_dict(r: &greeners::spectral::SpectralResult) -> Value {
    fit_dict(&[
        ("n_obs", Value::Int(r.n_obs as i64)),
        ("n_features", Value::Int(r.n_features as i64)),
        ("n_clusters", Value::Int(r.n_clusters as i64)),
        ("sigma", Value::Float(r.sigma)),
        ("inertia", Value::Float(r.inertia)),
    ])
}
