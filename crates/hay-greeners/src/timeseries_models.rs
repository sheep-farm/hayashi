use super::*;

pub(super) fn handle_autoreg(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["lags", "trend"])?;

    let lags = match options.get("lags") {
        Some(PluginValue::Int(v)) if *v >= 0 => *v as usize,

        Some(PluginValue::Float(v)) if *v >= 0.0 => *v as usize,

        Some(PluginValue::Nil) | None => 1,

        Some(_) => {
            return Err(PluginError::new(
                "autoreg: lags must be non-negative integer",
            ))
        }
    };

    let trend = option_string(options, "trend")?.unwrap_or_else(|| "c".to_string());

    let (y, _) = series_arg(args, 1, "autoreg")?;

    let result = greeners::AutoReg::fit(&y, lags, None, &trend)
        .map_err(|error| PluginError::new(format!("autoreg failed: {error}")))?;

    let display = result.to_string();

    let summary = format!(
        "AR(lags={}, n={}), R2={:.4}",
        result.lags, result.n_obs, result.r_squared
    );

    let mut model = PluginModel::new("AutoRegResult", summary)
        .with_coefficients(
            result.param_names.clone(),
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display);

    model.residuals = Some(result.residuals.to_vec());

    model.fitted_values = Some(result.fitted_values.to_vec());

    for (key, value) in [
        ("n_obs", result.n_obs as f64),
        ("n", result.n_obs as f64),
        ("r2", result.r_squared),
        ("r_squared", result.r_squared),
        ("adj_r2", result.adj_r_squared),
        ("aic", result.aic),
        ("bic", result.bic),
        ("lags", result.lags as f64),
    ] {
        model.fit.insert(key.into(), value);
    }

    model
        .extras
        .insert("trend".into(), PluginValue::Text(result.trend.clone()));

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_ardl(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["lags", "xlags", "terms"])?;

    let y_lags = match options.get("lags") {
        Some(PluginValue::Int(v)) if *v >= 0 => *v as usize,

        Some(PluginValue::Float(v)) if *v >= 0.0 => *v as usize,

        Some(PluginValue::Nil) | None => 1,

        Some(_) => return Err(PluginError::new("ardl: lags must be non-negative integer")),
    };

    let x_lags = match options.get("xlags") {
        Some(PluginValue::Int(v)) if *v >= 0 => *v as usize,

        Some(PluginValue::Float(v)) if *v >= 0.0 => *v as usize,

        Some(PluginValue::Nil) | None => 1,

        Some(_) => return Err(PluginError::new("ardl: xlags must be non-negative integer")),
    };

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "ardl: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("ardl: y column must be a string"))?;

    let mut design_opts = BTreeMap::new();

    design_opts.insert("intercept".into(), PluginValue::Bool(false));

    if let Some(terms) = options.get("terms") {
        design_opts.insert("terms".into(), terms.clone());
    }

    let (y, x, _terms) =
        build_table_design(table, y_name, args.get(2), &design_opts, false, "", "ardl")?;

    if x.ncols() == 0 {
        return Err(PluginError::new(
            "ardl: formula must have at least one regressor besides intercept",
        ));
    }

    let result = greeners::ARDL::fit(&y, &x, y_lags, x_lags)
        .map_err(|error| PluginError::new(format!("ardl failed: {error}")))?;

    let display = result.to_string();

    let summary = format!(
        "ARDL(y_lags={}, x_lags={}, n={}), R2={:.4}",
        result.y_lags, result.x_lags, result.n_obs, result.r_squared
    );

    let mut model = PluginModel::new("ArdlResult", summary)
        .with_coefficients(
            result.param_names.clone(),
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display);

    model.residuals = Some(result.residuals.to_vec());

    model.fitted_values = Some(result.fitted_values.to_vec());

    for (key, value) in [
        ("n_obs", result.n_obs as f64),
        ("n", result.n_obs as f64),
        ("r2", result.r_squared),
        ("r_squared", result.r_squared),
        ("adj_r2", result.adj_r_squared),
        ("aic", result.aic),
        ("bic", result.bic),
        ("y_lags", result.y_lags as f64),
        ("x_lags", result.x_lags as f64),
    ] {
        model.fit.insert(key.into(), value);
    }

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_ets(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["trend", "seasonal", "period", "damped"])?;

    let trend_str = option_string(options, "trend")?.unwrap_or_else(|| "add".to_string());

    let seas_str = option_string(options, "seasonal")?.unwrap_or_else(|| "add".to_string());

    let period = match options.get("period") {
        Some(PluginValue::Int(v)) if *v >= 0 => *v as usize,

        Some(PluginValue::Float(v)) if *v >= 0.0 => *v as usize,

        Some(PluginValue::Nil) | None => 12,

        Some(_) => return Err(PluginError::new("ets: period must be non-negative integer")),
    };

    let damped = match options.get("damped") {
        Some(PluginValue::Bool(b)) => *b,

        Some(PluginValue::Text(s)) => s == "true" || s == "yes",

        Some(PluginValue::Nil) | None => false,

        Some(_) => return Err(PluginError::new("ets: damped must be boolean")),
    };

    let trend_opt = if trend_str == "none" {
        None
    } else {
        Some(trend_str.as_str())
    };

    let seas_opt = if seas_str == "none" {
        None
    } else {
        Some(seas_str.as_str())
    };

    let seas_period = if seas_opt.is_some() { period } else { 0 };

    let (y, _) = series_arg(args, 1, "ets")?;

    let result = greeners::ExponentialSmoothing::fit(&y, trend_opt, seas_opt, seas_period, damped)
        .map_err(|error| PluginError::new(format!("ets failed: {error}")))?;

    let display = result.to_string();

    let summary = format!(
        "ETS({}, trend={}, n={})",
        result.seasonal_type, result.trend_type, result.n_obs
    );

    let mut model = PluginModel::new("EtsResult", summary)
        .with_coefficients(
            vec!["comp0".into(), "comp1".into(), "comp2".into()],
            vec![0.0; 3],
            vec![0.0; 3],
            vec![0.0; 3],
            vec![1.0; 3],
        )
        .with_display(display);

    model.residuals = Some(result.residuals.to_vec());

    model.fitted_values = Some(result.fitted_values.to_vec());

    for (key, value) in [
        ("n_obs", result.n_obs as f64),
        ("n", result.n_obs as f64),
        ("sse", result.sse),
        ("aic", result.aic),
        ("bic", result.bic),
        ("alpha", result.alpha),
        ("phi", result.phi.unwrap_or(f64::NAN)),
        ("seasonal_periods", result.seasonal_periods as f64),
        ("damped", result.damped as u8 as f64),
        ("last_level", result.last_level),
        ("last_trend", result.last_trend),
    ] {
        model.fit.insert(key.into(), value);
    }

    if let Some(beta) = result.beta {
        model.fit.insert("beta".into(), beta);
    }

    if let Some(gamma) = result.gamma {
        model.fit.insert("gamma".into(), gamma);
    }

    model.extras.insert(
        "trend_type".into(),
        PluginValue::Text(result.trend_type.clone()),
    );

    model.extras.insert(
        "seasonal_type".into(),
        PluginValue::Text(result.seasonal_type.clone()),
    );

    model.extras.insert(
        "level".into(),
        PluginValue::float_array(result.level.to_vec()),
    );

    model.extras.insert(
        "trend".into(),
        PluginValue::float_array(result.trend.to_vec()),
    );

    model.extras.insert(
        "seasonal".into(),
        PluginValue::float_array(result.seasonal.to_vec()),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_decompose(
    kind: &str,

    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    let period = match options.get("period") {
        Some(PluginValue::Int(v)) if *v >= 0 => *v as usize,

        Some(PluginValue::Float(v)) if *v >= 0.0 => *v as usize,

        Some(PluginValue::Nil) | None => 12,

        Some(_) => return Err(PluginError::new(format!("{kind}: period must be integer"))),
    };

    let result = if kind == "stl" {
        reject_unknown_options(options, &["period", "sw", "tw"])?;

        let sw = match options.get("sw") {
            Some(PluginValue::Int(v)) if *v >= 0 => *v as usize,

            Some(PluginValue::Float(v)) if *v >= 0.0 => *v as usize,

            Some(PluginValue::Nil) | None => 7,

            Some(_) => return Err(PluginError::new("stl: sw must be integer")),
        };

        let tw = match options.get("tw") {
            Some(PluginValue::Int(v)) if *v >= 0 => *v as usize,

            Some(PluginValue::Float(v)) if *v >= 0.0 => *v as usize,

            Some(PluginValue::Nil) | None => 0,

            Some(_) => return Err(PluginError::new("stl: tw must be integer")),
        };

        let (y, _) = series_arg(args, 1, "stl")?;

        greeners::Decomposition::stl(&y, period, sw, tw)
    } else {
        reject_unknown_options(options, &["period", "model"])?;

        let model_str = option_string(options, "model")?.unwrap_or_else(|| "additive".to_string());

        let (y, _) = series_arg(args, 1, "decompose")?;

        greeners::Decomposition::seasonal_decompose(&y, period, &model_str)
    }
    .map_err(|error| PluginError::new(format!("{kind} failed: {error}")))?;

    let display = result.to_string();

    let summary = format!(
        "Decomposition(n={}, model={})",
        result.observed.len(),
        result.model
    );

    let mut model = PluginModel::new("DecompResult", summary).with_display(display);

    let n = result.observed.len();

    model.fit.insert("n".into(), n as f64);

    model.fit.insert("n_obs".into(), n as f64);

    model
        .extras
        .insert("model".into(), PluginValue::Text(result.model.clone()));

    model.extras.insert(
        "observed".into(),
        PluginValue::float_array(result.observed.to_vec()),
    );

    model.extras.insert(
        "trend".into(),
        PluginValue::float_array(result.trend.to_vec()),
    );

    model.extras.insert(
        "seasonal".into(),
        PluginValue::float_array(result.seasonal.to_vec()),
    );

    model.extras.insert(
        "residual".into(),
        PluginValue::float_array(result.residual.to_vec()),
    );

    model.residuals = Some(result.residual.to_vec());

    model.fitted_values = Some(result.observed.to_vec());

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_mstl(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["periods"])?;

    let periods: Vec<usize> = match options.get("periods") {
        None | Some(PluginValue::Nil) => vec![7, 365],

        Some(PluginValue::Int(i)) if *i >= 0 => vec![*i as usize],

        Some(PluginValue::Float(f)) if *f >= 0.0 => vec![*f as usize],

        Some(PluginValue::List(items)) => items
            .iter()
            .map(|item| match item {
                PluginValue::Int(i) if *i >= 0 => Ok(*i as usize),

                PluginValue::Float(f) if *f >= 0.0 => Ok(*f as usize),

                _ => Err(PluginError::new("mstl: periods must be a list of integers")),
            })
            .collect::<Result<_, _>>()?,

        Some(PluginValue::Array(array)) => {
            if let Some(values) = array.as_any().downcast_ref::<Int64Array>() {
                values
                    .iter()
                    .map(|value| {
                        let value = value.unwrap_or(-1);

                        if value < 0 {
                            Err(PluginError::new("mstl: periods must be non-negative"))
                        } else {
                            Ok(value as usize)
                        }
                    })
                    .collect::<Result<_, _>>()?
            } else if let Some(values) = array.as_any().downcast_ref::<Float64Array>() {
                values
                    .iter()
                    .map(|value| {
                        let value = value.unwrap_or(-1.0);

                        if value < 0.0 {
                            Err(PluginError::new("mstl: periods must be non-negative"))
                        } else {
                            Ok(value as usize)
                        }
                    })
                    .collect::<Result<_, _>>()?
            } else {
                return Err(PluginError::new("mstl: periods must be a list of integers"));
            }
        }

        Some(_) => return Err(PluginError::new("mstl: periods must be integer or list")),
    };

    let (y, _) = series_arg(args, 1, "mstl")?;

    let result = greeners::mstl::MSTL::fit(&y, &periods)
        .map_err(|error| PluginError::new(format!("mstl failed: {error}")))?;

    let display = result.to_string();

    let summary = format!("MSTL(periods={:?}), n={}", result.periods, result.n_obs);

    let mut model = PluginModel::new("MstlResult", summary).with_display(display);

    model.fit.insert("n".into(), result.n_obs as f64);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model
        .fit
        .insert("n_periods".into(), result.periods.len() as f64);

    model.extras.insert(
        "trend".into(),
        PluginValue::float_array(result.trend.to_vec()),
    );

    model.extras.insert(
        "resid".into(),
        PluginValue::float_array(result.resid.to_vec()),
    );

    model.extras.insert(
        "observed".into(),
        PluginValue::float_array(result.observed().to_vec()),
    );

    for (index, seasonal) in result.seasonal.iter().enumerate() {
        model.extras.insert(
            format!("seasonal_idx_{index}"),
            PluginValue::float_array(seasonal.to_vec()),
        );

        if let Some(period) = result.periods.get(index) {
            model.extras.insert(
                format!("seasonal_{period}"),
                PluginValue::float_array(seasonal.to_vec()),
            );
        }
    }

    model.residuals = Some(result.resid.to_vec());

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_ucm(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["level", "seasonal", "period"])?;

    let level_str = option_string(options, "level")?.unwrap_or_else(|| "local_linear".to_string());

    let level = match level_str.to_lowercase().as_str() {

        "local_level" | "ll" => greeners::unobserved_components::UCLevel::LocalLevel,

        "local_linear" | "local_linear_trend" | "llt" => {

            greeners::unobserved_components::UCLevel::LocalLinearTrend

        }

        "smooth_trend" | "st" => greeners::unobserved_components::UCLevel::SmoothTrend,

        "random_walk" | "rw" => greeners::unobserved_components::UCLevel::RandomWalk,

        other => {

            return Err(PluginError::new(format!(

                "ucm: level='{other}' unknown — use: local_level, local_linear, smooth_trend, random_walk"

            )))

        }

    };

    let period = match options.get("period") {
        Some(PluginValue::Int(v)) if *v >= 0 => *v as usize,

        Some(PluginValue::Float(v)) if *v >= 0.0 => *v as usize,

        Some(PluginValue::Nil) | None => 12,

        Some(_) => return Err(PluginError::new("ucm: period must be integer")),
    };

    let seasonal_str = option_string(options, "seasonal")?.unwrap_or_else(|| "none".to_string());

    let seasonal = match seasonal_str.to_lowercase().as_str() {
        "none" => greeners::unobserved_components::UCSeasonal::None,

        "deterministic" => greeners::unobserved_components::UCSeasonal::Deterministic(period),

        "stochastic" => greeners::unobserved_components::UCSeasonal::Stochastic(period),

        other => {
            return Err(PluginError::new(format!(
                "ucm: seasonal='{other}' unknown — use: none, deterministic, stochastic"
            )))
        }
    };

    let (y, _) = series_arg(args, 1, "ucm")?;

    let result = greeners::unobserved_components::UnobservedComponents::fit(&y, level, seasonal)
        .map_err(|error| PluginError::new(format!("ucm failed: {error}")))?;

    let display = result.to_string();

    let summary = format!(
        "UC(level={:?}, seasonal={:?}), n={}, logLik={:.4}",
        result.level_type, result.seasonal_type, result.n_obs, result.log_likelihood
    );

    let mut model = PluginModel::new("UCResult", summary).with_display(display);

    model.residuals = Some(result.residuals.to_vec());

    for (key, value) in [
        ("log_lik", result.log_likelihood),
        ("log_likelihood", result.log_likelihood),
        ("aic", result.aic),
        ("bic", result.bic),
        ("n", result.n_obs as f64),
        ("n_obs", result.n_obs as f64),
    ] {
        model.fit.insert(key.into(), value);
    }

    model.extras.insert(
        "level_type".into(),
        PluginValue::Text(format!("{:?}", result.level_type)),
    );

    model.extras.insert(
        "seasonal_type".into(),
        PluginValue::Text(format!("{:?}", result.seasonal_type)),
    );

    model.extras.insert(
        "level".into(),
        PluginValue::float_array(result.level.to_vec()),
    );

    if let Some(trend) = &result.trend {
        model
            .extras
            .insert("trend".into(), PluginValue::float_array(trend.to_vec()));
    }

    if let Some(seasonal) = &result.seasonal {
        model.extras.insert(
            "seasonal".into(),
            PluginValue::float_array(seasonal.to_vec()),
        );
    }

    let variance_table = coef_table(
        &result.param_names,
        &result.params,
        &vec![0.0; result.params.len()],
        &vec![0.0; result.params.len()],
        &vec![1.0; result.params.len()],
    )?;

    model.extras.insert(
        "variance_coefficients".into(),
        PluginValue::Table(variance_table),
    );

    let coefficient_table = coef_table(
        &result.param_names,
        &result.params,
        &vec![0.0; result.params.len()],
        &vec![0.0; result.params.len()],
        &vec![0.0; result.params.len()],
    )?;

    model
        .extras
        .insert("coefficients".into(), PluginValue::Table(coefficient_table));

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_markov(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["k", "p"])?;

    let k = match options.get("k") {
        Some(PluginValue::Int(v)) => (*v as usize).max(2),

        Some(PluginValue::Float(v)) => (*v as usize).max(2),

        Some(PluginValue::Nil) | None => 2,

        Some(_) => return Err(PluginError::new("markov: k must be integer")),
    };

    let p = match options.get("p") {
        Some(PluginValue::Int(v)) if *v >= 0 => *v as usize,

        Some(PluginValue::Float(v)) if *v >= 0.0 => *v as usize,

        Some(PluginValue::Nil) | None => 1,

        Some(_) => return Err(PluginError::new("markov: p must be integer")),
    };

    let (y, _) = series_arg(args, 1, "markov")?;

    let result = greeners::MarkovSwitching::fit(&y, k, p)
        .map_err(|error| PluginError::new(format!("markov failed: {error}")))?;

    let display = result.to_string();

    let summary = format!(
        "Markov Switching(regimes={}, ar={}, n={})",
        result.n_regimes, result.ar_order, result.n_obs
    );

    let mut params = Vec::new();

    let mut names = Vec::new();

    for (i, rp) in result.regime_params.iter().enumerate() {
        for (j, &v) in rp.iter().enumerate() {
            params.push(v);

            names.push(format!("regime{}_x{}", i + 1, j));
        }
    }

    let n = params.len();

    let mut model = PluginModel::new("MarkovSwitchingResult", summary)
        .with_coefficients(names, params, vec![0.0; n], vec![0.0; n], vec![1.0; n])
        .with_display(display);

    for (key, value) in [
        ("log_lik", result.log_likelihood),
        ("log_likelihood", result.log_likelihood),
        ("aic", result.aic),
        ("bic", result.bic),
        ("n", result.n_obs as f64),
        ("n_obs", result.n_obs as f64),
        ("n_regimes", result.n_regimes as f64),
        ("ar_order", result.ar_order as f64),
    ] {
        model.fit.insert(key.into(), value);
    }

    let regime_names: Vec<String> = (0..result.n_regimes)
        .map(|i| format!("regime_{i}"))
        .collect();

    for (j, regime_params) in result.regime_params.iter().enumerate() {
        let ar_names: Vec<String> = (0..result.ar_order)
            .map(|l| format!("AR.L{}", l + 1))
            .collect();

        let coef = coef_table(
            &ar_names,
            regime_params.as_slice().unwrap_or(&[]),
            &vec![0.0; regime_params.len()],
            &vec![0.0; regime_params.len()],
            &vec![0.0; regime_params.len()],
        )?;

        let mut map = BTreeMap::new();

        map.insert("coefficients".into(), PluginValue::Table(coef));

        map.insert(
            "variance".into(),
            PluginValue::Float(result.regime_variances[j]),
        );

        model
            .extras
            .insert(format!("regime_{j}"), PluginValue::Dict(map));
    }

    model.extras.insert(
        "transition_matrix".into(),
        PluginValue::Table(matrix_table(&result.transition_matrix, &regime_names)?),
    );

    model.extras.insert(
        "smoothed_probs".into(),
        PluginValue::Table(matrix_table(&result.smoothed_probs, &regime_names)?),
    );

    model.extras.insert(
        "filtered_probs".into(),
        PluginValue::Table(matrix_table(&result.filtered_probs, &regime_names)?),
    );

    for (j, name) in regime_names.iter().enumerate() {
        model.extras.insert(
            format!("smoothed_{name}"),
            PluginValue::float_array(result.smoothed_probs.column(j).to_vec()),
        );
    }

    model.extras.insert(
        "n_regimes".into(),
        PluginValue::Int(result.n_regimes as i64),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_msauto(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["k", "p"])?;

    let k = match options.get("k") {
        Some(PluginValue::Int(v)) if *v >= 2 => *v as usize,

        Some(PluginValue::Float(v)) if *v >= 2.0 => *v as usize,

        Some(PluginValue::Nil) | None => 2,

        Some(_) => return Err(PluginError::new("msauto: k must be integer >= 2")),
    };

    let p = match options.get("p") {
        Some(PluginValue::Int(v)) if *v >= 0 => *v as usize,

        Some(PluginValue::Float(v)) if *v >= 0.0 => *v as usize,

        Some(PluginValue::Nil) | None => 1,

        Some(_) => return Err(PluginError::new("msauto: p must be integer")),
    };

    let (y, _) = series_arg(args, 1, "msauto")?;

    let result = greeners::markov_autoreg::MarkovAutoregression::fit(&y, k, p)
        .map_err(|error| PluginError::new(format!("msauto failed: {error}")))?;

    let display = result.to_string();

    let summary = format!(
        "MSAR(regimes={}, ar={}, n={})",
        result.k_regimes, result.ar_order, result.n_obs
    );

    let mut params = Vec::new();

    let mut names = Vec::new();

    for i in 0..result.k_regimes {
        params.push(result.regime_means[i]);

        names.push(format!("regime{}_intercept", i + 1));

        for p_idx in 0..result.ar_order {
            params.push(result.ar_params[[i, p_idx]]);

            names.push(format!("regime{}_ar{}", i + 1, p_idx + 1));
        }

        params.push(result.regime_sigmas[i]);

        names.push(format!("regime{}_sigma", i + 1));
    }

    let n = params.len();

    let mut model = PluginModel::new("MSARResult", summary)
        .with_coefficients(names, params, vec![0.0; n], vec![0.0; n], vec![1.0; n])
        .with_display(display);

    for (key, value) in [
        ("log_lik", result.log_likelihood),
        ("log_likelihood", result.log_likelihood),
        ("aic", result.aic),
        ("bic", result.bic),
        ("n", result.n_obs as f64),
        ("n_obs", result.n_obs as f64),
        ("k_regimes", result.k_regimes as f64),
        ("n_regimes", result.k_regimes as f64),
        ("ar_order", result.ar_order as f64),
    ] {
        model.fit.insert(key.into(), value);
    }

    let regime_names: Vec<String> = (0..result.k_regimes)
        .map(|i| format!("regime_{i}"))
        .collect();

    for j in 0..result.k_regimes {
        let ar_names: Vec<String> = (0..result.ar_order)
            .map(|l| format!("AR.L{}", l + 1))
            .collect();

        let ar_values = result.ar_params.row(j).to_vec();

        let coef = coef_table(
            &ar_names,
            &ar_values,
            &vec![0.0; ar_values.len()],
            &vec![0.0; ar_values.len()],
            &vec![0.0; ar_values.len()],
        )?;

        let mut map = BTreeMap::new();

        map.insert("mean".into(), PluginValue::Float(result.regime_means[j]));

        map.insert("sigma".into(), PluginValue::Float(result.regime_sigmas[j]));

        map.insert("ar_coefficients".into(), PluginValue::Table(coef));

        model
            .extras
            .insert(format!("regime_{j}"), PluginValue::Dict(map));
    }

    model.extras.insert(
        "transition_matrix".into(),
        PluginValue::Table(matrix_table(&result.transition_matrix, &regime_names)?),
    );

    model.extras.insert(
        "smoothed_probs".into(),
        PluginValue::Table(matrix_table(&result.smoothed_probs, &regime_names)?),
    );

    model.extras.insert(
        "filtered_probs".into(),
        PluginValue::Table(matrix_table(&result.filtered_probs, &regime_names)?),
    );

    for (j, name) in regime_names.iter().enumerate() {
        model.extras.insert(
            format!("smoothed_{name}"),
            PluginValue::float_array(result.smoothed_probs.column(j).to_vec()),
        );
    }

    model.extras.insert(
        "k_regimes".into(),
        PluginValue::Int(result.k_regimes as i64),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_varma(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["p", "q"])?;

    let p = match options.get("p") {
        Some(PluginValue::Int(v)) if *v >= 0 => *v as usize,

        Some(PluginValue::Float(v)) if *v >= 0.0 => *v as usize,

        Some(PluginValue::Nil) | None => 1,

        Some(_) => return Err(PluginError::new("varma: p must be integer")),
    };

    let q = match options.get("q") {
        Some(PluginValue::Int(v)) if *v >= 0 => *v as usize,

        Some(PluginValue::Float(v)) if *v >= 0.0 => *v as usize,

        Some(PluginValue::Nil) | None => 1,

        Some(_) => return Err(PluginError::new("varma: q must be integer")),
    };

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "varma: first argument must be a DataFrame/table",
            ))
        }
    };

    let var_names = string_list(args.get(1))?.unwrap_or_default();

    if var_names.is_empty() {
        return Err(PluginError::new("varma: at least one series is required"));
    }

    let n = table.num_rows();

    let k = var_names.len();

    let mut data = Array2::<f64>::zeros((n, k));

    for (j, name) in var_names.iter().enumerate() {
        let values = column_f64(table, name)?;

        if values.len() != n {
            return Err(PluginError::new(format!(
                "varma: column '{name}' length mismatch"
            )));
        }

        data.column_mut(j).assign(&Array1::from(values));
    }

    let result = greeners::VARMA::fit(&data, p, q)
        .map_err(|error| PluginError::new(format!("varma failed: {error}")))?;

    let display = result.to_string();

    let summary = format!(
        "VARMA(vars={}, p={}, q={}, n={})",
        result.n_vars, result.p_lags, result.q_lags, result.n_obs
    );

    let n_ar = result.ar_params.len();

    let n_ma = result.ma_params.len();

    let n_exog = result.exog_params.as_ref().map(|x| x.len()).unwrap_or(0);

    let mut names = Vec::with_capacity(n_ar + n_ma + n_exog);

    names.extend((0..n_ar).map(|i| format!("ar{i}")));

    names.extend((0..n_ma).map(|i| format!("ma{i}")));

    names.extend((0..n_exog).map(|i| format!("exog{i}")));

    let mut params = Vec::with_capacity(n_ar + n_ma + n_exog);

    params.extend(result.ar_params.iter());

    params.extend(result.ma_params.iter());

    if let Some(ex) = result.exog_params.as_ref() {
        params.extend(ex.iter());
    }

    let n_params = params.len();

    let mut model = PluginModel::new("VarmaResult", summary)
        .with_coefficients(
            names,
            params,
            vec![0.0; n_params],
            vec![0.0; n_params],
            vec![1.0; n_params],
        )
        .with_display(display);

    for (key, value) in [
        ("aic", result.aic),
        ("bic", result.bic),
        ("p_lags", result.p_lags as f64),
        ("q_lags", result.q_lags as f64),
        ("n_vars", result.n_vars as f64),
        ("n_exog", result.n_exog as f64),
        ("n", result.n_obs as f64),
        ("n_obs", result.n_obs as f64),
    ] {
        model.fit.insert(key.into(), value);
    }

    let col_names: Vec<String> = (0..result.n_vars).map(|i| format!("var{i}")).collect();

    let ar_names: Vec<String> = (0..result.ar_params.ncols())
        .map(|i| format!("col{i}"))
        .collect();

    let ma_names: Vec<String> = (0..result.ma_params.ncols())
        .map(|i| format!("col{i}"))
        .collect();

    model.extras.insert(
        "ar_params".into(),
        PluginValue::Table(matrix_table(&result.ar_params, &ar_names)?),
    );

    model.extras.insert(
        "ma_params".into(),
        PluginValue::Table(matrix_table(&result.ma_params, &ma_names)?),
    );

    if let Some(exog) = &result.exog_params {
        let exog_names: Vec<String> = (0..exog.ncols()).map(|i| format!("x{i}")).collect();

        model.extras.insert(
            "exog_params".into(),
            PluginValue::Table(matrix_table(exog, &exog_names)?),
        );
    }

    model.extras.insert(
        "sigma_u".into(),
        PluginValue::Table(matrix_table(&result.sigma_u, &col_names)?),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_locallevel(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &[])?;

    let (y, _) = series_arg(args, 1, "locallevel")?;

    let result = greeners::statespace::LocalLevel::fit(y.as_slice().unwrap_or(&[]))
        .map_err(|error| PluginError::new(format!("locallevel failed: {error}")))?;

    let display = result.to_string();

    let summary = format!(
        "LocalLevel(n={}, sigma_obs={:.4}, sigma_state={:.4})",
        result.n_obs, result.sigma_obs, result.sigma_state
    );

    let mut model = PluginModel::new("LocalLevelResult", summary).with_display(display);

    for (key, value) in [
        ("sigma_obs", result.sigma_obs),
        ("sigma_state", result.sigma_state),
        ("log_lik", result.log_likelihood),
        ("log_likelihood", result.log_likelihood),
        ("n", result.n_obs as f64),
        ("n_obs", result.n_obs as f64),
    ] {
        model.fit.insert(key.into(), value);
    }

    let filtered: Vec<f64> = result
        .filtered_states
        .iter()
        .map(|state| state.first().copied().unwrap_or(f64::NAN))
        .collect();

    let smoothed: Vec<f64> = result
        .smoothed_states
        .iter()
        .map(|state| state.first().copied().unwrap_or(f64::NAN))
        .collect();

    model
        .extras
        .insert("filtered".into(), PluginValue::float_array(filtered));

    model
        .extras
        .insert("smoothed".into(), PluginValue::float_array(smoothed));

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_dfm(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["factors", "order"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "dfm: first argument must be a DataFrame/table",
            ))
        }
    };

    let var_names = string_list(args.get(1))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("dfm: variable list is empty"))?;

    let n_factors = parse_nonneg_option(options, "factors", 2, "dfm")?;

    let factor_order = parse_nonneg_option(options, "order", 1, "dfm")?;

    let data = table_column_matrix(table, &var_names, "dfm")?;

    let result = greeners::dynamic_factor::DynamicFactor::fit(&data, n_factors, factor_order)
        .map_err(|error| PluginError::new(format!("dfm: {error}")))?;

    let summary = format!(
        "Dynamic Factor Model(factors={}, n={})",
        result.n_factors, result.n_obs
    );

    let display = result.to_string();

    let n = result.n_vars;

    let params = result.sigma_obs.mapv(|x| 1.0 - x);

    let std_errors = Array1::from_elem(n, f64::NAN);

    let test_values = Array1::zeros(n);

    let p_values = Array1::ones(n);

    let mut model = PluginModel::new("DFMResult", summary)
        .with_coefficients(
            var_names.clone(),
            params.to_vec(),
            std_errors.to_vec(),
            test_values.to_vec(),
            p_values.to_vec(),
        )
        .with_display(display);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model
        .fit
        .insert("n_factors".into(), result.n_factors as f64);

    model.fit.insert("n_vars".into(), result.n_vars as f64);

    model.extras.insert(
        "var_names".into(),
        PluginValue::List(var_names.iter().cloned().map(PluginValue::Text).collect()),
    );

    model.extras.insert(
        "factors".into(),
        PluginValue::List(
            result
                .factors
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
            ("n_factors", PluginValue::Int(result.n_factors as i64)),
            ("n_vars", PluginValue::Int(result.n_vars as i64)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_adf(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["lags"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "adf: first argument must be a DataFrame/table",
            ))
        }
    };

    let var_name = arg(args, 1, "var")?
        .as_str()
        .ok_or_else(|| PluginError::new("adf: variable name must be a string"))?;

    let max_lags = optional_lags(options, "adf")?;

    let series = Array1::from(column_f64(table, var_name)?);

    let r = greeners::TimeSeries::adf(&series, max_lags)
        .map_err(|error| PluginError::new(error.to_string()))?;

    let mut display = String::new();

    display.push_str(&format!("\n{:=^60}\n", " Augmented Dickey-Fuller Test "));

    display.push_str(&format!(
        "  Variable: {var_name}   Lags used: {}\n",
        r.lags_used
    ));

    display.push_str("  H₀: series has a unit root (non-stationary)\n");

    display.push_str(&format!("  Test statistic:  {:>10.4}\n", r.test_statistic));

    if let Some(p) = r.p_value {
        display.push_str(&format!("  p-value:         {:>10.4}\n", p));
    }

    let (cv1, cv5, cv10) = r.critical_values;

    display.push_str(&format!(
        "  Critical values:  1%={cv1:.3}  5%={cv5:.3}  10%={cv10:.3}\n"
    ));

    display.push_str(&format!(
        "  Conclusion: {}\n",
        if r.is_stationary {
            "REJECT H₀ — stationary"
        } else {
            "Does not reject H₀ — unit root present"
        }
    ));

    let summary = format!(
        "ADF test: stat={:.4}, lags={}, stationary={}",
        r.test_statistic, r.lags_used, r.is_stationary
    );

    let mut model = PluginModel::new("ADFTestResult", summary).with_display(display);

    model.fit.insert("statistic".into(), r.test_statistic);

    if let Some(p) = r.p_value {
        model.fit.insert("p_value".into(), p);
    }

    model.fit.insert("cv_1pct".into(), cv1);

    model.fit.insert("cv_5pct".into(), cv5);

    model.fit.insert("cv_10pct".into(), cv10);

    model.fit.insert("lags_used".into(), r.lags_used as f64);

    model.fit.insert("n_obs".into(), r.n_obs as f64);

    model
        .extras
        .insert("variable".into(), PluginValue::Text(var_name.to_string()));

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("statistic", PluginValue::Float(r.test_statistic)),
            (
                "p_value",
                match r.p_value {
                    Some(p) => PluginValue::Float(p),

                    None => PluginValue::Nil,
                },
            ),
            ("cv_1pct", PluginValue::Float(cv1)),
            ("cv_5pct", PluginValue::Float(cv5)),
            ("cv_10pct", PluginValue::Float(cv10)),
            ("is_stationary", PluginValue::Bool(r.is_stationary)),
            ("lags_used", PluginValue::Int(r.lags_used as i64)),
            ("n_obs", PluginValue::Int(r.n_obs as i64)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_kpss(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["lags", "regression"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "kpss: first argument must be a DataFrame/table",
            ))
        }
    };

    let var_name = arg(args, 1, "var")?
        .as_str()
        .ok_or_else(|| PluginError::new("kpss: variable name must be a string"))?;

    let regression = option_string(options, "regression")?.unwrap_or_else(|| "c".to_string());

    let max_lags = optional_lags(options, "kpss")?;

    let series = Array1::from(column_f64(table, var_name)?);

    let r = greeners::TimeSeries::kpss(&series, &regression, max_lags)
        .map_err(|error| PluginError::new(error.to_string()))?;

    let mut display = String::new();

    display.push_str(&format!("\n{:=^60}\n", " KPSS Test "));

    display.push_str(&format!(
        "  Variable: {var_name}   Regression: {}   Lags: {}\n",
        r.regression, r.lags_used
    ));

    display.push_str("  H₀: series is stationary\n");

    display.push_str(&format!("  Test statistic:  {:>10.4}\n", r.test_statistic));

    let (cv10, cv5, cv25, cv1) = r.critical_values;

    display.push_str(&format!(
        "  Critical values:  10%={cv10:.3}  5%={cv5:.3}  2.5%={cv25:.3}  1%={cv1:.3}\n"
    ));

    display.push_str(&format!(
        "  Conclusion: {}\n",
        if r.is_stationary {
            "Does not reject H₀ — stationary"
        } else {
            "REJECT H₀ — non-stationary"
        }
    ));

    let summary = format!(
        "KPSS test: stat={:.4}, regression={}, lags={}, stationary={}",
        r.test_statistic, r.regression, r.lags_used, r.is_stationary
    );

    let mut model = PluginModel::new("KPSSTestResult", summary).with_display(display);

    model.fit.insert("statistic".into(), r.test_statistic);

    model.fit.insert("cv_10pct".into(), cv10);

    model.fit.insert("cv_5pct".into(), cv5);

    model.fit.insert("cv_2_5pct".into(), cv25);

    model.fit.insert("cv_1pct".into(), cv1);

    model.fit.insert("lags_used".into(), r.lags_used as f64);

    model.fit.insert("n_obs".into(), r.n_obs as f64);

    model
        .extras
        .insert("variable".into(), PluginValue::Text(var_name.to_string()));

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("statistic", PluginValue::Float(r.test_statistic)),
            ("cv_10pct", PluginValue::Float(cv10)),
            ("cv_5pct", PluginValue::Float(cv5)),
            ("cv_2_5pct", PluginValue::Float(cv25)),
            ("cv_1pct", PluginValue::Float(cv1)),
            ("is_stationary", PluginValue::Bool(r.is_stationary)),
            ("lags_used", PluginValue::Int(r.lags_used as i64)),
            ("regression", PluginValue::Text(r.regression.clone())),
            ("n_obs", PluginValue::Int(r.n_obs as i64)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_pp(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["lags"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "pp: first argument must be a DataFrame/table",
            ))
        }
    };

    let var_name = arg(args, 1, "var")?
        .as_str()
        .ok_or_else(|| PluginError::new("pp: variable name must be a string"))?;

    let max_lags = optional_lags(options, "pp")?;

    let series = Array1::from(column_f64(table, var_name)?);

    let r = greeners::TimeSeries::phillips_perron(&series, max_lags)
        .map_err(|error| PluginError::new(error.to_string()))?;

    let mut display = String::new();

    display.push_str(&format!("\n{:=^60}\n", " Phillips-Perron Test "));

    display.push_str(&format!(
        "  Variable: {var_name}   Lags used: {}\n",
        r.lags_used
    ));

    display.push_str("  H₀: series has a unit root (non-stationary)\n");

    display.push_str(&format!("  Zα statistic:    {:>10.4}\n", r.z_alpha));

    display.push_str(&format!("  Zt statistic:    {:>10.4}\n", r.z_t));

    let (cv1, cv5, cv10) = r.critical_values;

    display.push_str(&format!(
        "  Critical values:  1%={cv1:.3}  5%={cv5:.3}  10%={cv10:.3}\n"
    ));

    display.push_str(&format!(
        "  Conclusion: {}\n",
        if r.is_stationary {
            "REJECT H₀ — stationary"
        } else {
            "Does not reject H₀ — unit root present"
        }
    ));

    let summary = format!(
        "Phillips-Perron: Zα={:.4}, Zt={:.4}, stationary={}",
        r.z_alpha, r.z_t, r.is_stationary
    );

    let mut model = PluginModel::new("PhillipsPerronResult", summary).with_display(display);

    model.fit.insert("statistic".into(), r.z_t);

    model.fit.insert("z_alpha".into(), r.z_alpha);

    model.fit.insert("z_t".into(), r.z_t);

    model.fit.insert("cv_1pct".into(), cv1);

    model.fit.insert("cv_5pct".into(), cv5);

    model.fit.insert("cv_10pct".into(), cv10);

    model.fit.insert("lags_used".into(), r.lags_used as f64);

    model.fit.insert("n_obs".into(), r.n_obs as f64);

    model
        .extras
        .insert("variable".into(), PluginValue::Text(var_name.to_string()));

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("statistic", PluginValue::Float(r.z_t)),
            ("z_alpha", PluginValue::Float(r.z_alpha)),
            ("z_t", PluginValue::Float(r.z_t)),
            ("cv_1pct", PluginValue::Float(cv1)),
            ("cv_5pct", PluginValue::Float(cv5)),
            ("cv_10pct", PluginValue::Float(cv10)),
            ("is_stationary", PluginValue::Bool(r.is_stationary)),
            ("lags_used", PluginValue::Int(r.lags_used as i64)),
            ("n_obs", PluginValue::Int(r.n_obs as i64)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_za(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["trim"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "za: first argument must be a DataFrame/table",
            ))
        }
    };

    let var_name = arg(args, 1, "var")?
        .as_str()
        .ok_or_else(|| PluginError::new("za: variable name must be a string"))?;

    let trim = match options.get("trim") {
        Some(PluginValue::Float(value)) => *value,

        Some(PluginValue::Int(value)) => *value as f64,

        None | Some(PluginValue::Nil) => 0.15,

        _ => return Err(PluginError::new("za: trim must be numeric")),
    };

    let series = Array1::from(column_f64(table, var_name)?);

    let r = greeners::TimeSeries::zivot_andrews(&series, trim)
        .map_err(|error| PluginError::new(error.to_string()))?;

    let mut display = String::new();

    display.push_str(&format!("\n{:=^60}\n", " Zivot-Andrews Test "));

    display.push_str(&format!("  Variable: {var_name}\n"));

    display.push_str("  H₀: unit root (sem quebra estrutural)\n");

    display.push_str(&format!("  Test statistic:  {:>10.4}\n", r.statistic));

    display.push_str(&format!("  Break point:     obs {}\n", r.break_point));

    let (cv1, cv5, cv10) = r.critical_values;

    display.push_str(&format!(
        "  Critical values:  1%={cv1:.3}  5%={cv5:.3}  10%={cv10:.3}\n"
    ));

    display.push_str(&format!(
        "  Conclusion: {}\n",
        if r.is_stationary {
            "REJECT H₀ — stationary with break"
        } else {
            "Does not reject H₀ — unit root"
        }
    ));

    let summary = format!(
        "Zivot-Andrews: stat={:.4}, break={}, stationary={}",
        r.statistic, r.break_point, r.is_stationary
    );

    let mut model = PluginModel::new("ZivotAndrewsResult", summary).with_display(display);

    model.fit.insert("statistic".into(), r.statistic);

    model.fit.insert("break_point".into(), r.break_point as f64);

    model.fit.insert("cv_1pct".into(), cv1);

    model.fit.insert("cv_5pct".into(), cv5);

    model.fit.insert("cv_10pct".into(), cv10);

    model.fit.insert("n_obs".into(), r.n_obs as f64);

    model
        .extras
        .insert("variable".into(), PluginValue::Text(var_name.to_string()));

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("statistic", PluginValue::Float(r.statistic)),
            ("break_point", PluginValue::Int(r.break_point as i64)),
            ("cv_1pct", PluginValue::Float(cv1)),
            ("cv_5pct", PluginValue::Float(cv5)),
            ("cv_10pct", PluginValue::Float(cv10)),
            ("is_stationary", PluginValue::Bool(r.is_stationary)),
            ("n_obs", PluginValue::Int(r.n_obs as i64)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_granger(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["lags"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "granger: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("granger: y name must be a string"))?;

    let x_name = arg(args, 2, "x")?
        .as_str()
        .ok_or_else(|| PluginError::new("granger: x name must be a string"))?;

    let lags = parse_nonneg_option(options, "lags", 4, "granger")?;

    let y = Array1::from(column_f64(table, y_name)?);

    let x = Array1::from(column_f64(table, x_name)?);

    let r = greeners::TimeSeries::granger_causality(&y, &x, lags)
        .map_err(|error| PluginError::new(error.to_string()))?;

    let mut display = String::new();

    display.push_str(&format!("\n{:=^60}\n", " Granger Causality Test "));

    display.push_str(&format!(
        "  H₀: {x_name} does not Granger-cause {y_name}   (lags={lags})\n"
    ));

    display.push_str(&format!(
        "  F({}, {}) = {:.4}   p = {:.4}\n",
        r.df_num, r.df_denom, r.f_statistic, r.p_value
    ));

    display.push_str(&format!(
        "  Conclusion: {}\n",
        if r.p_value < 0.05 {
            format!("REJECT H₀ — {x_name} Granger-causes {y_name}")
        } else {
            "Does not reject H₀".to_string()
        }
    ));

    let summary = format!(
        "Granger causality: F={:.4}, p={:.4}, lags={}",
        r.f_statistic, r.p_value, r.lags
    );

    let mut model = PluginModel::new("GrangerCausalityResult", summary).with_display(display);

    model.fit.insert("statistic".into(), r.f_statistic);

    model.fit.insert("p_value".into(), r.p_value);

    model.fit.insert("df_num".into(), r.df_num as f64);

    model.fit.insert("df_denom".into(), r.df_denom as f64);

    model.fit.insert("lags".into(), r.lags as f64);

    model
        .extras
        .insert("y".into(), PluginValue::Text(y_name.to_string()));

    model
        .extras
        .insert("x".into(), PluginValue::Text(x_name.to_string()));

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("statistic", PluginValue::Float(r.f_statistic)),
            ("p_value", PluginValue::Float(r.p_value)),
            ("df_num", PluginValue::Int(r.df_num as i64)),
            ("df_denom", PluginValue::Int(r.df_denom as i64)),
            ("lags", PluginValue::Int(r.lags as i64)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_engle_granger(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &[])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "engle_granger: first argument must be a DataFrame/table",
            ))
        }
    };

    let y1_name = arg(args, 1, "y1")?
        .as_str()
        .ok_or_else(|| PluginError::new("engle_granger: y1 must be a string"))?;

    let y2_name = arg(args, 2, "y2")?
        .as_str()
        .ok_or_else(|| PluginError::new("engle_granger: y2 must be a string"))?;

    let y1 = Array1::from(column_f64(table, y1_name)?);

    let y2 = Array1::from(column_f64(table, y2_name)?);

    let r = greeners::TimeSeries::engle_granger(&y1, &y2)
        .map_err(|error| PluginError::new(error.to_string()))?;

    let mut display = String::new();

    display.push_str(&format!(
        "\n{:=^60}\n",
        " Engle-Granger Cointegration Test "
    ));

    display.push_str(&format!("  Variables: {y1_name}, {y2_name}\n"));

    display.push_str("  H₀: no cointegration\n");

    display.push_str(&format!("  ADF statistic: {:>10.4}\n", r.adf_statistic));

    let (cv1, cv5, cv10) = r.critical_values;

    display.push_str(&format!(
        "  Critical values:  1%={cv1:.3}  5%={cv5:.3}  10%={cv10:.3}\n"
    ));

    let coef = &r.cointegrating_vector;

    if coef.len() >= 2 {
        display.push_str(&format!(
            "  Vetor cointegrante: [{:.4}, {:.4}]\n",
            coef[0], coef[1]
        ));
    }

    display.push_str(&format!(
        "  Conclusion: {}\n",
        if r.is_cointegrated {
            "REJECT H₀ — cointegrated series"
        } else {
            "Does not reject H₀ — no cointegration"
        }
    ));

    let summary = format!(
        "Engle-Granger: ADF={:.4}, cointegrated={}",
        r.adf_statistic, r.is_cointegrated
    );

    let mut model = PluginModel::new("EngleGrangerResult", summary).with_display(display);

    model.fit.insert("statistic".into(), r.adf_statistic);

    model.fit.insert("cv_1pct".into(), cv1);

    model.fit.insert("cv_5pct".into(), cv5);

    model.fit.insert("cv_10pct".into(), cv10);

    model
        .extras
        .insert("y1".into(), PluginValue::Text(y1_name.to_string()));

    model
        .extras
        .insert("y2".into(), PluginValue::Text(y2_name.to_string()));

    model.extras.insert(
        "cointegrating_vector".into(),
        PluginValue::float_array(r.cointegrating_vector.to_vec()),
    );

    model.extras.insert(
        "residuals".into(),
        PluginValue::float_array(r.residuals.to_vec()),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("statistic", PluginValue::Float(r.adf_statistic)),
            ("cv_1pct", PluginValue::Float(cv1)),
            ("cv_5pct", PluginValue::Float(cv5)),
            ("cv_10pct", PluginValue::Float(cv10)),
            ("is_cointegrated", PluginValue::Bool(r.is_cointegrated)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_johansen(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["lags", "det"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "johansen: first argument must be a DataFrame/table",
            ))
        }
    };

    let var_names = string_list(args.get(1))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("johansen: variable list is empty"))?;

    let lags = parse_nonneg_option(options, "lags", 2, "johansen")?;

    let det = match options.get("det") {
        Some(PluginValue::Int(value)) => *value as i32,

        Some(PluginValue::Float(value)) => *value as i32,

        None | Some(PluginValue::Nil) => 0,

        _ => return Err(PluginError::new("johansen: det must be an integer")),
    };

    let data = table_column_matrix(table, &var_names, "johansen")?;

    let r = greeners::TimeSeries::johansen(&data, lags, det)
        .map_err(|error| PluginError::new(error.to_string()))?;

    let mut display = String::new();

    display.push_str(&format!("\n{:=^60}\n", " Johansen Cointegration Test "));

    display.push_str(&format!(
        "  Variables: {}   Lags: {lags}   Det order: {det}\n",
        var_names.join(", ")
    ));

    display.push_str(&format!("  Cointegrating rank: {}\n", r.cointegrating_rank));

    display.push_str("\n  Trace Test:\n");

    display.push_str(&format!(
        "  {:>4}  {:>12}  {:>10}  {:>10}  {:>10}\n",
        "Rank", "Trace stat", "10%", "5%", "1%"
    ));

    let mut trace_rank = Vec::new();

    let mut trace_stat = Vec::new();

    let mut trace_cv10 = Vec::new();

    let mut trace_cv5 = Vec::new();

    let mut trace_cv1 = Vec::new();

    for i in 0..r.n_vars {
        let stat = r.trace_stats[i];

        let cv = r.trace_critical_values.row(i);

        display.push_str(&format!(
            "  {:>4}  {:>12.4}  {:>10.4}  {:>10.4}  {:>10.4}\n",
            i, stat, cv[0], cv[1], cv[2]
        ));

        trace_rank.push(i as i64);

        trace_stat.push(stat);

        trace_cv10.push(cv[0]);

        trace_cv5.push(cv[1]);

        trace_cv1.push(cv[2]);
    }

    let trace_table = PluginTable::try_new(vec![
        (
            "rank".to_string(),
            Arc::new(Int64Array::from(trace_rank)) as ArrayRef,
        ),
        (
            "trace_stat".to_string(),
            Arc::new(Float64Array::from(trace_stat)) as ArrayRef,
        ),
        (
            "cv_10pct".to_string(),
            Arc::new(Float64Array::from(trace_cv10)) as ArrayRef,
        ),
        (
            "cv_5pct".to_string(),
            Arc::new(Float64Array::from(trace_cv5)) as ArrayRef,
        ),
        (
            "cv_1pct".to_string(),
            Arc::new(Float64Array::from(trace_cv1)) as ArrayRef,
        ),
    ])?;

    display.push_str("\n  Max-Eigenvalue Test:\n");

    display.push_str(&format!(
        "  {:>4}  {:>12}  {:>10}  {:>10}  {:>10}\n",
        "Rank", "Max-eig", "10%", "5%", "1%"
    ));

    let mut me_rank = Vec::new();

    let mut me_stat = Vec::new();

    let mut me_cv10 = Vec::new();

    let mut me_cv5 = Vec::new();

    let mut me_cv1 = Vec::new();

    for i in 0..r.n_vars {
        let stat = r.max_eigen_stats[i];

        let cv = r.max_eigen_critical_values.row(i);

        display.push_str(&format!(
            "  {:>4}  {:>12.4}  {:>10.4}  {:>10.4}  {:>10.4}\n",
            i, stat, cv[0], cv[1], cv[2]
        ));

        me_rank.push(i as i64);

        me_stat.push(stat);

        me_cv10.push(cv[0]);

        me_cv5.push(cv[1]);

        me_cv1.push(cv[2]);
    }

    let max_eigen_table = PluginTable::try_new(vec![
        (
            "rank".to_string(),
            Arc::new(Int64Array::from(me_rank)) as ArrayRef,
        ),
        (
            "max_eigen_stat".to_string(),
            Arc::new(Float64Array::from(me_stat)) as ArrayRef,
        ),
        (
            "cv_10pct".to_string(),
            Arc::new(Float64Array::from(me_cv10)) as ArrayRef,
        ),
        (
            "cv_5pct".to_string(),
            Arc::new(Float64Array::from(me_cv5)) as ArrayRef,
        ),
        (
            "cv_1pct".to_string(),
            Arc::new(Float64Array::from(me_cv1)) as ArrayRef,
        ),
    ])?;

    let summary = format!(
        "Johansen: rank={}, n_vars={}, lags={}",
        r.cointegrating_rank, r.n_vars, lags
    );

    let mut model = PluginModel::new("JohansenResult", summary).with_display(display);

    model
        .fit
        .insert("cointegrating_rank".into(), r.cointegrating_rank as f64);

    model.fit.insert("n_vars".into(), r.n_vars as f64);

    model.fit.insert("lags".into(), lags as f64);

    model.fit.insert("det".into(), det as f64);

    model.extras.insert(
        "variables".into(),
        PluginValue::List(var_names.iter().cloned().map(PluginValue::Text).collect()),
    );

    model
        .extras
        .insert("trace".into(), PluginValue::Table(trace_table));

    model
        .extras
        .insert("max_eigen".into(), PluginValue::Table(max_eigen_table));

    model.extras.insert(
        "eigenvalues".into(),
        PluginValue::float_array(r.eigenvalues.to_vec()),
    );

    model.extras.insert(
        "eigenvectors".into(),
        PluginValue::Table(matrix_table(&r.eigenvectors, &var_names)?),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            (
                "cointegrating_rank",
                PluginValue::Int(r.cointegrating_rank as i64),
            ),
            ("n_vars", PluginValue::Int(r.n_vars as i64)),
            ("lags", PluginValue::Int(lags as i64)),
            ("det", PluginValue::Int(det as i64)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_cancorr(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["xvars", "yvars"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "cancorr: first argument must be a DataFrame/table",
            ))
        }
    };

    let x_names = match string_list(args.get(1))? {
        Some(names) => names,

        None => string_list(options.get("xvars"))?.unwrap_or_default(),
    };

    let y_names = match string_list(args.get(2))? {
        Some(names) => names,

        None => string_list(options.get("yvars"))?.unwrap_or_default(),
    };

    if x_names.is_empty() || y_names.is_empty() {
        return Err(PluginError::new("cancorr: xvars and yvars cannot be empty"));
    }

    let x_mat = table_column_matrix(table, &x_names, "cancorr")?;

    let y_mat = table_column_matrix(table, &y_names, "cancorr")?;

    let result = greeners::CanCorr::fit(&x_mat, &y_mat)
        .map_err(|error| PluginError::new(format!("cancorr: {error}")))?;

    let mut display = format!("{result}\n");

    display.push_str(&format!("  X vars: {}\n", x_names.join(", ")));

    display.push_str(&format!("  Y vars: {}\n", y_names.join(", ")));

    let summary = format!(
        "CanCorr(n={}), {} canonical correlations",
        result.n_obs,
        result.cancorr.len()
    );

    let weight_names =
        |cols: usize| -> Vec<String> { (0..cols).map(|i| format!("can{}", i + 1)).collect() };

    let mut model = PluginModel::new("CanCorrResult", summary).with_display(display);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model.fit.insert("wilks_lambda".into(), result.wilks_lambda);

    model.fit.insert("f_stat".into(), result.f_stat);

    model.fit.insert("p_value".into(), result.p_value);

    model.extras.insert(
        "cancorr".into(),
        PluginValue::float_array(result.cancorr.to_vec()),
    );

    model.extras.insert(
        "x_weights".into(),
        PluginValue::Table(matrix_table(
            &result.x_weights,
            &weight_names(result.x_weights.ncols()),
        )?),
    );

    model.extras.insert(
        "y_weights".into(),
        PluginValue::Table(matrix_table(
            &result.y_weights,
            &weight_names(result.y_weights.ncols()),
        )?),
    );

    model.extras.insert(
        "wilks_lambda".into(),
        PluginValue::Float(result.wilks_lambda),
    );

    model
        .extras
        .insert("f_stat".into(), PluginValue::Float(result.f_stat));

    model
        .extras
        .insert("p_value".into(), PluginValue::Float(result.p_value));

    model
        .extras
        .insert("n_obs".into(), PluginValue::Int(result.n_obs as i64));

    model.extras.insert(
        "x_vars".into(),
        PluginValue::List(x_names.into_iter().map(PluginValue::Text).collect()),
    );

    model.extras.insert(
        "y_vars".into(),
        PluginValue::List(y_names.into_iter().map(PluginValue::Text).collect()),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("wilks_lambda", PluginValue::Float(result.wilks_lambda)),
            ("f_stat", PluginValue::Float(result.f_stat)),
            ("p_value", PluginValue::Float(result.p_value)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_summarize_w(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["weight", "weights", "w", "mu0", "alpha"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "summarize_w: first argument must be a DataFrame/table",
            ))
        }
    };

    let var_name = arg(args, 1, "var")?
        .as_str()
        .ok_or_else(|| PluginError::new("summarize_w: variable name must be a string"))?;

    let data = Array1::from(column_f64(table, var_name)?);

    let weight_name = options
        .get("weight")
        .or_else(|| options.get("weights").or_else(|| options.get("w")));

    let weights: Option<Array1<f64>> = match weight_name {
        Some(PluginValue::Text(name)) => Some(Array1::from(column_f64(table, name)?)),

        _ => None,
    };

    let ds = greeners::DescrStatsW::new(&data, weights.as_ref())
        .map_err(|error| PluginError::new(format!("summarize_w: {error}")))?;

    let mu0 = match options.get("mu0") {
        Some(PluginValue::Float(value)) => *value,

        Some(PluginValue::Int(value)) => *value as f64,

        None | Some(PluginValue::Nil) => 0.0,

        _ => return Err(PluginError::new("summarize_w: mu0 must be numeric")),
    };

    let alpha = match options.get("alpha") {
        Some(PluginValue::Float(value)) => *value,

        Some(PluginValue::Int(value)) => *value as f64,

        None | Some(PluginValue::Nil) => 0.05,

        _ => return Err(PluginError::new("summarize_w: alpha must be numeric")),
    };

    let (t_stat, t_p) = ds
        .ttest_mean(mu0)
        .map_err(|error| PluginError::new(format!("summarize_w t-test: {error}")))?;

    let (ci_lo, ci_hi) = ds
        .conf_int_mean(alpha)
        .map_err(|error| PluginError::new(format!("summarize_w CI: {error}")))?;

    let label = if weights.is_some() {
        "(weighted)"
    } else {
        "(equal weights)"
    };

    let mut display = String::new();

    display.push_str(&format!(
        "\n{:=^60}\n",
        format!(" DescrStats {label} — {var_name} ")
    ));

    display.push_str(&format!(
        "{:<20} {:>12}   {:<20} {:>12}\n",
        "N",
        ds.nobs as usize,
        "Σ weights",
        format!("{:.2}", ds.sum_weights)
    ));

    display.push_str(&format!(
        "{:<20} {:>12.6}   {:<20} {:>12.6}\n",
        "Mean", ds.mean, "Std Dev", ds.std
    ));

    display.push_str(&format!(
        "{:<20} {:>12.6}   {:<20} {:>12.6}\n",
        "Min", ds.min, "Max", ds.max
    ));

    display.push_str(&format!(
        "{:<20} {:>12.6}   {:<20} {:>12.6}\n",
        "P25", ds.q25, "Median", ds.median
    ));

    display.push_str(&format!(
        "{:<20} {:>12.6}   {:<20} {:>12.6}\n",
        "P75", ds.q75, "Variance", ds.var
    ));

    display.push_str(&format!(
        "{:<20} {:>12.6}   {:<20} {:>12.6}\n",
        "Skewness", ds.skewness, "Kurtosis", ds.kurtosis
    ));

    display.push_str(&format!("{:-^60}\n", ""));

    display.push_str(&format!(
        "  t-test H₀: μ = {:.4}    t = {:.4}   p = {:.4}\n",
        mu0, t_stat, t_p
    ));

    display.push_str(&format!(
        "  CI {}%: [{:.6}, {:.6}]\n",
        ((1.0 - alpha) * 100.0) as usize,
        ci_lo,
        ci_hi
    ));

    display.push_str(&format!("{:=^60}\n", ""));

    let summary = format!(
        "DescrStatsW{label}, n={}, mean={:.4}, t={:.4}, p={:.4}",
        ds.nobs as usize, ds.mean, t_stat, t_p
    );

    let mut model = PluginModel::new("DescrStatsWResult", summary).with_display(display);

    model.fit.insert("n".into(), ds.nobs);

    model.fit.insert("sum_weights".into(), ds.sum_weights);

    model.fit.insert("mean".into(), ds.mean);

    model.fit.insert("std".into(), ds.std);

    model.fit.insert("min".into(), ds.min);

    model.fit.insert("max".into(), ds.max);

    model.fit.insert("p25".into(), ds.q25);

    model.fit.insert("median".into(), ds.median);

    model.fit.insert("p75".into(), ds.q75);

    model.fit.insert("variance".into(), ds.var);

    model.fit.insert("skewness".into(), ds.skewness);

    model.fit.insert("kurtosis".into(), ds.kurtosis);

    model.fit.insert("t_stat".into(), t_stat);

    model.fit.insert("t_pvalue".into(), t_p);

    model.fit.insert("ci_low".into(), ci_lo);

    model.fit.insert("ci_high".into(), ci_hi);

    model.fit.insert("mu0".into(), mu0);

    model.fit.insert("alpha".into(), alpha);

    model
        .extras
        .insert("variable".into(), PluginValue::Text(var_name.to_string()));

    model
        .extras
        .insert("weight".into(), PluginValue::Text(label.to_string()));

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("n", PluginValue::Int(ds.nobs as i64)),
            ("sum_weights", PluginValue::Float(ds.sum_weights)),
            ("mean", PluginValue::Float(ds.mean)),
            ("std", PluginValue::Float(ds.std)),
            ("min", PluginValue::Float(ds.min)),
            ("max", PluginValue::Float(ds.max)),
            ("p25", PluginValue::Float(ds.q25)),
            ("median", PluginValue::Float(ds.median)),
            ("p75", PluginValue::Float(ds.q75)),
            ("variance", PluginValue::Float(ds.var)),
            ("skewness", PluginValue::Float(ds.skewness)),
            ("kurtosis", PluginValue::Float(ds.kurtosis)),
            ("t_stat", PluginValue::Float(t_stat)),
            ("t_pvalue", PluginValue::Float(t_p)),
            ("ci_low", PluginValue::Float(ci_lo)),
            ("ci_high", PluginValue::Float(ci_hi)),
            ("mu0", PluginValue::Float(mu0)),
            ("alpha", PluginValue::Float(alpha)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_hpfilter(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["lambda", "df_name"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "hpfilter: first argument must be a DataFrame/table",
            ))
        }
    };

    let var_name = arg(args, 1, "var")?
        .as_str()
        .ok_or_else(|| PluginError::new("hpfilter: variable name must be a string"))?;

    let lambda = match options.get("lambda") {
        Some(PluginValue::Float(value)) => *value,

        Some(PluginValue::Int(value)) => *value as f64,

        None | Some(PluginValue::Nil) => 1600.0,

        _ => return Err(PluginError::new("hpfilter: lambda must be numeric")),
    };

    let df_name = option_string(options, "df_name")?.unwrap_or_default();

    let series = Array1::from(column_f64(table, var_name)?);

    let (trend, cycle) = greeners::TimeSeries::hp_filter(&series, lambda)
        .map_err(|error| PluginError::new(error.to_string()))?;

    let trend_name = format!("{var_name}_trend");

    let cycle_name = format!("{var_name}_cycle");

    let display =
        format!("hpfilter: λ={lambda}  →  {trend_name} and {cycle_name} added to {df_name}\n");

    let summary = format!("HPFilter λ={lambda}, {var_name} → {trend_name}/{cycle_name}");

    let mut model = PluginModel::new("HPFilterResult", summary).with_display(display);

    model.fit.insert("lambda".into(), lambda);

    model
        .extras
        .insert("trend".into(), PluginValue::float_array(trend.to_vec()));

    model
        .extras
        .insert("cycle".into(), PluginValue::float_array(cycle.to_vec()));

    model
        .extras
        .insert("trend_name".into(), PluginValue::Text(trend_name.clone()));

    model
        .extras
        .insert("cycle_name".into(), PluginValue::Text(cycle_name.clone()));

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("lambda", PluginValue::Float(lambda)),
            ("trend_name", PluginValue::Text(trend_name)),
            ("cycle_name", PluginValue::Text(cycle_name)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_bkfilter(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["low", "high", "k", "df_name"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "bkfilter: first argument must be a DataFrame/table",
            ))
        }
    };

    let var_name = arg(args, 1, "var")?
        .as_str()
        .ok_or_else(|| PluginError::new("bkfilter: variable name must be a string"))?;

    let low = parse_nonneg_option(options, "low", 6, "bkfilter")?;

    let high = parse_nonneg_option(options, "high", 32, "bkfilter")?;

    let k = parse_nonneg_option(options, "k", 12, "bkfilter")?;

    let df_name = option_string(options, "df_name")?.unwrap_or_default();

    let series = Array1::from(column_f64(table, var_name)?);

    let cycle = greeners::TimeSeries::bk_filter(&series, low, high, k)
        .map_err(|error| PluginError::new(error.to_string()))?;

    let cycle_name = format!("{var_name}_cycle");

    let display =
        format!("bkfilter: periods [{low},{high}] k={k}  →  {cycle_name} added to {df_name}\n");

    let summary = format!("BKFilter [{low},{high}] k={k}, {var_name} → {cycle_name}");

    let mut model = PluginModel::new("BKFilterResult", summary).with_display(display);

    model.fit.insert("low".into(), low as f64);

    model.fit.insert("high".into(), high as f64);

    model.fit.insert("k".into(), k as f64);

    model
        .extras
        .insert("cycle".into(), PluginValue::float_array(cycle.to_vec()));

    model
        .extras
        .insert("cycle_name".into(), PluginValue::Text(cycle_name.clone()));

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("low", PluginValue::Int(low as i64)),
            ("high", PluginValue::Int(high as i64)),
            ("k", PluginValue::Int(k as i64)),
            ("cycle_name", PluginValue::Text(cycle_name)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_cffilter(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["low", "high", "drift", "df_name"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "cffilter: first argument must be a DataFrame/table",
            ))
        }
    };

    let var_name = arg(args, 1, "var")?
        .as_str()
        .ok_or_else(|| PluginError::new("cffilter: variable name must be a string"))?;

    let low = parse_nonneg_option(options, "low", 6, "cffilter")?;

    let high = parse_nonneg_option(options, "high", 32, "cffilter")?;

    let drift = matches!(options.get("drift"), Some(PluginValue::Bool(true)));

    let df_name = option_string(options, "df_name")?.unwrap_or_default();

    let series = Array1::from(column_f64(table, var_name)?);

    let cycle = greeners::TimeSeries::cf_filter(&series, low, high, drift)
        .map_err(|error| PluginError::new(error.to_string()))?;

    let cycle_name = format!("{var_name}_cycle");

    let display = format!(
        "cffilter: periods [{low},{high}] drift={drift}  →  {cycle_name} added to {df_name}\n"
    );

    let summary = format!("CFFilter [{low},{high}] drift={drift}, {var_name} → {cycle_name}");

    let mut model = PluginModel::new("CFFilterResult", summary).with_display(display);

    model.fit.insert("low".into(), low as f64);

    model.fit.insert("high".into(), high as f64);

    model
        .extras
        .insert("drift".into(), PluginValue::Bool(drift));

    model
        .extras
        .insert("cycle".into(), PluginValue::float_array(cycle.to_vec()));

    model
        .extras
        .insert("cycle_name".into(), PluginValue::Text(cycle_name.clone()));

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("low", PluginValue::Int(low as i64)),
            ("high", PluginValue::Int(high as i64)),
            ("drift", PluginValue::Bool(drift)),
            ("cycle_name", PluginValue::Text(cycle_name)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_msvar(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["regimes", "lags"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "msvar: first argument must be a DataFrame/table",
            ))
        }
    };

    let columns = string_list(args.get(1))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("msvar: column list is empty"))?;

    let n_regimes = parse_nonneg_option(options, "regimes", 2, "msvar")?;

    let lags = parse_nonneg_option(options, "lags", 1, "msvar")?;

    let y_mat = table_column_matrix(table, &columns, "msvar")?;

    let result = greeners::ms_var::MSVAR::fit(&y_mat, n_regimes, lags, Some(columns))
        .map_err(|error| PluginError::new(error.to_string()))?;

    let var_names = &result.var_names;

    let lag_names: Vec<String> = var_param_names_plugin(result.n_vars, result.lags, var_names)
        .into_iter()
        .skip(1)
        .collect();

    let regime_names: Vec<String> = (0..result.n_regimes)
        .map(|i| format!("Regime{i}"))
        .collect();

    let summary = format!(
        "MSVAR(regimes={}, lags={}), n={}, vars={}",
        result.n_regimes, result.lags, result.n_obs, result.n_vars
    );

    let display = result.to_string();

    let mut model = PluginModel::new("MsVarResult", summary).with_display(display);

    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);

    model.fit.insert("log_lik".into(), result.log_likelihood);

    model.fit.insert("aic".into(), result.aic);

    model.fit.insert("bic".into(), result.bic);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model.fit.insert("n_vars".into(), result.n_vars as f64);

    model
        .fit
        .insert("n_regimes".into(), result.n_regimes as f64);

    model.fit.insert("lags".into(), result.lags as f64);

    model.extras.insert(
        "regime_intercepts".into(),
        PluginValue::Table(matrix_table(&result.regime_intercepts, var_names)?),
    );

    model.extras.insert(
        "ar_coeffs".into(),
        PluginValue::Table(matrix_table(&result.ar_coeffs, &lag_names)?),
    );

    model.extras.insert(
        "regime_covariances".into(),
        array3_to_plugin_tables(&result.regime_covariances, var_names)?,
    );

    model.extras.insert(
        "transition_matrix".into(),
        PluginValue::Table(matrix_table(&result.transition_matrix, &regime_names)?),
    );

    model.extras.insert(
        "filtered_probs".into(),
        PluginValue::Table(matrix_table(&result.filtered_probs, &regime_names)?),
    );

    model.extras.insert(
        "smoothed_probs".into(),
        PluginValue::Table(matrix_table(&result.smoothed_probs, &regime_names)?),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("log_likelihood", PluginValue::Float(result.log_likelihood)),
            ("aic", PluginValue::Float(result.aic)),
            ("bic", PluginValue::Float(result.bic)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_vars", PluginValue::Int(result.n_vars as i64)),
            ("n_regimes", PluginValue::Int(result.n_regimes as i64)),
            ("lags", PluginValue::Int(result.lags as i64)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_favar(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["factors", "lags", "irf", "observed"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "favar: first argument must be a DataFrame/table",
            ))
        }
    };

    let x_cols = string_list(args.get(1))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("favar: column list is empty"))?;

    let observed_col = option_string(options, "observed")?
        .ok_or_else(|| PluginError::new("favar() requires observed=\"column\" option"))?;

    let n_factors = parse_nonneg_option(options, "factors", 2, "favar")?;

    let lags = parse_nonneg_option(options, "lags", 1, "favar")?;

    let irf_steps = parse_nonneg_option(options, "irf", 0, "favar")?;

    let x_mat = table_column_matrix(table, &x_cols, "favar")?;

    let obs_vec = column_f64(table, &observed_col).map_err(|error| {
        PluginError::new(format!("favar: observed column '{observed_col}': {error}"))
    })?;

    let obs_mat = Array2::from_shape_vec((obs_vec.len(), 1), obs_vec)
        .map_err(|error| PluginError::new(error.to_string()))?;

    let result = greeners::favar::FAVAR::fit(
        &x_mat,
        &obs_mat,
        n_factors,
        lags,
        irf_steps,
        None,
        Some(vec![observed_col]),
    )
    .map_err(|error| PluginError::new(error.to_string()))?;

    let all_names: Vec<String> = result
        .factor_names
        .iter()
        .chain(result.observed_names.iter())
        .cloned()
        .collect();

    let k = all_names.len();

    let var_names = var_param_names_plugin(k, result.lags, &all_names);

    let summary = format!(
        "FAVAR(factors={}, observed={}, lags={}), n={}, R2={:.4}",
        result.n_factors,
        result.n_observed,
        result.lags,
        result.n_obs,
        result.total_variance_explained
    );

    let display = result.to_string();

    let mut model = PluginModel::new("FavarResult", summary).with_display(display);

    model.fit.insert(
        "total_variance_explained".into(),
        result.total_variance_explained,
    );

    model.fit.insert("aic".into(), result.aic);

    model.fit.insert("bic".into(), result.bic);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model.fit.insert("n_series".into(), result.n_series as f64);

    model
        .fit
        .insert("n_factors".into(), result.n_factors as f64);

    model
        .fit
        .insert("n_observed".into(), result.n_observed as f64);

    model.fit.insert("lags".into(), result.lags as f64);

    model.extras.insert(
        "factors".into(),
        PluginValue::Table(matrix_table(&result.factors, &result.factor_names)?),
    );

    model.extras.insert(
        "loadings".into(),
        PluginValue::Table(matrix_table(&result.loadings, &result.factor_names)?),
    );

    model.extras.insert(
        "var_coeffs".into(),
        PluginValue::Table(matrix_table(&result.var_coeffs, &var_names)?),
    );

    model.extras.insert(
        "var_sigma".into(),
        PluginValue::Table(matrix_table(&result.var_sigma, &all_names)?),
    );

    model.extras.insert(
        "irf".into(),
        if irf_steps > 0 {
            array3_to_plugin_tables(&result.irf, &all_names)?
        } else {
            PluginValue::List(Vec::new())
        },
    );

    model.extras.insert(
        "variance_explained".into(),
        PluginValue::float_array(result.variance_explained.to_vec()),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            (
                "total_variance_explained",
                PluginValue::Float(result.total_variance_explained),
            ),
            ("aic", PluginValue::Float(result.aic)),
            ("bic", PluginValue::Float(result.bic)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_series", PluginValue::Int(result.n_series as i64)),
            ("n_factors", PluginValue::Int(result.n_factors as i64)),
            ("n_observed", PluginValue::Int(result.n_observed as i64)),
            ("lags", PluginValue::Int(result.lags as i64)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_johansen_break(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["lags", "breaks"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "johansen_break: first argument must be a DataFrame/table",
            ))
        }
    };

    let columns = string_list(args.get(1))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("johansen_break: column list is empty"))?;

    let lags = parse_nonneg_option(options, "lags", 1, "johansen_break")?;

    let break_points: Vec<usize> = match options.get("breaks") {
        Some(PluginValue::Array(array)) => {
            if let Some(values) = array.as_any().downcast_ref::<Int64Array>() {
                values
                    .iter()
                    .filter_map(|value| value.map(|v| v as usize))
                    .collect()
            } else if let Some(values) = array.as_any().downcast_ref::<Float64Array>() {
                values
                    .iter()
                    .filter_map(|value| value.map(|v| v as usize))
                    .collect()
            } else {
                Vec::new()
            }
        }

        Some(PluginValue::List(items)) => items
            .iter()
            .filter_map(|item| match item {
                PluginValue::Int(value) => Some(*value as usize),

                PluginValue::Float(value) => Some(*value as usize),

                _ => None,
            })
            .collect(),

        _ => Vec::new(),
    };

    let y_mat = table_column_matrix(table, &columns, "johansen_break")?;

    let result = greeners::johansen_break::JohansenBreak::fit(&y_mat, lags, &break_points)
        .map_err(|error| PluginError::new(error.to_string()))?;

    let cv_names: Vec<String> = (0..result.cointegration_rank)
        .map(|i| format!("CV{}", i + 1))
        .collect();

    let summary = format!(
        "JohansenBreak(rank={}, breaks={}), n={}, vars={}",
        result.cointegration_rank, result.n_breaks, result.n_obs, result.n_vars
    );

    let display = result.to_string();

    let mut model = PluginModel::new("JohansenBreakResult", summary).with_display(display);

    model.fit.insert(
        "cointegration_rank".into(),
        result.cointegration_rank as f64,
    );

    model.fit.insert("n_vars".into(), result.n_vars as f64);

    model.fit.insert("lags".into(), result.lags as f64);

    model.fit.insert("n_breaks".into(), result.n_breaks as f64);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model.extras.insert(
        "trace_stats".into(),
        PluginValue::float_array(result.trace_stats.to_vec()),
    );

    model.extras.insert(
        "lambda_max_stats".into(),
        PluginValue::float_array(result.lambda_max_stats.to_vec()),
    );

    model.extras.insert(
        "trace_cv_5".into(),
        PluginValue::float_array(result.trace_cv_5.to_vec()),
    );

    model.extras.insert(
        "lambda_max_cv_5".into(),
        PluginValue::float_array(result.lambda_max_cv_5.to_vec()),
    );

    model.extras.insert(
        "eigenvalues".into(),
        PluginValue::float_array(result.eigenvalues.to_vec()),
    );

    model.extras.insert(
        "cointegrating_vectors".into(),
        PluginValue::Table(matrix_table(&result.cointegrating_vectors, &cv_names)?),
    );

    model.extras.insert(
        "break_points".into(),
        PluginValue::int_array(
            result
                .break_points
                .iter()
                .map(|value| *value as i64)
                .collect(),
        ),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            (
                "cointegration_rank",
                PluginValue::Int(result.cointegration_rank as i64),
            ),
            ("n_vars", PluginValue::Int(result.n_vars as i64)),
            ("lags", PluginValue::Int(result.lags as i64)),
            ("n_breaks", PluginValue::Int(result.n_breaks as i64)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_tvp_var(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["lags"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "tvp_var: first argument must be a DataFrame/table",
            ))
        }
    };

    let columns = string_list(args.get(1))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("tvp_var: column list is empty"))?;

    let lags = parse_nonneg_option(options, "lags", 1, "tvp_var")?;

    let y_mat = table_column_matrix(table, &columns, "tvp_var")?;

    let result = greeners::tvp_var::TvpVar::fit(&y_mat, lags, Some(columns))
        .map_err(|error| PluginError::new(error.to_string()))?;

    let var_names = &result.var_names;

    let summary = format!(
        "TVP-VAR(lags={}), n={}, vars={}",
        result.lags, result.n_obs, result.n_vars
    );

    let display = result.to_string();

    let mut model = PluginModel::new("TvpVarResult", summary).with_display(display);

    model.fit.insert("q_scale".into(), result.q_scale);

    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);

    model.fit.insert("log_lik".into(), result.log_likelihood);

    model.fit.insert("aic".into(), result.aic);

    model.fit.insert("bic".into(), result.bic);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model.fit.insert("n_vars".into(), result.n_vars as f64);

    model.fit.insert("lags".into(), result.lags as f64);

    model
        .fit
        .insert("n_regressors".into(), result.n_regressors as f64);

    model.extras.insert(
        "beta_smoothed".into(),
        array3_to_plugin_tables(&result.beta_smoothed, var_names)?,
    );

    model.extras.insert(
        "sigma".into(),
        PluginValue::Table(matrix_table(&result.sigma, var_names)?),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("q_scale", PluginValue::Float(result.q_scale)),
            ("log_likelihood", PluginValue::Float(result.log_likelihood)),
            ("aic", PluginValue::Float(result.aic)),
            ("bic", PluginValue::Float(result.bic)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_vars", PluginValue::Int(result.n_vars as i64)),
            ("lags", PluginValue::Int(result.lags as i64)),
            ("n_regressors", PluginValue::Int(result.n_regressors as i64)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_qvar(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["lags", "tau", "boot"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "qvar: first argument must be a DataFrame/table",
            ))
        }
    };

    let columns = string_list(args.get(1))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("qvar: column list is empty"))?;

    let lags = parse_nonneg_option(options, "lags", 1, "qvar")?;

    let tau = match options.get("tau") {
        Some(PluginValue::Float(value)) => *value,

        Some(PluginValue::Int(value)) => *value as f64,

        None | Some(PluginValue::Nil) => 0.5,

        _ => return Err(PluginError::new("qvar: tau must be numeric")),
    };

    let n_boot = parse_nonneg_option(options, "boot", 100, "qvar")?;

    let y_mat = table_column_matrix(table, &columns, "qvar")?;

    let result = greeners::quantile_var::QuantileVAR::fit(&y_mat, lags, tau, n_boot, Some(columns))
        .map_err(|error| PluginError::new(error.to_string()))?;

    let var_names = &result.var_names;

    let param_names = var_param_names_plugin(result.n_vars, result.lags, var_names);

    let summary = format!(
        "QVAR(tau={:.2}, lags={}), n={}, vars={}",
        result.tau, result.lags, result.n_obs, result.n_vars
    );

    let display = result.to_string();

    let mut model = PluginModel::new("QuantileVarResult", summary).with_display(display);

    model.fit.insert("tau".into(), result.tau);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model.fit.insert("n_vars".into(), result.n_vars as f64);

    model.fit.insert("lags".into(), result.lags as f64);

    model.extras.insert(
        "coeffs".into(),
        PluginValue::Table(matrix_table(&result.coeffs, &param_names)?),
    );

    model.extras.insert(
        "std_errors".into(),
        PluginValue::Table(matrix_table(&result.std_errors, &param_names)?),
    );

    model.extras.insert(
        "t_values".into(),
        PluginValue::Table(matrix_table(&result.t_values, &param_names)?),
    );

    model.extras.insert(
        "p_values".into(),
        PluginValue::Table(matrix_table(&result.p_values, &param_names)?),
    );

    model.extras.insert(
        "pseudo_r2".into(),
        PluginValue::float_array(result.pseudo_r2.to_vec()),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("tau", PluginValue::Float(result.tau)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_vars", PluginValue::Int(result.n_vars as i64)),
            ("lags", PluginValue::Int(result.lags as i64)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_tvar(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["lags", "delay", "q"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "tvar: first argument must be a DataFrame/table",
            ))
        }
    };

    let columns = string_list(args.get(1))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("tvar: column list is empty"))?;

    let lags = parse_nonneg_option(options, "lags", 1, "tvar")?;

    let max_delay = parse_nonneg_option(options, "delay", 1, "tvar")?;

    let q_col = option_string(options, "q")?
        .ok_or_else(|| PluginError::new("tvar() requires q=\"threshold_var\" option"))?;

    let y_mat = table_column_matrix(table, &columns, "tvar")?;

    let q = Array1::from(column_f64(table, &q_col).map_err(|error| {
        PluginError::new(format!("tvar: threshold variable '{q_col}': {error}"))
    })?);

    let result = greeners::tvar::TVAR::fit(&y_mat, &q, lags, max_delay, Some(columns))
        .map_err(|error| PluginError::new(error.to_string()))?;

    let var_names = &result.var_names;

    let lag_names: Vec<String> = var_param_names_plugin(result.n_vars, result.lags, var_names)
        .into_iter()
        .skip(1)
        .collect();

    let summary = format!(
        "TVAR(threshold={:.4}, delay={}), vars={}",
        result.threshold, result.delay, result.n_vars
    );

    let display = result.to_string();

    let mut model = PluginModel::new("TvarResult", summary).with_display(display);

    model.fit.insert("threshold".into(), result.threshold);

    model.fit.insert("delay".into(), result.delay as f64);

    model.fit.insert("n_low".into(), result.n_low as f64);

    model.fit.insert("n_high".into(), result.n_high as f64);

    model.fit.insert("rss".into(), result.rss);

    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);

    model.fit.insert("log_lik".into(), result.log_likelihood);

    model.fit.insert("aic".into(), result.aic);

    model.fit.insert("bic".into(), result.bic);

    model.fit.insert("n_vars".into(), result.n_vars as f64);

    model.fit.insert("lags".into(), result.lags as f64);

    model.extras.insert(
        "coeffs_low".into(),
        PluginValue::Table(matrix_table(&result.coeffs_low, &lag_names)?),
    );

    model.extras.insert(
        "coeffs_high".into(),
        PluginValue::Table(matrix_table(&result.coeffs_high, &lag_names)?),
    );

    model.extras.insert(
        "se_low".into(),
        PluginValue::Table(matrix_table(&result.se_low, &lag_names)?),
    );

    model.extras.insert(
        "se_high".into(),
        PluginValue::Table(matrix_table(&result.se_high, &lag_names)?),
    );

    model.extras.insert(
        "t_low".into(),
        PluginValue::Table(matrix_table(&result.t_low, &lag_names)?),
    );

    model.extras.insert(
        "t_high".into(),
        PluginValue::Table(matrix_table(&result.t_high, &lag_names)?),
    );

    model.extras.insert(
        "p_low".into(),
        PluginValue::Table(matrix_table(&result.p_low, &lag_names)?),
    );

    model.extras.insert(
        "p_high".into(),
        PluginValue::Table(matrix_table(&result.p_high, &lag_names)?),
    );

    model.extras.insert(
        "cov_low".into(),
        PluginValue::Table(matrix_table(&result.cov_low, var_names)?),
    );

    model.extras.insert(
        "cov_high".into(),
        PluginValue::Table(matrix_table(&result.cov_high, var_names)?),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("threshold", PluginValue::Float(result.threshold)),
            ("delay", PluginValue::Int(result.delay as i64)),
            ("n_low", PluginValue::Int(result.n_low as i64)),
            ("n_high", PluginValue::Int(result.n_high as i64)),
            ("rss", PluginValue::Float(result.rss)),
            ("log_likelihood", PluginValue::Float(result.log_likelihood)),
            ("aic", PluginValue::Float(result.aic)),
            ("bic", PluginValue::Float(result.bic)),
            ("n_vars", PluginValue::Int(result.n_vars as i64)),
            ("lags", PluginValue::Int(result.lags as i64)),
            (
                "threshold_var",
                PluginValue::Text(result.threshold_var.clone()),
            ),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_bvar(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["lags", "lambda1", "lambda2", "lambda3"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "bvar: first argument must be a DataFrame/table",
            ))
        }
    };

    let columns = string_list(args.get(1))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("bvar: column list is empty"))?;

    let lags = parse_nonneg_option(options, "lags", 1, "bvar")?;

    let lambda = |key: &str| -> Result<Option<f64>, PluginError> {
        match options.get(key) {
            Some(PluginValue::Float(value)) => Ok(Some(*value)),

            Some(PluginValue::Int(value)) => Ok(Some(*value as f64)),

            None | Some(PluginValue::Nil) => Ok(None),

            _ => Err(PluginError::new(format!("bvar: {key} must be numeric"))),
        }
    };

    let lambda1 = lambda("lambda1")?;

    let lambda2 = lambda("lambda2")?;

    let lambda3 = lambda("lambda3")?;

    let y_mat = table_column_matrix(table, &columns, "bvar")?;

    let result = greeners::bvar::BVAR::fit(&y_mat, lags, lambda1, lambda2, lambda3, Some(columns))
        .map_err(|error| PluginError::new(error.to_string()))?;

    let var_names = &result.var_names;

    let n_vars = result.n_vars;

    let lags = result.lags;

    let params: Vec<f64> = result.coeffs.iter().copied().collect();

    let std_errors: Vec<f64> = result.std_errors.iter().copied().collect();

    let t_values: Vec<f64> = result.t_values.iter().copied().collect();

    let p_values: Vec<f64> = result.p_values.iter().copied().collect();

    let mut variable_names = Vec::with_capacity(params.len());

    for eq in var_names.iter() {
        for lag in 1..=lags {
            for name in var_names.iter() {
                variable_names.push(format!("{eq}_L{lag}.{name}"));
            }
        }
    }

    let param_names = var_param_names_plugin(n_vars, lags, var_names);

    let table_names: Vec<String> = param_names.iter().skip(1).cloned().collect();

    let summary = format!(
        "BVAR(lags={}), n={}, vars={}",
        result.lags, result.n_obs, result.n_vars
    );

    let display = result.to_string();

    let mut model = PluginModel::new("BvarResult", summary)
        .with_coefficients(variable_names, params, std_errors, t_values, p_values)
        .with_display(display);

    let lambda1 = result.hyperparams.first().copied().unwrap_or(0.0);

    let lambda2 = result.hyperparams.get(1).copied().unwrap_or(0.0);

    let lambda3 = result.hyperparams.get(2).copied().unwrap_or(0.0);

    let mu = result.hyperparams.get(3).copied().unwrap_or(0.0);

    model.fit.insert("lambda1".into(), lambda1);

    model.fit.insert("lambda2".into(), lambda2);

    model.fit.insert("lambda3".into(), lambda3);

    model.fit.insert("mu".into(), mu);

    model.fit.insert("log_marginal".into(), result.log_marginal);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model.fit.insert("n_vars".into(), result.n_vars as f64);

    model.fit.insert("lags".into(), result.lags as f64);

    model.extras.insert(
        "coeffs".into(),
        PluginValue::Table(matrix_table(&result.coeffs, &table_names)?),
    );

    model.extras.insert(
        "std_errors".into(),
        PluginValue::Table(matrix_table(&result.std_errors, &table_names)?),
    );

    model.extras.insert(
        "t_values".into(),
        PluginValue::Table(matrix_table(&result.t_values, &table_names)?),
    );

    model.extras.insert(
        "p_values".into(),
        PluginValue::Table(matrix_table(&result.p_values, &table_names)?),
    );

    model.extras.insert(
        "resid_cov".into(),
        PluginValue::Table(matrix_table(&result.resid_cov, var_names)?),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("lambda1", PluginValue::Float(lambda1)),
            ("lambda2", PluginValue::Float(lambda2)),
            ("lambda3", PluginValue::Float(lambda3)),
            ("mu", PluginValue::Float(mu)),
            ("log_marginal", PluginValue::Float(result.log_marginal)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_vars", PluginValue::Int(result.n_vars as i64)),
            ("lags", PluginValue::Int(result.lags as i64)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_tvcopula(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["type"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "tvcopula: first argument must be a DataFrame/table",
            ))
        }
    };

    let columns = string_list(args.get(1))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("tvcopula: column list is empty"))?;

    let copula_type = match option_string(options, "type")?.as_deref() {
        None | Some("gaussian") | Some("normal") => greeners::tv_copula::TvCopulaType::Gaussian,

        Some("clayton") => greeners::tv_copula::TvCopulaType::Clayton,

        Some("gumbel") => greeners::tv_copula::TvCopulaType::Gumbel,

        Some(_) => {
            return Err(PluginError::new(
                "tvcopula: type must be gaussian, clayton, or gumbel",
            ))
        }
    };

    let x_mat = table_column_matrix(table, &columns, "tvcopula")?;

    let result = greeners::tv_copula::TvCopula::fit(&x_mat, copula_type, Some(columns))
        .map_err(|error| PluginError::new(error.to_string()))?;

    let summary = format!(
        "TvCopula({:?}), n={}, vars={}",
        result.copula_type, result.n_obs, result.n_vars
    );

    let display = result.to_string();

    let mut model = PluginModel::new("TvCopulaResult", summary).with_display(display);

    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);

    model.fit.insert("log_lik".into(), result.log_likelihood);

    model.fit.insert("aic".into(), result.aic);

    model.fit.insert("bic".into(), result.bic);

    model.fit.insert("mean_theta".into(), result.mean_theta);

    model.fit.insert("std_theta".into(), result.std_theta);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model.fit.insert("n_vars".into(), result.n_vars as f64);

    model.extras.insert(
        "theta_path".into(),
        PluginValue::float_array(result.theta_path.to_vec()),
    );

    model.extras.insert(
        "kendall_tau_path".into(),
        PluginValue::float_array(result.kendall_tau_path.to_vec()),
    );

    model.extras.insert(
        "dynamics_params".into(),
        PluginValue::float_array(result.dynamics_params.to_vec()),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            (
                "copula_type",
                PluginValue::Text(format!("{:?}", result.copula_type)),
            ),
            ("log_likelihood", PluginValue::Float(result.log_likelihood)),
            ("aic", PluginValue::Float(result.aic)),
            ("bic", PluginValue::Float(result.bic)),
            ("mean_theta", PluginValue::Float(result.mean_theta)),
            ("std_theta", PluginValue::Float(result.std_theta)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_vars", PluginValue::Int(result.n_vars as i64)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_midas(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["freq", "lags", "poly"])?;

    let y_table = match arg(args, 0, "y data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "midas: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_col = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("midas: y column must be a string"))?;

    let x_table = match arg(args, 2, "x data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "midas: third argument must be a DataFrame/table",
            ))
        }
    };

    let x_col = arg(args, 3, "x")?
        .as_str()
        .ok_or_else(|| PluginError::new("midas: x column must be a string"))?;

    let freq = parse_nonneg_option(options, "freq", 3, "midas")?;

    let n_lags = parse_nonneg_option(options, "lags", 12, "midas")?;

    let poly = parse_nonneg_option(options, "poly", 2, "midas")?;

    let y = Array1::from(column_f64(y_table, y_col)?);

    let x = Array1::from(column_f64(x_table, x_col)?);

    let result = greeners::midas::Midas::fit(&y, &x, freq, n_lags, poly)
        .map_err(|error| PluginError::new(error.to_string()))?;

    let summary = format!(
        "MIDAS(beta={:.4}, R2={:.4}), n={}, lags={}",
        result.beta, result.r_squared, result.n_obs, result.n_lags
    );

    let display = result.to_string();

    let mut model = PluginModel::new("MidasResult", summary).with_display(display);

    model.fit.insert("alpha".into(), result.alpha);

    model.fit.insert("beta".into(), result.beta);

    model.fit.insert("alpha_se".into(), result.alpha_se);

    model.fit.insert("beta_se".into(), result.beta_se);

    model.fit.insert("beta_t".into(), result.beta_t);

    model.fit.insert("beta_p".into(), result.beta_p);

    model.fit.insert("r_squared".into(), result.r_squared);

    model
        .fit
        .insert("adj_r_squared".into(), result.adj_r_squared);

    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);

    model.fit.insert("log_lik".into(), result.log_likelihood);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model.fit.insert("n_lags".into(), result.n_lags as f64);

    model
        .fit
        .insert("freq_ratio".into(), result.freq_ratio as f64);

    model
        .fit
        .insert("poly_degree".into(), result.poly_degree as f64);

    model.extras.insert(
        "weights".into(),
        PluginValue::float_array(result.weights.to_vec()),
    );

    model.extras.insert(
        "gamma".into(),
        PluginValue::float_array(result.gamma.to_vec()),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("alpha", PluginValue::Float(result.alpha)),
            ("beta", PluginValue::Float(result.beta)),
            ("alpha_se", PluginValue::Float(result.alpha_se)),
            ("beta_se", PluginValue::Float(result.beta_se)),
            ("beta_t", PluginValue::Float(result.beta_t)),
            ("beta_p", PluginValue::Float(result.beta_p)),
            ("r_squared", PluginValue::Float(result.r_squared)),
            ("adj_r_squared", PluginValue::Float(result.adj_r_squared)),
            ("log_likelihood", PluginValue::Float(result.log_likelihood)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_lags", PluginValue::Int(result.n_lags as i64)),
            ("freq_ratio", PluginValue::Int(result.freq_ratio as i64)),
            ("poly_degree", PluginValue::Int(result.poly_degree as i64)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_tvp(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["terms"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "tvp: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("tvp: y column must be a string"))?;

    let x_names = string_list(args.get(2))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("tvp: regressor list is empty"))?;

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
        "tvp",
    )?;

    let result = greeners::tvp::TVP::fit(&y, &x, Some(x_names))
        .map_err(|error| PluginError::new(error.to_string()))?;

    let names = result.variable_names.clone().unwrap_or_default();

    let summary = format!(
        "TVP(sigma_eps={:.4}, sigma_eta={:.4}), n={}, k={}",
        result.sigma_epsilon,
        result.sigma_eta,
        result.n_obs,
        result.k()
    );

    let display = result.to_string();

    let mut model = PluginModel::new("TvpResult", summary).with_display(display);

    model
        .fit
        .insert("sigma_epsilon".into(), result.sigma_epsilon);

    model.fit.insert("sigma_eta".into(), result.sigma_eta);

    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);

    model.fit.insert("log_lik".into(), result.log_likelihood);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model.fit.insert("n_regressors".into(), result.k() as f64);

    model.extras.insert(
        "beta_smoothed".into(),
        PluginValue::Table(matrix_table(&result.beta_smoothed, &names)?),
    );

    model.extras.insert(
        "beta_se".into(),
        PluginValue::Table(matrix_table(&result.beta_se, &names)?),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("sigma_epsilon", PluginValue::Float(result.sigma_epsilon)),
            ("sigma_eta", PluginValue::Float(result.sigma_eta)),
            ("log_likelihood", PluginValue::Float(result.log_likelihood)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_regressors", PluginValue::Int(result.k() as i64)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_setar(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["order", "delay"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "setar: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("setar: y column must be a string"))?;

    let ar_order = parse_nonneg_option(options, "order", 2, "setar")?;

    let delay = parse_nonneg_option(options, "delay", 1, "setar")?;

    let y = Array1::from(column_f64(table, y_name)?);

    let result = greeners::setar::SETAR::fit(&y, ar_order, delay)
        .map_err(|error| PluginError::new(error.to_string()))?;

    let mut names = vec!["const".to_string()];

    for i in 1..=result.ar_order {
        names.push(format!("AR.L{i}"));
    }

    let summary = format!(
        "SETAR(threshold={:.4}, delay={}), n={}, R2={:.4}",
        result.threshold, result.delay, result.n_obs, result.r_squared
    );

    let display = result.to_string();

    let low = coef_table(
        &names,
        result.beta_low.as_slice().unwrap_or(&[]),
        result.se_low.as_slice().unwrap_or(&[]),
        result.t_low.as_slice().unwrap_or(&[]),
        result.p_low.as_slice().unwrap_or(&[]),
    )?;

    let high = coef_table(
        &names,
        result.beta_high.as_slice().unwrap_or(&[]),
        result.se_high.as_slice().unwrap_or(&[]),
        result.t_high.as_slice().unwrap_or(&[]),
        result.p_high.as_slice().unwrap_or(&[]),
    )?;

    let mut model = PluginModel::new("SetarResult", summary).with_display(display);

    model.fit.insert("threshold".into(), result.threshold);

    model.fit.insert("delay".into(), result.delay as f64);

    model.fit.insert("ar_order".into(), result.ar_order as f64);

    model.fit.insert("n_low".into(), result.n_low as f64);

    model.fit.insert("n_high".into(), result.n_high as f64);

    model.fit.insert("r_squared".into(), result.r_squared);

    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);

    model.fit.insert("log_lik".into(), result.log_likelihood);

    model.fit.insert("sigma".into(), result.sigma);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model
        .extras
        .insert("regime_low".into(), PluginValue::Table(low));

    model
        .extras
        .insert("regime_high".into(), PluginValue::Table(high));

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("threshold", PluginValue::Float(result.threshold)),
            ("delay", PluginValue::Int(result.delay as i64)),
            ("ar_order", PluginValue::Int(result.ar_order as i64)),
            ("n_low", PluginValue::Int(result.n_low as i64)),
            ("n_high", PluginValue::Int(result.n_high as i64)),
            ("r_squared", PluginValue::Float(result.r_squared)),
            ("log_likelihood", PluginValue::Float(result.log_likelihood)),
            ("sigma", PluginValue::Float(result.sigma)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_modwt(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["scales"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "modwt: first argument must be a DataFrame/table",
            ))
        }
    };

    let var_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("modwt: variable must be a string"))?;

    let scales = parse_nonneg_option(options, "scales", 4, "modwt")?;

    let y = Array1::from(column_f64(table, var_name)?);

    let result = greeners::wavelet::MODWT::fit(&y, scales)
        .map_err(|error| PluginError::new(error.to_string()))?;

    let summary = format!(
        "MODWT({}), n={}, scales={}",
        result.wavelet, result.n_obs, result.n_scales
    );

    let display = result.to_string();

    let mut model = PluginModel::new("ModwtResult", summary).with_display(display);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model.fit.insert("n_scales".into(), result.n_scales as f64);

    model.extras.insert(
        "wavelet_coeffs".into(),
        PluginValue::List(
            result
                .wavelet_coeffs
                .iter()
                .map(|values| PluginValue::float_array(values.to_vec()))
                .collect(),
        ),
    );

    model.extras.insert(
        "details".into(),
        PluginValue::List(
            result
                .details
                .iter()
                .map(|values| PluginValue::float_array(values.to_vec()))
                .collect(),
        ),
    );

    model.extras.insert(
        "scaling_coeffs".into(),
        PluginValue::float_array(result.scaling_coeffs.to_vec()),
    );

    model.extras.insert(
        "smooth".into(),
        PluginValue::float_array(result.smooth.to_vec()),
    );

    model.extras.insert(
        "energy".into(),
        PluginValue::float_array(result.energy.clone()),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("wavelet", PluginValue::Text(result.wavelet.clone())),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_scales", PluginValue::Int(result.n_scales as i64)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_copula(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["type"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "copula: first argument must be a DataFrame/table",
            ))
        }
    };

    let columns = string_list(args.get(1))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("copula: column list is empty"))?;

    let copula_type = match option_string(options, "type")?.as_deref() {
        None | Some("gaussian") | Some("normal") => greeners::copula::CopulaType::Gaussian,

        Some("clayton") => greeners::copula::CopulaType::Clayton,

        Some("gumbel") => greeners::copula::CopulaType::Gumbel,

        Some("frank") => greeners::copula::CopulaType::Frank,

        Some(_) => {
            return Err(PluginError::new(
                "copula: type must be gaussian, clayton, gumbel, or frank",
            ))
        }
    };

    let x = table_column_matrix(table, &columns, "copula")?;

    let result = greeners::copula::Copula::fit(&x, copula_type, Some(columns))
        .map_err(|error| PluginError::new(error.to_string()))?;

    let var_names = result.var_names.clone();

    let summary = format!(
        "Copula({}), theta={:.4}, n={}, vars={}",
        result.copula_type, result.theta, result.n_obs, result.n_vars
    );

    let display = result.to_string();

    let mut model = PluginModel::new("CopulaResult", summary).with_display(display);

    model.fit.insert("theta".into(), result.theta);

    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);

    model.fit.insert("log_lik".into(), result.log_likelihood);

    model.fit.insert("aic".into(), result.aic);

    model.fit.insert("bic".into(), result.bic);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model.fit.insert("n_vars".into(), result.n_vars as f64);

    model
        .extras
        .insert("theta".into(), PluginValue::Float(result.theta));

    model.extras.insert(
        "corr_matrix".into(),
        PluginValue::Table(matrix_table(&result.corr_matrix, &var_names)?),
    );

    model.extras.insert(
        "kendall_tau".into(),
        PluginValue::Table(matrix_table(&result.kendall_tau, &var_names)?),
    );

    model.extras.insert(
        "spearman_rho".into(),
        PluginValue::Table(matrix_table(&result.spearman_rho, &var_names)?),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            (
                "copula_type",
                PluginValue::Text(result.copula_type.to_string()),
            ),
            ("theta", PluginValue::Float(result.theta)),
            ("log_likelihood", PluginValue::Float(result.log_likelihood)),
            ("aic", PluginValue::Float(result.aic)),
            ("bic", PluginValue::Float(result.bic)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_vars", PluginValue::Int(result.n_vars as i64)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_nardl(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["lags"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "nardl: first argument must be a DataFrame/table",
            ))
        }
    };

    let y_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("nardl: y column must be a string"))?;

    let x_name = arg(args, 2, "x")?
        .as_str()
        .ok_or_else(|| PluginError::new("nardl: x column must be a string"))?;

    let lags = parse_nonneg_option(options, "lags", 1, "nardl")?;

    let y = Array1::from(column_f64(table, y_name)?);

    let x = Array1::from(column_f64(table, x_name)?);

    let result = greeners::nardl::NARDL::fit(&y, &x, lags)
        .map_err(|error| PluginError::new(error.to_string()))?;

    let summary = format!(
        "NARDL(beta_pos={:.4}, beta_neg={:.4}), n={}, lags={}",
        result.beta_pos, result.beta_neg, result.n_obs, result.lags
    );

    let display = result.to_string();

    let coefficients = coef_table(
        &result.coef_names,
        result.coefficients.as_slice().unwrap_or(&[]),
        result.std_errors.as_slice().unwrap_or(&[]),
        result.t_values.as_slice().unwrap_or(&[]),
        result.p_values.as_slice().unwrap_or(&[]),
    )?;

    let mut model = PluginModel::new("NardlResult", summary)
        .with_coefficients(
            result.coef_names.clone(),
            result.coefficients.to_vec(),
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display);

    model.fit.insert("beta_pos".into(), result.beta_pos);

    model.fit.insert("beta_neg".into(), result.beta_neg);

    model.fit.insert("rho".into(), result.rho);

    model.fit.insert("r_squared".into(), result.r_squared);

    model.fit.insert("lr_asym_f".into(), result.lr_asym_f);

    model.fit.insert("lr_asym_p".into(), result.lr_asym_p);

    model.fit.insert("sr_asym_f".into(), result.sr_asym_f);

    model.fit.insert("sr_asym_p".into(), result.sr_asym_p);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model.fit.insert("lags".into(), result.lags as f64);

    model
        .extras
        .insert("coefficients".into(), PluginValue::Table(coefficients));

    model.extras.insert(
        "theta_pos".into(),
        PluginValue::float_array(result.theta_pos.to_vec()),
    );

    model.extras.insert(
        "theta_neg".into(),
        PluginValue::float_array(result.theta_neg.to_vec()),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("beta_pos", PluginValue::Float(result.beta_pos)),
            ("beta_neg", PluginValue::Float(result.beta_neg)),
            ("rho", PluginValue::Float(result.rho)),
            ("r_squared", PluginValue::Float(result.r_squared)),
            ("lr_asym_f", PluginValue::Float(result.lr_asym_f)),
            ("lr_asym_p", PluginValue::Float(result.lr_asym_p)),
            ("sr_asym_f", PluginValue::Float(result.sr_asym_f)),
            ("sr_asym_p", PluginValue::Float(result.sr_asym_p)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("lags", PluginValue::Int(result.lags as i64)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_dcc_garch(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &[])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "dcc_garch: first argument must be a DataFrame/table",
            ))
        }
    };

    let columns = string_list(args.get(1))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("dcc_garch: column list is empty"))?;

    let r_mat = table_column_matrix(table, &columns, "dcc_garch")?;

    let result = greeners::dcc_garch::DCCGARCH::fit(&r_mat, Some(columns))
        .map_err(|error| PluginError::new(error.to_string()))?;

    let var_names = result.var_names.clone();

    let garch_names = vec!["omega".to_string(), "alpha".to_string(), "beta".to_string()];

    let summary = format!(
        "DCC-GARCH(alpha={:.4}, beta={:.4}), n={}, series={}",
        result.dcc_alpha, result.dcc_beta, result.n_obs, result.n_series
    );

    let display = result.to_string();

    let mut model = PluginModel::new("DccGarchResult", summary).with_display(display);

    model.fit.insert("dcc_alpha".into(), result.dcc_alpha);

    model.fit.insert("dcc_beta".into(), result.dcc_beta);

    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);

    model.fit.insert("log_lik".into(), result.log_likelihood);

    model.fit.insert("aic".into(), result.aic);

    model.fit.insert("bic".into(), result.bic);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model.fit.insert("n_series".into(), result.n_series as f64);

    model.extras.insert(
        "garch_params".into(),
        PluginValue::Table(matrix_table(&result.garch_params, &garch_names)?),
    );

    model.extras.insert(
        "conditional_vols".into(),
        PluginValue::Table(matrix_table(&result.conditional_vols, &var_names)?),
    );

    model.extras.insert(
        "dcc_correlations".into(),
        array3_to_plugin_tables(&result.dcc_correlations, &var_names)?,
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("dcc_alpha", PluginValue::Float(result.dcc_alpha)),
            ("dcc_beta", PluginValue::Float(result.dcc_beta)),
            ("log_likelihood", PluginValue::Float(result.log_likelihood)),
            ("aic", PluginValue::Float(result.aic)),
            ("bic", PluginValue::Float(result.bic)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_series", PluginValue::Int(result.n_series as i64)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_sv(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["iter"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "sv: first argument must be a DataFrame/table",
            ))
        }
    };

    let var_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("sv: variable must be a string"))?;

    let n_iter = parse_nonneg_option(options, "iter", 100, "sv")?;

    let y = Array1::from(column_f64(table, var_name)?);

    let result = greeners::sv::SV::fit(&y, n_iter, Some(var_name.to_string()))
        .map_err(|error| PluginError::new(error.to_string()))?;

    let summary = format!(
        "SV(mu={:.4}, phi={:.4}, sigma_eta={:.4}), n={}",
        result.mu, result.phi, result.sigma_eta, result.n_obs
    );

    let display = result.to_string();

    let mut model = PluginModel::new("SvResult", summary).with_display(display);

    model.fit.insert("mu".into(), result.mu);

    model.fit.insert("phi".into(), result.phi);

    model.fit.insert("sigma_eta".into(), result.sigma_eta);

    model.fit.insert("mu_se".into(), result.mu_se);

    model.fit.insert("phi_se".into(), result.phi_se);

    model.fit.insert("sigma_eta_se".into(), result.sigma_eta_se);

    model.fit.insert("phi_t".into(), result.phi_t);

    model.fit.insert("phi_p".into(), result.phi_p);

    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);

    model.fit.insert("log_lik".into(), result.log_likelihood);

    model.fit.insert("aic".into(), result.aic);

    model.fit.insert("bic".into(), result.bic);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model.fit.insert("n_iter".into(), result.n_iter as f64);

    model.extras.insert(
        "log_vol".into(),
        PluginValue::float_array(result.log_vol.to_vec()),
    );

    model.extras.insert(
        "cond_vol".into(),
        PluginValue::float_array(result.cond_vol.to_vec()),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("mu", PluginValue::Float(result.mu)),
            ("phi", PluginValue::Float(result.phi)),
            ("sigma_eta", PluginValue::Float(result.sigma_eta)),
            ("mu_se", PluginValue::Float(result.mu_se)),
            ("phi_se", PluginValue::Float(result.phi_se)),
            ("sigma_eta_se", PluginValue::Float(result.sigma_eta_se)),
            ("phi_t", PluginValue::Float(result.phi_t)),
            ("phi_p", PluginValue::Float(result.phi_p)),
            ("log_likelihood", PluginValue::Float(result.log_likelihood)),
            ("aic", PluginValue::Float(result.aic)),
            ("bic", PluginValue::Float(result.bic)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_iter", PluginValue::Int(result.n_iter as i64)),
            ("var_name", PluginValue::Text(result.var_name.clone())),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_hawkes(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["T"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "hawkes: first argument must be a DataFrame/table",
            ))
        }
    };

    let var_name = arg(args, 1, "y")?
        .as_str()
        .ok_or_else(|| PluginError::new("hawkes: variable must be a string"))?;

    let t_window = match options.get("T") {
        Some(PluginValue::Float(value)) => Some(*value),

        Some(PluginValue::Int(value)) => Some(*value as f64),

        None | Some(PluginValue::Nil) => None,

        _ => return Err(PluginError::new("hawkes: T must be numeric")),
    };

    let event_times = column_f64(table, var_name)?;

    let result = greeners::hawkes::Hawkes::fit(&event_times, t_window)
        .map_err(|error| PluginError::new(error.to_string()))?;

    let summary = format!(
        "Hawkes(mu={:.4}, alpha={:.4}, beta={:.4}), n={}, eta={:.4}",
        result.mu, result.alpha, result.beta, result.n_events, result.branching_ratio
    );

    let display = result.to_string();

    let mut model = PluginModel::new("HawkesResult", summary).with_display(display);

    model.fit.insert("mu".into(), result.mu);

    model.fit.insert("alpha".into(), result.alpha);

    model.fit.insert("beta".into(), result.beta);

    model
        .fit
        .insert("branching_ratio".into(), result.branching_ratio);

    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);

    model.fit.insert("log_lik".into(), result.log_likelihood);

    model.fit.insert("aic".into(), result.aic);

    model.fit.insert("bic".into(), result.bic);

    model.fit.insert("n_events".into(), result.n_events as f64);

    model.fit.insert("time_window".into(), result.time_window);

    model.extras.insert(
        "intensity_at_events".into(),
        PluginValue::float_array(result.intensity_at_events.to_vec()),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("mu", PluginValue::Float(result.mu)),
            ("alpha", PluginValue::Float(result.alpha)),
            ("beta", PluginValue::Float(result.beta)),
            (
                "branching_ratio",
                PluginValue::Float(result.branching_ratio),
            ),
            ("log_likelihood", PluginValue::Float(result.log_likelihood)),
            ("aic", PluginValue::Float(result.aic)),
            ("bic", PluginValue::Float(result.bic)),
            ("n_events", PluginValue::Int(result.n_events as i64)),
            ("time_window", PluginValue::Float(result.time_window)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_var(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["lags"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "var: first argument must be a DataFrame/table",
            ))
        }
    };

    let names = string_list(args.get(1))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("var: variable column list cannot be empty"))?;

    let lags = match options.get("lags") {
        Some(PluginValue::Int(value)) if *value >= 0 => *value as usize,

        Some(PluginValue::Float(value)) if *value >= 0.0 => *value as usize,

        None | Some(PluginValue::Nil) => 1,

        _ => return Err(PluginError::new("var: lags must be a non-negative integer")),
    };

    let data = table_column_matrix(table, &names, "var")?;

    let result = greeners::VAR::fit(&data, lags, Some(names))
        .map_err(|error| PluginError::new(format!("VAR: {error}")))?;

    let display = result.to_string();

    let summary = format!(
        "VAR(vars={}, lags={}, n={})",
        result.n_vars, result.lags, result.n_obs
    );

    let (terms, params, std_errors) = flatten_var_fields(&result);

    let n = params.len();

    let mut model = PluginModel::new("VarResult", summary)
        .with_coefficients(terms, params, std_errors, vec![0.0; n], vec![1.0; n])
        .with_display(display);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model.fit.insert("n_vars".into(), result.n_vars as f64);

    model.fit.insert("lags".into(), result.lags as f64);

    model.fit.insert("aic".into(), result.aic);

    model.fit.insert("bic".into(), result.bic);

    model.extras.insert(
        "var_names".into(),
        PluginValue::List(
            result
                .var_names
                .iter()
                .cloned()
                .map(PluginValue::Text)
                .collect(),
        ),
    );

    model.extras.insert(
        "sigma_u".into(),
        PluginValue::Table(matrix_table(&result.sigma_u, &result.var_names)?),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("aic", PluginValue::Float(result.aic)),
            ("bic", PluginValue::Float(result.bic)),
            ("lags", PluginValue::Int(result.lags as i64)),
            ("n_vars", PluginValue::Int(result.n_vars as i64)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
        ]),
    );

    model.extras.insert(
        "_greeners_result".into(),
        PluginValue::Object(PluginObject::new("VarResult", result)),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_vecm(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["lags", "rank"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "vecm: first argument must be a DataFrame/table",
            ))
        }
    };

    let names = string_list(args.get(1))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("vecm: variable column list cannot be empty"))?;

    let lags = match options.get("lags") {
        Some(PluginValue::Int(value)) if *value >= 0 => *value as usize,

        Some(PluginValue::Float(value)) if *value >= 0.0 => *value as usize,

        None | Some(PluginValue::Nil) => 2,

        _ => {
            return Err(PluginError::new(
                "vecm: lags must be a non-negative integer",
            ))
        }
    };

    let rank = match options.get("rank") {
        Some(PluginValue::Int(value)) if *value >= 0 => *value as usize,

        Some(PluginValue::Float(value)) if *value >= 0.0 => *value as usize,

        None | Some(PluginValue::Nil) => 1,

        _ => {
            return Err(PluginError::new(
                "vecm: rank must be a non-negative integer",
            ))
        }
    };

    let data = table_column_matrix(table, &names, "vecm")?;

    let result = greeners::VECM::fit(&data, lags, rank)
        .map_err(|error| PluginError::new(format!("VECM: {error}")))?
        .with_inference(200)
        .map_err(|error| PluginError::new(format!("VECM inference: {error}")))?;

    let display = result.to_string();

    let summary = format!(
        "VECM(vars={}, rank={}, lags={}, n={})",
        result.n_vars, result.rank, result.lags, result.n_obs
    );

    let (terms, params, std_errors) = flatten_vecm_fields(&result);

    let n = params.len();

    let mut model = PluginModel::new("VecmResult", summary)
        .with_coefficients(terms, params, std_errors, vec![0.0; n], vec![1.0; n])
        .with_display(display);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model.fit.insert("n_vars".into(), result.n_vars as f64);

    model.fit.insert("rank".into(), result.rank as f64);

    model.fit.insert("lags".into(), result.lags as f64);

    model.extras.insert(
        "variable_names".into(),
        PluginValue::List(
            result
                .variable_names
                .iter()
                .cloned()
                .map(PluginValue::Text)
                .collect(),
        ),
    );

    let ec_names: Vec<String> = (0..result.rank).map(|i| format!("ec{}", i + 1)).collect();

    model.extras.insert(
        "alpha".into(),
        PluginValue::Table(matrix_table(&result.alpha, &ec_names)?),
    );

    model.extras.insert(
        "beta".into(),
        PluginValue::Table(matrix_table(&result.beta, &ec_names)?),
    );

    model.extras.insert(
        "gamma".into(),
        PluginValue::Table(matrix_table_auto(&result.gamma, "c")?),
    );

    model.extras.insert(
        "std_errors_alpha".into(),
        PluginValue::Table(matrix_table(&result.std_errors_alpha, &ec_names)?),
    );

    model.extras.insert(
        "std_errors_beta".into(),
        PluginValue::Table(matrix_table(&result.std_errors_beta, &ec_names)?),
    );

    model.extras.insert(
        "std_errors_gamma".into(),
        PluginValue::Table(matrix_table_auto(&result.std_errors_gamma, "c")?),
    );

    model.extras.insert(
        "residuals".into(),
        PluginValue::Table(matrix_table(&result.residuals, &result.variable_names)?),
    );

    model.extras.insert(
        "eigenvalues".into(),
        PluginValue::float_array(result.eigenvalues.to_vec()),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("rank", PluginValue::Int(result.rank as i64)),
            ("n_vars", PluginValue::Int(result.n_vars as i64)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("lags", PluginValue::Int(result.lags as i64)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_svar(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["lags", "id"])?;

    let table = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table,

        _ => {
            return Err(PluginError::new(
                "svar: first argument must be a DataFrame/table",
            ))
        }
    };

    let names = string_list(args.get(1))?
        .filter(|names| !names.is_empty())
        .ok_or_else(|| PluginError::new("svar: variable column list cannot be empty"))?;

    let lags = match options.get("lags") {
        Some(PluginValue::Int(value)) if *value >= 0 => *value as usize,

        Some(PluginValue::Float(value)) if *value >= 0.0 => *value as usize,

        None | Some(PluginValue::Nil) => 1,

        _ => {
            return Err(PluginError::new(
                "svar: lags must be a non-negative integer",
            ))
        }
    };

    let identification = match option_string(options, "id")?.as_deref() {
        None | Some("cholesky") | Some("recursive") => greeners::SVarIdentification::Cholesky,

        Some("longrun") | Some("long_run") | Some("bq") | Some("blanchard_quah") => {
            let k = names.len();

            greeners::SVarIdentification::LongRun(Array2::from_elem((k, k), f64::NAN))
        }

        Some(other) => {
            return Err(PluginError::new(format!(
                "svar: id='{other}' unknown — use: cholesky, longrun"
            )))
        }
    };

    let data = table_column_matrix(table, &names, "svar")?;

    let result = greeners::SVAR::fit(&data, lags, identification)
        .map_err(|error| PluginError::new(format!("svar: {error}")))?;

    let display = result.to_string();

    let vr = &result.var_result;

    let summary = format!(
        "SVAR(vars={}, lags={}, n={}), id={}",
        vr.n_vars, vr.lags, vr.n_obs, result.identification
    );

    let (terms, params, std_errors) = flatten_var_fields(vr);

    let n = params.len();

    let mut model = PluginModel::new("SVarResult", summary)
        .with_coefficients(terms, params, std_errors, vec![0.0; n], vec![1.0; n])
        .with_display(display);

    model.fit.insert("n_obs".into(), vr.n_obs as f64);

    model.fit.insert("n_vars".into(), vr.n_vars as f64);

    model.fit.insert("lags".into(), vr.lags as f64);

    model.fit.insert("aic".into(), vr.aic);

    model.fit.insert("bic".into(), vr.bic);

    model.extras.insert(
        "identification".into(),
        PluginValue::Text(result.identification.clone()),
    );

    model.extras.insert(
        "var_names".into(),
        PluginValue::List(
            vr.var_names
                .iter()
                .cloned()
                .map(PluginValue::Text)
                .collect(),
        ),
    );

    model.extras.insert(
        "sigma_u".into(),
        PluginValue::Table(matrix_table(&vr.sigma_u, &vr.var_names)?),
    );

    model.extras.insert(
        "a_matrix".into(),
        PluginValue::Table(matrix_table_auto(&result.a_matrix, "c")?),
    );

    model.extras.insert(
        "b_matrix".into(),
        PluginValue::Table(matrix_table_auto(&result.b_matrix, "c")?),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("aic", PluginValue::Float(vr.aic)),
            ("bic", PluginValue::Float(vr.bic)),
            ("lags", PluginValue::Int(vr.lags as i64)),
            ("n_vars", PluginValue::Int(vr.n_vars as i64)),
            ("n_obs", PluginValue::Int(vr.n_obs as i64)),
        ]),
    );

    model.extras.insert(
        "_greeners_result".into(),
        PluginValue::Object(PluginObject::new("SVarResult", result)),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_var_tensor(
    kind: &str,

    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,

    structural: bool,

    fevd: bool,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["steps"])?;

    let model = match arg(args, 0, "model")? {
        PluginValue::Model(model) => model,

        _ => {
            return Err(PluginError::new(format!(
                "{kind}: first argument must be a timeseries model"
            )))
        }
    };

    let steps = match options.get("steps") {
        Some(PluginValue::Int(value)) => *value as usize,

        Some(PluginValue::Float(value)) => *value as usize,

        None | Some(PluginValue::Nil) => 10,

        _ => {
            return Err(PluginError::new(format!(
                "{kind}: steps must be an integer"
            )))
        }
    };

    let object = match model.extras.get("_greeners_result") {
        Some(PluginValue::Object(object)) => object,

        _ => return Err(PluginError::new(format!("{kind}: model has no state"))),
    };

    let (tensor, names, lags, identification) = if structural {
        let result = object
            .downcast_ref::<greeners::svar::SVarResult>()
            .ok_or_else(|| PluginError::new(format!("{kind}: invalid SVAR model state")))?;

        let tensor = if fevd {
            result.structural_fevd(steps)
        } else {
            result.structural_irf(steps)
        }
        .map_err(|error| PluginError::new(format!("{kind}: {error}")))?;

        (
            tensor,
            result.var_result.var_names.clone(),
            result.var_result.lags,
            Some(result.identification.clone()),
        )
    } else {
        let result = object
            .downcast_ref::<greeners::var::VarResult>()
            .ok_or_else(|| PluginError::new(format!("{kind}: invalid VAR model state")))?;

        let tensor = if fevd {
            result.fevd(steps)
        } else {
            result.irf(steps)
        }
        .map_err(|error| PluginError::new(format!("{kind}: {error}")))?;

        (tensor, result.var_names.clone(), result.lags, None)
    };

    let (n_steps, k1, k2) = tensor.dim();

    if k1 != k2 {
        return Err(PluginError::new(format!("{kind}: tensor is not square")));
    }

    let k = k1;

    let mut values = Vec::with_capacity(n_steps * k * k);

    for h in 0..n_steps {
        for i in 0..k {
            for j in 0..k {
                values.push(tensor[[h, i, j]]);
            }
        }
    }

    let mut entries = vec![
        ("values", PluginValue::float_array(values)),
        ("k", PluginValue::Int(k as i64)),
        ("lags", PluginValue::Int(lags as i64)),
        (
            "names",
            PluginValue::List(names.into_iter().map(PluginValue::Text).collect()),
        ),
    ];

    if let Some(identification) = identification {
        entries.push(("identification", PluginValue::Text(identification)));
    }

    Ok(PluginValue::dict(entries))
}

pub(super) fn handle_arima(
    kind: &str,

    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["p", "d", "q", "P", "D", "Q", "s", "method"])?;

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
        .ok_or_else(|| PluginError::new(format!("{kind}: column name must be a string")))?;

    let get_usize = |key: &str, default: usize| -> Result<usize, PluginError> {
        match options.get(key) {
            None | Some(PluginValue::Nil) => Ok(default),

            Some(PluginValue::Int(value)) if *value >= 0 => Ok(*value as usize),

            Some(PluginValue::Float(value)) if *value >= 0.0 => Ok(*value as usize),

            Some(_) => Err(PluginError::new(format!(
                "{kind}: {key} must be a non-negative integer"
            ))),
        }
    };

    let p = get_usize("p", 1)?;

    let d = get_usize("d", 1)?;

    let q = get_usize("q", 1)?;

    let method = option_string(options, "method")?.unwrap_or_else(|| "hr".to_string());

    let y = Array1::from(column_f64(table, y_name)?);

    let result = if kind == "sarima" {
        let sp = get_usize("P", 0)?;

        let sd = get_usize("D", 0)?;

        let sq = get_usize("Q", 0)?;

        let s = get_usize("s", 12)?;

        if method == "mle" && (sp > 0 || sd > 0 || sq > 0) {
            return Err(PluginError::new(
                "SARIMA MLE is not supported; use method='hr' for seasonal models",
            ));
        }

        if method == "mle" {
            greeners::ARIMA::fit_mle(&y, (p, d, q))
                .map_err(|error| PluginError::new(format!("ARIMA(MLE): {error}")))?
        } else {
            greeners::ARIMA::fit_sarimax(&y, (p, d, q), (sp, sd, sq, s), None)
                .map_err(|error| PluginError::new(format!("SARIMA: {error}")))?
        }
    } else if method == "mle" {
        greeners::ARIMA::fit_mle(&y, (p, d, q))
            .map_err(|error| PluginError::new(format!("ARIMA(MLE): {error}")))?
    } else {
        greeners::ARIMA::fit(&y, (p, d, q))
            .map_err(|error| PluginError::new(format!("ARIMA: {error}")))?
    };

    let mut all_params = Vec::new();

    all_params.push(result.intercept);

    all_params.extend(result.ar_params.iter().copied());

    all_params.extend(result.ma_params.iter().copied());

    all_params.extend(result.seasonal_ar_params.iter().copied());

    all_params.extend(result.seasonal_ma_params.iter().copied());

    if let Some(exog) = &result.exog_params {
        all_params.extend(exog.iter().copied());
    }

    let display = result.to_string();

    let summary = format!(
        "{}(p={},d={},q={}), n={}, logLik={:.4}",
        if kind == "sarima" { "SARIMA" } else { "ARIMA" },
        result.order.p,
        result.order.d,
        result.order.q,
        result.n_obs,
        result.log_likelihood
    );

    let mut model = PluginModel::new("ArimaResult", summary)
        .with_coefficients(
            result.param_names.clone(),
            all_params,
            result.std_errors.to_vec(),
            result.t_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display);

    model.conf_lower = Some(result.conf_lower.to_vec());

    model.conf_upper = Some(result.conf_upper.to_vec());

    model.residuals = Some(result.residuals.to_vec());

    model.fit.insert("sigma2".into(), result.sigma2);

    model.fit.insert("aic".into(), result.aic);

    model.fit.insert("bic".into(), result.bic);

    model.fit.insert("log_lik".into(), result.log_likelihood);

    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model.fit.insert("df_model".into(), result.df_model as f64);

    model.fit.insert("df_resid".into(), result.df_resid as f64);

    model.fit.insert("p".into(), result.order.p as f64);

    model.fit.insert("d".into(), result.order.d as f64);

    model.fit.insert("q".into(), result.order.q as f64);

    let mut fit_entries = vec![
        ("sigma2", PluginValue::Float(result.sigma2)),
        ("aic", PluginValue::Float(result.aic)),
        ("bic", PluginValue::Float(result.bic)),
        ("log_lik", PluginValue::Float(result.log_likelihood)),
        ("n_obs", PluginValue::Int(result.n_obs as i64)),
        ("df_model", PluginValue::Int(result.df_model as i64)),
        ("df_resid", PluginValue::Int(result.df_resid as i64)),
        ("p", PluginValue::Int(result.order.p as i64)),
        ("d", PluginValue::Int(result.order.d as i64)),
        ("q", PluginValue::Int(result.order.q as i64)),
        (
            "method",
            PluginValue::Text(result.estimation_method.clone()),
        ),
    ];

    if let Some(so) = &result.seasonal_order {
        model.fit.insert("seasonal_p".into(), so.p as f64);

        model.fit.insert("seasonal_d".into(), so.d as f64);

        model.fit.insert("seasonal_q".into(), so.q as f64);

        model.fit.insert("seasonal_period".into(), so.s as f64);

        fit_entries.push(("seasonal_p", PluginValue::Int(so.p as i64)));

        fit_entries.push(("seasonal_d", PluginValue::Int(so.d as i64)));

        fit_entries.push(("seasonal_q", PluginValue::Int(so.q as i64)));

        fit_entries.push(("seasonal_period", PluginValue::Int(so.s as i64)));
    }

    model.extras.insert(
        "method".into(),
        PluginValue::Text(result.estimation_method.clone()),
    );

    model
        .extras
        .insert("fit".into(), PluginValue::dict(fit_entries));

    model.extras.insert(
        "_greeners_result".into(),
        PluginValue::Object(PluginObject::new("ArimaResult", result)),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_arima_forecast(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["steps", "alpha"])?;

    let model = match arg(args, 0, "model")? {
        PluginValue::Model(model) => model,

        _ => {
            return Err(PluginError::new(
                "arima_forecast: first argument must be an ARIMA model",
            ))
        }
    };

    let steps = match options.get("steps") {
        Some(PluginValue::Int(value)) => *value as usize,

        Some(PluginValue::Float(value)) => *value as usize,

        None | Some(PluginValue::Nil) => 8,

        _ => return Err(PluginError::new("arima_forecast: steps must be an integer")),
    };

    let alpha = match options.get("alpha") {
        Some(PluginValue::Float(value)) => *value,

        Some(PluginValue::Int(value)) => *value as f64,

        None | Some(PluginValue::Nil) => 0.05,

        _ => return Err(PluginError::new("arima_forecast: alpha must be numeric")),
    };

    let result = match model.extras.get("_greeners_result") {
        Some(PluginValue::Object(object)) => object
            .downcast_ref::<greeners::arima::ArimaResult>()
            .ok_or_else(|| PluginError::new("arima_forecast: invalid model state"))?,

        _ => return Err(PluginError::new("arima_forecast: model has no ARIMA state")),
    };

    let (forecast, lower, upper) = result
        .predict_with_ci(steps, None, alpha)
        .map_err(|error| PluginError::new(format!("forecast: {error}")))?;

    Ok(PluginValue::dict(vec![
        ("forecast", PluginValue::float_array(forecast.to_vec())),
        ("lower", PluginValue::float_array(lower.to_vec())),
        ("upper", PluginValue::float_array(upper.to_vec())),
    ]))
}

pub(super) fn handle_garch(
    kind: &str,

    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["p", "q", "dist"])?;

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
        .ok_or_else(|| PluginError::new(format!("{kind}: column name must be a string")))?;

    let p = match options.get("p") {
        Some(PluginValue::Int(value)) => *value as usize,

        Some(PluginValue::Float(value)) => *value as usize,

        None | Some(PluginValue::Nil) => 1,

        _ => return Err(PluginError::new(format!("{kind}: p must be an integer"))),
    };

    let q = match options.get("q") {
        Some(PluginValue::Int(value)) => *value as usize,

        Some(PluginValue::Float(value)) => *value as usize,

        None | Some(PluginValue::Nil) => 1,

        _ => return Err(PluginError::new(format!("{kind}: q must be an integer"))),
    };

    let use_t_dist = matches!(
        option_string(options, "dist")?.as_deref(),
        Some("t") | Some("studentt") | Some("student_t")
    );

    let y = Array1::from(column_f64(table, y_name)?);

    let result = match (kind, use_t_dist) {
        ("garch", false) => greeners::garch::GARCH::fit(&y, p, q),

        ("garch", true) => greeners::garch::GARCH::fit_t(&y, p, q),

        ("egarch", false) => greeners::garch::EGARCH::fit(&y, p, q),

        ("egarch", true) => greeners::garch::EGARCH::fit_t(&y, p, q),

        ("gjrgarch", false) => greeners::garch::GJRGARCH::fit(&y, p, q),

        ("gjrgarch", true) => greeners::garch::GJRGARCH::fit_t(&y, p, q),

        _ => return Err(PluginError::new(format!("unknown GARCH variant '{kind}'"))),
    }
    .map_err(|error| PluginError::new(format!("{kind}: {error}")))?;

    let display = result.to_string();

    let summary = format!(
        "{}({}, p={}, q={}), n={}",
        result.model_type, result.dist, result.p, result.q, result.n_obs
    );

    let model_type = format!("{:?}", result.model_type);

    let dist = format!("{:?}", result.dist);

    let mut model = PluginModel::new("GarchResult", summary)
        .with_coefficients(
            result.variable_names.clone(),
            result.params.to_vec(),
            result.std_errors.to_vec(),
            result.z_values.to_vec(),
            result.p_values.to_vec(),
        )
        .with_display(display);

    model.conf_lower = Some(result.conf_lower.to_vec());

    model.conf_upper = Some(result.conf_upper.to_vec());

    model.residuals = Some(result.residuals.to_vec());

    model.fit.insert("n_obs".into(), result.n_obs as f64);

    model
        .fit
        .insert("log_likelihood".into(), result.log_likelihood);

    model.fit.insert("log_lik".into(), result.log_likelihood);

    model.fit.insert("aic".into(), result.aic);

    model.fit.insert("bic".into(), result.bic);

    model.fit.insert("p".into(), result.p as f64);

    model.fit.insert("q".into(), result.q as f64);

    model.fit.insert("n_iter".into(), result.n_iter as f64);

    model
        .extras
        .insert("model_type".into(), PluginValue::Text(model_type.clone()));

    model
        .extras
        .insert("dist".into(), PluginValue::Text(dist.clone()));

    model
        .extras
        .insert("converged".into(), PluginValue::Bool(result.converged));

    model.extras.insert(
        "conditional_variance".into(),
        PluginValue::float_array(result.conditional_variance.to_vec()),
    );

    model.extras.insert(
        "standardized_residuals".into(),
        PluginValue::float_array(result.standardized_residuals.to_vec()),
    );

    model.extras.insert(
        "fit".into(),
        PluginValue::dict(vec![
            ("log_lik", PluginValue::Float(result.log_likelihood)),
            ("aic", PluginValue::Float(result.aic)),
            ("bic", PluginValue::Float(result.bic)),
            ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ("n_iter", PluginValue::Int(result.n_iter as i64)),
            ("converged", PluginValue::Bool(result.converged)),
            ("p", PluginValue::Int(result.p as i64)),
            ("q", PluginValue::Int(result.q as i64)),
            ("model_type", PluginValue::Text(model_type)),
            ("dist", PluginValue::Text(dist)),
        ]),
    );

    Ok(PluginValue::Model(model))
}

pub(super) fn handle_garch_forecast(
    args: &[PluginValue],

    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    reject_unknown_options(options, &["steps"])?;

    let model = match arg(args, 0, "model")? {
        PluginValue::Model(model) => model,

        _ => {
            return Err(PluginError::new(
                "garch_forecast: first argument must be a GARCH model",
            ))
        }
    };

    let steps = match options.get("steps") {
        Some(PluginValue::Int(value)) => *value as usize,

        Some(PluginValue::Float(value)) => *value as usize,

        None | Some(PluginValue::Nil) => 10,

        _ => return Err(PluginError::new("garch_forecast: steps must be an integer")),
    };

    let fit_number = |key: &str| -> Result<f64, PluginError> {
        model
            .fit
            .get(key)
            .copied()
            .ok_or_else(|| PluginError::new(format!("garch_forecast: missing fit '{key}'")))
    };

    let text_extra = |key: &str| -> Result<String, PluginError> {
        match model.extras.get(key) {
            Some(PluginValue::Text(text)) => Ok(text.clone()),

            _ => Err(PluginError::new(format!(
                "garch_forecast: missing extra '{key}'"
            ))),
        }
    };

    let model_type = match text_extra("model_type")?.as_str() {
        "GARCH" => greeners::GarchModelType::GARCH,

        "EGARCH" => greeners::GarchModelType::EGARCH,

        "GJRGARCH" => greeners::GarchModelType::GJRGARCH,

        other => {
            return Err(PluginError::new(format!(
                "garch_forecast: unknown model_type '{other}'"
            )))
        }
    };

    let dist = match text_extra("dist")?.as_str() {
        "Normal" => greeners::GarchDist::Normal,

        "StudentT" => greeners::GarchDist::StudentT,

        other => {
            return Err(PluginError::new(format!(
                "garch_forecast: unknown distribution '{other}'"
            )))
        }
    };

    let conditional_variance = match model.extras.get("conditional_variance") {
        Some(value) => plugin_value_f64_vec(value, "conditional_variance")?,

        None => {
            return Err(PluginError::new(
                "garch_forecast: missing conditional_variance",
            ))
        }
    };

    let standardized_residuals = match model.extras.get("standardized_residuals") {
        Some(value) => plugin_value_f64_vec(value, "standardized_residuals")?,

        None => {
            return Err(PluginError::new(
                "garch_forecast: missing standardized_residuals",
            ))
        }
    };

    let params_len = model.estimates.len();

    let nan_vec = || vec![f64::NAN; params_len];

    let result = greeners::garch::GarchResult {
        params: Array1::from(model.estimates.clone()),

        std_errors: Array1::from(model.std_errors.clone()),

        z_values: Array1::from(model.test_values.clone()),

        p_values: Array1::from(model.p_values.clone()),

        conf_lower: Array1::from(model.conf_lower.clone().unwrap_or_else(nan_vec)),

        conf_upper: Array1::from(model.conf_upper.clone().unwrap_or_else(nan_vec)),

        log_likelihood: fit_number("log_likelihood").unwrap_or(0.0),

        aic: fit_number("aic").unwrap_or(0.0),

        bic: fit_number("bic").unwrap_or(0.0),

        n_iter: fit_number("n_iter").unwrap_or(0.0) as usize,

        converged: matches!(model.extras.get("converged"), Some(PluginValue::Bool(true))),

        residuals: Array1::from(model.residuals.clone().unwrap_or_default()),

        conditional_variance: Array1::from(conditional_variance),

        standardized_residuals: Array1::from(standardized_residuals),

        n_obs: fit_number("n_obs")? as usize,

        p: fit_number("p")? as usize,

        q: fit_number("q")? as usize,

        model_type,

        dist,

        variable_names: model.terms.clone(),
    };

    let vol = result.forecast_volatility(steps);

    Ok(PluginValue::float_array(vol.to_vec()))
}
