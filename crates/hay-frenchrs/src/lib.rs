//! In-process Hayashi plugin for Frenchrs.
//!
//! This crate depends on `hay-plugin-api` and `frenchrs` — never on Hayashi
//! internals. The host registers [`FrenchrsPlugin`] with
//! `Interpreter::register_plugin("frenchrs", Box::new(FrenchrsPlugin))`.

use arrow::array::{ArrayRef, Float64Array, StringArray};
use frenchrs::{
    CovarianceType, Markowitz, MarkowitzResult, PortfolioConstraints, PortfolioMechanics,
    PortfolioRisk, RollingCAPM, CAPM,
};
use hay_plugin_api::{Plugin, PluginError, PluginModel, PluginTable, PluginValue};
use ndarray::{Array1, Array2};
use std::collections::BTreeMap;
use std::sync::Arc;

mod walk_forward;

/// Frenchrs in-process plugin.
#[derive(Default)]
pub struct FrenchrsPlugin;

impl FrenchrsPlugin {
    pub fn new() -> Self {
        Self
    }
}

impl Plugin for FrenchrsPlugin {
    fn name(&self) -> &str {
        "frenchrs"
    }

    fn version(&self) -> &str {
        env!("CARGO_PKG_VERSION")
    }

    fn description(&self) -> Option<&str> {
        Some("Frenchrs asset-pricing, Markowitz and portfolio-risk models")
    }

    fn call(&mut self, func_name: &str, args: &[PluginValue]) -> Result<PluginValue, PluginError> {
        match func_name {
            "capm" => handle_capm(args),
            "markowitz_min_variance" => handle_min_variance(args),
            "markowitz_max_sharpe" => handle_max_sharpe(args),
            "markowitz_target_return" => handle_target_return(args),
            "markowitz_efficient_frontier" | "markowitz_frontier" => handle_frontier(args),
            "markowitz_prune_cardinality" => handle_prune_cardinality(args),
            "portfolio_risk" => handle_portfolio_risk(args),
            "portfolio_risk_contributions" => handle_risk_contributions(args),
            "rolling_capm_expected_returns" => handle_rolling_capm_expected_returns(args),
            "walk_forward_markowitz" => walk_forward::handle_walk_forward_markowitz(args),
            "portfolio_sort" => handle_portfolio_sort(args),
            "double_sort" => handle_double_sort(args),
            other => Err(PluginError::new(format!("unknown function '{other}'"))),
        }
    }

    fn call_with_options(
        &mut self,
        func_name: &str,
        args: &[PluginValue],
        options: &BTreeMap<String, PluginValue>,
    ) -> Result<PluginValue, PluginError> {
        if options.is_empty() {
            return self.call(func_name, args);
        }
        let mut args = args.to_vec();
        match func_name {
            "capm" => {
                apply_string_option(&mut args, 3, options, &["cov", "cov_type"])?;
            }
            "markowitz_min_variance" => apply_constraint_options(&mut args, 1, 1, options)?,
            "markowitz_max_sharpe" => apply_constraint_options(&mut args, 3, 3, options)?,
            "markowitz_target_return" => apply_constraint_options(&mut args, 4, 4, options)?,
            "markowitz_efficient_frontier" | "markowitz_frontier" => {
                apply_constraint_options(&mut args, 4, 4, options)?
            }
            "markowitz_prune_cardinality" => {
                reject_unknown_options(
                    options,
                    &["max_positions", "tracking_error_target", "te_target"],
                )?;
                if let Some(value) = options.get("max_positions") {
                    set_arg(&mut args, 2, value.clone());
                }
                if let Some(value) = options
                    .get("tracking_error_target")
                    .or_else(|| options.get("te_target"))
                {
                    set_arg(&mut args, 3, value.clone());
                }
            }
            "portfolio_risk" => {
                reject_unknown_options(options, &["confidence", "confidence_level"])?;
                if let Some(value) = options
                    .get("confidence_level")
                    .or_else(|| options.get("confidence"))
                {
                    set_arg(&mut args, 3, value.clone());
                }
            }
            "portfolio_risk_contributions" => {
                reject_unknown_options(options, &[])?;
            }
            _ => return self.call(func_name, &args),
        }
        self.call(func_name, &args)
    }
}

fn arg<'a>(
    args: &'a [PluginValue],
    index: usize,
    name: &str,
) -> Result<&'a PluginValue, PluginError> {
    args.get(index)
        .ok_or_else(|| PluginError::new(format!("missing argument '{name}'")))
}

fn numeric_vec(value: &PluginValue, what: &str) -> Result<Vec<f64>, PluginError> {
    if let PluginValue::Dict(map) = value {
        if let Some(inner) = map.get("values") {
            return numeric_vec(inner, what);
        }
    }
    value
        .to_f64_vec()
        .map_err(|error| PluginError::new(format!("{what}: {error}")))
}

fn numeric_matrix(
    value: &PluginValue,
    what: &str,
) -> Result<(Vec<String>, Array2<f64>), PluginError> {
    let columns = match value {
        PluginValue::Table(table) => table
            .to_f64_columns()
            .map_err(|error| PluginError::new(format!("{what}: {error}")))?,
        PluginValue::List(items) => {
            if items.is_empty() {
                return Err(PluginError::new(format!("{what}: empty matrix")));
            }
            let mut cols = Vec::with_capacity(items.len());
            for (index, item) in items.iter().enumerate() {
                cols.push((format!("col{}", index + 1), numeric_vec(item, what)?));
            }
            cols
        }
        _ => {
            return Err(PluginError::new(format!(
                "{what}: expected a numeric table or list of numeric columns"
            )))
        }
    };
    if columns.is_empty() {
        return Err(PluginError::new(format!("{what}: empty matrix")));
    }
    let rows = columns[0].1.len();
    if columns.iter().any(|(_, col)| col.len() != rows) {
        return Err(PluginError::new(format!(
            "{what}: all columns must have the same length"
        )));
    }
    let names = columns.iter().map(|(name, _)| name.clone()).collect();
    let cols = columns.len();
    let mut data = Vec::with_capacity(rows * cols);
    for row in 0..rows {
        for (_, column) in &columns {
            data.push(column[row]);
        }
    }
    let matrix = Array2::from_shape_vec((rows, cols), data)
        .map_err(|error| PluginError::new(format!("{what}: {error}")))?;
    Ok((names, matrix))
}

fn default_asset_names(n: usize) -> Vec<String> {
    (1..=n).map(|index| format!("Asset{index}")).collect()
}

fn parse_constraints(
    args: &[PluginValue],
    index: usize,
    n_assets: usize,
) -> Result<PortfolioConstraints, PluginError> {
    let Some(value) = args.get(index) else {
        return Ok(PortfolioConstraints::long_only(n_assets));
    };
    match value {
        PluginValue::Nil => Ok(PortfolioConstraints::long_only(n_assets)),
        PluginValue::Array(_) => {
            let upper = numeric_vec(value, "constraints")?;
            if upper.len() != n_assets {
                return Err(PluginError::new(format!(
                    "upper bounds has {} elements but covariance has {} assets",
                    upper.len(),
                    n_assets
                )));
            }
            PortfolioConstraints::with_upper_bounds(Array1::from_vec(upper))
                .map_err(|error| PluginError::new(format!("invalid constraints: {error}")))
        }
        PluginValue::List(items) if items.iter().all(|item| item.as_f64().is_some()) => {
            let upper = numeric_vec(value, "constraints")?;
            if upper.len() != n_assets {
                return Err(PluginError::new(format!(
                    "upper bounds has {} elements but covariance has {} assets",
                    upper.len(),
                    n_assets
                )));
            }
            PortfolioConstraints::with_upper_bounds(Array1::from_vec(upper))
                .map_err(|error| PluginError::new(format!("invalid constraints: {error}")))
        }
        PluginValue::Dict(map) => {
            let get = |keys: &[&str]| keys.iter().find_map(|key| map.get(*key));
            let lower = match get(&["lower_bounds", "lower"]) {
                Some(value) => numeric_vec(value, "lower bounds")?,
                None => match get(&["min_weight"]) {
                    Some(value) => {
                        let min_weight = value.as_f64().ok_or_else(|| {
                            PluginError::new("constraints.min_weight must be a number")
                        })?;
                        vec![min_weight; n_assets]
                    }
                    None => vec![0.0; n_assets],
                },
            };
            let upper = match get(&["upper_bounds", "upper"]) {
                Some(value) => numeric_vec(value, "upper bounds")?,
                None => match get(&["max_weight"]) {
                    Some(value) => {
                        let max_weight = value.as_f64().ok_or_else(|| {
                            PluginError::new("constraints.max_weight must be a number")
                        })?;
                        vec![max_weight; n_assets]
                    }
                    None => vec![1.0; n_assets],
                },
            };
            let budget = match get(&["budget"]) {
                Some(value) => value
                    .as_f64()
                    .ok_or_else(|| PluginError::new("constraints.budget must be a number"))?,
                None => 1.0,
            };
            if lower.len() != n_assets || upper.len() != n_assets {
                return Err(PluginError::new(format!(
                    "constraints bounds must have {n_assets} elements"
                )));
            }
            PortfolioConstraints::with_bounds(
                Array1::from_vec(lower),
                Array1::from_vec(upper),
                budget,
            )
            .map_err(|error| PluginError::new(format!("invalid constraints: {error}")))
        }
        _ => Err(PluginError::new(
            "constraints must be a dict, numeric array/list of upper bounds, or nil",
        )),
    }
}

fn parse_cov_type(value: Option<&PluginValue>) -> Result<CovarianceType, PluginError> {
    let Some(value) = value else {
        return Ok(CovarianceType::HC3);
    };
    if matches!(value, PluginValue::Nil) {
        return Ok(CovarianceType::HC3);
    }
    let text = value
        .as_str()
        .ok_or_else(|| PluginError::new("cov_type must be a string"))?
        .to_lowercase();
    match text.replace(['_', '-', ' '], "").as_str() {
        "ols" | "nonrobust" | "none" | "classical" | "" => Ok(CovarianceType::NonRobust),
        "hc1" => Ok(CovarianceType::HC1),
        "hc2" => Ok(CovarianceType::HC2),
        "hc3" => Ok(CovarianceType::HC3),
        "hc4" => Ok(CovarianceType::HC4),
        other => Err(PluginError::new(format!(
            "unsupported covariance type '{other}' (use ols/nonrobust or HC1-HC4)"
        ))),
    }
}

fn opt_number(value: Option<f64>) -> PluginValue {
    match value {
        Some(number) if number.is_finite() => PluginValue::Float(number),
        _ => PluginValue::Nil,
    }
}

fn weights_table(names: &[String], weights: &Array1<f64>) -> Result<PluginTable, PluginError> {
    let asset_col = Arc::new(StringArray::from(names.to_vec())) as ArrayRef;
    let weight_vals: Vec<f64> = weights.iter().copied().collect();
    let weight_col = Arc::new(Float64Array::from(weight_vals)) as ArrayRef;
    PluginTable::try_new(vec![
        ("asset".to_string(), asset_col),
        ("weight".to_string(), weight_col),
    ])
    .map_err(|error| PluginError::new(error.to_string()))
}

fn markowitz_result_value(
    method: &str,
    result: &MarkowitzResult,
    names: &[String],
) -> Result<PluginValue, PluginError> {
    let table = weights_table(names, &result.weights)?;
    Ok(PluginValue::dict(vec![
        ("model", PluginValue::Text("Markowitz".into())),
        ("method", PluginValue::Text(method.into())),
        ("weights", PluginValue::float_array(result.weights.to_vec())),
        ("expected_return", opt_number(result.expected_return)),
        ("variance", PluginValue::Float(result.variance)),
        ("volatility", PluginValue::Float(result.volatility)),
        ("sharpe_ratio", opt_number(result.sharpe_ratio)),
        ("target_return", opt_number(result.target_return)),
        ("n_assets", PluginValue::Int(result.n_assets as i64)),
        ("iterations", PluginValue::Int(result.iterations as i64)),
        ("converged", PluginValue::Bool(result.converged)),
        ("table", PluginValue::Table(table)),
    ]))
}

fn handle_capm(args: &[PluginValue]) -> Result<PluginValue, PluginError> {
    let asset = Array1::from_vec(numeric_vec(
        arg(args, 0, "asset_returns")?,
        "asset_returns",
    )?);
    let market = Array1::from_vec(numeric_vec(
        arg(args, 1, "market_returns")?,
        "market_returns",
    )?);
    let rf = arg(args, 2, "risk_free_rate")?
        .as_f64()
        .ok_or_else(|| PluginError::new("risk_free_rate must be a number"))?;
    let cov_type = parse_cov_type(args.get(3))?;
    let result = CAPM::fit(&asset, &market, rf, cov_type)
        .map_err(|error| PluginError::new(format!("CAPM failed: {error}")))?;
    let model = PluginModel::new(
        "CAPM",
        format!(
            "CAPM(alpha={:.6}, beta={:.6}, R2={:.4})",
            result.alpha, result.beta, result.r_squared
        ),
    )
    .with_coefficients(
        vec!["alpha".into(), "beta".into()],
        vec![result.alpha, result.beta],
        vec![result.alpha_se, result.beta_se],
        vec![result.alpha_tstat, result.beta_tstat],
        vec![result.alpha_pvalue, result.beta_pvalue],
    )
    .with_fit("r_squared", result.r_squared)
    .with_fit("adj_r_squared", result.adj_r_squared)
    .with_fit("n_obs", result.n_obs as f64)
    .with_fit("sharpe_ratio", result.sharpe_ratio)
    .with_fit("tracking_error", result.tracking_error);
    let mut model = model;
    model.conf_lower = Some(vec![result.alpha_conf_lower, result.beta_conf_lower]);
    model.conf_upper = Some(vec![result.alpha_conf_upper, result.beta_conf_upper]);
    model.residuals = Some(result.residuals.to_vec());
    model.fitted_values = Some(result.fitted_values.to_vec());
    Ok(PluginValue::Model(model))
}

fn handle_min_variance(args: &[PluginValue]) -> Result<PluginValue, PluginError> {
    let (names, cov) = numeric_matrix(arg(args, 0, "covariance")?, "covariance")?;
    let constraints = parse_constraints(args, 1, cov.nrows())?;
    let result = Markowitz::min_variance_with_constraints(&cov, &constraints)
        .map_err(|error| PluginError::new(format!("Markowitz min variance failed: {error}")))?;
    let names = if names.len() == result.n_assets {
        names
    } else {
        default_asset_names(result.n_assets)
    };
    markowitz_result_value("min_variance", &result, &names)
}

fn handle_max_sharpe(args: &[PluginValue]) -> Result<PluginValue, PluginError> {
    let mu = Array1::from_vec(numeric_vec(
        arg(args, 0, "expected_returns")?,
        "expected_returns",
    )?);
    let (names, cov) = numeric_matrix(arg(args, 1, "covariance")?, "covariance")?;
    let rf = arg(args, 2, "risk_free_rate")?
        .as_f64()
        .ok_or_else(|| PluginError::new("risk_free_rate must be a number"))?;
    if mu.len() != cov.nrows() {
        return Err(PluginError::new(format!(
            "expected_returns has {} elements but covariance has {} assets",
            mu.len(),
            cov.nrows()
        )));
    }
    let constraints = parse_constraints(args, 3, cov.nrows())?;
    let result = Markowitz::max_sharpe_with_constraints(&mu, &cov, rf, &constraints)
        .map_err(|error| PluginError::new(format!("Markowitz max Sharpe failed: {error}")))?;
    let names = if names.len() == result.n_assets {
        names
    } else {
        default_asset_names(result.n_assets)
    };
    markowitz_result_value("max_sharpe", &result, &names)
}

fn handle_target_return(args: &[PluginValue]) -> Result<PluginValue, PluginError> {
    let mu = Array1::from_vec(numeric_vec(
        arg(args, 0, "expected_returns")?,
        "expected_returns",
    )?);
    let (names, cov) = numeric_matrix(arg(args, 1, "covariance")?, "covariance")?;
    let target = arg(args, 2, "target_return")?
        .as_f64()
        .ok_or_else(|| PluginError::new("target_return must be a number"))?;
    let rf = arg(args, 3, "risk_free_rate")?
        .as_f64()
        .ok_or_else(|| PluginError::new("risk_free_rate must be a number"))?;
    if mu.len() != cov.nrows() {
        return Err(PluginError::new(format!(
            "expected_returns has {} elements but covariance has {} assets",
            mu.len(),
            cov.nrows()
        )));
    }
    let constraints = parse_constraints(args, 4, cov.nrows())?;
    let result = Markowitz::target_return_with_constraints(&mu, &cov, target, rf, &constraints)
        .map_err(|error| PluginError::new(format!("Markowitz target return failed: {error}")))?;
    let names = if names.len() == result.n_assets {
        names
    } else {
        default_asset_names(result.n_assets)
    };
    markowitz_result_value("target_return", &result, &names)
}

fn handle_frontier(args: &[PluginValue]) -> Result<PluginValue, PluginError> {
    let mu = Array1::from_vec(numeric_vec(
        arg(args, 0, "expected_returns")?,
        "expected_returns",
    )?);
    let (names, cov) = numeric_matrix(arg(args, 1, "covariance")?, "covariance")?;
    let rf = arg(args, 2, "risk_free_rate")?
        .as_f64()
        .ok_or_else(|| PluginError::new("risk_free_rate must be a number"))?;
    let n_points = arg(args, 3, "n_points")?
        .as_i64()
        .ok_or_else(|| PluginError::new("n_points must be an integer"))?;
    if n_points < 0 {
        return Err(PluginError::new("n_points must be non-negative"));
    }
    let n_points = n_points as usize;
    if mu.len() != cov.nrows() {
        return Err(PluginError::new(format!(
            "expected_returns has {} elements but covariance has {} assets",
            mu.len(),
            cov.nrows()
        )));
    }
    let constraints = parse_constraints(args, 4, cov.nrows())?;
    let frontier =
        Markowitz::efficient_frontier_with_constraints(&mu, &cov, rf, n_points, &constraints)
            .map_err(|error| {
                PluginError::new(format!("Markowitz efficient frontier failed: {error}"))
            })?;
    let names = if names.len() == cov.nrows() && names.first().map(String::as_str) != Some("col1") {
        names
    } else {
        default_asset_names(cov.nrows())
    };
    let mut portfolios = Vec::with_capacity(frontier.len());
    let mut weights_columns: Vec<(String, ArrayRef)> = vec![(
        "asset".to_string(),
        Arc::new(StringArray::from(names)) as ArrayRef,
    )];
    let mut all_converged = true;
    for (index, result) in frontier.iter().enumerate() {
        portfolios.push(PluginValue::dict(vec![
            ("weights", PluginValue::float_array(result.weights.to_vec())),
            ("expected_return", opt_number(result.expected_return)),
            ("variance", PluginValue::Float(result.variance)),
            ("volatility", PluginValue::Float(result.volatility)),
            ("sharpe_ratio", opt_number(result.sharpe_ratio)),
            ("target_return", opt_number(result.target_return)),
            ("iterations", PluginValue::Int(result.iterations as i64)),
            ("converged", PluginValue::Bool(result.converged)),
        ]));
        weights_columns.push((
            format!("point_{}", index + 1),
            Arc::new(Float64Array::from(result.weights.to_vec())) as ArrayRef,
        ));
        all_converged = all_converged && result.converged;
    }
    let n = frontier.len();
    let summary_table = PluginTable::try_new(vec![
        (
            "point".to_string(),
            Arc::new(Float64Array::from(
                (1..=n).map(|index| index as f64).collect::<Vec<_>>(),
            )) as ArrayRef,
        ),
        (
            "target_return".to_string(),
            Arc::new(Float64Array::from(
                frontier
                    .iter()
                    .map(|result| result.target_return.unwrap_or(f64::NAN))
                    .collect::<Vec<_>>(),
            )) as ArrayRef,
        ),
        (
            "expected_return".to_string(),
            Arc::new(Float64Array::from(
                frontier
                    .iter()
                    .map(|result| result.expected_return.unwrap_or(f64::NAN))
                    .collect::<Vec<_>>(),
            )) as ArrayRef,
        ),
        (
            "volatility".to_string(),
            Arc::new(Float64Array::from(
                frontier
                    .iter()
                    .map(|result| result.volatility)
                    .collect::<Vec<_>>(),
            )) as ArrayRef,
        ),
        (
            "variance".to_string(),
            Arc::new(Float64Array::from(
                frontier
                    .iter()
                    .map(|result| result.variance)
                    .collect::<Vec<_>>(),
            )) as ArrayRef,
        ),
        (
            "sharpe_ratio".to_string(),
            Arc::new(Float64Array::from(
                frontier
                    .iter()
                    .map(|result| result.sharpe_ratio.unwrap_or(f64::NAN))
                    .collect::<Vec<_>>(),
            )) as ArrayRef,
        ),
    ])
    .map_err(|error| PluginError::new(error.to_string()))?;
    let weights_table = PluginTable::try_new(weights_columns)
        .map_err(|error| PluginError::new(error.to_string()))?;
    Ok(PluginValue::dict(vec![
        ("model", PluginValue::Text("Markowitz".into())),
        ("method", PluginValue::Text("efficient_frontier".into())),
        ("n_assets", PluginValue::Int(cov.nrows() as i64)),
        ("n_points", PluginValue::Int(n as i64)),
        ("risk_free_rate", PluginValue::Float(rf)),
        ("converged", PluginValue::Bool(all_converged)),
        ("portfolios", PluginValue::List(portfolios)),
        ("table", PluginValue::Table(summary_table)),
        ("weights_table", PluginValue::Table(weights_table)),
    ]))
}

fn handle_prune_cardinality(args: &[PluginValue]) -> Result<PluginValue, PluginError> {
    let weights = Array1::from_vec(numeric_vec(arg(args, 0, "weights")?, "weights")?);
    let (names, cov) = numeric_matrix(arg(args, 1, "covariance")?, "covariance")?;
    let max_positions = arg(args, 2, "max_positions")?
        .as_i64()
        .ok_or_else(|| PluginError::new("max_positions must be an integer"))?;
    if max_positions < 0 {
        return Err(PluginError::new("max_positions must be non-negative"));
    }
    let max_positions = max_positions as usize;
    let te_target = arg(args, 3, "tracking_error_target")?
        .as_f64()
        .ok_or_else(|| PluginError::new("tracking_error_target must be a number"))?;
    if weights.len() != cov.nrows() {
        return Err(PluginError::new(format!(
            "weights has {} elements but covariance has {} assets",
            weights.len(),
            cov.nrows()
        )));
    }
    let result = Markowitz::prune_by_tracking_error(&weights, &cov, max_positions, te_target)
        .map_err(|error| {
            PluginError::new(format!("Markowitz cardinality pruning failed: {error}"))
        })?;
    let names = if names.len() == result.n_assets {
        names
    } else {
        default_asset_names(result.n_assets)
    };
    let table = weights_table(&names, &result.weights)?;
    Ok(PluginValue::dict(vec![
        ("model", PluginValue::Text("Markowitz".into())),
        ("method", PluginValue::Text("cardinality_prune".into())),
        ("n_assets", PluginValue::Int(result.n_assets as i64)),
        ("n_positions", PluginValue::Int(result.n_positions as i64)),
        (
            "max_positions",
            PluginValue::Int(result.max_positions as i64),
        ),
        ("tracking_error", PluginValue::Float(result.tracking_error)),
        (
            "tracking_error_target",
            PluginValue::Float(result.tracking_error_target),
        ),
        ("threshold", PluginValue::Float(result.threshold)),
        ("meets_target", PluginValue::Bool(result.meets_target)),
        ("used_fallback", PluginValue::Bool(result.used_fallback)),
        ("weights", PluginValue::float_array(result.weights.to_vec())),
        ("table", PluginValue::Table(table)),
    ]))
}

fn handle_portfolio_risk(args: &[PluginValue]) -> Result<PluginValue, PluginError> {
    let returns = Array1::from_vec(numeric_vec(arg(args, 0, "returns")?, "returns")?);
    let rf = arg(args, 1, "risk_free_rate")?
        .as_f64()
        .ok_or_else(|| PluginError::new("risk_free_rate must be a number"))?;
    let periods = arg(args, 2, "periods_per_year")?
        .as_f64()
        .ok_or_else(|| PluginError::new("periods_per_year must be a number"))?;
    let confidence = match args.get(3) {
        None | Some(PluginValue::Nil) => 0.95,
        Some(value) => value
            .as_f64()
            .ok_or_else(|| PluginError::new("confidence_level must be a number"))?,
    };
    let result = PortfolioRisk::from_returns(&returns, rf, periods, confidence)
        .map_err(|error| PluginError::new(format!("Portfolio risk failed: {error}")))?;
    let metric_names = vec![
        "mean_return",
        "annualized_return",
        "variance",
        "volatility",
        "sharpe_ratio",
        "var",
        "cvar",
        "max_drawdown",
    ];
    let metric_values = vec![
        result.mean_return,
        result.annualized_return,
        result.variance,
        result.volatility,
        result.sharpe_ratio,
        result.var,
        result.cvar,
        result.max_drawdown,
    ];
    let table = PluginTable::try_new(vec![
        (
            "metric".to_string(),
            Arc::new(StringArray::from(metric_names)) as ArrayRef,
        ),
        (
            "value".to_string(),
            Arc::new(Float64Array::from(metric_values)) as ArrayRef,
        ),
    ])
    .map_err(|error| PluginError::new(error.to_string()))?;
    Ok(PluginValue::dict(vec![
        ("model", PluginValue::Text("PortfolioRisk".into())),
        ("method", PluginValue::Text("from_returns".into())),
        ("n_obs", PluginValue::Int(result.n_obs as i64)),
        (
            "periods_per_year",
            PluginValue::Float(result.periods_per_year),
        ),
        ("risk_free_rate", PluginValue::Float(result.risk_free_rate)),
        (
            "confidence_level",
            PluginValue::Float(result.confidence_level),
        ),
        ("mean_return", PluginValue::Float(result.mean_return)),
        (
            "annualized_return",
            PluginValue::Float(result.annualized_return),
        ),
        ("variance", PluginValue::Float(result.variance)),
        ("volatility", PluginValue::Float(result.volatility)),
        ("sharpe_ratio", PluginValue::Float(result.sharpe_ratio)),
        ("var", PluginValue::Float(result.var)),
        ("cvar", PluginValue::Float(result.cvar)),
        ("max_drawdown", PluginValue::Float(result.max_drawdown)),
        ("table", PluginValue::Table(table)),
    ]))
}

fn handle_risk_contributions(args: &[PluginValue]) -> Result<PluginValue, PluginError> {
    let weights = Array1::from_vec(numeric_vec(arg(args, 0, "weights")?, "weights")?);
    let (names, cov) = numeric_matrix(arg(args, 1, "covariance")?, "covariance")?;
    if weights.len() != cov.nrows() {
        return Err(PluginError::new(format!(
            "weights has {} elements but covariance has {} assets",
            weights.len(),
            cov.nrows()
        )));
    }
    let contributions = PortfolioRisk::risk_contributions(&weights, &cov).map_err(|error| {
        PluginError::new(format!("Portfolio risk contributions failed: {error}"))
    })?;
    let names = if names.len() == weights.len() {
        names
    } else {
        default_asset_names(weights.len())
    };
    let table = PluginTable::try_new(vec![
        (
            "asset".to_string(),
            Arc::new(StringArray::from(names)) as ArrayRef,
        ),
        (
            "risk_contribution".to_string(),
            Arc::new(Float64Array::from(
                contributions.iter().copied().collect::<Vec<_>>(),
            )) as ArrayRef,
        ),
    ])
    .map_err(|error| PluginError::new(error.to_string()))?;
    Ok(PluginValue::dict(vec![
        ("model", PluginValue::Text("PortfolioRisk".into())),
        ("method", PluginValue::Text("risk_contributions".into())),
        ("n_assets", PluginValue::Int(weights.len() as i64)),
        ("weights", PluginValue::float_array(weights.to_vec())),
        (
            "risk_contributions",
            PluginValue::float_array(contributions.iter().copied().collect()),
        ),
        ("sum", PluginValue::Float(contributions.sum())),
        ("table", PluginValue::Table(table)),
    ]))
}

const CONSTRAINT_KEYS: [&str; 7] = [
    "lower_bounds",
    "lower",
    "upper_bounds",
    "upper",
    "budget",
    "min_weight",
    "max_weight",
];

fn set_arg(args: &mut Vec<PluginValue>, index: usize, value: PluginValue) {
    while args.len() <= index {
        args.push(PluginValue::Nil);
    }
    args[index] = value;
}

fn reject_unknown_options(
    options: &BTreeMap<String, PluginValue>,
    allowed: &[&str],
) -> Result<(), PluginError> {
    for key in options.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(PluginError::new(format!("unknown option '{key}'")));
        }
    }
    Ok(())
}

fn apply_string_option(
    args: &mut Vec<PluginValue>,
    index: usize,
    options: &BTreeMap<String, PluginValue>,
    keys: &[&str],
) -> Result<(), PluginError> {
    reject_unknown_options(options, keys)?;
    if let Some(value) = keys.iter().find_map(|key| options.get(*key)) {
        set_arg(args, index, value.clone());
    }
    Ok(())
}

fn apply_constraint_options(
    args: &mut Vec<PluginValue>,
    base_len: usize,
    constraints_index: usize,
    options: &BTreeMap<String, PluginValue>,
) -> Result<(), PluginError> {
    reject_unknown_options(options, &CONSTRAINT_KEYS)?;
    let mut constraint_map = BTreeMap::new();
    for key in CONSTRAINT_KEYS {
        if let Some(value) = options.get(key) {
            constraint_map.insert(key.to_string(), value.clone());
        }
    }
    if !constraint_map.is_empty() {
        args.truncate(base_len);
        set_arg(args, constraints_index, PluginValue::Dict(constraint_map));
    }
    Ok(())
}

/// Rolling CAPM expected returns for a panel of asset return series.
///
/// Args:
/// 0. data: table or list of asset return columns (n_assets x n_obs)
/// 1. benchmark: market return series
/// 2. risk_free: risk-free return series (same length as data)
/// 3. window_start: first observation index of the rolling window
/// 4. window_len: number of observations in the rolling window
/// 5. rf_form: risk-free rate used in the CAPM formula (per period)
/// 6. erp: annual equity risk premium (returned in same per-period units)
/// 7. mode: "capm" or "historical"
fn handle_rolling_capm_expected_returns(args: &[PluginValue]) -> Result<PluginValue, PluginError> {
    let data = match arg(args, 0, "data")? {
        PluginValue::Table(table) => table
            .to_f64_columns()
            .map_err(|e| PluginError::new(format!("data: {e}")))?
            .into_iter()
            .map(|(_, values)| values)
            .collect::<Vec<_>>(),
        PluginValue::List(items) => items
            .iter()
            .map(|item| numeric_vec(item, "data"))
            .collect::<Result<Vec<_>, _>>()?,
        _ => {
            return Err(PluginError::new(
                "rolling_capm_expected_returns: data must be a table or list of columns",
            ))
        }
    };
    if data.is_empty() {
        return Err(PluginError::new(
            "rolling_capm_expected_returns: empty data",
        ));
    }
    let benchmark = numeric_vec(arg(args, 1, "benchmark")?, "benchmark")?;
    let risk_free = numeric_vec(arg(args, 2, "risk_free")?, "risk_free")?;
    let window_start = arg(args, 3, "window_start")?
        .as_i64()
        .ok_or_else(|| {
            PluginError::new("rolling_capm_expected_returns: window_start must be integer")
        })?
        .max(0) as usize;
    let window_len = arg(args, 4, "window_len")?
        .as_i64()
        .ok_or_else(|| {
            PluginError::new("rolling_capm_expected_returns: window_len must be integer")
        })?
        .max(0) as usize;
    let rf_form = arg(args, 5, "rf_form")?.as_f64().ok_or_else(|| {
        PluginError::new("rolling_capm_expected_returns: rf_form must be numeric")
    })?;
    let erp = arg(args, 6, "erp")?
        .as_f64()
        .ok_or_else(|| PluginError::new("rolling_capm_expected_returns: erp must be numeric"))?;
    let mode = arg(args, 7, "mode")?
        .as_str()
        .ok_or_else(|| PluginError::new("rolling_capm_expected_returns: mode must be text"))?
        .to_lowercase();
    let n_obs = data[0].len();
    if data.iter().any(|column| column.len() != n_obs)
        || benchmark.len() != n_obs
        || risk_free.len() != n_obs
    {
        return Err(PluginError::new(
            "rolling_capm_expected_returns: all series must have the same length",
        ));
    }
    if window_len == 0 || window_start + window_len > n_obs {
        return Err(PluginError::new(format!(
            "rolling_capm_expected_returns: invalid window start={window_start} len={window_len} for n_obs={n_obs}"
        )));
    }
    let mut expected = Vec::with_capacity(data.len());
    if mode == "capm" {
        let panel = Array2::from_shape_fn((n_obs, data.len()), |(t, asset)| data[asset][t]);
        let market_arr = Array1::from(benchmark.clone());
        let rf_arr = Array1::from(risk_free.clone());
        let mu = RollingCAPM::expected_returns(
            &panel,
            &market_arr,
            &rf_arr,
            window_start,
            window_len,
            rf_form,
            erp,
        )
        .map_err(|e| PluginError::new(format!("rolling CAPM failed: {e}")))?;
        expected.extend(mu.iter().copied());
    } else if mode == "historical" {
        for asset in &data {
            let sum: f64 = asset[window_start..window_start + window_len].iter().sum();
            expected.push((sum / window_len as f64) * 252.0);
        }
    } else {
        return Err(PluginError::new(format!(
            "rolling_capm_expected_returns: unknown mode '{mode}' (use capm or historical)"
        )));
    }
    Ok(PluginValue::float_array(expected))
}

fn t_pvalue_two(t: f64, df: f64) -> f64 {
    use statrs::distribution::{ContinuousCDF, StudentsT};
    if !t.is_finite() || df <= 0.0 || !df.is_finite() {
        return f64::NAN;
    }
    match StudentsT::new(0.0, 1.0, df) {
        Ok(dist) => (2.0 * (1.0 - dist.cdf(t.abs()))).clamp(0.0, 1.0),
        Err(_) => f64::NAN,
    }
}

fn nan_last_cmp(a: f64, b: f64) -> std::cmp::Ordering {
    match (a.is_nan(), b.is_nan()) {
        (false, false) => a.partial_cmp(&b).unwrap_or(std::cmp::Ordering::Equal),
        (true, false) => std::cmp::Ordering::Greater,
        (false, true) => std::cmp::Ordering::Less,
        (true, true) => std::cmp::Ordering::Equal,
    }
}

fn named_matrix_table(arr: &Array2<f64>, names: &[String]) -> Result<PluginTable, PluginError> {
    let mut columns: Vec<(String, ArrayRef)> = Vec::with_capacity(names.len());
    for (j, name) in names.iter().enumerate() {
        let values: Vec<f64> = arr.column(j).iter().copied().collect();
        columns.push((
            name.clone(),
            Arc::new(Float64Array::from(values)) as ArrayRef,
        ));
    }
    PluginTable::try_new(columns).map_err(|error| PluginError::new(error.to_string()))
}

fn opt_str(args: &[PluginValue], index: usize, name: &str) -> Result<String, PluginError> {
    Ok(arg(args, index, name)?
        .as_str()
        .ok_or_else(|| PluginError::new(format!("{name} must be a string")))?
        .to_string())
}

fn handle_portfolio_sort(args: &[PluginValue]) -> Result<PluginValue, PluginError> {
    let ret_col = numeric_vec(arg(args, 0, "returns")?, "returns")?;
    let sort_col = numeric_vec(arg(args, 1, "sort")?, "sort")?;
    let n_ports = arg(args, 2, "n")?
        .as_i64()
        .ok_or_else(|| PluginError::new("portfolio_sort: n must be integer"))?
        .max(2) as usize;
    let ret_name = opt_str(args, 3, "ret_name")?;
    let sort_name = opt_str(args, 4, "sort_name")?;
    if ret_col.len() != sort_col.len() {
        return Err(PluginError::new(
            "portfolio_sort: return and sort columns must have the same length",
        ));
    }
    let mut pairs: Vec<(f64, f64)> = sort_col
        .iter()
        .zip(ret_col.iter())
        .filter(|(s, r)| s.is_finite() && r.is_finite())
        .map(|(&s, &r)| (s, r))
        .collect();
    pairs.sort_by(|a, b| nan_last_cmp(a.0, b.0));
    let n_valid = pairs.len();
    let per_port = n_valid / n_ports;
    if per_port < 1 {
        return Err(PluginError::new(format!(
            "portsort: {n_valid} valid obs insufficient for {n_ports} portfolios"
        )));
    }
    struct PortStats {
        mean: f64,
        se: f64,
        n: usize,
    }
    let mut ports = Vec::new();
    for p in 0..n_ports {
        let start = p * per_port;
        let end = if p == n_ports - 1 {
            n_valid
        } else {
            (p + 1) * per_port
        };
        let rets: Vec<f64> = pairs[start..end].iter().map(|(_, r)| *r).collect();
        let n = rets.len();
        let mean = rets.iter().sum::<f64>() / n as f64;
        let var = rets.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / (n as f64 - 1.0).max(1.0);
        let se = (var / n as f64).sqrt();
        ports.push(PortStats { mean, se, n });
    }
    let hl_mean = ports.last().unwrap().mean - ports[0].mean;
    let hl_se = (ports.last().unwrap().se.powi(2) + ports[0].se.powi(2)).sqrt();
    let hl_t = if hl_se > 1e-15 {
        hl_mean / hl_se
    } else {
        f64::NAN
    };
    let hl_p = t_pvalue_two(hl_t, (ports.last().unwrap().n + ports[0].n - 2) as f64);
    let thick = "═".repeat(60);
    let thin = "─".repeat(60);
    let mut display = String::new();
    display.push_str(&format!("\n{thick}\n"));
    display.push_str(&format!(
        "{:^60}\n",
        format!(" Portfolio Sort: {ret_name} by {sort_name} ({n_ports} groups) ")
    ));
    display.push_str(&format!("{thin}\n"));
    display.push_str(&format!(
        "{:<12} {:>8} {:>12} {:>10} {:>10}\n",
        "Portfolio", "N", "Mean", "SE", "t"
    ));
    display.push_str(&format!("{thin}\n"));
    for (i, ps) in ports.iter().enumerate() {
        let t = if ps.se > 1e-15 {
            ps.mean / ps.se
        } else {
            f64::NAN
        };
        let label = if i == 0 {
            "Low".to_string()
        } else if i == n_ports - 1 {
            "High".to_string()
        } else {
            format!("P{}", i + 1)
        };
        display.push_str(&format!(
            "{:<12} {:>8} {:>12.4} {:>10.4} {:>10.4}\n",
            label, ps.n, ps.mean, ps.se, t
        ));
    }
    display.push_str(&format!("{thin}\n"));
    let sig = if hl_p < 0.01 {
        "***"
    } else if hl_p < 0.05 {
        "**"
    } else if hl_p < 0.10 {
        "*"
    } else {
        ""
    };
    display.push_str(&format!(
        "{:<12} {:>8} {:>12.4} {:>10.4} {:>10.4} {sig}\n",
        "H-L", "", hl_mean, hl_se, hl_t
    ));
    display.push_str(&format!("{thick}\n"));
    let means: Vec<f64> = ports.iter().map(|p| p.mean).collect();
    let ses: Vec<f64> = ports.iter().map(|p| p.se).collect();
    let ns: Vec<i64> = ports.iter().map(|p| p.n as i64).collect();
    let ts: Vec<f64> = ports
        .iter()
        .map(|p| {
            if p.se > 1e-15 {
                p.mean / p.se
            } else {
                f64::NAN
            }
        })
        .collect();
    let labels: Vec<PluginValue> = (0..n_ports)
        .map(|i| {
            PluginValue::Text(match i {
                0 => "Low".into(),
                i if i == n_ports - 1 => "High".into(),
                _ => format!("P{}", i + 1),
            })
        })
        .collect();
    let summary = format!(
        "PortfolioSort(n_ports={}, n_valid={}), H-L={:.4}, p={:.4}",
        n_ports, n_valid, hl_mean, hl_p
    );
    let mut model = PluginModel::new("PortfolioSortResult", summary).with_display(display);
    for (key, value) in [
        ("n_ports", n_ports as f64),
        ("n_valid", n_valid as f64),
        ("hl_mean", hl_mean),
        ("hl_se", hl_se),
        ("hl_t", hl_t),
        ("hl_p", hl_p),
    ] {
        model.fit.insert(key.into(), value);
    }
    model
        .extras
        .insert("labels".into(), PluginValue::List(labels));
    model
        .extras
        .insert("means".into(), PluginValue::float_array(means));
    model
        .extras
        .insert("se".into(), PluginValue::float_array(ses));
    model.extras.insert("n".into(), PluginValue::int_array(ns));
    model
        .extras
        .insert("t".into(), PluginValue::float_array(ts));
    Ok(PluginValue::Model(model))
}

fn handle_double_sort(args: &[PluginValue]) -> Result<PluginValue, PluginError> {
    let ret_col = numeric_vec(arg(args, 0, "returns")?, "returns")?;
    let s1_col = numeric_vec(arg(args, 1, "sort1")?, "sort1")?;
    let s2_col = numeric_vec(arg(args, 2, "sort2")?, "sort2")?;
    let n1 = arg(args, 3, "n1")?
        .as_i64()
        .ok_or_else(|| PluginError::new("double_sort: n1 must be integer"))?
        .max(2) as usize;
    let n2 = arg(args, 4, "n2")?
        .as_i64()
        .ok_or_else(|| PluginError::new("double_sort: n2 must be integer"))?
        .max(2) as usize;
    let ret_name = opt_str(args, 5, "ret_name")?;
    let s1_name = opt_str(args, 6, "sort1_name")?;
    let s2_name = opt_str(args, 7, "sort2_name")?;
    if ret_col.len() != s1_col.len() || ret_col.len() != s2_col.len() {
        return Err(PluginError::new(
            "double_sort: return and sort columns must have the same length",
        ));
    }
    let assign_quantile = |vals: &[f64], n_q: usize| -> Vec<usize> {
        let mut indexed: Vec<(usize, f64)> = vals
            .iter()
            .enumerate()
            .filter(|(_, v)| v.is_finite())
            .map(|(i, &v)| (i, v))
            .collect();
        indexed.sort_by(|a, b| nan_last_cmp(a.1, b.1));
        let n = indexed.len();
        let mut q = vec![usize::MAX; vals.len()];
        for (rank, &(orig_i, _)) in indexed.iter().enumerate() {
            q[orig_i] = (rank * n_q / n).min(n_q - 1);
        }
        q
    };
    let q1 = assign_quantile(&s1_col, n1);
    let q2 = assign_quantile(&s2_col, n2);
    let mut cell_sum = vec![vec![0.0; n2]; n1];
    let mut cell_n = vec![vec![0usize; n2]; n1];
    for i in 0..ret_col.len() {
        if q1[i] < n1 && q2[i] < n2 && ret_col[i].is_finite() {
            cell_sum[q1[i]][q2[i]] += ret_col[i];
            cell_n[q1[i]][q2[i]] += 1;
        }
    }
    let n_valid: usize = cell_n.iter().map(|row| row.iter().sum::<usize>()).sum();
    let row_labels: Vec<String> = (0..n1)
        .map(|i| match i {
            0 => "Low".into(),
            i if i == n1 - 1 => "High".into(),
            _ => format!("Q{}", i + 1),
        })
        .collect();
    let col_labels: Vec<String> = (0..n2)
        .map(|j| match j {
            0 => "Low".into(),
            j if j == n2 - 1 => "High".into(),
            _ => format!("Q{}", j + 1),
        })
        .collect();
    let means = Array2::from_shape_fn((n1, n2), |(i, j)| {
        if cell_n[i][j] > 0 {
            cell_sum[i][j] / cell_n[i][j] as f64
        } else {
            f64::NAN
        }
    });
    let counts = Array2::from_shape_fn((n1, n2), |(i, j)| cell_n[i][j] as f64);
    let thick = "═".repeat(12 + n2 * 10);
    let thin = "─".repeat(12 + n2 * 10);
    let mut display = String::new();
    display.push_str(&format!("\n{thick}\n"));
    display.push_str(&format!(
        " Double Sort: {ret_name} by {s1_name} (rows) × {s2_name} (cols)\n"
    ));
    display.push_str(&format!("{thin}\n"));
    display.push_str(&format!("{:<12}", format!("{s1_name}\\{s2_name}")));
    for (j, label) in col_labels.iter().enumerate() {
        let label = if j == 0 {
            "Low".to_string()
        } else if j == n2 - 1 {
            "High".to_string()
        } else {
            label.clone()
        };
        display.push_str(&format!("{:>10}", label));
    }
    display.push('\n');
    display.push_str(&format!("{thin}\n"));
    for i in 0..n1 {
        display.push_str(&format!("{:<12}", row_labels[i]));
        for j in 0..n2 {
            let mean = if cell_n[i][j] > 0 {
                cell_sum[i][j] / cell_n[i][j] as f64
            } else {
                f64::NAN
            };
            if mean.is_nan() {
                display.push_str(&format!("{:>10}", "."));
            } else {
                display.push_str(&format!("{:>10.4}", mean));
            }
        }
        display.push('\n');
    }
    display.push_str(&format!("{thick}\n"));
    let summary = format!(
        "DoubleSort(n1={}, n2={}, n_valid={}), ret={}, s1={}, s2={}",
        n1, n2, n_valid, ret_name, s1_name, s2_name
    );
    let mut model = PluginModel::new("DoubleSortResult", summary).with_display(display);
    for (key, value) in [
        ("n1", n1 as f64),
        ("n2", n2 as f64),
        ("n_valid", n_valid as f64),
    ] {
        model.fit.insert(key.into(), value);
    }
    model.extras.insert(
        "means".into(),
        PluginValue::Table(named_matrix_table(&means, &col_labels)?),
    );
    model.extras.insert(
        "counts".into(),
        PluginValue::Table(named_matrix_table(&counts, &col_labels)?),
    );
    model.extras.insert(
        "row_labels".into(),
        PluginValue::List(row_labels.into_iter().map(PluginValue::Text).collect()),
    );
    model.extras.insert(
        "col_labels".into(),
        PluginValue::List(col_labels.into_iter().map(PluginValue::Text).collect()),
    );
    Ok(PluginValue::Model(model))
}
