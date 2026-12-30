use super::*;
use greeners::linalg::{LinalgEigh as _, UPLO};

fn matrix_arg(args: &[PluginValue], index: usize, name: &str) -> Result<Array2<f64>, PluginError> {
    match arg(args, index, name)? {
        PluginValue::Table(table) => table_all_f64_matrix(table, name),
        _ => Err(PluginError::new(format!(
            "{name}: argument must be a matrix table"
        ))),
    }
}

pub(super) fn handle_stats_helper(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    let op = option_string(options, "op")?
        .ok_or_else(|| PluginError::new("stats_helper: op option is required"))?;
    match op.as_str() {
        "ttest_paired" => {
            let a = Array1::from(plugin_value_f64_vec(arg(args, 0, "a")?, "a")?);
            let b = Array1::from(plugin_value_f64_vec(arg(args, 1, "b")?, "b")?);
            let res = greeners::Stats::ttest_paired_full(&a, &b)
                .map_err(|e| PluginError::new(e.to_string()))?;
            Ok(PluginValue::dict(vec![
                ("n", PluginValue::Int(res.n as i64)),
                ("mean", PluginValue::Float(res.mean)),
                ("std_dev", PluginValue::Float(res.std_dev)),
                ("std_err", PluginValue::Float(res.std_err)),
                ("ci_lower", PluginValue::Float(res.ci_lower)),
                ("ci_upper", PluginValue::Float(res.ci_upper)),
                ("t_stat", PluginValue::Float(res.t_statistic)),
                ("df", PluginValue::Float(res.df)),
                ("p_value", PluginValue::Float(res.p_value)),
            ]))
        }
        "ttest_two_sample" => {
            let a = Array1::from(plugin_value_f64_vec(arg(args, 0, "a")?, "a")?);
            let b = Array1::from(plugin_value_f64_vec(arg(args, 1, "b")?, "b")?);
            let equal_var = parse_bool_option(options, "equal_var", false)?;
            let res = greeners::Stats::compare_means(&a, &b, equal_var)
                .map_err(|e| PluginError::new(e.to_string()))?;
            Ok(PluginValue::dict(vec![
                ("mean1", PluginValue::Float(res.mean1)),
                ("mean2", PluginValue::Float(res.mean2)),
                ("diff", PluginValue::Float(res.diff)),
                ("n1", PluginValue::Int(res.n1 as i64)),
                ("n2", PluginValue::Int(res.n2 as i64)),
                ("std_dev1", PluginValue::Float(res.std_dev1)),
                ("std_dev2", PluginValue::Float(res.std_dev2)),
                ("std_err1", PluginValue::Float(res.std_err1)),
                ("std_err2", PluginValue::Float(res.std_err2)),
                ("t_stat", PluginValue::Float(res.t_statistic)),
                ("df", PluginValue::Float(res.df)),
                ("p_value", PluginValue::Float(res.p_value)),
                ("ci_lower", PluginValue::Float(res.ci_lower)),
                ("ci_upper", PluginValue::Float(res.ci_upper)),
                ("cohens_d", PluginValue::Float(res.cohens_d)),
            ]))
        }
        "ttest_one_sample" => {
            let data = Array1::from(plugin_value_f64_vec(arg(args, 0, "data")?, "data")?);
            let mu = arg(args, 1, "mu")?
                .as_f64()
                .ok_or_else(|| PluginError::new("ttest_one_sample: mu must be numeric"))?;
            let res = greeners::Stats::ttest_1samp_full(&data, mu)
                .map_err(|e| PluginError::new(e.to_string()))?;
            Ok(PluginValue::dict(vec![
                ("n", PluginValue::Int(res.n as i64)),
                ("mean", PluginValue::Float(res.mean)),
                ("std_dev", PluginValue::Float(res.std_dev)),
                ("std_err", PluginValue::Float(res.std_err)),
                ("ci_lower", PluginValue::Float(res.ci_lower)),
                ("ci_upper", PluginValue::Float(res.ci_upper)),
                ("t_stat", PluginValue::Float(res.t_statistic)),
                ("df", PluginValue::Float(res.df)),
                ("p_value", PluginValue::Float(res.p_value)),
            ]))
        }
        "anova_oneway" => {
            let outcome = Array1::from(plugin_value_f64_vec(arg(args, 0, "outcome")?, "outcome")?);
            let groups: Vec<usize> = plugin_value_i64_vec(arg(args, 1, "groups")?, "groups")?
                .into_iter()
                .map(|g| g.max(0) as usize)
                .collect();
            let result = greeners::Stats::anova_oneway(&outcome, &Array1::from(groups))
                .map_err(|e| PluginError::new(e.to_string()))?;
            Ok(PluginValue::dict(vec![
                ("ss_between", PluginValue::Float(result.ss_between)),
                ("ss_within", PluginValue::Float(result.ss_within)),
                ("ss_total", PluginValue::Float(result.ss_total)),
                ("df_between", PluginValue::Int(result.df_between as i64)),
                ("df_within", PluginValue::Int(result.df_within as i64)),
                ("ms_between", PluginValue::Float(result.ms_between)),
                ("ms_within", PluginValue::Float(result.ms_within)),
                ("f_stat", PluginValue::Float(result.f_statistic)),
                ("p_value", PluginValue::Float(result.p_value)),
                ("n_groups", PluginValue::Int(result.n_groups as i64)),
                ("n_obs", PluginValue::Int(result.n_obs as i64)),
                ("display", PluginValue::Text(result.to_string())),
            ]))
        }
        "manova" => {
            let y = matrix_arg(args, 0, "y")?;
            let groups: Vec<usize> = plugin_value_i64_vec(arg(args, 1, "groups")?, "groups")?
                .into_iter()
                .map(|g| g.max(0) as usize)
                .collect();
            let result = greeners::MANOVA::fit(&y, &Array1::from(groups))
                .map_err(|e| PluginError::new(e.to_string()))?;
            Ok(PluginValue::dict(vec![
                ("display", PluginValue::Text(result.to_string())),
                ("n_obs", PluginValue::Int(result.n_obs as i64)),
                ("n_groups", PluginValue::Int(result.n_groups as i64)),
                ("n_vars", PluginValue::Int(result.n_vars as i64)),
                ("wilks_lambda", PluginValue::Float(result.wilks_lambda)),
                ("pillai_trace", PluginValue::Float(result.pillai_trace)),
                (
                    "hotelling_lawley",
                    PluginValue::Float(result.hotelling_lawley),
                ),
                (
                    "roys_largest_root",
                    PluginValue::Float(result.roys_largest_root),
                ),
                (
                    "f_values",
                    PluginValue::float_array(result.f_values.to_vec()),
                ),
                (
                    "p_values",
                    PluginValue::float_array(result.p_values.to_vec()),
                ),
            ]))
        }
        "collinearity" => {
            let x = matrix_arg(args, 0, "x")?;
            let tolerance = match options.get("tol") {
                Some(value) => value
                    .as_f64()
                    .ok_or_else(|| PluginError::new("collinearity: tol must be numeric"))?,
                None => 1e-10,
            };
            let (_clean, keep, omit) = greeners::OLS::detect_collinearity(&x, tolerance);
            Ok(PluginValue::dict(vec![
                (
                    "keep",
                    PluginValue::int_array(keep.into_iter().map(|v| v as i64).collect()),
                ),
                (
                    "omit",
                    PluginValue::int_array(omit.into_iter().map(|v| v as i64).collect()),
                ),
            ]))
        }
        "kde" => {
            let data = Array1::from(plugin_value_f64_vec(arg(args, 0, "data")?, "data")?);
            let bw = match options.get("bw") {
                Some(PluginValue::Float(v)) => Some(*v),
                Some(PluginValue::Int(v)) => Some(*v as f64),
                _ => None,
            };
            let kernel_name =
                option_string(options, "kernel")?.unwrap_or_else(|| "gaussian".into());
            let kernel = match kernel_name.as_str() {
                "epanechnikov" | "epa" => greeners::Kernel::Epanechnikov,
                "triangular" => greeners::Kernel::Triangular,
                "uniform" => greeners::Kernel::Uniform,
                _ => greeners::Kernel::Gaussian,
            };
            let result = greeners::KDEUnivariate::fit(&data, bw, kernel)
                .map_err(|e| PluginError::new(format!("kde: {e}")))?;
            Ok(PluginValue::dict(vec![
                ("n_obs", PluginValue::Int(result.n_obs as i64)),
                ("bandwidth", PluginValue::Float(result.bandwidth)),
                ("support", PluginValue::float_array(result.support.to_vec())),
                ("density", PluginValue::float_array(result.density.to_vec())),
            ]))
        }
        other => Err(PluginError::new(format!(
            "stats_helper: unknown op '{other}'"
        ))),
    }
}

pub(super) fn handle_ts_diag(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    let op = option_string(options, "op")?
        .ok_or_else(|| PluginError::new("ts_diag: op option is required"))?;
    match op.as_str() {
        "ljung_box" => {
            let series = Array1::from(plugin_value_f64_vec(arg(args, 0, "series")?, "series")?);
            let lags = parse_nonneg_option(options, "lags", 10, "ljung_box")?;
            let res = greeners::Diagnostics::ljung_box(&series, lags)
                .map_err(|e| PluginError::new(e.to_string()))?;
            Ok(PluginValue::dict(vec![
                ("q_stat", PluginValue::Float(res.q_stat)),
                ("p_value", PluginValue::Float(res.p_value)),
                ("lags", PluginValue::Int(res.lags as i64)),
                ("n_obs", PluginValue::Int(res.n_obs as i64)),
                ("acf", PluginValue::float_array(res.acf)),
            ]))
        }
        "leverage" => {
            let x = matrix_arg(args, 0, "x")?;
            let h =
                greeners::Diagnostics::leverage(&x).map_err(|e| PluginError::new(e.to_string()))?;
            Ok(PluginValue::dict(vec![(
                "values",
                PluginValue::float_array(h.to_vec()),
            )]))
        }
        "cooks_distance" => {
            let residuals = Array1::from(plugin_value_f64_vec(
                arg(args, 0, "residuals")?,
                "residuals",
            )?);
            let x = matrix_arg(args, 1, "x")?;
            let mse = arg(args, 2, "mse")?
                .as_f64()
                .ok_or_else(|| PluginError::new("cooks_distance: mse must be numeric"))?;
            let d = greeners::Diagnostics::cooks_distance(&residuals, &x, mse)
                .map_err(|e| PluginError::new(e.to_string()))?;
            Ok(PluginValue::dict(vec![(
                "values",
                PluginValue::float_array(d.to_vec()),
            )]))
        }
        "vif" => {
            let x = matrix_arg(args, 0, "x")?;
            let values =
                greeners::Diagnostics::vif(&x).map_err(|e| PluginError::new(e.to_string()))?;
            Ok(PluginValue::dict(vec![(
                "values",
                PluginValue::float_array(values.to_vec()),
            )]))
        }
        "condition_number" => {
            let x = matrix_arg(args, 0, "x")?;
            let value = greeners::Diagnostics::condition_number(&x)
                .map_err(|e| PluginError::new(e.to_string()))?;
            Ok(PluginValue::dict(vec![(
                "value",
                PluginValue::Float(value),
            )]))
        }
        "durbin_watson" => {
            let residuals = Array1::from(plugin_value_f64_vec(
                arg(args, 0, "residuals")?,
                "residuals",
            )?);
            Ok(PluginValue::dict(vec![(
                "value",
                PluginValue::Float(greeners::Diagnostics::durbin_watson(&residuals)),
            )]))
        }
        "white_test" => {
            let residuals = Array1::from(plugin_value_f64_vec(
                arg(args, 0, "residuals")?,
                "residuals",
            )?);
            let x = matrix_arg(args, 1, "x")?;
            let (lm_stat, p_value, df) = greeners::SpecificationTests::white_test(&residuals, &x)
                .map_err(PluginError::new)?;
            Ok(PluginValue::dict(vec![
                ("lm_stat", PluginValue::Float(lm_stat)),
                ("p_value", PluginValue::Float(p_value)),
                ("df", PluginValue::Int(df as i64)),
            ]))
        }
        "reset_test" => {
            let y = Array1::from(plugin_value_f64_vec(arg(args, 0, "y")?, "y")?);
            let x = matrix_arg(args, 1, "x")?;
            let fitted = Array1::from(plugin_value_f64_vec(arg(args, 2, "fitted")?, "fitted")?);
            let power = parse_nonneg_option(options, "power", 3, "reset_test")?;
            let (f_stat, p_value, df1, df2) =
                greeners::SpecificationTests::reset_test(&y, &x, &fitted, power)
                    .map_err(PluginError::new)?;
            Ok(PluginValue::dict(vec![
                ("f_stat", PluginValue::Float(f_stat)),
                ("p_value", PluginValue::Float(p_value)),
                ("df1", PluginValue::Int(df1 as i64)),
                ("df2", PluginValue::Int(df2 as i64)),
            ]))
        }
        "jarque_bera" => {
            let series = Array1::from(plugin_value_f64_vec(arg(args, 0, "series")?, "series")?);
            let (stat, p_value) = greeners::Diagnostics::jarque_bera(&series)
                .map_err(|e| PluginError::new(e.to_string()))?;
            Ok(PluginValue::dict(vec![
                ("stat", PluginValue::Float(stat)),
                ("p_value", PluginValue::Float(p_value)),
            ]))
        }
        "breusch_godfrey" => {
            let residuals = Array1::from(plugin_value_f64_vec(
                arg(args, 0, "residuals")?,
                "residuals",
            )?);
            let x = matrix_arg(args, 1, "x")?;
            let lags = parse_nonneg_option(options, "lags", 4, "breusch_godfrey")?;
            let (lm_stat, p_value, df) =
                greeners::SpecificationTests::breusch_godfrey_test(&residuals, &x, lags)
                    .map_err(PluginError::new)?;
            Ok(PluginValue::dict(vec![
                ("lm_stat", PluginValue::Float(lm_stat)),
                ("p_value", PluginValue::Float(p_value)),
                ("df", PluginValue::Int(df as i64)),
            ]))
        }
        "arch_test" => {
            let series = Array1::from(plugin_value_f64_vec(arg(args, 0, "series")?, "series")?);
            let lags = parse_nonneg_option(options, "lags", 5, "arch_test")?;
            let res = greeners::Diagnostics::arch_test(&series, lags)
                .map_err(|e| PluginError::new(e.to_string()))?;
            Ok(PluginValue::dict(vec![
                ("lm_stat", PluginValue::Float(res.lm_stat)),
                ("lm_pvalue", PluginValue::Float(res.lm_pvalue)),
                ("f_stat", PluginValue::Float(res.f_stat)),
                ("f_pvalue", PluginValue::Float(res.f_pvalue)),
                ("lags", PluginValue::Int(res.lags as i64)),
                ("n_obs", PluginValue::Int(res.n_obs as i64)),
                ("r_squared", PluginValue::Float(res.r_squared)),
            ]))
        }
        "acf" | "pacf" => {
            let series = Array1::from(plugin_value_f64_vec(arg(args, 0, "series")?, "series")?);
            let lags = parse_nonneg_option(options, "lags", 20, &op)?;
            let values = if op == "acf" {
                greeners::TimeSeries::acf(&series, lags)
            } else {
                greeners::TimeSeries::pacf(&series, lags)
            }
            .map_err(|e| PluginError::new(e.to_string()))?;
            Ok(PluginValue::float_array(values.to_vec()))
        }
        "cusum_test" => {
            let y = Array1::from(plugin_value_f64_vec(arg(args, 0, "y")?, "y")?);
            let x = matrix_arg(args, 1, "x")?;
            let result =
                greeners::CUSUMTest::test(&y, &x).map_err(|e| PluginError::new(e.to_string()))?;
            Ok(PluginValue::dict(vec![
                ("display", PluginValue::Text(result.to_string())),
                ("cusum", PluginValue::float_array(result.cusum.to_vec())),
                (
                    "upper_bound",
                    PluginValue::float_array(result.upper_bound.to_vec()),
                ),
                (
                    "lower_bound",
                    PluginValue::float_array(result.lower_bound.to_vec()),
                ),
                ("is_stable", PluginValue::Bool(result.is_stable)),
                ("n_obs", PluginValue::Int(result.n_obs as i64)),
            ]))
        }
        "anderson_darling" => {
            let data = Array1::from(plugin_value_f64_vec(arg(args, 0, "data")?, "data")?);
            let r = greeners::Diagnostics::anderson_darling(&data)
                .map_err(|e| PluginError::new(e.to_string()))?;
            Ok(PluginValue::dict(vec![
                ("statistic", PluginValue::Float(r.statistic)),
                (
                    "critical_values",
                    PluginValue::float_array(r.critical_values.to_vec()),
                ),
                (
                    "significance_levels",
                    PluginValue::float_array(r.significance_levels.to_vec()),
                ),
                ("n_obs", PluginValue::Int(r.n_obs as i64)),
            ]))
        }
        "lilliefors" => {
            let data = Array1::from(plugin_value_f64_vec(arg(args, 0, "data")?, "data")?);
            let (statistic, p_value) = greeners::Diagnostics::lilliefors(&data)
                .map_err(|e| PluginError::new(e.to_string()))?;
            Ok(PluginValue::dict(vec![
                ("statistic", PluginValue::Float(statistic)),
                ("p_value", PluginValue::Float(p_value)),
            ]))
        }
        "omnibus" => {
            let data = Array1::from(plugin_value_f64_vec(arg(args, 0, "data")?, "data")?);
            let (statistic, p_value) = greeners::Diagnostics::omnibus(&data)
                .map_err(|e| PluginError::new(e.to_string()))?;
            Ok(PluginValue::dict(vec![
                ("statistic", PluginValue::Float(statistic)),
                ("p_value", PluginValue::Float(p_value)),
            ]))
        }
        "shapiro_wilk" => {
            let data = Array1::from(plugin_value_f64_vec(arg(args, 0, "data")?, "data")?);
            let res = greeners::Diagnostics::shapiro_wilk(&data)
                .map_err(|e| PluginError::new(e.to_string()))?;
            Ok(PluginValue::dict(vec![
                ("w", PluginValue::Float(res.w)),
                ("p_value", PluginValue::Float(res.p_value)),
                ("n_obs", PluginValue::Int(res.n_obs as i64)),
            ]))
        }
        "shapiro_francia" => {
            let data = Array1::from(plugin_value_f64_vec(arg(args, 0, "data")?, "data")?);
            let res = greeners::Diagnostics::shapiro_francia(&data)
                .map_err(|e| PluginError::new(e.to_string()))?;
            Ok(PluginValue::dict(vec![
                ("w_prime", PluginValue::Float(res.w_prime)),
                ("p_value", PluginValue::Float(res.p_value)),
                ("n_obs", PluginValue::Int(res.n_obs as i64)),
            ]))
        }
        "moments" => {
            let data = plugin_value_f64_vec(arg(args, 0, "data")?, "data")?;
            let skewness = greeners::moment_helpers::MomentHelpers::skewness(&data);
            let kurtosis = greeners::moment_helpers::MomentHelpers::kurtosis(&data);
            let (jb, jb_p) = greeners::moment_helpers::MomentHelpers::jarque_bera(&data);
            let (k2, k2_p) = greeners::moment_helpers::MomentHelpers::dagostino(&data);
            Ok(PluginValue::dict(vec![
                ("skewness", PluginValue::Float(skewness)),
                ("kurtosis", PluginValue::Float(kurtosis)),
                ("jb", PluginValue::Float(jb)),
                ("jb_p", PluginValue::Float(jb_p)),
                ("k2", PluginValue::Float(k2)),
                ("k2_p", PluginValue::Float(k2_p)),
            ]))
        }
        "harvey_collier" => {
            let y = Array1::from(plugin_value_f64_vec(arg(args, 0, "y")?, "y")?);
            let x = matrix_arg(args, 1, "x")?;
            let (statistic, p_value) = greeners::Diagnostics::harvey_collier(&y, &x)
                .map_err(|e| PluginError::new(e.to_string()))?;
            Ok(PluginValue::dict(vec![
                ("statistic", PluginValue::Float(statistic)),
                ("p_value", PluginValue::Float(p_value)),
            ]))
        }
        "prop_ztest_1" => {
            let count = arg(args, 0, "count")?
                .as_i64()
                .ok_or_else(|| PluginError::new("prop_ztest_1: count must be integer"))?
                as usize;
            let n = arg(args, 1, "n")?
                .as_i64()
                .ok_or_else(|| PluginError::new("prop_ztest_1: n must be integer"))?
                as usize;
            let mu = arg(args, 2, "mu")?
                .as_f64()
                .ok_or_else(|| PluginError::new("prop_ztest_1: mu must be numeric"))?;
            let (z, p) =
                greeners::proportion::ProportionTests::proportions_ztest_1samp(count, n, mu)
                    .map_err(|e| PluginError::new(e.to_string()))?;
            Ok(PluginValue::dict(vec![
                ("z", PluginValue::Float(z)),
                ("p_value", PluginValue::Float(p)),
            ]))
        }
        "prop_ztest_2" => {
            let get = |i: usize, name: &str| -> Result<usize, PluginError> {
                Ok(arg(args, i, name)?.as_i64().ok_or_else(|| {
                    PluginError::new(format!("prop_ztest_2: {name} must be integer"))
                })? as usize)
            };
            let c1 = get(0, "c1")?;
            let n1 = get(1, "n1")?;
            let c2 = get(2, "c2")?;
            let n2 = get(3, "n2")?;
            let (z, p) =
                greeners::proportion::ProportionTests::proportions_ztest_2samp(c1, n1, c2, n2)
                    .map_err(|e| PluginError::new(e.to_string()))?;
            Ok(PluginValue::dict(vec![
                ("z", PluginValue::Float(z)),
                ("p_value", PluginValue::Float(p)),
            ]))
        }
        "prop_confint" => {
            let count = arg(args, 0, "count")?
                .as_i64()
                .ok_or_else(|| PluginError::new("prop_confint: count must be integer"))?
                as usize;
            let n = arg(args, 1, "n")?
                .as_i64()
                .ok_or_else(|| PluginError::new("prop_confint: n must be integer"))?
                as usize;
            let alpha = arg(args, 2, "alpha")?
                .as_f64()
                .ok_or_else(|| PluginError::new("prop_confint: alpha must be numeric"))?;
            let (lo, hi) =
                greeners::proportion::ProportionTests::proportion_confint(count, n, alpha)
                    .map_err(|e| PluginError::new(e.to_string()))?;
            Ok(PluginValue::dict(vec![
                ("lo", PluginValue::Float(lo)),
                ("hi", PluginValue::Float(hi)),
            ]))
        }
        "chi2_contingency" => {
            let get = |i: usize, name: &str| -> Result<usize, PluginError> {
                Ok(arg(args, i, name)?.as_i64().ok_or_else(|| {
                    PluginError::new(format!("chi2_contingency: {name} must be integer"))
                })? as usize)
            };
            let table = [[get(0, "a")?, get(1, "b")?], [get(2, "c")?, get(3, "d")?]];
            let (chi2, p) = greeners::proportion::ProportionTests::chi2_contingency(&table)
                .map_err(|e| PluginError::new(e.to_string()))?;
            Ok(PluginValue::dict(vec![
                ("chi2", PluginValue::Float(chi2)),
                ("p_value", PluginValue::Float(p)),
            ]))
        }
        "multipletests" => {
            let pvals = plugin_value_f64_vec(arg(args, 0, "pvalues")?, "pvalues")?;
            let alpha = arg(args, 1, "alpha")?
                .as_f64()
                .ok_or_else(|| PluginError::new("multipletests: alpha must be numeric"))?;
            let method_name = arg(args, 2, "method")?
                .as_str()
                .ok_or_else(|| PluginError::new("multipletests: method must be text"))?;
            let method = match method_name.to_lowercase().as_str() {
                "bonferroni" => greeners::multipletests::MultiTestMethod::Bonferroni,
                "sidak" => greeners::multipletests::MultiTestMethod::Sidak,
                "holm" | "holm_bonferroni" | "holmbonferroni" => {
                    greeners::multipletests::MultiTestMethod::HolmBonferroni
                }
                "bh" | "benjamini_hochberg" | "fdr_bh" => {
                    greeners::multipletests::MultiTestMethod::BenjaminiHochberg
                }
                "by" | "benjamini_yekutieli" | "fdr_by" => {
                    greeners::multipletests::MultiTestMethod::BenjaminiYekutieli
                }
                other => {
                    return Err(PluginError::new(format!(
                        "multipletests: unknown method '{other}'"
                    )))
                }
            };
            let (rejects, pvals_adj) =
                greeners::multipletests::MultipleTests::multipletests(&pvals, alpha, method)
                    .map_err(|e| PluginError::new(e.to_string()))?;
            Ok(PluginValue::dict(vec![
                (
                    "rejects",
                    PluginValue::List(rejects.into_iter().map(PluginValue::Bool).collect()),
                ),
                ("pvals_adj", PluginValue::float_array(pvals_adj)),
            ]))
        }
        "eigvalsh" => {
            let x = matrix_arg(args, 0, "x")?;
            let (eigenvalues, _) = x
                .eigh(UPLO::Lower)
                .map_err(|e| PluginError::new(e.to_string()))?;
            Ok(PluginValue::dict(vec![(
                "values",
                PluginValue::float_array(eigenvalues.to_vec()),
            )]))
        }
        other => Err(PluginError::new(format!("ts_diag: unknown op '{other}'"))),
    }
}

pub(super) fn handle_micro_diag(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    let op = option_string(options, "op")?
        .ok_or_else(|| PluginError::new("micro_diag: op option is required"))?;
    match op.as_str() {
        "sargan" => {
            let y = Array1::from(plugin_value_f64_vec(arg(args, 0, "y")?, "y")?);
            let x = matrix_arg(args, 1, "x")?;
            let z = matrix_arg(args, 2, "z")?;
            let iv_result =
                greeners::IV::fit_with_names(&y, &x, &z, greeners::CovarianceType::NonRobust, None)
                    .map_err(|e| PluginError::new(e.to_string()))?;
            let result = greeners::IV::sargan_test(&y, &x, &z, &iv_result.params)
                .map_err(|e| PluginError::new(e.to_string()))?;
            Ok(PluginValue::dict(vec![
                ("display", PluginValue::Text(result.to_string())),
                ("j_stat", PluginValue::Float(result.sargan_stat)),
                ("df", PluginValue::Int(result.df as i64)),
                ("p_value", PluginValue::Float(result.p_value)),
                (
                    "n_instruments",
                    PluginValue::Int(result.n_instruments as i64),
                ),
                ("n_regressors", PluginValue::Int(result.n_regressors as i64)),
            ]))
        }
        "endogeneity" => {
            let y = Array1::from(plugin_value_f64_vec(arg(args, 0, "y")?, "y")?);
            let x = matrix_arg(args, 1, "x")?;
            let z = matrix_arg(args, 2, "z")?;
            let endog_cols: Vec<usize> =
                plugin_value_i64_vec(arg(args, 3, "endog_cols")?, "endog_cols")?
                    .into_iter()
                    .map(|v| v.max(0) as usize)
                    .collect();
            let endog_names = plugin_value_string_vec(arg(args, 4, "endog_names")?, "endog_names")?;
            let result = greeners::IV::endogeneity_test(&y, &x, &z, &endog_cols, endog_names)
                .map_err(|e| PluginError::new(e.to_string()))?;
            Ok(PluginValue::dict(vec![
                ("display", PluginValue::Text(result.to_string())),
                ("f_stat", PluginValue::Float(result.f_stat)),
                ("df", PluginValue::Int(result.df as i64)),
                ("p_value", PluginValue::Float(result.p_value)),
                (
                    "endogenous_vars",
                    PluginValue::List(
                        result
                            .endogenous_vars
                            .into_iter()
                            .map(PluginValue::Text)
                            .collect(),
                    ),
                ),
            ]))
        }
        "classification" => {
            let y = plugin_value_f64_vec(arg(args, 0, "y")?, "y")?;
            let probs = plugin_value_f64_vec(arg(args, 1, "probs")?, "probs")?;
            let threshold = arg(args, 2, "threshold")?
                .as_f64()
                .ok_or_else(|| PluginError::new("classification: threshold must be numeric"))?;
            let result = greeners::BinaryDiagnostics::classification(&y, &probs, threshold)
                .map_err(|e| PluginError::new(e.to_string()))?;
            Ok(PluginValue::dict(vec![
                ("display", PluginValue::Text(result.to_string())),
                ("threshold", PluginValue::Float(result.threshold)),
                ("tp", PluginValue::Int(result.tp as i64)),
                ("tn", PluginValue::Int(result.tn as i64)),
                ("fp", PluginValue::Int(result.fp as i64)),
                ("fn", PluginValue::Int(result.fn_count as i64)),
                ("sensitivity", PluginValue::Float(result.sensitivity)),
                ("specificity", PluginValue::Float(result.specificity)),
                ("correct_rate", PluginValue::Float(result.correct_rate)),
                ("n", PluginValue::Int(result.n as i64)),
            ]))
        }
        "roc" => {
            let y = plugin_value_f64_vec(arg(args, 0, "y")?, "y")?;
            let probs = plugin_value_f64_vec(arg(args, 1, "probs")?, "probs")?;
            let result = greeners::BinaryDiagnostics::roc(&y, &probs)
                .map_err(|e| PluginError::new(e.to_string()))?;
            Ok(PluginValue::dict(vec![
                ("display", PluginValue::Text(result.to_string())),
                ("auc", PluginValue::Float(result.auc)),
                ("gini", PluginValue::Float(result.gini)),
                ("n_thresholds", PluginValue::Int(result.n_thresholds as i64)),
                ("fpr", PluginValue::float_array(result.fpr)),
                ("tpr", PluginValue::float_array(result.tpr)),
            ]))
        }
        "hosmer_lemeshow" => {
            let y = plugin_value_f64_vec(arg(args, 0, "y")?, "y")?;
            let probs = plugin_value_f64_vec(arg(args, 1, "probs")?, "probs")?;
            let n_groups = arg(args, 2, "n_groups")?
                .as_i64()
                .ok_or_else(|| PluginError::new("hosmer_lemeshow: n_groups must be integer"))?
                as usize;
            let result = greeners::BinaryDiagnostics::hosmer_lemeshow(&y, &probs, n_groups)
                .map_err(|e| PluginError::new(e.to_string()))?;
            Ok(PluginValue::dict(vec![
                ("display", PluginValue::Text(result.to_string())),
                ("hl_stat", PluginValue::Float(result.hl_stat)),
                ("p_value", PluginValue::Float(result.p_value)),
                ("n_groups", PluginValue::Int(result.n_groups as i64)),
                ("df", PluginValue::Int(result.df as i64)),
            ]))
        }
        "linktest" => {
            let y = Array1::from(plugin_value_f64_vec(arg(args, 0, "y")?, "y")?);
            let x = matrix_arg(args, 1, "x")?;
            let params = Array1::from(plugin_value_f64_vec(arg(args, 2, "params")?, "params")?);
            let result = greeners::BinaryDiagnostics::linktest(&y, &x, &params)
                .map_err(|e| PluginError::new(e.to_string()))?;
            Ok(PluginValue::dict(vec![
                ("display", PluginValue::Text(result.to_string())),
                ("n", PluginValue::Int(result.n as i64)),
                ("hat_coef", PluginValue::Float(result.hat_coef)),
                ("hat_se", PluginValue::Float(result.hat_se)),
                ("hat_z", PluginValue::Float(result.hat_z)),
                ("hat_p", PluginValue::Float(result.hat_p)),
                ("hatsq_coef", PluginValue::Float(result.hatsq_coef)),
                ("hatsq_se", PluginValue::Float(result.hatsq_se)),
                ("hatsq_z", PluginValue::Float(result.hatsq_z)),
                ("hatsq_p", PluginValue::Float(result.hatsq_p)),
            ]))
        }
        "weak_iv" => handle_weak_iv(args),
        "influence" => {
            let residuals = Array1::from(plugin_value_f64_vec(
                arg(args, 0, "residuals")?,
                "residuals",
            )?);
            let x = matrix_arg(args, 1, "x")?;
            let mse = arg(args, 2, "mse")?
                .as_f64()
                .ok_or_else(|| PluginError::new("influence: mse must be numeric"))?;
            let result = greeners::Influence::compute(&residuals, &x, mse)
                .map_err(|e| PluginError::new(e.to_string()))?;
            let influential = result.influential_dffits();
            let dfbetas_columns: Vec<PluginValue> = (0..result.dfbetas.ncols())
                .map(|col| PluginValue::float_array(result.dfbetas.column(col).to_vec()))
                .collect();
            Ok(PluginValue::dict(vec![
                ("display", PluginValue::Text(result.to_string())),
                ("n_obs", PluginValue::Int(result.n_obs as i64)),
                ("n_params", PluginValue::Int(result.n_params as i64)),
                (
                    "dfbetas_threshold",
                    PluginValue::Float(result.dfbetas_threshold()),
                ),
                (
                    "dffits_threshold",
                    PluginValue::Float(result.dffits_threshold()),
                ),
                (
                    "influential_dffits",
                    PluginValue::int_array(influential.into_iter().map(|v| v as i64).collect()),
                ),
                ("dffits", PluginValue::float_array(result.dffits.to_vec())),
                (
                    "leverage",
                    PluginValue::float_array(result.leverage.to_vec()),
                ),
                (
                    "student_resid",
                    PluginValue::float_array(result.student_resid.to_vec()),
                ),
                (
                    "student_resid_external",
                    PluginValue::float_array(result.student_resid_external.to_vec()),
                ),
                ("dfbetas", PluginValue::List(dfbetas_columns)),
            ]))
        }
        other => Err(PluginError::new(format!(
            "micro_diag: unknown op '{other}'"
        ))),
    }
}

pub(super) fn handle_ols_inference(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    use greeners::linalg::LinalgInverse as _;
    use statrs::distribution::{ContinuousCDF, Normal};

    let op = option_string(options, "op")?
        .ok_or_else(|| PluginError::new("ols_inference: op option is required"))?;
    let x = matrix_arg(args, 0, "x")?;
    let params = Array1::from(plugin_value_f64_vec(arg(args, 1, "params")?, "params")?);
    let sigma = arg(args, 2, "sigma")?
        .as_f64()
        .ok_or_else(|| PluginError::new("ols_inference: sigma must be numeric"))?;
    let df_resid = arg(args, 3, "df_resid")?
        .as_i64()
        .ok_or_else(|| PluginError::new("ols_inference: df_resid must be integer"))?;
    if x.ncols() != params.len() || x.nrows() == 0 {
        return Err(PluginError::new(format!(
            "ols_inference: design matrix is {}x{} but params has {} entries",
            x.nrows(),
            x.ncols(),
            params.len()
        )));
    }
    if !sigma.is_finite() || df_resid <= 0 {
        return Err(PluginError::new(
            "ols_inference: sigma must be finite and df_resid positive",
        ));
    }
    let inference = arg(args, 4, "inference_type")?
        .as_str()
        .unwrap_or("StudentT")
        .to_string();
    let xtx_inv = x.t().dot(&x).inv().map_err(|error| {
        PluginError::new(format!("ols_inference: singular X'X matrix: {error}"))
    })?;
    let vcov = xtx_inv * sigma.powi(2);

    let t_pvalue = |t_stat: f64| -> Result<f64, PluginError> {
        if inference == "Normal" {
            let normal = Normal::new(0.0, 1.0)
                .map_err(|e| PluginError::new(format!("normal distribution: {e}")))?;
            Ok(2.0 * (1.0 - normal.cdf(t_stat.abs())))
        } else {
            Ok(greeners::distributions::t_pvalue_two(
                t_stat,
                df_resid as f64,
            ))
        }
    };

    match op.as_str() {
        "t_test" => {
            let r = Array1::from(plugin_value_f64_vec(arg(args, 5, "r")?, "r")?);
            let q = arg(args, 6, "q")?
                .as_f64()
                .ok_or_else(|| PluginError::new("ols_inference: q must be numeric"))?;
            if r.len() != params.len() {
                return Err(PluginError::new(
                    "ols_inference: restriction vector length mismatch",
                ));
            }
            let se = r.dot(&vcov.dot(&r)).max(0.0).sqrt();
            if se < 1e-15 {
                return Err(PluginError::new("Standard error is zero"));
            }
            let t_stat = (r.dot(&params) - q) / se;
            Ok(PluginValue::dict(vec![
                ("t_stat", PluginValue::Float(t_stat)),
                ("p_value", PluginValue::Float(t_pvalue(t_stat)?)),
            ]))
        }
        "f_test" | "wald_test" => {
            let (r_matrix, q): (Array2<f64>, Array1<f64>) = if op == "f_test" {
                let indices: Vec<usize> =
                    plugin_value_i64_vec(arg(args, 5, "indices")?, "indices")?
                        .into_iter()
                        .map(|value| value.max(0) as usize)
                        .collect();
                if indices.is_empty() || indices.iter().any(|&index| index >= params.len()) {
                    return Err(PluginError::new("ols_inference: invalid index"));
                }
                let mut r = Array2::<f64>::zeros((indices.len(), params.len()));
                for (row, &col) in indices.iter().enumerate() {
                    r[[row, col]] = 1.0;
                }
                (r, Array1::zeros(indices.len()))
            } else {
                let r = matrix_arg(args, 5, "r")?;
                let q = Array1::from(plugin_value_f64_vec(arg(args, 6, "q")?, "q")?);
                if r.ncols() != params.len() || r.nrows() == 0 || q.len() != r.nrows() {
                    return Err(PluginError::new(
                        "ols_inference: restriction matrix/vector dimensions mismatch",
                    ));
                }
                (r, q)
            };
            let j = r_matrix.nrows();
            let diff = &r_matrix.dot(&params) - &q;
            let r_cov_r = r_matrix.dot(&vcov).dot(&r_matrix.t());
            let r_cov_r_inv = r_cov_r.inv().map_err(|error| {
                PluginError::new(format!("ols_inference: singular R V R': {error}"))
            })?;
            let stat = diff.dot(&r_cov_r_inv.dot(&diff)) / j as f64;
            let p_value = greeners::distributions::f_pvalue(stat, j as f64, df_resid as f64);
            Ok(PluginValue::dict(vec![
                ("f_stat", PluginValue::Float(stat)),
                ("p_value", PluginValue::Float(p_value)),
            ]))
        }
        "delta" => {
            let grad = Array1::from(plugin_value_f64_vec(arg(args, 5, "grad")?, "grad")?);
            let g_hat = arg(args, 6, "g_hat")?
                .as_f64()
                .ok_or_else(|| PluginError::new("ols_inference: g_hat must be numeric"))?;
            if grad.len() != params.len() {
                return Err(PluginError::new("ols_inference: gradient length mismatch"));
            }
            let se = grad.dot(&vcov.dot(&grad)).max(0.0).sqrt();
            let t_stat = if se > 1e-15 { g_hat / se } else { f64::NAN };
            let p_value = greeners::distributions::t_pvalue_two(t_stat, df_resid as f64);
            Ok(PluginValue::dict(vec![
                ("se", PluginValue::Float(se)),
                ("t_stat", PluginValue::Float(t_stat)),
                ("p_value", PluginValue::Float(p_value)),
            ]))
        }
        other => Err(PluginError::new(format!(
            "ols_inference: unknown op '{other}'"
        ))),
    }
}

fn handle_weak_iv(args: &[PluginValue]) -> Result<PluginValue, PluginError> {
    use greeners::linalg::{LinalgEigh as _, LinalgInverse as _, UPLO};

    let n = arg(args, 3, "n")?
        .as_i64()
        .ok_or_else(|| PluginError::new("weak_iv: n must be integer"))?;
    if n <= 0 {
        return Err(PluginError::new("weak_iv: n must be positive"));
    }
    let n = n as usize;
    let x_exog = match arg(args, 0, "x_exog")? {
        PluginValue::Nil => Array2::<f64>::zeros((n, 0)),
        PluginValue::Table(table) => table_all_f64_matrix(table, "weak_iv")?,
        _ => {
            return Err(PluginError::new(
                "weak_iv: x_exog must be a matrix table or nil",
            ))
        }
    };
    let z_excl = matrix_arg(args, 1, "z_excl")?;
    let x_endog = matrix_arg(args, 2, "x_endog")?;
    let endog_names = plugin_value_string_vec(arg(args, 4, "endog_names")?, "endog_names")?;
    let k_endog = x_endog.ncols();
    let l = z_excl.ncols();
    let k_exog = x_exog.ncols();
    if x_endog.nrows() != n || z_excl.nrows() != n || x_exog.nrows() != n {
        return Err(PluginError::new(
            "weak_iv: matrices must have the same number of observations",
        ));
    }
    if k_endog == 0 || l == 0 || endog_names.len() != k_endog {
        return Err(PluginError::new(
            "weak_iv: invalid endogenous/instrument dimensions",
        ));
    }
    if n <= k_exog + l + 1 {
        return Err(PluginError::new(format!(
            "weak_iv: requires more observations than first-stage regressors (n={n}, regressors={})",
            k_exog + l
        )));
    }
    let xtx_exog_inv = if k_exog == 0 {
        None
    } else {
        Some(x_exog.t().dot(&x_exog).inv().map_err(|error| {
            PluginError::new(format!("weak_iv: singular exogenous matrix: {error}"))
        })?)
    };
    let proj_exog = |a: &Array2<f64>| -> Array2<f64> {
        match &xtx_exog_inv {
            Some(inv) => x_exog.dot(&inv.dot(&x_exog.t().dot(a))),
            None => Array2::zeros(a.raw_dim()),
        }
    };
    let mz = &z_excl - &proj_exog(&z_excl);
    let mut w_full = Array2::<f64>::zeros((n, k_exog + l));
    w_full.slice_mut(ndarray::s![.., ..k_exog]).assign(&x_exog);
    w_full.slice_mut(ndarray::s![.., k_exog..]).assign(&z_excl);
    let wtw = w_full.t().dot(&w_full);
    let wtw_inv = wtw.inv().map_err(|error| {
        PluginError::new(format!("weak_iv: singular first-stage matrix: {error}"))
    })?;
    let pi_hat = wtw_inv.dot(&w_full.t().dot(&x_endog));
    let x_hat = w_full.dot(&pi_hat);
    let v_hat = &x_endog - &x_hat;
    let pi_z = pi_hat.slice(ndarray::s![k_exog.., ..]).to_owned();
    let df_fs = n - k_exog - l;
    let vtv = v_hat.t().dot(&v_hat);
    let sigma_v = &vtv / df_fs as f64;
    let zmz = mz.t().dot(&mz);
    let cd_mat = pi_z.t().dot(&zmz.dot(&pi_z));
    let mut first_stage_f = Vec::with_capacity(k_endog);
    let mut first_stage_p = Vec::with_capacity(k_endog);
    for j in 0..k_endog {
        let pi_zj = pi_z.column(j);
        let numerator = pi_zj.dot(&zmz.dot(&pi_zj)) / l as f64;
        let sigma_vj = sigma_v[[j, j]];
        let f_j = if sigma_vj > 1e-15 {
            numerator / sigma_vj
        } else {
            f64::NAN
        };
        let p_j = if f_j.is_finite() {
            greeners::distributions::f_pvalue(f_j, l as f64, df_fs as f64)
        } else {
            f64::NAN
        };
        first_stage_f.push(f_j);
        first_stage_p.push(p_j);
    }
    let sigma_v_inv = sigma_v.inv().map_err(|error| {
        PluginError::new(format!("weak_iv: singular residual covariance: {error}"))
    })?;
    let cd_core = sigma_v_inv.dot(&cd_mat);
    let cd_stat = if k_endog == 1 {
        cd_core[[0, 0]] / l as f64
    } else {
        let (eigenvalues, _) = cd_core
            .eigh(UPLO::Lower)
            .map_err(|error| PluginError::new(format!("weak_iv: eigvalsh: {error}")))?;
        eigenvalues[0] / l as f64
    };
    Ok(PluginValue::dict(vec![
        ("n", PluginValue::Int(n as i64)),
        ("k_endog", PluginValue::Int(k_endog as i64)),
        ("n_instruments", PluginValue::Int(l as i64)),
        ("df_first_stage", PluginValue::Int(df_fs as i64)),
        ("cragg_donald_f", PluginValue::Float(cd_stat)),
        (
            "first_stage_names",
            PluginValue::List(endog_names.into_iter().map(PluginValue::Text).collect()),
        ),
        ("first_stage_f", PluginValue::float_array(first_stage_f)),
        ("first_stage_p", PluginValue::float_array(first_stage_p)),
    ]))
}

fn binary_mle_vcov(
    kind: &str,
    params: &Array1<f64>,
    y: &Array1<f64>,
    x: &Array2<f64>,
) -> Option<Array2<f64>> {
    use greeners::linalg::LinalgInverse as _;
    use statrs::distribution::{ContinuousCDF, Normal};

    if x.ncols() != params.len() || x.nrows() != y.len() {
        return None;
    }

    let xb = x.dot(params);
    let normal_dist = match kind {
        "logit" => None,
        "probit" => Some(Normal::new(0.0, 1.0).ok()?),
        _ => return None,
    };

    let mut x_weighted = x.to_owned();
    for i in 0..x.nrows() {
        let weight = if kind == "logit" {
            let p = greeners::distributions::logistic(xb[i]);
            p * (1.0 - p)
        } else {
            // Observed-information probit Hessian, matching statsmodels:
            // -H = X' diag(lambda_i * (lambda_i + x_i'beta)) X.
            let q = if y[i] > 0.5 { 1.0 } else { -1.0 };
            let qxb = q * xb[i];
            let p = normal_dist
                .as_ref()
                .map(|dist| dist.cdf(qxb))
                .unwrap_or(f64::NAN)
                .clamp(1e-10, 1.0 - 1e-10);
            let lambda = q * greeners::distributions::norm_pdf(qxb) / p;
            lambda * (lambda + xb[i])
        };
        if !weight.is_finite() || weight <= 0.0 {
            return None;
        }
        for j in 0..x.ncols() {
            x_weighted[[i, j]] *= weight;
        }
    }

    x.t().dot(&x_weighted).inv().ok()
}

pub(super) fn handle_margins_peer(
    args: &[PluginValue],
    _options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    let op = arg(args, 0, "op")?
        .as_str()
        .ok_or_else(|| PluginError::new("margins: op must be a string"))?;
    let params = Array1::from(plugin_value_f64_vec(arg(args, 1, "params")?, "params")?);
    let x = matrix_arg(args, 2, "x")?;
    let names = plugin_value_string_vec(arg(args, 3, "names")?, "names")?;
    if op == "ame_ordered" {
        let cuts = plugin_value_f64_vec(arg(args, 4, "cuts")?, "cuts")?;
        let n_categories = arg(args, 5, "n_categories")?
            .as_i64()
            .ok_or_else(|| PluginError::new("margins: n_categories must be integer"))?;
        let model_name = arg(args, 6, "model_name")?
            .as_str()
            .ok_or_else(|| PluginError::new("margins: model_name must be a string"))?;
        if n_categories <= 0 {
            return Err(PluginError::new("margins: n_categories must be positive"));
        }
        let j = n_categories as usize;
        let n = x.nrows();
        let k = params.len();
        if x.ncols() != k || n == 0 || k == 0 || cuts.len() + 1 < j {
            return Err(PluginError::new(
                "margins: invalid ordered model dimensions",
            ));
        }
        let is_logit = model_name.to_lowercase().contains("logit");
        let link_pdf = |u: f64| -> f64 {
            if is_logit {
                let p = greeners::distributions::logistic(u);
                p * (1.0 - p)
            } else {
                greeners::distributions::norm_pdf(u)
            }
        };
        let xb: Vec<f64> = (0..n).map(|i| x.row(i).dot(&params)).collect();
        let mut effects = Vec::with_capacity(k * j);
        for k_idx in 0..k {
            for cat_j in 0..j {
                let f_lo: f64 = if cat_j == 0 {
                    0.0
                } else {
                    (0..n)
                        .map(|i| link_pdf(cuts[cat_j - 1] - xb[i]))
                        .sum::<f64>()
                        / n as f64
                };
                let f_hi: f64 = if cat_j == j - 1 {
                    0.0
                } else {
                    (0..n).map(|i| link_pdf(cuts[cat_j] - xb[i])).sum::<f64>() / n as f64
                };
                effects.push((f_lo - f_hi) * params[k_idx]);
            }
        }
        let category_names: Vec<String> = (1..=j).map(|c| format!("P(Y={c})")).collect();
        return Ok(PluginValue::dict(vec![
            (
                "variable_names",
                PluginValue::List(names.into_iter().map(PluginValue::Text).collect()),
            ),
            (
                "category_names",
                PluginValue::List(category_names.into_iter().map(PluginValue::Text).collect()),
            ),
            ("effects", PluginValue::float_array(effects)),
            ("n_obs", PluginValue::Int(n as i64)),
        ]));
    }
    let mle_kind = match op {
        "ame_logit_mle" => Some("logit"),
        "ame_probit_mle" => Some("probit"),
        _ => None,
    };
    let vcov = if let Some(kind) = mle_kind {
        let y = Array1::from(plugin_value_f64_vec(arg(args, 4, "y")?, "y")?);
        let x_model = if args.len() > 5 && !matches!(args[5], PluginValue::Nil) {
            matrix_arg(args, 5, "x_model")?
        } else {
            x.clone()
        };
        binary_mle_vcov(kind, &params, &y, &x_model)
    } else if args.len() > 4 && !matches!(args[4], PluginValue::Nil) {
        Some(match &args[4] {
            PluginValue::Table(table) => table_all_f64_matrix(table, "vcov")?,
            _ => return Err(PluginError::new("margins: vcov must be a matrix table")),
        })
    } else {
        None
    };
    let mut result = match (op, &vcov) {
        ("ame_logit", Some(v)) => {
            greeners::margins::Margins::ame_logit_with_vcov(&params, &x, &names, v)
        }
        ("ame_logit", None) => greeners::margins::Margins::ame_logit(&params, &x, &names),
        ("ame_logit_mle", Some(v)) => {
            greeners::margins::Margins::ame_logit_with_vcov(&params, &x, &names, v)
        }
        ("ame_logit_mle", None) => greeners::margins::Margins::ame_logit(&params, &x, &names),
        ("ame_probit", Some(v)) => {
            greeners::margins::Margins::ame_probit_with_vcov(&params, &x, &names, v)
        }
        ("ame_probit", None) => greeners::margins::Margins::ame_probit(&params, &x, &names),
        ("ame_probit_mle", Some(v)) => {
            greeners::margins::Margins::ame_probit_with_vcov(&params, &x, &names, v)
        }
        ("ame_probit_mle", None) => greeners::margins::Margins::ame_probit(&params, &x, &names),
        ("ame_exponential", Some(v)) => {
            greeners::margins::Margins::ame_exponential_with_vcov(&params, &x, &names, v)
        }
        ("ame_exponential", None) => {
            greeners::margins::Margins::ame_exponential(&params, &x, &names)
        }
        other => {
            return Err(PluginError::new(format!(
                "margins: unknown op '{}'",
                other.0
            )))
        }
    };
    if mle_kind.is_some() {
        use statrs::distribution::{ContinuousCDF, Normal};
        let normal_dist = Normal::new(0.0, 1.0)
            .map_err(|e| PluginError::new(format!("normal distribution: {e}")))?;
        for i in 0..result.effects.len() {
            let se = result.std_errors[i];
            if se.is_finite() && se > 1e-15 {
                let z = result.effects[i] / se;
                result.z_values[i] = z;
                result.p_values[i] = 2.0 * (1.0 - normal_dist.cdf(z.abs()));
            }
        }
    }
    Ok(PluginValue::dict(vec![
        (
            "variable_names",
            PluginValue::List(
                result
                    .variable_names
                    .into_iter()
                    .map(PluginValue::Text)
                    .collect(),
            ),
        ),
        ("effects", PluginValue::float_array(result.effects)),
        ("std_errors", PluginValue::float_array(result.std_errors)),
        ("z_values", PluginValue::float_array(result.z_values)),
        ("p_values", PluginValue::float_array(result.p_values)),
        ("n_obs", PluginValue::Int(result.n_obs as i64)),
    ]))
}

pub(super) fn handle_predict(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    let op = option_string(options, "op")?
        .ok_or_else(|| PluginError::new("predict: op option is required"))?;
    let kind = arg(args, 0, "kind")?
        .as_str()
        .ok_or_else(|| PluginError::new("predict: kind must be a string"))?;
    let values = match op.as_str() {
        "binary" => predict_binary(kind, args)?,
        "ordered" => predict_ordered(kind, args)?,
        "beta" => predict_beta(kind, args)?,
        "zero_inflated" => predict_zero_inflated(kind, args)?,
        "cox" => predict_cox(kind, args)?,
        other => return Err(PluginError::new(format!("predict: unknown op '{other}'"))),
    };
    Ok(PluginValue::dict(vec![(
        "values",
        PluginValue::float_array(values),
    )]))
}

fn predict_binary(kind: &str, args: &[PluginValue]) -> Result<Vec<f64>, PluginError> {
    use statrs::distribution::{ContinuousCDF, Normal};

    let params = Array1::from(plugin_value_f64_vec(arg(args, 1, "params")?, "params")?);
    let x = matrix_arg(args, 2, "x")?;
    if x.ncols() != params.len() {
        return Err(PluginError::new(
            "predict Binary: design matrix dimension mismatch",
        ));
    }
    let eta = x.dot(&params);
    match kind {
        "logit" => Ok(eta.mapv(greeners::distributions::logistic).to_vec()),
        "probit" => {
            let normal = Normal::new(0.0, 1.0).map_err(|e| {
                PluginError::new(format!("predict Binary: normal distribution: {e}"))
            })?;
            Ok(eta.mapv(|value| normal.cdf(value)).to_vec())
        }
        other => Err(PluginError::new(format!(
            "predict Binary: unknown model kind '{other}'"
        ))),
    }
}

fn predict_ordered(kind: &str, args: &[PluginValue]) -> Result<Vec<f64>, PluginError> {
    use statrs::distribution::{ContinuousCDF, Normal};

    let params = Array1::from(plugin_value_f64_vec(arg(args, 1, "params")?, "params")?);
    let x = matrix_arg(args, 2, "x")?;
    let cuts = plugin_value_f64_vec(arg(args, 3, "cuts")?, "cuts")?;
    let n_categories = arg(args, 4, "n_categories")?
        .as_i64()
        .ok_or_else(|| PluginError::new("predict: n_categories must be integer"))?;
    let model_name = arg(args, 5, "model_name")?
        .as_str()
        .ok_or_else(|| PluginError::new("predict: model_name must be a string"))?;
    if n_categories <= 0 || x.ncols() != params.len() {
        return Err(PluginError::new(
            "predict Ordered: invalid model dimensions",
        ));
    }
    let n_categories = n_categories as usize;
    let is_logit = model_name.to_lowercase().contains("logit");
    let normal = Normal::new(0.0, 1.0)
        .map_err(|e| PluginError::new(format!("predict Ordered: normal distribution: {e}")))?;
    let link_cdf = |u: f64| -> f64 {
        if is_logit {
            greeners::distributions::logistic(u)
        } else {
            normal.cdf(u)
        }
    };
    let probs_row = |i: usize| -> Vec<f64> {
        let xb = x.row(i).dot(&params);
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
        "xb" => Ok(x.dot(&params).to_vec()),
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
                PluginError::new(format!(
                    "predict Ordered: '{s}' — use prN where N is the category (1-indexed)"
                ))
            })?;
            if cat == 0 || cat > n_categories {
                return Err(PluginError::new(format!(
                    "predict Ordered: category {cat} out of range 1..{n_categories}"
                )));
            }
            Ok((0..x.nrows()).map(|i| probs_row(i)[cat - 1]).collect())
        }
        "pr" => {
            let last = n_categories - 1;
            Ok((0..x.nrows()).map(|i| probs_row(i)[last]).collect())
        }
        k => Err(PluginError::new(format!(
            "predict Ordered: kind '{k}' unknown — use: pr, prN, yhat, xb"
        ))),
    }
}

fn nan_last_cmp(a: &f64, b: &f64) -> std::cmp::Ordering {
    match (a.is_nan(), b.is_nan()) {
        (false, false) => a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal),
        (true, false) => std::cmp::Ordering::Greater,
        (false, true) => std::cmp::Ordering::Less,
        (true, true) => std::cmp::Ordering::Equal,
    }
}

fn predict_beta(kind: &str, args: &[PluginValue]) -> Result<Vec<f64>, PluginError> {
    use statrs::distribution::{ContinuousCDF, Normal};

    let params = Array1::from(plugin_value_f64_vec(arg(args, 1, "params")?, "params")?);
    let x = matrix_arg(args, 2, "x")?;
    let link = arg(args, 3, "link")?.as_str().unwrap_or("logit");
    if x.ncols() != params.len() {
        return Err(PluginError::new(
            "predict BetaReg: design matrix dimension mismatch",
        ));
    }
    let eta = x.dot(&params);
    match kind {
        "pr" | "mu" | "fitted" => {
            let normal = Normal::new(0.0, 1.0).map_err(|e| {
                PluginError::new(format!("predict BetaReg: normal distribution: {e}"))
            })?;
            Ok(eta
                .iter()
                .map(|&value| match link {
                    "probit" => normal.cdf(value),
                    "cloglog" => 1.0 - (-value.exp()).exp(),
                    _ => greeners::distributions::logistic(value),
                })
                .collect())
        }
        "xb" => Ok(eta.to_vec()),
        k => Err(PluginError::new(format!(
            "predict BetaReg: kind '{k}' unknown — use: pr, xb"
        ))),
    }
}

fn predict_zero_inflated(kind: &str, args: &[PluginValue]) -> Result<Vec<f64>, PluginError> {
    let count_params = Array1::from(plugin_value_f64_vec(
        arg(args, 1, "count_params")?,
        "count_params",
    )?);
    let x_count = matrix_arg(args, 2, "x_count")?;
    let inflate_params = Array1::from(plugin_value_f64_vec(
        arg(args, 3, "inflate_params")?,
        "inflate_params",
    )?);
    let x_inflate = matrix_arg(args, 4, "x_inflate")?;
    let alpha = match arg(args, 5, "alpha")? {
        PluginValue::Float(value) => Some(*value),
        PluginValue::Int(value) => Some(*value as f64),
        _ => None,
    };
    if x_count.ncols() != count_params.len()
        || x_inflate.ncols() != inflate_params.len()
        || x_count.nrows() != x_inflate.nrows()
    {
        return Err(PluginError::new(
            "predict ZIP/ZINB: design matrix dimension mismatch",
        ));
    }
    let mu = x_count.dot(&count_params).mapv(f64::exp);
    let pi = x_inflate
        .dot(&inflate_params)
        .mapv(greeners::distributions::logistic);
    match kind {
        "count" | "mu" | "fitted" => Ok(((1.0 - &pi) * mu).to_vec()),
        "pr0" => {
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
        k => Err(PluginError::new(format!(
            "predict ZIP/ZINB: kind '{k}' unknown — use: count, pr0"
        ))),
    }
}

fn predict_cox(kind: &str, args: &[PluginValue]) -> Result<Vec<f64>, PluginError> {
    let params = Array1::from(plugin_value_f64_vec(arg(args, 1, "params")?, "params")?);
    let x = matrix_arg(args, 2, "x")?;
    if x.ncols() != params.len() {
        return Err(PluginError::new(
            "predict Cox: design matrix dimension mismatch",
        ));
    }
    match kind {
        "loghr" | "xb" => Ok(x.dot(&params).to_vec()),
        "hr" | "hazard" => Ok(x.dot(&params).mapv(f64::exp).to_vec()),
        k => Err(PluginError::new(format!(
            "predict Cox: kind '{k}' unknown — use: loghr, hr"
        ))),
    }
}

pub(super) fn handle_state_space(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, PluginError> {
    let op = option_string(options, "op")?.unwrap_or_else(|| "llt".into());
    if op != "llt" {
        return Err(PluginError::new(format!("state_space: unknown op '{op}'")));
    }
    let y = plugin_value_f64_vec(arg(args, 0, "y")?, "y")?;
    let sigma_obs = arg(args, 1, "sigma_obs")?
        .as_f64()
        .ok_or_else(|| PluginError::new("state_space: sigma_obs must be numeric"))?;
    let sigma_state = arg(args, 2, "sigma_state")?
        .as_f64()
        .ok_or_else(|| PluginError::new("state_space: sigma_state must be numeric"))?;
    let sigma_slope = arg(args, 3, "sigma_slope")?
        .as_f64()
        .ok_or_else(|| PluginError::new("state_space: sigma_slope must be numeric"))?;
    let h = ndarray::array![[1.0_f64, 0.0]];
    let f = ndarray::array![[1.0_f64, 1.0], [0.0, 1.0]];
    let r = Array2::<f64>::eye(2);
    let mut q = Array2::<f64>::zeros((2, 2));
    q[[0, 0]] = sigma_state.powi(2);
    q[[1, 1]] = sigma_slope.powi(2);
    let r_obs = Array2::from_elem((1, 1), sigma_obs.powi(2));
    let init_slope = if y.len() > 1 { y[1] - y[0] } else { 0.0 };
    let model = greeners::StateSpaceModel {
        h,
        f,
        r,
        q,
        r_obs,
        s0: Array1::from_vec(vec![y[0], init_slope]),
        p0: {
            let mut p = Array2::<f64>::zeros((2, 2));
            p[[0, 0]] = sigma_obs.powi(2) * 10.0;
            p[[1, 1]] = sigma_slope.powi(2) * 10.0;
            p
        },
    };
    let obs: Vec<Array1<f64>> = y.iter().map(|&v| Array1::from_vec(vec![v])).collect();
    let result = greeners::state_space_estimate(&model, &obs)
        .map_err(|e| PluginError::new(e.to_string()))?;
    let filtered_level: Vec<f64> = result.filtered_states.iter().map(|s| s[0]).collect();
    let filtered_slope: Vec<f64> = result
        .filtered_states
        .iter()
        .map(|s| s.get(1).copied().unwrap_or(f64::NAN))
        .collect();
    let smoothed_level: Vec<f64> = result.smoothed_states.iter().map(|s| s[0]).collect();
    let smoothed_slope: Vec<f64> = result
        .smoothed_states
        .iter()
        .map(|s| s.get(1).copied().unwrap_or(f64::NAN))
        .collect();
    Ok(PluginValue::dict(vec![
        ("log_likelihood", PluginValue::Float(result.log_likelihood)),
        ("n_obs", PluginValue::Int(result.n_obs as i64)),
        ("filtered_level", PluginValue::float_array(filtered_level)),
        ("filtered_slope", PluginValue::float_array(filtered_slope)),
        ("smoothed_level", PluginValue::float_array(smoothed_level)),
        ("smoothed_slope", PluginValue::float_array(smoothed_slope)),
    ]))
}
