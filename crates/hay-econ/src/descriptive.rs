use hayashi_lang::lang::ast::{Expr, Opt};
use hayashi_lang::lang::dap::model_expansion;
use hayashi_lang::lang::error::{HayashiError, Result};
use hayashi_lang::lang::host_extension::HostContext;
use hayashi_lang::lang::interpreter::value::Value;
use std::collections::HashMap;
use std::sync::Arc;

struct CodebookEntry {
    name: String,
    type_name: &'static str,
    obs: i64,
    missing: i64,
    unique: i64,
    mean: f64,
    sd: f64,
    min: f64,
    p25: f64,
    p50: f64,
    p75: f64,
    max: f64,
    trues: i64,
    falses: i64,
    values: String,
}

type CoefRow = (String, f64, Option<f64>, Option<f64>);

struct ModelInfo {
    label: String,
    coefs: Vec<CoefRow>,
    n: usize,
    r2: Option<f64>,
    adj_r2: Option<f64>,
    #[allow(dead_code)]
    ll: Option<f64>,
}

fn esttab_stars(p: Option<f64>) -> &'static str {
    match p {
        Some(p) if p < 0.01 => "***",
        Some(p) if p < 0.05 => "**",
        Some(p) if p < 0.10 => "*",
        _ => "",
    }
}

fn fit_float(fit: &std::collections::HashMap<String, Value>, keys: &[&str]) -> Option<f64> {
    for k in keys {
        if let Some(Value::Float(v)) = fit.get(*k) {
            return Some(*v);
        }
    }
    None
}

fn model_view_to_model_info(
    mv: &hayashi_lang::lang::interpreter::model_view::ModelView,
) -> ModelInfo {
    let coefs = mv.to_coef_rows();
    let n = mv.n_obs().unwrap_or(0);
    let r2 = mv
        .r_squared()
        .or_else(|| fit_float(&mv.fit, &["r2", "r_squared", "r_squared_overall"]));
    let adj_r2 = fit_float(&mv.fit, &["adj_r2", "adj_r_squared"]);
    let ll = fit_float(&mv.fit, &["log_lik", "log_likelihood"]);
    let label = if mv.type_name == "OrderedResult" {
        match mv.extras.get("model_name") {
            Some(Value::Str(name)) => name.clone(),
            _ => "Ordered".to_string(),
        }
    } else if mv.type_name == "PoissonResult" {
        "Poisson".to_string()
    } else if mv.type_name == "NegBinResult" {
        "NegBin".to_string()
    } else if mv.type_name == "GlmResult" {
        let family = match mv.extras.get("family") {
            Some(Value::Str(family)) => family.as_str(),
            _ => "Gaussian",
        };
        format!("GLM({family})")
    } else if mv.type_name == "GeeResult" {
        "GEE".to_string()
    } else if mv.type_name == "PanelResult" {
        "FE".to_string()
    } else if mv.type_name == "ReResult" {
        "RE".to_string()
    } else if mv.type_name == "QuantileResult" {
        let tau = fit_float(&mv.fit, &["tau"]).unwrap_or(0.5);
        format!("QReg(τ={tau:.2})")
    } else if mv.type_name == "BinaryResult" {
        match mv.extras.get("kind") {
            Some(Value::Str(kind)) if kind == "logit" => "Logit".to_string(),
            Some(Value::Str(kind)) if kind == "probit" => "Probit".to_string(),
            _ => "Binary".to_string(),
        }
    } else if mv.type_name == "AutoRegResult" {
        "AutoReg".to_string()
    } else if mv.type_name == "ArdlResult" {
        "ARDL".to_string()
    } else if mv.type_name == "GmmResult" {
        "GMM".to_string()
    } else if mv.type_name == "ConditionalResult" {
        match mv.extras.get("model_name") {
            Some(Value::Str(name)) => name.clone(),
            _ => "Conditional".to_string(),
        }
    } else if mv.type_name == "BetweenResult" {
        "Between".to_string()
    } else if mv.type_name == "AbResult" {
        "AB-GMM".to_string()
    } else if mv.type_name == "SysGmmResult" {
        "SysGMM".to_string()
    } else if mv.type_name == "PcseResult" {
        "PCSE".to_string()
    } else if mv.type_name == "PanelGlsResult" {
        match mv.extras.get("panels") {
            Some(Value::Str(panels)) if panels == "Correlated" => "XTGLS-C".to_string(),
            _ => "XTGLS-H".to_string(),
        }
    } else if mv.type_name == "FE2SLSResult" {
        "FE-IV".to_string()
    } else if mv.type_name == "CoxResult" {
        "CoxPH".to_string()
    } else if mv.type_name == "MixedResult" {
        "MixedLM".to_string()
    } else if mv.type_name == "TobitResult" {
        "Tobit".to_string()
    } else if mv.type_name == "HeckmanResult" {
        "Heckman".to_string()
    } else if mv.type_name == "RlmResult" {
        "RLM".to_string()
    } else if mv.type_name == "BetaResult" {
        "BetaReg".to_string()
    } else if mv.type_name == "GlsarResult" {
        "GLSAR".to_string()
    } else if mv.type_name == "OlsResult" {
        let suffix = match mv.extras.get("cov_type") {
            Some(Value::Str(cov)) => match cov.as_str() {
                "HC1" => " (robust)",
                "HC2" => " (HC2)",
                "HC3" => " (HC3)",
                "HC4" => " (HC4)",
                "NeweyWest" => " (NW)",
                "Clustered" => " (cluster)",
                "ClusteredTwoWay" => " (2w-cluster)",
                _ => "",
            },
            _ => "",
        };
        format!("OLS{suffix}")
    } else {
        mv.type_name.clone()
    };
    let mut coefs = coefs;
    if mv.type_name == "TobitResult" {
        if let Some(sigma) = fit_float(&mv.fit, &["sigma"]) {
            coefs.push(("_sigma".into(), sigma, None, None));
        }
    } else if mv.type_name == "HeckmanResult" {
        let delta = fit_float(&mv.fit, &["delta"]).unwrap_or(f64::NAN);
        let delta_se = fit_float(&mv.fit, &["delta_se"]);
        let n_selected = fit_float(&mv.fit, &["n_selected"]).unwrap_or(0.0);
        let dp = match delta_se {
            Some(se) if se > 0.0 && delta.is_finite() => {
                HostContext::t_pvalue_two(delta / se, n_selected)
            }
            _ => f64::NAN,
        };
        coefs.push(("_lambda".into(), delta, delta_se, Some(dp)));
    }
    ModelInfo {
        label,
        coefs,
        n,
        r2,
        adj_r2,
        ll,
    }
}

fn codebook_numeric_stats(vals: &[f64]) -> (f64, f64, f64, f64, f64, f64, f64, usize) {
    let n = vals.len();
    let mean = vals.iter().sum::<f64>() / n as f64;
    let var = vals.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n as f64 - 1.0).max(1.0);
    let sd = var.sqrt();
    let min = vals.iter().cloned().fold(f64::INFINITY, f64::min);
    let max = vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let mut sorted = vals.to_vec();
    sorted.sort_by(HostContext::nan_last_cmp);
    let pctile = |p: f64| -> f64 {
        let idx = (p * (n - 1) as f64).round() as usize;
        sorted[idx.min(n - 1)]
    };
    let mut unique = sorted.clone();
    unique.dedup();
    (
        mean,
        sd,
        min,
        pctile(0.25),
        pctile(0.50),
        pctile(0.75),
        max,
        unique.len(),
    )
}

pub(crate) struct DescriptiveHost<'a, 'b> {
    pub host: &'a mut HostContext<'b>,
}

impl<'a, 'b> DescriptiveHost<'a, 'b> {
    pub(crate) fn dispatch(
        &mut self,
        func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Option<Value>> {
        let value = match func {
            "describe" => Some(self.describe(func, args, opts, opt_map)?),
            "codebook" => Some(self.codebook(func, args, opts, opt_map)?),
            "format" | "fmt" => Some(self.format(func, args, opts, opt_map)?),
            "duplicates" => Some(self.duplicates(func, args, opts, opt_map)?),
            "label" => Some(self.label(func, args, opts, opt_map)?),
            "correlate" | "corr" | "pwcorr" => Some(self.correlate(func, args, opts, opt_map)?),
            "summarize" => Some(self.summarize(func, args, opts, opt_map)?),
            "eststo" | "est_store" => Some(self.eststo(func, args, opts, opt_map)?),
            "estclear" => Some(self.estclear(func, args, opts, opt_map)?),
            "esttab" => Some(self.esttab(func, args, opts, opt_map)?),
            "help" => Some(self.help(func, args, opts, opt_map)?),
            _ => None,
        };
        Ok(value)
    }
    pub(super) fn describe(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() != 1 {
            return Err(HayashiError::Runtime("describe() takes 1 argument".into()));
        }
        let df_name = match &args[0] {
            Expr::Var(n) => Some(n.clone()),
            _ => None,
        };
        match self.host.eval_expr(&args[0])? {
            Value::DataFrame(df) => {
                println!("{}", df);
                // mostrar labels se existirem
                if let Some(ref name) = df_name {
                    if let Some(var_labels) = self.host.var_labels(name) {
                        if !var_labels.is_empty() {
                            println!("\n  Labels:");
                            let mut sorted: Vec<_> = var_labels.iter().collect();
                            sorted.sort_by_key(|(k, _)| (*k).clone());
                            for (var, lbl) in sorted {
                                println!("    {:<20} {}", var, lbl);
                            }
                        }
                    }
                }
                // Return Nil to avoid the DataFrame being auto-printed a second time.
                Ok(Value::Nil)
            }
            _ => Err(HayashiError::Type("describe() requires a DataFrame".into())),
        }
    }

    pub(super) fn codebook(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime(
                "codebook(df [, var1, var2, ...])".into(),
            ));
        }
        let df = match self.host.eval_expr(&args[0])? {
            Value::DataFrame(df) => df,
            other => return Err(self.host.type_mismatch("DataFrame", &other)),
        };

        let requested: Vec<String> = if args.len() > 1 {
            self.host.resolve_var_list(&args[1..], &df)?
        } else {
            let mut names = df.column_names();
            names.sort();
            names
        };

        let sep = "─".repeat(76);
        println!("\n{:═^76}", " Codebook ");

        let mut rows: Vec<CodebookEntry> = Vec::new();
        for name in &requested {
            use hay_data::Column;
            let col = df
                .get_column(name)
                .map_err(|e| HayashiError::Runtime(e.to_string()))?;
            println!("\n{sep}");
            rows.push(match col {
                Column::Float(arr) => self.codebook_float(name, arr),
                Column::Int(arr) => self.codebook_int(name, arr),
                Column::String(arr) => self.codebook_string(name, arr),
                Column::Bool(arr) => self.codebook_bool(name, arr),
                _ => Self::codebook_other(name),
            });
        }
        println!("\n{sep}");
        println!();

        let mut columns = HashMap::new();
        columns.insert(
            "variable".into(),
            Value::List(Arc::new(
                rows.iter().map(|r| Value::Str(r.name.clone())).collect(),
            )),
        );
        columns.insert(
            "type".into(),
            Value::List(Arc::new(
                rows.iter()
                    .map(|r| Value::Str(r.type_name.into()))
                    .collect(),
            )),
        );
        columns.insert(
            "obs".into(),
            Value::List(Arc::new(rows.iter().map(|r| Value::Int(r.obs)).collect())),
        );
        columns.insert(
            "missing".into(),
            Value::List(Arc::new(
                rows.iter().map(|r| Value::Int(r.missing)).collect(),
            )),
        );
        columns.insert(
            "unique".into(),
            Value::List(Arc::new(
                rows.iter().map(|r| Value::Int(r.unique)).collect(),
            )),
        );
        columns.insert(
            "mean".into(),
            Value::List(Arc::new(
                rows.iter().map(|r| Value::Float(r.mean)).collect(),
            )),
        );
        columns.insert(
            "sd".into(),
            Value::List(Arc::new(rows.iter().map(|r| Value::Float(r.sd)).collect())),
        );
        columns.insert(
            "min".into(),
            Value::List(Arc::new(rows.iter().map(|r| Value::Float(r.min)).collect())),
        );
        columns.insert(
            "p25".into(),
            Value::List(Arc::new(rows.iter().map(|r| Value::Float(r.p25)).collect())),
        );
        columns.insert(
            "p50".into(),
            Value::List(Arc::new(rows.iter().map(|r| Value::Float(r.p50)).collect())),
        );
        columns.insert(
            "p75".into(),
            Value::List(Arc::new(rows.iter().map(|r| Value::Float(r.p75)).collect())),
        );
        columns.insert(
            "max".into(),
            Value::List(Arc::new(rows.iter().map(|r| Value::Float(r.max)).collect())),
        );
        columns.insert(
            "true".into(),
            Value::List(Arc::new(rows.iter().map(|r| Value::Int(r.trues)).collect())),
        );
        columns.insert(
            "false".into(),
            Value::List(Arc::new(
                rows.iter().map(|r| Value::Int(r.falses)).collect(),
            )),
        );
        columns.insert(
            "values".into(),
            Value::List(Arc::new(
                rows.iter().map(|r| Value::Str(r.values.clone())).collect(),
            )),
        );
        let cb_df = self.host.dict_to_dataframe(&columns)?;
        Ok(Value::DataFrame(Arc::new(cb_df)))
    }

    fn codebook_float(&self, name: &str, arr: &ndarray::Array1<f64>) -> CodebookEntry {
        let total = arr.len();
        let vals: Vec<f64> = arr.iter().copied().filter(|x| x.is_finite()).collect();
        let missing = total - vals.len();
        println!(
            "  {:<20} type: float    obs: {}    missing: {}",
            name, total, missing
        );
        if vals.is_empty() {
            return CodebookEntry {
                name: name.to_string(),
                type_name: "float",
                obs: total as i64,
                missing: missing as i64,
                unique: 0,
                mean: f64::NAN,
                sd: f64::NAN,
                min: f64::NAN,
                p25: f64::NAN,
                p50: f64::NAN,
                p75: f64::NAN,
                max: f64::NAN,
                trues: 0,
                falses: 0,
                values: String::new(),
            };
        }
        let (mean, sd, min, p25, p50, p75, max, unique) = codebook_numeric_stats(&vals);
        println!("  unique: {}    mean: {:.4}    sd: {:.4}", unique, mean, sd);
        println!(
            "  min: {:.4}    p25: {:.4}    p50: {:.4}    p75: {:.4}    max: {:.4}",
            min, p25, p50, p75, max
        );
        CodebookEntry {
            name: name.to_string(),
            type_name: "float",
            obs: total as i64,
            missing: missing as i64,
            unique: unique as i64,
            mean,
            sd,
            min,
            p25,
            p50,
            p75,
            max,
            trues: 0,
            falses: 0,
            values: String::new(),
        }
    }

    fn codebook_int(&self, name: &str, arr: &ndarray::Array1<i64>) -> CodebookEntry {
        let total = arr.len();
        let vals: Vec<f64> = arr.iter().map(|&x| x as f64).collect();
        println!("  {:<20} type: int      obs: {}    missing: 0", name, total);
        if vals.is_empty() {
            return CodebookEntry {
                name: name.to_string(),
                type_name: "int",
                obs: total as i64,
                missing: 0,
                unique: 0,
                mean: f64::NAN,
                sd: f64::NAN,
                min: f64::NAN,
                p25: f64::NAN,
                p50: f64::NAN,
                p75: f64::NAN,
                max: f64::NAN,
                trues: 0,
                falses: 0,
                values: String::new(),
            };
        }
        let (mean, sd, min, _, _, _, max, unique) = codebook_numeric_stats(&vals);
        println!("  unique: {}    mean: {:.4}    sd: {:.4}", unique, mean, sd);
        println!("  min: {:.0}    max: {:.0}", min, max);
        CodebookEntry {
            name: name.to_string(),
            type_name: "int",
            obs: total as i64,
            missing: 0,
            unique: unique as i64,
            mean,
            sd,
            min,
            p25: f64::NAN,
            p50: f64::NAN,
            p75: f64::NAN,
            max,
            trues: 0,
            falses: 0,
            values: String::new(),
        }
    }

    fn codebook_string(&self, name: &str, arr: &ndarray::Array1<String>) -> CodebookEntry {
        let total = arr.len();
        let non_empty = arr.iter().filter(|s: &&String| !s.is_empty()).count();
        let missing = total - non_empty;
        let mut unique: Vec<&str> = arr.iter().map(|s: &String| s.as_str()).collect();
        unique.sort();
        unique.dedup();
        println!(
            "  {:<20} type: string   obs: {}    missing: {}",
            name, total, missing
        );
        println!("  unique: {}", unique.len());
        let values = if unique.len() <= 10 {
            let examples: Vec<&str> = unique.iter().take(10).copied().collect();
            println!("  values: {}", examples.join(", "));
            examples.join(", ")
        } else {
            let first5: Vec<&str> = unique.iter().take(5).copied().collect();
            println!(
                "  values: {}, ... ({} more)",
                first5.join(", "),
                unique.len() - 5
            );
            format!("{}, ... ({} more)", first5.join(", "), unique.len() - 5)
        };
        CodebookEntry {
            name: name.to_string(),
            type_name: "string",
            obs: total as i64,
            missing: missing as i64,
            unique: unique.len() as i64,
            mean: f64::NAN,
            sd: f64::NAN,
            min: f64::NAN,
            p25: f64::NAN,
            p50: f64::NAN,
            p75: f64::NAN,
            max: f64::NAN,
            trues: 0,
            falses: 0,
            values,
        }
    }

    fn codebook_bool(&self, name: &str, arr: &ndarray::Array1<bool>) -> CodebookEntry {
        let total = arr.len();
        let trues = arr.iter().filter(|&&b| b).count();
        let falses = total - trues;
        println!("  {:<20} type: bool     obs: {}    missing: 0", name, total);
        println!("  true: {}    false: {}", trues, falses);
        CodebookEntry {
            name: name.to_string(),
            type_name: "bool",
            obs: total as i64,
            missing: 0,
            unique: 2,
            mean: f64::NAN,
            sd: f64::NAN,
            min: f64::NAN,
            p25: f64::NAN,
            p50: f64::NAN,
            p75: f64::NAN,
            max: f64::NAN,
            trues: trues as i64,
            falses: falses as i64,
            values: String::new(),
        }
    }

    fn codebook_other(name: &str) -> CodebookEntry {
        println!("  {:<20} type: other", name);
        CodebookEntry {
            name: name.to_string(),
            type_name: "other",
            obs: 0,
            missing: 0,
            unique: 0,
            mean: f64::NAN,
            sd: f64::NAN,
            min: f64::NAN,
            p25: f64::NAN,
            p50: f64::NAN,
            p75: f64::NAN,
            max: f64::NAN,
            trues: 0,
            falses: 0,
            values: String::new(),
        }
    }

    pub(super) fn format(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 2 {
            return Err(HayashiError::Runtime(
                "format(value, fmt_str) — e.g. format(3.14, \"%.2f\")".into(),
            ));
        }
        let val = match self.host.eval_expr(&args[0])? {
            Value::Float(f) => f,
            Value::Int(i) => i as f64,
            other => {
                return Err(HayashiError::Type(format!(
                    "format(): first argument must be numeric, not {other}"
                )))
            }
        };
        let fmt_s = match self.host.eval_expr(&args[1])? {
            Value::Str(s) => s,
            _ => {
                return Err(HayashiError::Type(
                    "format(): second argument must be string (e.g. \"%.2f\")".into(),
                ))
            }
        };
        // parse "%.Nf" → N decimal places
        let decimals: usize = if fmt_s.starts_with("%.") && fmt_s.ends_with('f') {
            fmt_s[2..fmt_s.len() - 1].parse().unwrap_or(4)
        } else if fmt_s.starts_with('%') && fmt_s.ends_with('f') {
            // "%f" without specifying decimals
            6
        } else {
            return Err(HayashiError::Runtime(format!(
                "format(): format string '{fmt_s}' not recognized (use \"%.Nf\")"
            )));
        };
        Ok(Value::Str(format!("{:.prec$}", val, prec = decimals)))
    }

    pub(super) fn duplicates(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 2 {
            return Err(HayashiError::Runtime(
                "duplicates(df, var [, action=report|drop|tag])".into(),
            ));
        }
        let df_name = match &args[0] {
            Expr::Var(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "duplicates(): first argument must be variable name".into(),
                ))
            }
        };
        let df = match self.host.get_value(&df_name) {
            Some(Value::DataFrame(d)) => d.clone(),
            _ => {
                return Err(HayashiError::Runtime(format!(
                    "'{df_name}' is not a DataFrame"
                )))
            }
        };
        let var_name = match &args[1] {
            Expr::Var(n) | Expr::Str(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "duplicates(): second argument must be column name".into(),
                ))
            }
        };
        let action = match opt_map.get("action") {
            Some(Value::Str(s)) => s.clone(),
            None => "report".into(),
            _ => "report".into(),
        };

        let col = self.host.column_f64(&df, &var_name)?;
        let n = col.len();

        // count occurrences of each value
        let mut counts: HashMap<i64, usize> = HashMap::new();
        for &v in col.iter() {
            let key = v.to_bits() as i64;
            *counts.entry(key).or_insert(0) += 1;
        }

        let n_dup: usize = counts.values().filter(|&&c| c > 1).map(|c| c - 1).sum();
        let n_unique = counts.len();

        match action.as_str() {
            "report" => {
                let mut display = String::new();
                display.push_str(&format!("duplicates report: {var_name}\n"));
                display.push_str(&format!("  observations:    {n}\n"));
                display.push_str(&format!("  unique values: {n_unique}\n"));
                display.push_str(&format!("  duplicates:    {n_dup}\n"));
                let summary = format!("duplicates report for {var_name}: {n_dup} duplicates");
                let fields = vec![
                    ("action".to_string(), Value::Str("report".into())),
                    ("df".to_string(), Value::Str(df_name.clone())),
                    ("variable".to_string(), Value::Str(var_name.clone())),
                    ("observations".to_string(), Value::Int(n as i64)),
                    ("unique".to_string(), Value::Int(n_unique as i64)),
                    ("duplicates".to_string(), Value::Int(n_dup as i64)),
                ];
                Ok(model_expansion::model_result(
                    display,
                    summary,
                    "duplicates",
                    fields,
                ))
            }
            "drop" => {
                let mut seen: std::collections::HashSet<i64> = std::collections::HashSet::new();
                let keep: Vec<usize> = (0..n)
                    .filter(|&i| {
                        let key = col[i].to_bits() as i64;
                        seen.insert(key)
                    })
                    .collect();
                let new_df = df
                    .iloc(Some(&keep), None)
                    .map_err(|e| HayashiError::Runtime(e.to_string()))?;
                let remaining = new_df.n_rows();
                let mut display = String::new();
                display.push_str(&format!(
                    "duplicates drop: {n_dup} obs removed, {remaining} remaining\n"
                ));
                self.host
                    .set_value(&df_name, Value::DataFrame(Arc::new(new_df)))?;
                let summary = format!("dropped {n_dup} duplicate observations from {df_name}");
                let fields = vec![
                    ("action".to_string(), Value::Str("drop".into())),
                    ("df".to_string(), Value::Str(df_name.clone())),
                    ("variable".to_string(), Value::Str(var_name.clone())),
                    ("removed".to_string(), Value::Int(n_dup as i64)),
                    ("remaining".to_string(), Value::Int(remaining as i64)),
                ];
                Ok(model_expansion::model_result(
                    display,
                    summary,
                    "duplicates",
                    fields,
                ))
            }
            "tag" => {
                let dup_col: Vec<f64> = (0..n)
                    .map(|i| {
                        let key = col[i].to_bits() as i64;
                        *counts.get(&key).unwrap_or(&1) as f64
                    })
                    .collect();
                let mut df_mut = df.clone();
                let arr = ndarray::Array1::from(dup_col);
                Arc::make_mut(&mut df_mut)
                    .insert("_dup".to_string(), arr)
                    .map_err(|e| HayashiError::Runtime(e.to_string()))?;
                let mut display = String::new();
                display.push_str(&format!(
                    "duplicates tag: _dup column generated ({n_dup} duplicates)\n"
                ));
                self.host.set_value(&df_name, Value::DataFrame(df_mut))?;
                let summary = format!("tagged {n_dup} duplicates in {df_name}.{var_name}");
                let fields = vec![
                    ("action".to_string(), Value::Str("tag".into())),
                    ("df".to_string(), Value::Str(df_name.clone())),
                    ("variable".to_string(), Value::Str(var_name.clone())),
                    ("column".to_string(), Value::Str("_dup".into())),
                    ("duplicates".to_string(), Value::Int(n_dup as i64)),
                ];
                Ok(model_expansion::model_result(
                    display,
                    summary,
                    "duplicates",
                    fields,
                ))
            }
            other => Err(HayashiError::Runtime(format!(
                "duplicates(): action '{other}' unknown (report|drop|tag)"
            ))),
        }
    }

    pub(super) fn label(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.len() < 3 {
            return Err(HayashiError::Runtime(
                "label(df, var, \"description\")".into(),
            ));
        }
        let df_name = match &args[0] {
            Expr::Var(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "label(): first argument must be DataFrame name".into(),
                ))
            }
        };
        let var_name = match &args[1] {
            Expr::Var(n) | Expr::Str(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "label(): second argument must be variable name".into(),
                ))
            }
        };
        let description = match self.host.eval_expr(&args[2])? {
            Value::Str(s) => s,
            _ => {
                return Err(HayashiError::Type(
                    "label(): third argument must be string".into(),
                ))
            }
        };
        self.host.set_var_label(&df_name, &var_name, &description);
        let display = format!("label {df_name}.{var_name} = \"{description}\"");
        let summary = format!("set label for {df_name}.{var_name}");
        let fields = vec![
            ("df".to_string(), Value::Str(df_name.clone())),
            ("variable".to_string(), Value::Str(var_name.clone())),
            ("label".to_string(), Value::Str(description.clone())),
        ];
        Ok(model_expansion::model_result(
            display, summary, "label", fields,
        ))
    }

    pub(super) fn correlate(
        &mut self,
        func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime(
                "correlate() requires a DataFrame as first argument".into(),
            ));
        }
        let df = match self.host.eval_expr(&args[0])? {
            Value::DataFrame(df) => df,
            other => return Err(self.host.type_mismatch("DataFrame", &other)),
        };

        // requested variables or all numeric
        let names: Vec<String> = if args.len() > 1 {
            self.host.resolve_var_list(&args[1..], &df)?
        } else {
            use hay_data::Column;
            let mut ns: Vec<String> = df
                .column_names()
                .into_iter()
                .filter(|n| matches!(df.get_column(n), Ok(Column::Float(_)) | Ok(Column::Int(_))))
                .collect();
            ns.sort();
            ns
        };

        if names.len() < 2 {
            return Err(HayashiError::Runtime(
                "correlate() needs at least 2 numeric variables".into(),
            ));
        }

        let mut sorted_names = names.clone();
        sorted_names.sort();
        let refs: Vec<&str> = sorted_names.iter().map(String::as_str).collect();
        let sub = df
            .select(&refs)
            .map_err(|e| HayashiError::Runtime(e.to_string()))?;
        let mat = sub
            .corr()
            .map_err(|e| HayashiError::Runtime(e.to_string()))?;

        let col_w = 10usize;
        let row_label_w = 16usize;
        let trunc = |s: &str, w: usize| {
            if s.len() > w {
                s[..w].to_string()
            } else {
                s.to_string()
            }
        };

        // header
        print!("{:>width$} |", "", width = row_label_w);
        for name in &sorted_names {
            print!(" {:>width$}", trunc(name, col_w), width = col_w);
        }
        println!();
        println!(
            "{}-+{}",
            "-".repeat(row_label_w),
            "-".repeat((col_w + 1) * sorted_names.len())
        );

        // p-value: t = r*sqrt(n-2)/sqrt(1-r²), df=n-2
        let show_stars = func == "pwcorr" || matches!(opt_map.get("star"), Some(Value::Bool(true)));
        let n_obs = df.n_rows() as f64;
        let corr_pval = |r: f64| -> f64 {
            if n_obs <= 2.0 || (1.0 - r * r) <= 0.0 {
                return 1.0;
            }
            let t = r * (n_obs - 2.0).sqrt() / (1.0 - r * r).sqrt();
            HostContext::t_pvalue_two(t, n_obs - 2.0)
        };
        let star = |p: f64| -> &str {
            if p < 0.01 {
                "***"
            } else if p < 0.05 {
                "**"
            } else if p < 0.10 {
                "*"
            } else {
                ""
            }
        };

        let mut var1 = Vec::new();
        let mut var2 = Vec::new();
        let mut r_vec = Vec::new();
        let mut p_vec = Vec::new();
        for (i, row_name) in sorted_names.iter().enumerate() {
            print!(
                "{:>width$} |",
                trunc(row_name, row_label_w),
                width = row_label_w
            );
            for j in 0..=i {
                let r = mat[[i, j]];
                if i >= j {
                    var1.push(Value::Str(sorted_names[i].clone()));
                    var2.push(Value::Str(sorted_names[j].clone()));
                    r_vec.push(Value::Float(r));
                    let p = if i == j { 0.0 } else { corr_pval(r) };
                    p_vec.push(Value::Float(p));
                }
                if show_stars && i != j {
                    let s = star(corr_pval(r));
                    print!(" {:>7.4}{:<3}", r, s);
                } else {
                    print!(" {:>10.4}", r);
                }
            }
            println!();
        }
        if show_stars {
            println!("* p<0.10  ** p<0.05  *** p<0.01");
        }
        println!();

        let mut columns = HashMap::new();
        columns.insert("var1".into(), Value::List(Arc::new(var1)));
        columns.insert("var2".into(), Value::List(Arc::new(var2)));
        columns.insert("r".into(), Value::List(Arc::new(r_vec)));
        columns.insert("p".into(), Value::List(Arc::new(p_vec)));
        let df = self.host.dict_to_dataframe(&columns)?;
        Ok(Value::DataFrame(Arc::new(df)))
    }

    pub(super) fn summarize(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime(
                "summarize() requires a DataFrame as first argument".into(),
            ));
        }
        let df = match self.host.eval_expr(&args[0])? {
            Value::DataFrame(df) => df,
            other => return Err(self.host.type_mismatch("DataFrame", &other)),
        };

        let requested: Vec<String> = if args.len() > 1 {
            self.host.resolve_var_list(&args[1..], &df)?
        } else {
            let mut names = df.column_names();
            names.sort();
            names
        };

        let detail = matches!(opt_map.get("detail"), Some(Value::Bool(true)))
            || matches!(opt_map.get("d"), Some(Value::Bool(true)));
        let quiet = self.host.is_capturing();

        if !quiet {
            println!(
                "\n{:<16} {:>9}  {:>7}  {:>12} {:>12} {:>12} {:>12}",
                "Variable", "Obs", "Missing", "Mean", "Std. Dev.", "Min", "Max"
            );
            println!("{}", "-".repeat(91));
        }

        let mut result_dicts: Vec<(String, HashMap<String, Value>)> = Vec::new();

        for name in &requested {
            if let Some(d) = self.summarize_variable(name, &df, detail, quiet)? {
                result_dicts.push((name.clone(), d));
            }
        }
        if !quiet {
            println!();
        }

        if result_dicts.len() == 1 {
            let (_, d) = result_dicts.into_iter().next().unwrap();
            Ok(Value::Dict(Arc::new(d)))
        } else {
            let mut outer = HashMap::new();
            for (name, d) in result_dicts {
                outer.insert(name, Value::Dict(Arc::new(d)));
            }
            Ok(Value::Dict(Arc::new(outer)))
        }
    }

    fn summarize_variable(
        &self,
        name: &str,
        df: &hay_data::DataFrame,
        detail: bool,
        quiet: bool,
    ) -> Result<Option<HashMap<String, Value>>> {
        use hay_data::Column;
        let col = df
            .get_column(name)
            .map_err(|e| HayashiError::Runtime(e.to_string()))?;

        let (n_total, n_missing, vals): (usize, usize, Vec<f64>) = match col {
            Column::Float(arr) => {
                let total = arr.len();
                let vals: Vec<f64> = arr.iter().copied().filter(|x| x.is_finite()).collect();
                let missing = total - vals.len();
                (total, missing, vals)
            }
            Column::Int(arr) => {
                let vals: Vec<f64> = arr.iter().map(|&x| x as f64).collect();
                (vals.len(), 0, vals)
            }
            _ => {
                if !quiet {
                    println!("{:<16} {:>9}  {:>7}", name, "(non-numeric)", "");
                }
                return Ok(None);
            }
        };

        let n = vals.len();
        if n == 0 {
            if !quiet {
                println!("{:<16} {:>9}  {:>7}  (all missing)", name, 0, n_total);
            }
            return Ok(None);
        }

        let mean = vals.iter().sum::<f64>() / n as f64;
        let variance =
            vals.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n as f64 - 1.0).max(1.0);
        let sd = variance.sqrt();
        let min = vals.iter().cloned().fold(f64::INFINITY, f64::min);
        let max = vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);

        if !quiet {
            let miss_str = if n_missing > 0 {
                format!("{}", n_missing)
            } else {
                String::new()
            };
            println!(
                "{:<16} {:>9}  {:>7}  {:>12.4} {:>12.4} {:>12.4} {:>12.4}",
                name, n, miss_str, mean, sd, min, max
            );
        }

        let mut d = HashMap::new();
        d.insert("N".into(), Value::Int(n as i64));
        d.insert("missing".into(), Value::Int(n_missing as i64));
        d.insert("mean".into(), Value::Float(mean));
        d.insert("sd".into(), Value::Float(sd));
        d.insert("min".into(), Value::Float(min));
        d.insert("max".into(), Value::Float(max));
        d.insert("variance".into(), Value::Float(variance));

        if detail {
            let mut sorted = vals.clone();
            sorted.sort_by(HostContext::nan_last_cmp);
            let pctile = |p: f64| -> f64 {
                let idx = (p * (n - 1) as f64).round() as usize;
                sorted[idx.min(n - 1)]
            };
            let p1 = pctile(0.01);
            let p5 = pctile(0.05);
            let p10 = pctile(0.10);
            let p25 = pctile(0.25);
            let p50 = pctile(0.50);
            let p75 = pctile(0.75);
            let p90 = pctile(0.90);
            let p95 = pctile(0.95);
            let p99 = pctile(0.99);
            let skew = if n > 2 {
                let m3 = vals.iter().map(|x| ((x - mean) / sd).powi(3)).sum::<f64>();
                m3 * n as f64 / ((n - 1) as f64 * (n - 2) as f64)
            } else {
                f64::NAN
            };
            let kurt = if n > 3 {
                let m4 = vals.iter().map(|x| ((x - mean) / sd).powi(4)).sum::<f64>() / n as f64;
                m4
            } else {
                f64::NAN
            };
            if !quiet {
                println!("         Percentiles:");
                println!("          1%  {:>10.4}       Skewness  {:>10.4}", p1, skew);
                println!("          5%  {:>10.4}       Kurtosis  {:>10.4}", p5, kurt);
                println!("         10%  {:>10.4}", p10);
                println!(
                    "         25%  {:>10.4}       Variance  {:>10.4}",
                    p25, variance
                );
                println!("         50%  {:>10.4}", p50);
                println!("         75%  {:>10.4}", p75);
                println!("         90%  {:>10.4}", p90);
                println!("         95%  {:>10.4}", p95);
                println!("         99%  {:>10.4}", p99);
            }
            d.insert("p1".into(), Value::Float(p1));
            d.insert("p5".into(), Value::Float(p5));
            d.insert("p10".into(), Value::Float(p10));
            d.insert("p25".into(), Value::Float(p25));
            d.insert("p50".into(), Value::Float(p50));
            d.insert("p75".into(), Value::Float(p75));
            d.insert("p90".into(), Value::Float(p90));
            d.insert("p95".into(), Value::Float(p95));
            d.insert("p99".into(), Value::Float(p99));
            d.insert("skewness".into(), Value::Float(skew));
            d.insert("kurtosis".into(), Value::Float(kurt));
        }
        Ok(Some(d))
    }

    pub(super) fn eststo(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime("eststo(model)".into()));
        }
        let val = self.host.eval_expr(&args[0])?;
        let n = self.host.stored_models_len() + 1;
        self.host.push_stored_model(val);
        println!(
            "eststo: model {n} stored ({} total)",
            self.host.stored_models_len()
        );
        Ok(Value::Int(n as i64))
    }

    pub(super) fn estclear(
        &mut self,
        _func: &str,
        _args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let n = self.host.stored_models_len();
        self.host.clear_stored_models();
        println!("estclear: {n} models removed");
        Ok(Value::Int(n as i64))
    }
    pub(super) fn esttab(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        // sem args → usa modelos acumulados via eststo
        let use_stored = args.is_empty();
        if use_stored && self.host.stored_models_len() == 0 {
            return Err(HayashiError::Runtime(
                "esttab() requires models — pass as args or use eststo() first".into(),
            ));
        }

        let fmt = match opt_map.get("fmt") {
            Some(Value::Str(s)) => s.clone(),
            None => "txt".to_string(),
            _ => return Err(HayashiError::Type("fmt= must be a string".into())),
        };
        let out_path = match opt_map.get("path") {
            Some(Value::Str(s)) => Some(s.clone()),
            None => None,
            _ => return Err(HayashiError::Type("path= must be a string".into())),
        };

        // helpers: esttab_parse_csv, esttab_stars, esttab_extract_std

        let mut models: Vec<ModelInfo> = Vec::new();
        let model_vals: Vec<Value> = if use_stored {
            self.host.stored_models_clone()
        } else {
            let mut vals = Vec::new();
            for a in args {
                let v = self.host.eval_expr(a)?;
                if let Value::List(items) = v {
                    vals.extend(items.iter().cloned());
                } else {
                    vals.push(v);
                }
            }
            vals
        };
        for val in model_vals {
            // Use the canonical ModelView for any single-equation regression-like
            // estimator.  Models with special esttab formatting (OLS covariance
            // labels, thresholds, lambdas, multi-equation systems, or non-β
            // results) fall through to the explicit match arms below.
            if let Some(mv) = val.to_model_view() {
                let skip = matches!(
                    mv.type_name.as_str(),
                    "ZeroInflatedResult"
                        | "SurResult"
                        | "RollingResult"
                        | "RecursiveLSResult"
                        | "MNLogitResult"
                        | "DidResult"
                        | "KMResult"
                        | "RdResult"
                        | "SynthResult"
                        | "PsmResult"
                        | "VarmaResult"
                        | "MarkovSwitchingResult"
                        | "LocalLevelResult"
                        | "DecompResult"
                        | "MstlResult"
                        | "UCResult"
                        | "GamResult"
                        | "MiceResult"
                        | "MSARResult"
                        | "SVarResult"
                        | "ThreeSLSResult"
                        | "DFMResult"
                        | "EtsResult"
                        | "ThresholdResult"
                        | "VarResult"
                        | "VecmResult"
                        | "PcaResult"
                        | "FactorResult"
                        | "GmmClusteringResult"
                        | "HierarchicalResult"
                        | "SpectralResult"
                        | "KmeansResult"
                        | "DbscanResult"
                        | "IsotonicResult"
                        | "KdeResult"
                        | "BartResult"
                        | "GpResult"
                        | "LowessResult"
                );
                if !skip && !mv.to_coef_rows().is_empty() {
                    models.push(model_view_to_model_info(&mv));
                    continue;
                }
            }
            match val {
                Value::Model(m) => {
                    let message = match m.type_name() {
                        "ZeroInflatedResult" => {
                            "esttab() does not support zip/zinb (two equations) — use print()"
                        }
                        "MNLogitResult" => {
                            "esttab() does not support mlogit (multiple equations) — use print()"
                        }
                        "ThresholdResult" => {
                            "esttab() does not support panel threshold (two regimes) — use print()"
                        }
                        "DecompResult" | "MstlResult" => {
                            "esttab() does not support seasonal decomposition — use print()"
                        }
                        "UCResult" => {
                            "esttab() does not support UCM (variance parameters, not β) — use print()"
                        }
                        "EtsResult" => {
                            "esttab() does not support ETS (smoothing parameters) — use print()"
                        }
                        "VarmaResult" => {
                            "esttab() does not support VARMA (state-space parameters) — use print()"
                        }
                        "MSARResult" => {
                            "esttab() does not support Markov-AR (regime parameters) — use print()"
                        }
                        "MarkovSwitchingResult" => {
                            "esttab() does not support Markov Switching — use print() to see regime parameters"
                        }
                        "LocalLevelResult" => {
                            "esttab() does not support Kalman local-level models — use print()"
                        }
                        "LowessResult" => {
                            "esttab() does not support lowess — use predict to extract smoothed values"
                        }
                        "RollingResult" | "RecursiveLSResult" => {
                            "esttab() does not support rolling/recursive — coefficients vary over time; use print()"
                        }
                        "DidResult" => {
                            "esttab() does not support did/km — result has its own format; use print()"
                        }
                        "KMResult" => {
                            "esttab() does not support did/km — result has its own format; use print()"
                        }
                        "RdResult" | "SynthResult" | "PsmResult" => {
                            "esttab() does not support causal estimators (rd, psm, synth) — use print()"
                        }
                        "MiceResult" => {
                            "esttab() does not support MICE (multiple datasets) — estimate model in each dataset and use Rubin's rules"
                        }
                        "GamResult" => {
                            "esttab() does not support GAM (smooth terms do not have a standard β table) — use print()"
                        }
                        "VarResult" => {
                            "esttab() does not support VAR (multi-equation) — use print()"
                        }
                        "VecmResult" => {
                            "esttab() does not support VECM (cointegration matrices) — use print()"
                        }
                        "SVarResult" => {
                            "esttab() does not support SVAR (structural A/B matrices) — use print()"
                        }
                        _ => "esttab() does not support this model type",
                    };
                    return Err(HayashiError::Runtime(message.into()));
                }
                _ => {
                    return Err(HayashiError::Type(
                        "esttab(): model type not supported — use print()".into(),
                    ))
                }
            }
        }

        // union of variable names in order of first occurrence
        let mut all_vars: Vec<String> = Vec::new();
        let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
        for mi in &models {
            let coefs = &mi.coefs;
            for (nm, _, _, _) in coefs {
                if seen.insert(nm.clone()) {
                    all_vars.push(nm.clone());
                }
            }
        }

        // Build long-format table for return value
        let mut tab_var: Vec<Value> = Vec::new();
        let mut tab_model: Vec<Value> = Vec::new();
        let mut tab_coef: Vec<Value> = Vec::new();
        let mut tab_se: Vec<Value> = Vec::new();
        let mut tab_p: Vec<Value> = Vec::new();
        let mut tab_n: Vec<Value> = Vec::new();
        let mut tab_r2: Vec<Value> = Vec::new();
        let mut tab_adj_r2: Vec<Value> = Vec::new();
        for (m_idx, mi) in models.iter().enumerate() {
            let model_label = format!("({}) {}", m_idx + 1, mi.label);
            for var in &all_vars {
                let row = mi.coefs.iter().find(|(nm, _, _, _)| nm == var);
                let (c, se, p) = match row {
                    Some((_, c, se, p)) => (*c, *se, *p),
                    None => (f64::NAN, None, None),
                };
                tab_var.push(Value::Str(var.clone()));
                tab_model.push(Value::Str(model_label.clone()));
                tab_coef.push(Value::Float(c));
                tab_se.push(Value::Float(se.unwrap_or(f64::NAN)));
                tab_p.push(Value::Float(p.unwrap_or(f64::NAN)));
                tab_n.push(Value::Int(mi.n as i64));
                tab_r2.push(Value::Float(mi.r2.unwrap_or(f64::NAN)));
                tab_adj_r2.push(Value::Float(mi.adj_r2.unwrap_or(f64::NAN)));
            }
        }

        let n_models = models.len();
        let col_w = 16usize;
        let label_w = all_vars.iter().map(|s| s.len()).max().unwrap_or(8).max(12) + 2;
        let total_w = label_w + n_models * (col_w + 1);

        // build content (txt or latex)
        let mut buf = String::new();

        if fmt == "latex" || fmt == "tex" {
            buf.push_str("\\begin{tabular}{l");
            for _ in 0..n_models {
                buf.push('r');
            }
            buf.push_str("}\n\\hline\\hline\n");
            // header
            buf.push_str(" &");
            for (i, mi) in models.iter().enumerate() {
                let label = &mi.label;
                buf.push_str(&format!(" ({}) {}", i + 1, label));
                if i + 1 < n_models {
                    buf.push('&');
                }
            }
            buf.push_str(" \\\\\n\\hline\n");

            for var in &all_vars {
                if var == "_cons" {
                    continue;
                } // _cons vai no final
                buf.push_str(&var.to_string());
                for mi in &models {
                    let coefs = &mi.coefs;
                    let row = coefs.iter().find(|(nm, _, _, _)| nm == var);
                    match row {
                        Some((_, c, _, p)) => {
                            buf.push_str(&format!(" & {:.4}{}", c, esttab_stars(*p)))
                        }
                        None => buf.push_str(" &"),
                    }
                }
                buf.push_str(" \\\\\n");
                // SE linha
                let has_se = models.iter().any(|mi| {
                    mi.coefs
                        .iter()
                        .find(|(nm, _, _, _)| nm == var)
                        .and_then(|(_, _, se, _)| *se)
                        .is_some()
                });
                if has_se {
                    buf.push(' ');
                    for mi in &models {
                        let coefs = &mi.coefs;
                        let row = coefs.iter().find(|(nm, _, _, _)| nm == var);
                        match row.and_then(|(_, _, se, _)| *se) {
                            Some(se) => buf.push_str(&format!(" & ({:.4})", se)),
                            None => buf.push_str(" &"),
                        }
                    }
                    buf.push_str(" \\\\\n");
                }
            }
            // _cons at the end
            if all_vars.iter().any(|v| v == "_cons") {
                buf.push_str("Constant");
                for mi in &models {
                    let coefs = &mi.coefs;
                    let row = coefs.iter().find(|(nm, _, _, _)| nm == "_cons");
                    match row {
                        Some((_, c, _, p)) => {
                            buf.push_str(&format!(" & {:.4}{}", c, esttab_stars(*p)))
                        }
                        None => buf.push_str(" &"),
                    }
                }
                buf.push_str(" \\\\\n");
                let has_se = models.iter().any(|mi| {
                    mi.coefs
                        .iter()
                        .find(|(nm, _, _, _)| nm == "_cons")
                        .and_then(|(_, _, se, _)| *se)
                        .is_some()
                });
                if has_se {
                    buf.push(' ');
                    for mi in &models {
                        let coefs = &mi.coefs;
                        let row = coefs.iter().find(|(nm, _, _, _)| nm == "_cons");
                        match row.and_then(|(_, _, se, _)| *se) {
                            Some(se) => buf.push_str(&format!(" & ({:.4})", se)),
                            None => buf.push_str(" &"),
                        }
                    }
                    buf.push_str(" \\\\\n");
                }
            }
            buf.push_str("\\hline\nN");
            for mi in &models {
                buf.push_str(&format!(" & {}", mi.n));
            }
            buf.push_str(" \\\\\n");
            if models.iter().any(|mi| mi.r2.is_some()) {
                buf.push_str("$R^2$");
                for mi in &models {
                    match mi.r2 {
                        Some(v) => buf.push_str(&format!(" & {:.4}", v)),
                        None => buf.push_str(" &"),
                    }
                }
                buf.push_str(" \\\\\n");
            }
            if models.iter().any(|mi| mi.adj_r2.is_some()) {
                buf.push_str("Adj. $R^2$");
                for mi in &models {
                    match mi.adj_r2 {
                        Some(v) => buf.push_str(&format!(" & {:.4}", v)),
                        None => buf.push_str(" &"),
                    }
                }
                buf.push_str(" \\\\\n");
            }
            buf.push_str("\\hline\\hline\n\\end{tabular}\n");
            buf.push_str("\\footnotesize{* p$<$0.10, ** p$<$0.05, *** p$<$0.01}\n");
        } else {
            // ── ASCII txt ─────────────────────────────────────────────
            let sep = "─".repeat(total_w);

            // header: numbering
            let mut line = format!("{:<lw$}", "", lw = label_w);
            for i in 0..n_models {
                line.push_str(&format!(" {:>cw$}", format!("({})", i + 1), cw = col_w));
            }
            buf.push_str(&format!("{line}\n"));

            // header: labels
            let mut line = format!("{:<lw$}", "", lw = label_w);
            for mi in &models {
                line.push_str(&format!(" {:>cw$}", mi.label, cw = col_w));
            }
            buf.push_str(&format!("{line}\n"));
            buf.push_str(&format!("{sep}\n"));

            let print_var = |var: &str, buf: &mut String| {
                // linha de coeficientes
                let display_name = if var == "_cons" { "Constant" } else { var };
                let mut line = format!("{:<lw$}", display_name, lw = label_w);
                for mi in &models {
                    let coefs = &mi.coefs;
                    let row = coefs.iter().find(|(nm, _, _, _)| nm == var);
                    match row {
                        Some((_, c, _, p)) => {
                            let s = esttab_stars(*p);
                            let cell = format!("{:.4}{}", c, s);
                            line.push_str(&format!(" {:>cw$}", cell, cw = col_w));
                        }
                        None => line.push_str(&format!(" {:>cw$}", "", cw = col_w)),
                    }
                }
                buf.push_str(&format!("{line}\n"));

                // standard error row
                let has_se = models.iter().any(|mi| {
                    mi.coefs
                        .iter()
                        .find(|(nm, _, _, _)| nm == var)
                        .and_then(|(_, _, se, _)| *se)
                        .is_some()
                });
                if has_se {
                    let mut line = format!("{:<lw$}", "", lw = label_w);
                    for mi in &models {
                        let coefs = &mi.coefs;
                        let row = coefs.iter().find(|(nm, _, _, _)| nm == var);
                        match row.and_then(|(_, _, se, _)| *se) {
                            Some(se) => line.push_str(&format!(
                                " {:>cw$}",
                                format!("({:.4})", se),
                                cw = col_w
                            )),
                            None => line.push_str(&format!(" {:>cw$}", "", cw = col_w)),
                        }
                    }
                    buf.push_str(&format!("{line}\n"));
                }
            };

            for var in &all_vars {
                if var == "_cons" {
                    continue;
                }
                print_var(var, &mut buf);
            }
            if all_vars.iter().any(|v| v == "_cons") {
                print_var("_cons", &mut buf);
            }

            buf.push_str(&format!("{sep}\n"));
            let mut line = format!("{:<lw$}", "N", lw = label_w);
            for mi in &models {
                line.push_str(&format!(" {:>cw$}", mi.n, cw = col_w));
            }
            buf.push_str(&format!("{line}\n"));
            if models.iter().any(|mi| mi.r2.is_some()) {
                let mut line = format!("{:<lw$}", "R²", lw = label_w);
                for mi in &models {
                    match mi.r2 {
                        Some(v) => line.push_str(&format!(" {:>cw$.4}", v, cw = col_w)),
                        None => line.push_str(&format!(" {:>cw$}", "", cw = col_w)),
                    }
                }
                buf.push_str(&format!("{line}\n"));
            }
            if models.iter().any(|mi| mi.adj_r2.is_some()) {
                let mut line = format!("{:<lw$}", "Adj. R²", lw = label_w);
                for mi in &models {
                    match mi.adj_r2 {
                        Some(v) => line.push_str(&format!(" {:>cw$.4}", v, cw = col_w)),
                        None => line.push_str(&format!(" {:>cw$}", "", cw = col_w)),
                    }
                }
                buf.push_str(&format!("{line}\n"));
            }
            buf.push_str(&format!("{sep}\n"));
            buf.push_str("* p<0.10  ** p<0.05  *** p<0.01\n");
        }

        if let Some(path) = out_path {
            std::fs::write(&path, &buf).map_err(|e| HayashiError::Io(e.to_string()))?;
            println!("Exported table → '{path}'");
        } else {
            print!("\n{buf}");
        }

        let mut columns = HashMap::new();
        columns.insert("variable".into(), Value::List(Arc::new(tab_var)));
        columns.insert("model".into(), Value::List(Arc::new(tab_model)));
        columns.insert("coef".into(), Value::List(Arc::new(tab_coef)));
        columns.insert("se".into(), Value::List(Arc::new(tab_se)));
        columns.insert("p".into(), Value::List(Arc::new(tab_p)));
        columns.insert("n".into(), Value::List(Arc::new(tab_n)));
        columns.insert("r2".into(), Value::List(Arc::new(tab_r2)));
        columns.insert("adj_r2".into(), Value::List(Arc::new(tab_adj_r2)));
        let df = self.host.dict_to_dataframe(&columns)?;
        Ok(Value::DataFrame(Arc::new(df)))
    }
    pub(super) fn help(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        let topic = if args.is_empty() {
            String::new()
        } else {
            match &args[0] {
                Expr::Var(n) | Expr::Str(n) => n.clone(),
                _ => String::new(),
            }
        };
        let mut display = String::new();
        let mut found = false;
        if topic == "about" {
            display.push_str(&crate::help_docs::help_about());
            found = true;
        } else if topic == "license" {
            display.push_str(&crate::help_docs::help_license());
            found = true;
        } else {
            match crate::help_docs::help_text(&topic) {
                Some(h) => {
                    display.push_str(&h);
                    found = true;
                }
                None => {
                    if let Some(Value::UserFn(uf)) = self.host.get_value(&topic) {
                        if let Some(doc) = &uf.doc {
                            display.push_str(&format!(
                                "fn {}({})\n{}",
                                topic,
                                uf.params.join(", "),
                                doc
                            ));
                        } else {
                            display.push_str(&format!(
                                "fn {}({})\n  (no docstring)",
                                topic,
                                uf.params.join(", ")
                            ));
                        }
                        found = true;
                    } else {
                        display.push_str(&format!(
                            "help: '{}' not documented. Type help() for full list.",
                            topic
                        ));
                    }
                }
            }
        }
        let summary = if found {
            format!("help topic '{topic}'")
        } else {
            format!("help topic '{topic}' not found")
        };
        let fields = vec![
            ("topic".to_string(), Value::Str(topic.clone())),
            ("found".to_string(), Value::Bool(found)),
        ];
        Ok(model_expansion::model_result(
            display, summary, "help", fields,
        ))
    }
}
