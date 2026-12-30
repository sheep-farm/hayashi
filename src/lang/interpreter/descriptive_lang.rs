use super::helpers::*;
#[allow(unused_imports)]
use super::*;
use crate::lang::dap::model_expansion;
use std::sync::Arc;

impl Interpreter {
    pub(super) fn eval_call_descriptive_lang(
        &mut self,
        func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Option<Value>> {
        let result: Result<Value> = match func {
            "set_seed" | "seed" | "setseed" => self.set_seed(func, args, opts, opt_map),
            "timer" | "time" | "bench" => self.timer(func, args, opts, opt_map),
            "quietly" | "quiet" => self.quietly(func, args, opts, opt_map),
            "capture" | "cap" => self.capture(func, args, opts, opt_map),
            "assert" => self.assert(func, args, opts, opt_map),
            "preserve" => self.preserve(func, args, opts, opt_map),
            "restore" => self.restore(func, args, opts, opt_map),
            "source" | "do" | "run" | "include" => self.source(func, args, opts, opt_map),
            "import" | "require" => self.import(func, args, opts, opt_map),
            "install" => self.install(func, args, opts, opt_map),
            "plugin_path" => self.plugin_path(func, args, opts, opt_map),
            "help" => self.help(func, args, opts, opt_map),
            _ => return Ok(None),
        };
        result.map(Some)
    }

    pub(super) fn set_seed(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime("set_seed(N) — sets RNG seed".into()));
        }
        let s = match self.eval_expr(&args[0])? {
            Value::Int(v) => v as u64,
            Value::Float(v) => v as u64,
            _ => return Err(HayashiError::Type("seed must be integer".into())),
        };
        self.rng_seed = Some(s);
        use rand::SeedableRng;
        self.rng = rand::rngs::StdRng::seed_from_u64(s);
        let display = format!("set seed {s}");
        let summary = format!("RNG seed set to {s}");
        let fields = vec![("seed".to_string(), Value::Int(s as i64))];
        Ok(model_expansion::model_result(
            display, summary, "set_seed", fields,
        ))
    }

    pub(super) fn timer(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime(
                "timer(expr [, digits=N]) — measures evaluation time".into(),
            ));
        }
        let digits: usize = match opt_map.get("digits") {
            Some(Value::Int(n)) if *n >= 0 => *n as usize,
            Some(Value::Float(n)) if *n >= 0.0 => *n as usize,
            _ => 4,
        };
        let start = std::time::Instant::now();
        let result = self.eval_expr(&args[0])?;
        let elapsed = start.elapsed();
        println!("  elapsed: {:.1$}s", elapsed.as_secs_f64(), digits);
        Ok(result)
    }

    pub(super) fn quietly(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime(
                "quietly(expr) — evaluates without printing".into(),
            ));
        }
        let _ = self.eval_expr(&args[0])?;
        let display = String::new();
        let summary = "expression evaluated quietly";
        let fields = vec![("quiet".to_string(), Value::Bool(true))];
        Ok(model_expansion::model_result(
            display, summary, "quietly", fields,
        ))
    }

    pub(super) fn capture(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime(
                "capture(expr) — evaluates ignoring errors".into(),
            ));
        }
        match self.eval_expr(&args[0]) {
            Ok(v) => Ok(v),
            Err(e) => {
                let display = String::new();
                let summary = format!("captured error: {e}");
                let fields = vec![
                    ("error".to_string(), Value::Str(e.to_string())),
                    ("captured".to_string(), Value::Bool(true)),
                ];
                Ok(model_expansion::model_result(
                    display, summary, "capture", fields,
                ))
            }
        }
    }

    pub(super) fn assert(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime(
                "assert(cond [, msg]) — error if condition is false".into(),
            ));
        }
        let val = self.eval_expr(&args[0])?;
        if !value_as_bool(&val) {
            let msg = if args.len() >= 2 {
                match self.eval_expr(&args[1])? {
                    Value::Str(s) => s,
                    _ => "assertion failed".into(),
                }
            } else {
                "assertion failed".into()
            };
            return Err(HayashiError::Runtime(msg));
        }
        let display = "assertion passed".to_string();
        let summary = "assertion passed";
        let fields = vec![("passed".to_string(), Value::Bool(true))];
        Ok(model_expansion::model_result(
            display, summary, "assert", fields,
        ))
    }

    pub(super) fn preserve(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime(
                "preserve(df) — saves a copy of the DataFrame".into(),
            ));
        }
        let name = match &args[0] {
            Expr::Var(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "preserve() requires a variable name".into(),
                ))
            }
        };
        let val = self
            .env
            .get(&name)
            .ok_or_else(|| self.rt_err(format!("'{name}' not found")))?
            .clone();
        self.preserved.insert(name.clone(), val);
        let display = format!("preserve {name}");
        let summary = format!("preserved variable '{name}'");
        let fields = vec![
            ("name".to_string(), Value::Str(name.clone())),
            ("preserved".to_string(), Value::Bool(true)),
        ];
        Ok(model_expansion::model_result(
            display, summary, "preserve", fields,
        ))
    }

    pub(super) fn restore(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(HayashiError::Runtime(
                "restore(df) — restaura DataFrame salvo".into(),
            ));
        }
        let name = match &args[0] {
            Expr::Var(n) => n.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "restore() requires a variable name".into(),
                ))
            }
        };
        let val = self
            .preserved
            .remove(&name)
            .ok_or_else(|| self.rt_err(format!("'{name}' was not preserved")))?;
        self.env.set(&name, val)?;
        let display = format!("restore {name}");
        let summary = format!("restored variable '{name}'");
        let fields = vec![
            ("name".to_string(), Value::Str(name.clone())),
            ("restored".to_string(), Value::Bool(true)),
        ];
        Ok(model_expansion::model_result(
            display, summary, "restore", fields,
        ))
    }

    pub(super) fn source(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(self.rt_err("source(\"script.hay\")"));
        }
        let path = match self.eval_expr(&args[0])? {
            Value::Str(s) => s,
            _ => return Err(HayashiError::Type("source() requires a string path".into())),
        };
        let src = std::fs::read_to_string(&path)
            .map_err(|e| self.rt_err(format!("cannot read '{path}': {e}")))?;
        let display = format!("source {path}");
        let summary = format!("sourced script '{path}'");
        crate::lang::run_source_with_path(&src, self, Some(std::path::Path::new(&path)))?;
        let fields = vec![
            ("path".to_string(), Value::Str(path.clone())),
            ("sourced".to_string(), Value::Bool(true)),
        ];
        Ok(model_expansion::model_result(
            display, summary, "source", fields,
        ))
    }

    pub(super) fn import(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(self.rt_err("import(\"module_or_url\")"));
        }
        let module = match self.eval_expr(&args[0])? {
            Value::Str(s) => s,
            _ => return Err(HayashiError::Type("import() requires a string".into())),
        };

        // In-process plugins (API v2) are registered directly in the
        // interpreter. `import("namespace")` only marks the namespace as
        // imported (and supports `as=` aliasing).
        if self.plugins.contains_key(&module) {
            let alias = match opt_map.get("as") {
                Some(Value::Str(alias)) if alias != &module => Some(alias.clone()),
                _ => None,
            };
            let mut namespace = module.clone();
            if let Some(alias) = alias {
                if let Some(plugin) = self.plugins.remove(&module) {
                    self.plugins.insert(alias.clone(), plugin);
                    for (owner, _) in self.builtin_bindings.values_mut() {
                        if owner == &module {
                            *owner = alias.clone();
                        }
                    }
                    namespace = alias;
                }
            }
            self.imported.insert(module.clone());
            let metadata = self.plugins.get(&namespace).map(|plugin| plugin.metadata());
            let mut fields = vec![
                ("module".to_string(), Value::Str(module.clone())),
                ("namespace".to_string(), Value::Str(namespace)),
                ("plugin_type".to_string(), Value::Str("in-process".into())),
                ("status".to_string(), Value::Str("loaded".into())),
            ];
            if let Some(metadata) = metadata {
                fields.push(("version".to_string(), Value::Str(metadata.version)));
                fields.push((
                    "api_version".to_string(),
                    Value::Int(metadata.api_version as i64),
                ));
            }
            let display = format!("import {module} (in-process plugin)");
            let summary = format!("loaded in-process plugin '{module}'");
            return Ok(model_expansion::model_result(
                display, summary, "import", fields,
            ));
        }

        if self.imported.contains(&module) {
            let display = format!("import {module} (already imported)");
            let summary = format!("{module} already imported");
            let fields = vec![
                ("module".to_string(), Value::Str(module.clone())),
                ("status".to_string(), Value::Str("already_imported".into())),
            ];
            return Ok(model_expansion::model_result(
                display, summary, "import", fields,
            ));
        }

        let resolved = {
            #[cfg(feature = "network")]
            {
                if crate::io::fetch::is_url(&module) {
                    let tmp = crate::io::fetch::download_to_temp(&module)?;
                    tmp.to_string_lossy().to_string()
                } else {
                    self.resolve_import(&module)?
                }
            }
            #[cfg(not(feature = "network"))]
            {
                self.resolve_import(&module)?
            }
        };

        let alias = match opt_map.get("as") {
            Some(Value::Str(s)) => Some(s.clone()),
            _ => None,
        };
        let only: Option<Vec<String>> = match opt_map.get("only") {
            Some(Value::List(lst)) => Some(
                lst.iter()
                    .filter_map(|v| match v {
                        Value::Str(s) => Some(s.clone()),
                        _ => None,
                    })
                    .collect(),
            ),
            _ => None,
        };

        let ns = alias.clone().unwrap_or_else(|| {
            let base = module
                .trim_end_matches(".hay")
                .trim_end_matches(".wasm")
                .trim_end_matches(".so")
                .trim_end_matches(".dll")
                .trim_end_matches(".dylib");
            base.rsplit('/').next().unwrap_or(&module).to_string()
        });

        let is_wasm = resolved.ends_with(".wasm");
        let is_native =
            resolved.ends_with(".so") || resolved.ends_with(".dll") || resolved.ends_with(".dylib");

        if is_wasm {
            #[cfg(not(feature = "wasm"))]
            return Err(self.rt_err("import: WASM plugins require 'wasm' feature"));
            #[cfg(feature = "wasm")]
            {
                use crate::lang::plugin::WasmPlugin;
                let plugin = WasmPlugin::new(&resolved, &ns)
                    .map_err(|e| self.rt_err(format!("import: failed to load WASM plugin: {e}")))?;
                self.plugins.insert(ns.clone(), Box::new(plugin));
                self.imported.insert(module.clone());
                let display = format!("import {module} (WASM plugin)");
                let summary = format!("loaded WASM plugin '{ns}' from {resolved}");
                let fields = vec![
                    ("module".to_string(), Value::Str(module.clone())),
                    ("namespace".to_string(), Value::Str(ns.clone())),
                    ("resolved".to_string(), Value::Str(resolved.clone())),
                    ("plugin_type".to_string(), Value::Str("wasm".into())),
                    ("status".to_string(), Value::Str("loaded".into())),
                ];
                return Ok(model_expansion::model_result(
                    display, summary, "import", fields,
                ));
            }
        } else if is_native {
            #[cfg(not(feature = "network"))]
            return Err(self.rt_err("import: native plugins require 'network' feature"));
            #[cfg(feature = "network")]
            {
                use crate::lang::plugin::RustNativePlugin;
                let plugin = RustNativePlugin::new(&resolved, &ns).map_err(|e| {
                    self.rt_err(format!("import: failed to load native plugin: {e}"))
                })?;
                self.plugins.insert(ns.clone(), Box::new(plugin));
                self.imported.insert(module.clone());
                let display = format!("import {module} (native plugin)");
                let summary = format!("loaded native plugin '{ns}' from {resolved}");
                let fields = vec![
                    ("module".to_string(), Value::Str(module.clone())),
                    ("namespace".to_string(), Value::Str(ns.clone())),
                    ("resolved".to_string(), Value::Str(resolved.clone())),
                    ("plugin_type".to_string(), Value::Str("native".into())),
                    ("status".to_string(), Value::Str("loaded".into())),
                ];
                return Ok(model_expansion::model_result(
                    display, summary, "import", fields,
                ));
            }
        }

        // Default script plugin (.hay) loading
        let src = std::fs::read_to_string(&resolved)
            .map_err(|e| self.rt_err(format!("import: cannot read '{resolved}': {e}")))?;

        self.imported.insert(module.clone());

        let before: std::collections::HashSet<String> = self.env.var_names().into_iter().collect();

        crate::lang::run_source_with_path(&src, self, Some(std::path::Path::new(&resolved)))?;

        let new_names: Vec<String> = self
            .env
            .var_names()
            .into_iter()
            .filter(|n| !before.contains(n))
            .collect();

        if let Some(ref allowed) = only {
            for name in &new_names {
                if !allowed.contains(name) {
                    self.env.remove(name);
                }
            }
        } else {
            for name in &new_names {
                if let Some(val) = self.env.get(name).cloned() {
                    let qualified = format!("{ns}::{name}");
                    self.env.declare(&qualified, val).ok();
                    self.env.remove(name);
                }
            }
        }

        let new_names_val = Value::List(Arc::new(
            new_names.iter().map(|n| Value::Str(n.clone())).collect(),
        ));
        let display = format!("import {module}");
        let summary = format!(
            "loaded script '{module}' as namespace '{ns}' with {} new names",
            new_names.len()
        );
        let fields = vec![
            ("module".to_string(), Value::Str(module.clone())),
            ("namespace".to_string(), Value::Str(ns.clone())),
            ("resolved".to_string(), Value::Str(resolved.clone())),
            ("new_names".to_string(), new_names_val),
            ("status".to_string(), Value::Str("loaded".into())),
        ];
        Ok(model_expansion::model_result(
            display, summary, "import", fields,
        ))
    }

    pub(super) fn install(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            return Err(self.rt_err("install(\"user/repo\")"));
        }
        let spec = match self.eval_expr(&args[0])? {
            Value::Str(s) => s,
            _ => return Err(HayashiError::Type("install() requires a string".into())),
        };

        let version = if args.len() >= 2 {
            match self.eval_expr(&args[1])? {
                Value::Str(s) => Some(s),
                _ => {
                    return Err(HayashiError::Type(
                        "install(): version must be a string".into(),
                    ))
                }
            }
        } else if let Some(Value::Str(s)) = opt_map.get("version") {
            Some(s.clone())
        } else {
            None
        };

        let force = if args.len() >= 3 {
            match self.eval_expr(&args[2])? {
                Value::Bool(b) => b,
                Value::Int(i) => i != 0,
                Value::Float(f) => f != 0.0,
                _ => {
                    return Err(HayashiError::Type(
                        "install(): force must be boolean or numeric".into(),
                    ))
                }
            }
        } else {
            opt_map.get("force").map(value_as_bool).unwrap_or(false)
        };

        // Silence unused-variable warnings when the `network` feature is off.
        #[cfg(not(feature = "network"))]
        let _ = (&spec, &version, force);

        #[cfg(feature = "network")]
        {
            crate::io::packages::install(&spec, version.as_deref(), force)?;
            let display = format!("install {spec}");
            let summary = format!("installed plugin '{spec}'");
            let fields = vec![
                ("spec".to_string(), Value::Str(spec.clone())),
                (
                    "version".to_string(),
                    version
                        .as_ref()
                        .map(|v| Value::Str(v.clone()))
                        .unwrap_or(Value::Nil),
                ),
                ("force".to_string(), Value::Bool(force)),
                ("installed".to_string(), Value::Bool(true)),
            ];
            Ok(model_expansion::model_result(
                display, summary, "install", fields,
            ))
        }
        #[cfg(not(feature = "network"))]
        {
            Err(HayashiError::Runtime(
                "install() requires the 'network' feature".into(),
            ))
        }
    }

    pub(super) fn plugin_path(
        &mut self,
        _func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Value> {
        if args.is_empty() {
            let mut display = String::new();
            if self.plugin_paths.is_empty() {
                display.push_str("plugin_path: (none)\n");
            } else {
                for p in &self.plugin_paths {
                    display.push_str(&format!("  {p}\n"));
                }
            }
            let paths_val = Value::List(Arc::new(
                self.plugin_paths
                    .iter()
                    .map(|p| Value::Str(p.clone()))
                    .collect(),
            ));
            let summary = "plugin paths";
            let fields = vec![("paths".to_string(), paths_val)];
            return Ok(model_expansion::model_result(
                display,
                summary,
                "plugin_path",
                fields,
            ));
        }
        let mut added: Vec<String> = Vec::new();
        for arg in args {
            let path = match self.eval_expr(arg)? {
                Value::Str(s) => s,
                other => {
                    return Err(self.type_err(format!("plugin_path: expected string, got {other}")))
                }
            };
            if !self.plugin_paths.contains(&path) {
                self.plugin_paths.push(path.clone());
            }
            added.push(path);
        }
        let display = format!("plugin_path: added {}", added.join(", "));
        let summary = display.clone();
        let paths_val = Value::List(Arc::new(
            self.plugin_paths
                .iter()
                .map(|p| Value::Str(p.clone()))
                .collect(),
        ));
        let fields = vec![
            ("added".to_string(), Value::Str(added.join(", "))),
            ("paths".to_string(), paths_val),
        ];
        Ok(model_expansion::model_result(
            display,
            summary,
            "plugin_path",
            fields,
        ))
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
            display.push_str(&crate::lang::help::help_about());
            found = true;
        } else if topic == "license" {
            display.push_str(&crate::lang::help::help_license());
            found = true;
        } else {
            match crate::lang::help::help_text(&topic) {
                Some(h) => {
                    display.push_str(&h);
                    found = true;
                }
                None => {
                    if let Some(Value::UserFn(uf)) = self.env.get(&topic) {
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
