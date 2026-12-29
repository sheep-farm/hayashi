use hayashi_lang::lang::host_api::Session;
use hayashi_lang::plugin_api::{
    Plugin, PluginError, PluginModel, PluginTable, PluginValue, PLUGIN_API_VERSION,
};
use std::collections::BTreeMap;

struct DemoPlugin;

impl Plugin for DemoPlugin {
    fn name(&self) -> &str {
        "demo"
    }

    fn version(&self) -> &str {
        "1.2.3"
    }

    fn description(&self) -> Option<&str> {
        Some("test plugin for the neutral in-process API")
    }

    fn call(&mut self, func: &str, args: &[PluginValue]) -> Result<PluginValue, PluginError> {
        match func {
            "add" => {
                let a = args
                    .first()
                    .and_then(PluginValue::as_f64)
                    .ok_or_else(|| PluginError::new("add: expected number"))?;
                let b = args
                    .get(1)
                    .and_then(PluginValue::as_f64)
                    .ok_or_else(|| PluginError::new("add: expected number"))?;
                Ok(PluginValue::Float(a + b))
            }
            "sum_values" => {
                let values = args
                    .first()
                    .ok_or_else(|| PluginError::new("sum_values: missing argument"))?
                    .to_f64_vec()?;
                Ok(PluginValue::Float(values.iter().sum()))
            }
            "scale_table" => {
                let table = args
                    .first()
                    .and_then(PluginValue::as_table)
                    .ok_or_else(|| PluginError::new("scale_table: expected Table"))?;
                let factor = args
                    .get(1)
                    .and_then(PluginValue::as_f64)
                    .ok_or_else(|| PluginError::new("scale_table: expected factor"))?;
                let cols = table
                    .to_f64_columns()?
                    .into_iter()
                    .map(|(name, values)| (name, values.into_iter().map(|v| v * factor).collect()))
                    .collect::<Vec<_>>();
                Ok(PluginValue::Table(PluginTable::from_f64_columns(cols)?))
            }
            "make_table" => {
                let table = PluginTable::from_f64_columns(vec![
                    ("x".to_string(), vec![1.0, 2.0, 3.0]),
                    ("y".to_string(), vec![4.0, 5.0, 6.0]),
                ])?;
                Ok(PluginValue::Table(table))
            }
            "fit_demo" => {
                let model = PluginModel::new("DemoOLS", "DemoOLS(k=2, n=10), R2=0.9000")
                    .with_coefficients(
                        vec!["_cons".into(), "x".into()],
                        vec![1.0, 2.0],
                        vec![0.1, 0.2],
                        vec![10.0, 10.0],
                        vec![0.001, 0.001],
                    )
                    .with_fit("r2", 0.9);
                Ok(PluginValue::Model(model))
            }
            "fail" => Err(PluginError::new("boom from demo")),
            other => Err(PluginError::new(format!("unknown function '{other}'"))),
        }
    }

    fn call_with_options(
        &mut self,
        func: &str,
        args: &[PluginValue],
        options: &BTreeMap<String, PluginValue>,
    ) -> Result<PluginValue, PluginError> {
        if func == "scale" {
            let x = args
                .first()
                .and_then(PluginValue::as_f64)
                .ok_or_else(|| PluginError::new("scale: expected number"))?;
            let factor = options
                .get("factor")
                .and_then(PluginValue::as_f64)
                .ok_or_else(|| PluginError::new("scale: missing factor option"))?;
            return Ok(PluginValue::Float(x * factor));
        }
        self.call(func, args)
    }
}

struct LegacyVersionPlugin;

impl Plugin for LegacyVersionPlugin {
    fn name(&self) -> &str {
        "legacy"
    }

    fn api_version(&self) -> u32 {
        1
    }

    fn call(&mut self, _func: &str, _args: &[PluginValue]) -> Result<PluginValue, PluginError> {
        Ok(PluginValue::Nil)
    }
}

#[test]
fn registers_and_calls_in_process_plugin() {
    let mut session = Session::new();
    session
        .register_plugin("demo", Box::new(DemoPlugin))
        .unwrap();
    assert!(session.interp.has_plugin("demo"));

    let metadata = session.interp.plugin_metadata("demo").unwrap();
    assert_eq!(metadata.name, "demo");
    assert_eq!(metadata.version, "1.2.3");
    assert_eq!(metadata.api_version, PLUGIN_API_VERSION);
    assert_eq!(
        metadata.description.as_deref(),
        Some("test plugin for the neutral in-process API")
    );

    let result = session.run(
        r#"
import("demo")
let a = demo::add(2, 3)
let s = demo::sum_values([1.0, 2.0, 3.5])
let d = dataframe({"x": [1.0, 2.0, 3.0]})
let scaled = demo::scale_table(d, 2.0)
let t = demo::make_table()
let m = demo::fit_demo()
let tt = tidy(m)
let gl = glance(m)
assert(a == 5, "add")
assert(s == 6.5, "sum")
assert(nrow(scaled) == 3, "scaled table rows")
assert(scaled["x"][2] == 6, "scaled table value")
assert(nrow(t) == 3, "make table rows")
assert(tt["estimate"][1] == 2, "tidy estimate")
assert(gl["r2"][0] == 0.9, "glance fit")
assert(m["r2"] == 0.9, "model field")
assert(coef(m, "x") == 2, "plugin model coef")
assert(se(m, "x") == 0.2, "plugin model se")
assert(demo::scale(3, factor=4) == 12, "named plugin option")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn supports_alias_import_and_error_propagation() {
    let mut session = Session::new();
    session
        .register_plugin("demo", Box::new(DemoPlugin))
        .unwrap();
    let aliased =
        session.run("import(\"demo\", as=d)\nlet z = d::add(4, 6)\nassert(z == 10, \"alias add\")");
    assert!(aliased.error.is_none(), "{:?}", aliased.error);
    assert!(!session.interp.has_plugin("demo"));
    assert!(session.interp.has_plugin("d"));

    let failed = session.run("d::fail()");
    let error = failed.error.expect("expected plugin error");
    assert!(
        error.contains("boom from demo"),
        "unexpected error: {error}"
    );
}

#[test]
fn rejects_incompatible_plugin_api_version() {
    let mut session = Session::new();
    let result = session.register_plugin("legacy", Box::new(LegacyVersionPlugin));
    assert!(result.is_err());
    assert!(!session.interp.has_plugin("legacy"));
}

#[test]
fn unregister_plugin_removes_namespace() {
    let mut session = Session::new();
    session
        .register_plugin("demo", Box::new(DemoPlugin))
        .unwrap();
    assert!(session.interp.unregister_plugin("demo"));
    assert!(!session.interp.unregister_plugin("demo"));
    assert!(!session.interp.has_plugin("demo"));
}
