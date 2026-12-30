use hayashi_lang::lang::host_api::Session;
use hayashi_lang::plugin_api::{
    Plugin, PluginBuiltin, PluginError, PluginModel, PluginObject, PluginTable, PluginValue,
    PLUGIN_API_VERSION,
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
            "make_counter" => {
                let start = args.first().and_then(PluginValue::as_f64).unwrap_or(0.0);
                Ok(PluginValue::Object(PluginObject::new(
                    "counter",
                    std::sync::Mutex::new(start),
                )))
            }
            "counter_add" => {
                let object = args
                    .first()
                    .and_then(PluginValue::as_object)
                    .ok_or_else(|| PluginError::new("counter_add: expected object"))?;
                let counter = object
                    .downcast_ref::<std::sync::Mutex<f64>>()
                    .ok_or_else(|| PluginError::new("counter_add: expected counter object"))?;
                let delta = args
                    .get(1)
                    .and_then(PluginValue::as_f64)
                    .ok_or_else(|| PluginError::new("counter_add: expected number"))?;
                let mut guard = counter
                    .lock()
                    .map_err(|_| PluginError::new("counter_add: poisoned lock"))?;
                *guard += delta;
                Ok(PluginValue::Float(*guard))
            }
            "counter_get" => {
                let object = args
                    .first()
                    .and_then(PluginValue::as_object)
                    .ok_or_else(|| PluginError::new("counter_get: expected object"))?;
                let counter = object
                    .downcast_ref::<std::sync::Mutex<f64>>()
                    .ok_or_else(|| PluginError::new("counter_get: expected counter object"))?;
                let guard = counter
                    .lock()
                    .map_err(|_| PluginError::new("counter_get: poisoned lock"))?;
                Ok(PluginValue::Float(*guard))
            }
            "echo_object" => {
                let object = args
                    .first()
                    .and_then(PluginValue::as_object)
                    .ok_or_else(|| PluginError::new("echo_object: expected object"))?;
                Ok(PluginValue::Object(object.clone()))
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

struct FmbBinderPlugin;

impl Plugin for FmbBinderPlugin {
    fn name(&self) -> &str {
        "binder"
    }

    fn builtins(&self) -> &'static [PluginBuiltin] {
        &[PluginBuiltin {
            name: "fmb",
            function: "fmb",
        }]
    }

    fn call(&mut self, func: &str, _args: &[PluginValue]) -> Result<PluginValue, PluginError> {
        if func != "fmb" {
            return Err(PluginError::new(format!("unknown function '{func}'")));
        }
        let mut model = PluginModel::new("BoundFmb", "BoundFmb")
            .with_coefficients(
                vec!["x".into()],
                vec![7.0],
                vec![0.5],
                vec![14.0],
                vec![0.01],
            )
            .with_fit("n_periods", 1.0);
        model
            .extras
            .insert("via_plugin".into(), PluginValue::Text("yes".into()));
        Ok(PluginValue::Model(model))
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
        .register_extension(std::sync::Arc::new(hay_econ::EconExtension::new()))
        .unwrap();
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
let c = demo::make_counter(10)
assert(demo::counter_add(c, 5) == 15, "opaque object mutation")
assert(demo::counter_get(demo::echo_object(c)) == 15, "opaque object roundtrip")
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

#[test]
fn plugin_builtin_binding_dispatches_global_fmb() {
    let mut session = Session::new();
    session
        .register_extension(std::sync::Arc::new(hay_econ::EconExtension::new()))
        .unwrap();
    session
        .register_plugin("binder", Box::new(FmbBinderPlugin))
        .unwrap();
    let result = session.run(
        r#"
let df = dataframe({"y": [1.0, 2.0, 3.0, 4.0], "x": [1.0, 2.0, 3.0, 4.0], "t": [1.0, 1.0, 2.0, 2.0]})
let m = fmb(y ~ x, df, time=t)
assert(m["via_plugin"] == "yes", "plugin builtin used")
assert(coef(m, "x") == 7.0, "plugin builtin coefficient")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);

    session.reset();
    let after_reset = session.run(
        r#"
let df = dataframe({"y": [1.0, 2.0, 3.0, 4.0], "x": [1.0, 2.0, 3.0, 4.0], "t": [1.0, 1.0, 2.0, 2.0]})
let m = fmb(y ~ x, df, time=t)
assert(m["via_plugin"] == "yes", "plugin builtin survives session reset")
"#,
    );
    assert!(
        after_reset.error.is_none(),
        "reset runtime error: {:?}",
        after_reset.error
    );

    let conflict = session.register_plugin("other", Box::new(FmbBinderPlugin));
    assert!(conflict.is_err(), "duplicate builtin binding must fail");

    assert!(session.interp.unregister_plugin("binder"));
    let after_unregister = session.run(
        r#"
let df = dataframe({
  "y": [3.1, 4.9, 7.1, 8.9, 2.9, 5.1, 6.9, 9.1, 3.05, 4.95, 7.05, 8.95],
  "x": [1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0],
  "t": [1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0]
})
let m = fmb(y ~ x, df, time=t)
"#,
    );
    assert!(
        after_unregister
            .error
            .as_deref()
            .is_some_and(|error| error.contains("no plugin registered")),
        "expected explicit plugin-required error, got: {:?}",
        after_unregister.error
    );
}

#[test]
fn using_namespace_enables_unqualified_plugin_calls() {
    let mut session = Session::new();
    session
        .register_plugin("demo", Box::new(DemoPlugin))
        .unwrap();
    let ok = session.run(
        r#"
using namespace demo
assert(add(2, 3) == 5, "unqualified add")
assert(scale(3, factor=4) == 12, "unqualified plugin option call")
assert(demo::add(1, 1) == 2, "qualified call still works")
"#,
    );
    assert!(ok.error.is_none(), "runtime error: {:?}", ok.error);

    // Local user functions keep precedence over using-namespace calls.
    let shadow =
        session.run("fn add(a, b) { return 99 }\nassert(add(1, 2) == 99, \"local fn shadows\")");
    assert!(shadow.error.is_none(), "shadow error: {:?}", shadow.error);

    let missing = session.run("using namespace missing_ns");
    assert!(
        missing
            .error
            .as_deref()
            .is_some_and(|error| error.contains("is not registered")),
        "expected unknown namespace error, got: {:?}",
        missing.error
    );

    // using namespace is lexical: a using directive inside a block is gone after it.
    let mut scoped = Session::new();
    scoped
        .register_plugin("demo", Box::new(DemoPlugin))
        .unwrap();
    let scoped_err = scoped.run(
        r#"
{
  using namespace demo
  assert(add(2, 2) == 4, "block using")
}
add(1, 2)
"#,
    );
    assert!(
        scoped_err
            .error
            .as_deref()
            .is_some_and(|error| error.contains("undefined function 'add'")),
        "expected scoped namespace to expire, got: {:?}",
        scoped_err.error
    );

    // Two active namespaces exposing the same function are ambiguous.
    let mut ambiguous = Session::new();
    ambiguous
        .register_plugin("demo", Box::new(DemoPlugin))
        .unwrap();
    ambiguous
        .register_plugin("demo2", Box::new(DemoPlugin))
        .unwrap();
    let err = ambiguous.run(
        r#"
using namespace demo
using namespace demo2
add(1, 2)
"#,
    );
    assert!(
        err.error
            .as_deref()
            .is_some_and(|error| error.contains("ambiguous between using namespaces")),
        "expected ambiguity error, got: {:?}",
        err.error
    );

    // Aliased namespaces work too.
    let mut aliased = Session::new();
    aliased
        .register_plugin("demo", Box::new(DemoPlugin))
        .unwrap();
    let alias_ok = aliased.run(
        r#"
import("demo", as=dm)
using namespace dm
assert(add(4, 6) == 10, "aliased using namespace")
"#,
    );
    assert!(
        alias_ok.error.is_none(),
        "alias error: {:?}",
        alias_ok.error
    );
}
