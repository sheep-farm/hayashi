use hay_greeners::GreenersPlugin;
use hayashi_lang::lang::host_api::Session;

fn session_with_plugins() -> Session {
    let mut session = Session::new();
    session
        .register_plugin("greeners", Box::new(GreenersPlugin::new()))
        .expect("register greeners plugin");
    session
        .register_extension(std::sync::Arc::new(hay_econ::EconExtension::new()))
        .expect("register hay-econ extension");
    session
}

#[test]
fn coef_and_se_on_ols_and_tidy_dict() {
    let mut session = session_with_plugins();
    let result = session.run(
        r#"
let df = dataframe({"x": [1.0, 2.0, 3.0, 4.0, 5.0], "y": [2.1, 3.9, 6.2, 7.8, 10.1]})
let m = ols(y ~ x, df)
let c = coef(m, "x")
let e = se(m, "x")
let tt = tidy(m)
let c2 = coef(tt, "x")
let e2 = se(tt, "x")
assert(abs(c - 2.0) < 0.05, "coef value")
assert(e > 0, "se positive")
assert(abs(c - c2) < 1e-12, "coef tidy dict")
assert(abs(e - e2) < 1e-12, "se tidy dict")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn coef_and_se_error_on_unknown_term_or_non_model() {
    let mut session = session_with_plugins();
    let setup = session
        .run("let df = dataframe({\"x\": [1.0, 2.0, 3.0, 4.0, 5.0], \"y\": [2.1, 3.9, 6.2, 7.8, 10.1]})\nlet m = ols(y ~ x, df)");
    assert!(setup.error.is_none(), "setup error: {:?}", setup.error);
    let missing = session.run("coef(m, \"nope\")");
    let error = missing.error.expect("expected missing-term error");
    assert!(error.contains("not found"), "unexpected error: {error}");
    let not_model = session.run("coef(42, \"x\")");
    let error = not_model.error.expect("expected non-model error");
    assert!(
        error.contains("model or tidy dict"),
        "unexpected error: {error}"
    );
}

#[test]
fn order_and_argsort_list_and_series() {
    let mut session = Session::new();
    let ok = session.run(
        r#"
let a = order([3, 1, 2])
assert(a[0] == 1 && a[1] == 2 && a[2] == 0, "order ascending")
let d = order([3, 1, 2], descending=true)
assert(d[0] == 0 && d[1] == 2 && d[2] == 1, "order descending")
let s = argsort(["b", "a", "c"])
assert(s[0] == 1 && s[1] == 0 && s[2] == 2, "argsort strings")
let df = dataframe({"w": [0.2, 0.8, 0.5]})
let o = argsort(df["w"])
assert(o[0] == 0 && o[1] == 2 && o[2] == 1, "argsort series")
"#,
    );
    assert!(ok.error.is_none(), "runtime error: {:?}", ok.error);
    let bad = session.run("order(42)");
    assert!(bad.error.is_some());
}

#[test]
fn ols_model_is_exported_typed() {
    use hayashi_lang::lang::host_api::{value_from_json, value_kind, value_to_json, Session};
    let mut session = session_with_plugins();
    let json = serde_json::json!({
        "kind": "dataframe",
        "n": 5,
        "columns": [
            {"name": "x", "type": "float", "values": [1, 2, 3, 4, 5]},
            {"name": "y", "type": "float", "values": [2, 4, 6, 8, 10]}
        ]
    });
    session
        .set_value("df", value_from_json(&json).unwrap())
        .unwrap();
    let run = session.run("let m = ols(y ~ x, df)");
    assert!(run.error.is_none(), "{:?}", run.error);
    let model = session.get_value("m").expect("model");
    assert_eq!(value_kind(&model), "model");
    let exported = value_to_json(&model);
    assert_eq!(exported["kind"], "model");
    assert_eq!(exported["modelType"], "OlsResult");
    assert!(!exported["estimate"].as_array().unwrap().is_empty());
}
