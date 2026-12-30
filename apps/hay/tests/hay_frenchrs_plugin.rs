use hay_frenchrs::FrenchrsPlugin;
use hayashi_lang::lang::host_api::Session;

fn session() -> Session {
    let mut session = Session::new();
    session
        .register_plugin("frenchrs", Box::new(FrenchrsPlugin::new()))
        .expect("register frenchrs plugin");
    session
        .register_extension(std::sync::Arc::new(hay_econ::EconExtension::new()))
        .expect("register hay-econ extension");
    session
}

#[test]
fn frenchrs_in_process_plugin_end_to_end() {
    let mut session = session();
    let metadata = session.interp.plugin_metadata("frenchrs").unwrap();
    assert_eq!(metadata.name, "frenchrs");
    assert_eq!(metadata.api_version, 2);
    assert!(metadata.version.starts_with("0.3.0"));

    let result = session.run(
        r#"
import("frenchrs")

let cov = [[1.0, 0.0], [0.0, 4.0]]
let mv = frenchrs::markowitz_min_variance(cov)
assert(mv["method"] == "min_variance", "min variance method")
assert(abs(mv["weights"][0] - 0.8) < 1e-8, "min variance w0")
assert(nrow(mv["table"]) == 2, "min variance table")

let ms = frenchrs::markowitz_max_sharpe([0.05, 0.15], [[0.01, 0.0], [0.0, 0.01]], 0.03)
assert(ms["weights"][0] > 0.14 && ms["weights"][0] < 0.15, "max sharpe w0")
let msc = frenchrs::markowitz_max_sharpe([0.05, 0.15], [[0.01, 0.0], [0.0, 0.01]], 0.03, {"max_weight": 0.7})
assert(msc["weights"][1] < 0.701, "max sharpe cap")
let msc_opt = frenchrs::markowitz_max_sharpe([0.05, 0.15], [[0.01, 0.0], [0.0, 0.01]], 0.03, max_weight=0.7)
assert(msc_opt["weights"][1] < 0.701, "max sharpe named option")

let target = frenchrs::markowitz_target_return([1.0, 2.0], [[1.0, 0.0], [0.0, 1.0]], 1.5, 0.0)
assert(abs(target["weights"][0] - 0.5) < 1e-8, "target return")

let fr = frenchrs::markowitz_efficient_frontier([0.05, 0.15, 0.25], [[0.04, 0.0, 0.0], [0.0, 0.09, 0.0], [0.0, 0.0, 0.16]], 0.02, 5)
assert(nrow(fr["table"]) == 5, "frontier table")
assert(nrow(fr["weights_table"]) == 3, "frontier weights table")
assert(len(fr["portfolios"]) == 5, "frontier portfolios")

let pr = frenchrs::portfolio_risk([0.01, -0.02, 0.03, -0.01, 0.0], 0.02, 252.0, 0.95)
assert(pr["n_obs"] == 5, "portfolio risk n_obs")
assert(pr["var"] > 0.0179 && pr["var"] < 0.0181, "portfolio risk var")
assert(nrow(pr["table"]) == 8, "portfolio risk table")

let rc = frenchrs::portfolio_risk_contributions([0.8, 0.2], cov)
assert(rc["risk_contributions"][0] > 0.799 && rc["risk_contributions"][0] < 0.801, "risk contribution")

let pruned = frenchrs::markowitz_prune_cardinality([0.4, 0.3, 0.2, 0.1], [[1.0, 0.0, 0.0, 0.0], [0.0, 4.0, 0.0, 0.0], [0.0, 0.0, 9.0, 0.0], [0.0, 0.0, 0.0, 16.0]], 2, 1.2)
assert(pruned["meets_target"], "prune meets target")
assert(pruned["n_positions"] <= 2, "prune positions")

let cm = frenchrs::capm([0.02, -0.04, 0.06, 0.02, -0.02], [0.01, -0.02, 0.03, 0.01, -0.01], 0.0)
assert(abs(coef(cm, "beta") - 2.0) < 1e-8, "capm model coef")
let cm_opt = frenchrs::capm([0.02, -0.04, 0.06, 0.02, -0.02], [0.01, -0.02, 0.03, 0.01, -0.01], 0.0, cov="HC1")
assert(abs(coef(cm_opt, "beta") - 2.0) < 1e-8, "capm named cov option")
assert(se(cm, "beta") < 1e-6, "capm model se")
assert(glance(cm)["r_squared"][0] > 0.999, "capm model r2")

let ret = [[0.02, -0.04, 0.06, 0.02, -0.02], [0.01, -0.02, 0.03, 0.01, -0.01]]
let bm = [0.01, -0.02, 0.03, 0.01, -0.01]
let rf = [0.0, 0.0, 0.0, 0.0, 0.0]
let mu = frenchrs::rolling_capm_expected_returns(ret, bm, rf, 0, 5, 0.0, 0.05, "capm")
assert(len(mu) == 2, "rolling capm length")
assert(abs(mu[0] - 0.1) < 1e-8, "rolling capm beta=2 erp=5%")
let mu_hist = frenchrs::rolling_capm_expected_returns(ret, bm, rf, 0, 5, 0.0, 0.05, "historical")
assert(abs(mu_hist[0] - 0.008 * 252.0) < 1e-8, "rolling historical mu")

let wf_dates = ["2020-01-01", "2020-01-02", "2020-01-03", "2020-02-03", "2020-02-04", "2020-03-02"]
let wf_ret = [[0.01, -0.02, 0.03, 0.01, -0.01, 0.02], [0.0, 0.01, -0.01, 0.02, 0.01, -0.02]]
let wf_rf = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
let wf = frenchrs::walk_forward_markowitz(wf_ret, wf_rf, wf_rf, wf_rf, wf_dates, ["A", "B"], 3, 1, 10.0, 0.94, "historical", 0.05, "fixed", 0.01, 1, 0.01, "SPY")
assert(nrow(wf["summary"]) == 4, "walk-forward summary rows")
assert(nrow(wf["latest_weights"]) == 2, "walk-forward latest weights")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);

    let unknown = session.run("frenchrs::does_not_exist()");
    let error = unknown.error.expect("expected unknown-function error");
    assert!(
        error.contains("unknown function"),
        "unexpected error: {error}"
    );
}

#[test]
fn frenchrs_plugin_alias_and_unregister() {
    let mut session = session();
    let aliased = session.run(
        "import(\"frenchrs\", as=fr)\nlet m = fr::markowitz_min_variance([[1.0, 0.0], [0.0, 4.0]])\nassert(abs(m[\"weights\"][0] - 0.8) < 1e-8, \"alias call\")",
    );
    assert!(
        aliased.error.is_none(),
        "runtime error: {:?}",
        aliased.error
    );
    assert!(!session.interp.has_plugin("frenchrs"));
    assert!(session.interp.has_plugin("fr"));
}
