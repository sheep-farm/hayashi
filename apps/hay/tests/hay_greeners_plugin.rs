use hay_greeners::GreenersPlugin;
use hayashi_lang::lang::host_api::Session;

fn session() -> Session {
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
fn greeners_ols_in_process_plugin() {
    let mut session = session();
    let metadata = session.interp.plugin_metadata("greeners").unwrap();
    assert_eq!(metadata.name, "greeners");
    assert_eq!(metadata.api_version, 2);

    let result = session.run(
        r#"
import("greeners")
let df = dataframe({
  "x1": [1.0, 2.0, 3.0, 4.0, 5.0],
  "x2": [2.0, 1.0, 4.0, 2.0, 3.0],
  "y":  [2.0, 4.5, 5.0, 8.0, 9.5]
})
let m = greeners::ols(df, "y", ["x1", "x2"], "HC1")
assert(abs(coef(m, "_cons") - 1.0) < 1e-8, "intercept")
assert(abs(coef(m, "x1") - 2.0) < 1e-8, "x1 coefficient")
assert(abs(coef(m, "x2") + 0.5) < 1e-8, "x2 coefficient")
let tt = tidy(m)
assert(nrow(tt) == 3, "tidy rows")
assert(abs(glance(m)["r2"][0] - 1.0) < 1e-8, "r2")
assert(abs(m["r2"] - 1.0) < 1e-8, "model field r2")

let m_all = greeners::ols(df, "y", [], "ols")
assert(abs(coef(m_all, "x1") - 2.0) < 1e-8, "all numeric columns form")
let m_opt = greeners::ols(df, "y", ["x1", "x2"], cov="HC1")
assert(abs(coef(m_opt, "x1") - 2.0) < 1e-8, "named cov option")

let y = [2.0, 4.5, 5.0, 8.0, 9.5]
let x = dataframe({"x1": [1.0, 2.0, 3.0, 4.0, 5.0], "x2": [2.0, 1.0, 4.0, 2.0, 3.0]})
let m_vec = greeners::ols(y, x, "HC1")
assert(abs(coef(m_vec, "x2") + 0.5) < 1e-8, "vector y form")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);

    let unknown = session.run("greeners::does_not_exist()");
    let error = unknown.error.expect("expected unknown-function error");
    assert!(
        error.contains("unknown function"),
        "unexpected error: {error}"
    );
}

#[test]
fn greeners_plugin_alias_and_unregister() {
    let mut session = session();
    let aliased = session.run(
        "import(\"greeners\", as=gr)\nlet df = dataframe({\"x\": [1.0, 2.0, 3.0, 4.0], \"y\": [2.0, 4.0, 6.0, 8.0]})\nlet m = gr::ols(df, \"y\", [\"x\"], \"ols\")\nassert(abs(coef(m, \"x\") - 2.0) < 1e-8, \"alias ols\")",
    );
    assert!(
        aliased.error.is_none(),
        "runtime error: {:?}",
        aliased.error
    );
    assert!(!session.interp.has_plugin("greeners"));
    assert!(session.interp.has_plugin("gr"));
}

#[test]
fn greeners_fmb_in_process_plugin() {
    let mut session = session();
    let result = session.run(
        r#"
import("greeners")
let df = dataframe({
  "t": [1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0],
  "x": [1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0],
  "y": [3.1, 4.9, 7.1, 8.9, 2.9, 5.1, 6.9, 9.1, 3.05, 4.95, 7.05, 8.95]
})
let m = greeners::fmb(df, "y", ["x"], "t", 0)
assert(abs(coef(m, "const") - 1.0) < 0.1, "fmb intercept")
let m_opt = greeners::fmb(df, "y", ["x"], time="t", nw=0)
assert(abs(coef(m_opt, "x") - 2.0) < 0.1, "fmb named options")
assert(abs(coef(m, "x") - 2.0) < 0.1, "fmb slope")
assert(nrow(tidy(m)) == 2, "fmb tidy rows")
assert(glance(m)["n_periods"][0] == 3, "fmb n_periods")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn greeners_fmb_backs_global_builtin() {
    let mut session = session();
    let result = session.run(
        r#"
let df = dataframe({
  "y": [3.1, 4.9, 7.1, 8.9, 2.9, 5.1, 6.9, 9.1, 3.05, 4.95, 7.05, 8.95],
  "x": [1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0],
  "t": [1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0]
})
let m = fmb(y ~ x, df, time=t, nw=1)
assert(abs(coef(m, "x") - 2.0) < 0.1, "global fmb slope")
assert(abs(coef(m, "const") - 1.0) < 0.1, "global fmb intercept")
assert(glance(m)["n_periods"][0] == 3, "global fmb periods")
assert(m["fit"]["n_periods"] == 3, "global fmb fit field")
assert(nrow(m["coefficients"]) == 2, "global fmb coefficients")
assert(m["display"] != "", "global fmb display")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn greeners_ols_backs_global_builtin() {
    let mut session = session();
    let result = session.run(
        r#"
let df = dataframe({
  "x": [1.0, 2.0, 3.0, 4.0, 5.0],
  "y": [3.0, 5.0, 7.0, 9.0, 11.0],
  "grp": [1.0, 1.0, 2.0, 2.0, 3.0]
})
let m = ols(y ~ x, df, cov="HC1")
assert(abs(coef(m, "x") - 2.0) < 1e-8, "global ols slope via plugin")
assert(abs(coef(m, "_cons") - 1.0) < 1e-8, "global ols intercept via plugin")
assert(nrow(tidy(m)) == 2, "global ols tidy via plugin")
assert(abs(glance(m)["r2"][0] - 1.0) < 1e-8, "global ols glance via plugin")
let mo = ols(y ~ 1, df)
assert(nrow(tidy(mo)) == 1, "global intercept-only ols via plugin")
assert(abs(coef(mo, "_cons") - 7.0) < 1e-8, "global intercept-only mean")
let mc = ols(y ~ x, df, cluster=grp)
assert(abs(coef(mc, "x") - 2.0) < 1e-8, "global clustered ols via plugin")
assert(mc["cov_type"] != "", "global clustered cov_type")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn greeners_iv_in_process_plugin_and_global_builtin() {
    let mut session = session();
    let result = session.run(
        r#"
let df = dataframe({
  "y": [3.0, 5.0, 4.0, 7.0, 6.0, 9.0, 8.0, 11.0, 10.0, 13.0],
  "x": [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0],
  "z1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
  "z2": [3.0, 1.0, 4.0, 2.0, 5.0, 3.0, 6.0, 4.0, 7.0, 5.0]
})
let m = iv(y ~ x, ~ z1 + z2, df)
assert(abs(coef(m, "x") - 1.01) < 0.01, "global iv coefficient")
assert(nrow(tidy(m)) == 2, "global iv tidy rows")
assert(glance(m)["r2"][0] > 0.8, "global iv r2")
let direct = greeners::iv(df, "y", ["x"], ["z1", "z2"], "HC1")
assert(abs(coef(direct, "x") - coef(m, "x")) < 1e-8, "direct plugin iv matches global")
assert(abs(coef(direct, "const") - coef(m, "const")) < 1e-8, "direct plugin iv intercept")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn greeners_binary_plugins_and_global_builtins() {
    let mut session = session();
    let result = session.run(
        r#"
let df = dataframe({
  "y": [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0,
        0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0],
  "x": [-2.0, -1.8, -1.6, -1.4, -1.2, -1.0, -0.8, -0.6, -0.4, -0.2,
        0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8]
})
let ml = logit(y ~ x, df)
assert(nrow(tidy(ml)) == 2, "global logit tidy rows")
assert(glance(ml)["pseudo_r2"][0] > 0.0, "global logit pseudo r2")
let direct_l = greeners::logit(df, "y", ["x"])
assert(abs(coef(direct_l, "x") - coef(ml, "x")) < 1e-8, "direct logit matches global")
let mp = probit(y ~ x, df)
assert(nrow(tidy(mp)) == 2, "global probit tidy rows")
let direct_p = greeners::probit(df, "y", ["x"])
assert(abs(coef(direct_p, "x") - coef(mp, "x")) < 1e-8, "direct probit matches global")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn greeners_wls_plugin_and_global_builtin() {
    let mut session = session();
    let result = session.run(
        r#"
let df = dataframe({
  "x": [1.0, 2.0, 3.0, 4.0, 5.0],
  "y": [3.0, 5.0, 7.0, 9.0, 11.0],
  "w": [1.0, 1.0, 1.0, 1.0, 1.0]
})
let m = wls(y ~ x, df, weights="w")
assert(abs(coef(m, "x") - 2.0) < 1e-8, "global wls slope")
assert(abs(coef(m, "_cons") - 1.0) < 1e-8, "global wls intercept")
assert(nrow(tidy(m)) == 2, "global wls tidy rows")
let direct = greeners::wls(df, "y", ["x"], weights="w")
assert(abs(coef(direct, "x") - 2.0) < 1e-8, "direct plugin wls slope")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn greeners_qreg_plugin_and_global_builtin() {
    let mut session = session();
    let result = session.run(
        r#"
let df = dataframe({
  "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
  "y": [3.2, 4.8, 7.1, 9.2, 10.7, 13.3, 14.8, 17.2, 18.9, 21.3]
})
let m = qreg(y ~ x, df, tau=0.5, boot=20)
assert(nrow(tidy(m)) == 2, "global qreg tidy rows")
assert(abs(glance(m)["tau"][0] - 0.5) < 1e-12, "global qreg tau")
assert(abs(coef(m, "x") - 2.0) < 0.4, "global qreg slope")
let direct = greeners::qreg(df, "y", ["x"], tau=0.5, boot=20)
assert(abs(coef(direct, "x") - coef(m, "x")) < 1e-8, "direct qreg matches global")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn greeners_fe_re_plugins_and_global_builtins() {
    let mut session = session();
    let result = session.run(
        r#"
let df = dataframe({
  "output": [10.2, 11.0, 12.5, 11.8, 19.3, 20.1, 23.1, 20.7,
             14.6, 15.3, 17.9, 15.2, 24.8, 25.5, 27.3, 26.1],
  "capital": [5.0, 5.0, 6.0, 5.0, 10.0, 10.0, 12.0, 11.0,
              7.0, 7.0, 8.0, 7.0, 13.0, 13.0, 14.0, 14.0],
  "labor": [8.0, 9.0, 9.0, 10.0, 12.0, 13.0, 14.0, 13.0,
            10.0, 11.0, 11.0, 12.0, 15.0, 16.0, 16.0, 17.0],
  "firm": [1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0,
           3.0, 3.0, 3.0, 3.0, 4.0, 4.0, 4.0, 4.0]
})
let mfe = fe(output ~ capital + labor, df, id="firm")
assert(nrow(tidy(mfe)) == 2, "global fe tidy rows")
assert(glance(mfe)["n_entities"][0] == 4, "global fe entities")
let direct_fe = greeners::fe(df, "output", ["capital", "labor"], id="firm")
assert(abs(coef(direct_fe, "capital") - coef(mfe, "capital")) < 1e-8, "direct fe matches global")
let mre = re(output ~ capital + labor, df, id="firm")
assert(nrow(tidy(mre)) == 3, "global re tidy rows")
assert(glance(mre)["theta"][0] > 0, "global re theta")
let direct_re = greeners::re(df, "output", ["capital", "labor"], id="firm")
assert(abs(coef(direct_re, "capital") - coef(mre, "capital")) < 1e-8, "direct re matches global")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn greeners_xt_and_glm_plugins_and_global_builtins() {
    let mut session = session();
    let result = session.run(
        r#"
let df = dataframe({
  "id": [1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0],
  "y": [0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
  "x1": [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5],
  "x2": [2.0, 2.5, 3.0, 3.5, 1.0, 1.5, 2.0, 2.5, 4.0, 4.5, 5.0, 5.5]
})
let m = xtlogit(y ~ x1 + x2, df, id="id")
assert(nrow(tidy(m)) == 3, "xtlogit tidy rows")
assert(glance(m)["n_groups"][0] == 3, "xtlogit groups")
let direct = greeners::xtlogit(df, "y", ["x1", "x2"], id="id")
assert(abs(coef(direct, "x1") - coef(m, "x1")) < 1e-8, "direct xtlogit matches global")

let counts = dataframe({
  "id": [1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0],
  "y": [2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 5.0, 6.0, 7.0],
  "x": [1.0, 1.5, 2.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
})
let mp = xtpoisson(y ~ x, counts, id="id")
assert(nrow(tidy(mp)) == 2, "xtpoisson tidy rows")

let gdata = dataframe({
  "x": [1.0, 2.0, 3.0, 4.0, 5.0],
  "y": [3.0, 5.0, 7.0, 9.0, 11.0]
})
let mg = glm(y ~ x, gdata, family="gaussian")
assert(nrow(tidy(mg)) == 2, "glm tidy rows")
assert(abs(coef(mg, "x") - 2.0) < 1e-6, "glm slope")
let direct_g = greeners::glm(gdata, "y", ["x"], family="gaussian")
assert(abs(coef(direct_g, "x") - coef(mg, "x")) < 1e-8, "direct glm matches global")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn greeners_poisson_and_nbreg_plugins_and_global_builtins() {
    let mut session = session();
    let result = session.run(
        r#"
let df = dataframe({
  "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
  "y": [1.0, 2.0, 2.0, 4.0, 3.0, 6.0, 5.0, 8.0]
})
let mp = poisson(y ~ x, df)
assert(nrow(tidy(mp)) == 2, "poisson tidy rows")
assert(glance(mp)["n_obs"][0] == 8, "poisson n_obs")
let dp = greeners::poisson(df, "y", ["x"])
assert(abs(coef(dp, "x") - coef(mp, "x")) < 1e-8, "direct poisson matches global")
let mn = nbreg(y ~ x, df)
assert(nrow(tidy(mn)) == 2, "nbreg tidy rows")
assert(glance(mn)["alpha"][0] >= 0.0, "nbreg alpha")
let dn = greeners::nbreg(df, "y", ["x"])
assert(abs(coef(dn, "x") - coef(mn, "x")) < 1e-8, "direct nbreg matches global")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn greeners_ordered_plugins_and_global_builtins() {
    let mut session = session();
    let result = session.run(
        r#"
let df = dataframe({
  "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
  "y": [1.0, 2.0, 1.0, 2.0, 2.0, 3.0, 2.0, 3.0, 3.0, 2.0]
})
let ml = ologit(y ~ x, df)
assert(nrow(tidy(ml)) == 3, "ologit tidy rows")
assert(glance(ml)["n_categories"][0] == 3, "ologit categories")
assert(nrow(margins(ml)) == 3, "ologit margins rows")
let dl = greeners::ologit(df, "y", ["x"])
assert(abs(coef(dl, "x") - coef(ml, "x")) < 1e-8, "direct ologit matches global")
let mp = oprobit(y ~ x, df)
assert(nrow(tidy(mp)) == 3, "oprobit tidy rows")
assert(nrow(margins(mp)) == 3, "oprobit margins rows")
let dp = greeners::oprobit(df, "y", ["x"])
assert(abs(coef(dp, "x") - coef(mp, "x")) < 1e-8, "direct oprobit matches global")
ic(ml, mp)
predict df p1 = ml, "pr1"
predict df p3 = ml, "pr"
predict df yh = ml, "yhat"
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn greeners_mnlogit_and_zero_inflated_plugins() {
    let mut session = session();
    let result = session.run(
        r#"
let cat = dataframe({
  "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
  "y": [1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0, 3.0, 2.0, 2.0, 3.0, 1.0]
})
let mm = mlogit(y ~ x, cat)
assert(nrow(tidy(mm)) == 4, "mlogit tidy rows")
assert(glance(mm)["n_categories"][0] == 3, "mlogit categories")
let dm = greeners::mlogit(cat, "y", ["x"])
assert(abs(coef(dm, "x:1") - coef(mm, "x:1")) < 1e-8, "direct mlogit matches global")

let zi = dataframe({
  "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
  "y": [0.0, 0.0, 1.0, 2.0, 0.0, 3.0, 1.0, 0.0, 2.0, 4.0]
})
let mz = zip(y ~ x, zi)
assert(nrow(tidy(mz)) == 4, "zip tidy rows")
assert(glance(mz)["n"][0] == 10, "zip n")
let dz = greeners::zip(zi, "y", ["x"])
assert(abs(coef(dz, "count_x") - coef(mz, "count_x")) < 1e-8, "direct zip matches global")
let mn = zinb(y ~ x, zi)
assert(nrow(tidy(mn)) == 4, "zinb tidy rows")
assert(glance(mn)["alpha"][0] >= 0.0, "zinb alpha")
predict zi cnt = mz, "count"
predict zi p0 = mz, "pr0"
predict zi ncnt = mn, "count"
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn greeners_rlm_betareg_and_glsar_plugins() {
    let mut session = session();
    let result = session.run(
        r#"
let lin = dataframe({
  "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
  "y": [2.1, 3.9, 6.2, 7.8, 10.1, 12.2, 13.8, 16.1]
})
let mr = rlm(y ~ x, lin)
assert(nrow(tidy(mr)) == 2, "rlm tidy rows")
assert(abs(coef(mr, "x") - 2.0) < 0.05, "rlm slope")
let dr = greeners::rlm(lin, "y", ["x"], norm="huber", cov="HC1")
assert(abs(coef(dr, "x") - coef(mr, "x")) < 1e-8, "direct rlm matches global")

let mg = glsar(y ~ x, lin, ar=1)
assert(nrow(tidy(mg)) == 2, "glsar tidy rows")
assert(glance(mg)["r2"][0] > 0.99, "glsar r2")
let dg = greeners::glsar(lin, "y", ["x"], ar=1)
assert(abs(coef(dg, "x") - coef(mg, "x")) < 1e-8, "direct glsar matches global")
predict lin gf = mg, "fitted"
predict lin grs = mg, "residuals"

let props = dataframe({
  "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
  "p": [0.20, 0.35, 0.42, 0.55, 0.61, 0.70, 0.82, 0.90]
})
let mb = betareg(p ~ x, props)
assert(nrow(tidy(mb)) == 2, "betareg tidy rows")
assert(abs(coef(mb, "x") - 0.456) < 0.05, "betareg slope")
let db = greeners::betareg(props, "p", ["x"], link="logit")
assert(abs(coef(db, "x") - coef(mb, "x")) < 1e-8, "direct betareg matches global")
predict props bp = mb, "pr"
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn greeners_tobit_and_heckman_plugins() {
    let mut session = session();
    let result = session.run(
        r#"
let tdf = dataframe({
  "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
  "y": [0.0, 0.0, 1.0, 2.0, 5.0, 6.0, 8.0, 9.0]
})
let mt = tobit(y ~ x, tdf)
assert(nrow(tidy(mt)) == 2, "tobit tidy rows")
assert(glance(mt)["n_censored"][0] == 2, "tobit censored count")
assert(glance(mt)["sigma"][0] > 0.0, "tobit sigma")
let dt = greeners::tobit(tdf, "y", ["x"], ll=0.0)
assert(abs(coef(dt, "x") - coef(mt, "x")) < 1e-8, "direct tobit matches global")
predict tdf tyh = mt, "xb"
esttab(mt) |> nrow()

seed(42)
input hdf
id
1
end
for i in 1..=8 { hdf = append(hdf, hdf) }
hdf |> filter(_n <= 200)
generate hdf x = rnormal()
generate hdf z = rnormal()
generate hdf e = rnormal()
generate hdf v = rnormal()
generate hdf s = (0.5 + 1.5 * z + v) > 0
generate hdf y = (1.0 + 2.0 * x + e) * s
let mh = heckman(y ~ x - 1, s ~ z - 1, hdf)
assert(nrow(tidy(mh)) == 1, "heckman outcome tidy rows")
assert(glance(mh)["rho"][0] > -1.5, "heckman rho")
let dh = greeners::heckman(hdf, "y", ["x"], hdf, "s", ["z"], intercept_out=false, intercept_sel=false)
assert(abs(coef(dh, "x") - coef(mh, "x")) < 1e-8, "direct heckman matches global")
predict hdf hyh = mh, "xb"
esttab(mh) |> nrow()
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn greeners_mixedlm_plugin_and_global_builtin() {
    let mut session = session();
    let result = session.run(
        r#"
let df = dataframe({
  "id": [1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0],
  "x": [1.0, 2.0, 1.5, 2.5, 1.0, 2.0, 1.5, 2.5, 1.0, 2.0, 1.5, 2.5],
  "y": [3.0, 4.5, 3.5, 5.0, 5.0, 6.8, 5.7, 7.1, 7.0, 8.8, 7.5, 9.2]
})
let m = mixed(y ~ x, df, id="id")
assert(nrow(tidy(m)) == 2, "mixed tidy rows")
assert(glance(m)["n_groups"][0] == 3, "mixed groups")
assert(glance(m)["log_lik"][0] > -100, "mixed loglik")
let d = greeners::mixed(df, "y", ["x"], id="id")
assert(abs(coef(d, "x") - coef(m, "x")) < 1e-8, "direct mixed matches global")
predict df yh = m, "xb"
assert(nrow(esttab(m)) == 2, "mixed esttab rows")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn greeners_panel_plugins_and_global_builtins() {
    let mut session = session();
    let result = session.run(
        r#"
let df = dataframe({
  "id": [1.0,1.0,1.0,1.0,1.0,1.0,2.0,2.0,2.0,2.0,2.0,2.0,3.0,3.0,3.0,3.0,3.0,3.0,4.0,4.0,4.0,4.0,4.0,4.0,5.0,5.0,5.0,5.0,5.0,5.0,6.0,6.0,6.0,6.0,6.0,6.0,7.0,7.0,7.0,7.0,7.0,7.0,8.0,8.0,8.0,8.0,8.0,8.0],
  "t": [1.0,2.0,3.0,4.0,5.0,6.0,1.0,2.0,3.0,4.0,5.0,6.0,1.0,2.0,3.0,4.0,5.0,6.0,1.0,2.0,3.0,4.0,5.0,6.0,1.0,2.0,3.0,4.0,5.0,6.0,1.0,2.0,3.0,4.0,5.0,6.0,1.0,2.0,3.0,4.0,5.0,6.0,1.0,2.0,3.0,4.0,5.0,6.0],
  "y": [1.581,1.688,0.974,3.573,2.037,1.91,1.164,2.43,2.918,3.149,2.756,3.154,3.741,4.004,0.894,2.342,4.182,4.071,3.586,4.326,2.562,2.783,3.208,4.87,3.393,3.245,4.05,4.699,5.358,5.881,3.761,2.908,4.196,4.514,5.146,4.304,4.885,4.367,3.876,4.185,6.501,6.75,5.434,6.305,4.819,5.112,8.454,5.692],
  "x": [-0.705,-0.537,-1.85,1.307,0.51,-1.814,-1.423,0.326,0.191,-0.29,-0.187,0.298,0.918,1.029,-1.843,-0.745,0.32,0.657,0.589,0.675,-1.328,-1.01,-1.678,1.456,-0.565,-1.072,0.356,0.265,0.062,1.12,-0.43,-1.731,-0.64,-0.546,0.456,-1.509,-0.136,-0.941,-1.908,-1.892,1.453,1.088,-0.681,1.224,-1.093,-0.882,1.826,-0.541],
  "z": [-1.397,-1.768,-0.265,-1.505,1.791,1.434,-1.529,0.556,-1.749,-0.743,-0.801,0.101,-0.848,-1.392,0.673,0.781,-0.175,-1.757,1.972,-1.91,-1.532,-0.436,-0.203,-0.886,1.537,-1.067,-0.949,1.812,0.47,1.498,-0.404,-1.165,-1.79,-1.898,-1.406,1.396,-0.065,1.315,1.804,0.112,0.785,0.13,-1.108,1.273,0.071,-0.963,-0.211,-1.118],
  "q": [3.255,2.537,0.349,1.116,2.886,1.448,1.542,1.862,0.298,2.928,3.972,4.376,4.901,2.445,3.823,2.972,4.2,3.507,4.11,2.308,0.295,4.357,2.747,2.076,4.789,2.425,0.02,3.452,3.381,3.989,0.518,0.812,0.001,4.372,1.261,4.966,0.429,0.807,2.641,4.893,1.306,3.895,4.058,3.699,1.778,3.463,4.685,1.134]
})
let b = be(y ~ x, df, id="id")
assert(nrow(tidy(b)) == 2, "be tidy rows")
let db = greeners::be(df, "y", ["x"], id="id")
assert(abs(coef(db, "x") - coef(b, "x")) < 1e-8, "direct be matches global")

let p = pcse(y ~ x, df, id="id", time="t")
assert(nrow(tidy(p)) == 2, "pcse tidy rows")
let dp = greeners::pcse(df, "y", ["x"], id="id", time="t")
assert(abs(coef(dp, "x") - coef(p, "x")) < 1e-8, "direct pcse matches global")

let g = xtgls(y ~ x, df, id="id", time="t", panels="hetero")
assert(nrow(tidy(g)) == 2, "xtgls tidy rows")
let dg = greeners::xtgls(df, "y", ["x"], id="id", time="t", panels="hetero")
assert(abs(coef(dg, "x") - coef(g, "x")) < 1e-8, "direct xtgls matches global")

let f = feiv(y ~ x, ~ z, df, id="id")
assert(nrow(tidy(f)) >= 1, "feiv tidy rows")
let dfv = greeners::feiv(df, "y", ["x"], df, ["z"], id="id")
assert(abs(coef(dfv, "x") - coef(f, "x")) < 1e-8, "direct feiv matches global")

let a = ab(y ~ x, df, id="id", time="t", lags=1)
assert(nrow(tidy(a)) >= 1, "ab tidy rows")
let da = greeners::ab(df, "y", ["x"], id="id", time="t", lags=1)
assert(abs(coef(da, "Δx") - coef(a, "Δx")) < 1e-8, "direct ab matches global")

let s = sysgmm(y ~ x, df, id="id", time="t", lags=1, step=2)
assert(nrow(tidy(s)) >= 1, "sysgmm tidy rows")
let ds = greeners::sysgmm(df, "y", ["x"], id="id", time="t", lags=1, step=2)
assert(abs(coef(ds, "x") - coef(s, "x")) < 1e-8, "direct sysgmm matches global")

let th = pthresh(y ~ x, df, q="q", id="id")
assert(glance(th)["n_search"][0] > 0, "pthresh search count")
let dth = greeners::pthresh(df, "y", ["x"], q="q", id="id")
assert(abs(coef(dth, "threshold") - coef(th, "threshold")) < 1e-8, "direct pthresh matches global")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn greeners_conditional_and_gmm_plugins() {
    let mut session = session();
    let result = session.run(
        r#"
let cdf = dataframe({
  "group": [1.0,1.0,1.0,1.0,1.0,2.0,2.0,2.0,2.0,2.0,3.0,3.0,3.0,3.0,3.0,4.0,4.0,4.0,4.0,4.0,5.0,5.0,5.0,5.0,5.0,6.0,6.0,6.0,6.0,6.0,7.0,7.0,7.0,7.0,7.0,8.0,8.0,8.0,8.0,8.0,9.0,9.0,9.0,9.0,9.0,10.0,10.0,10.0,10.0,10.0,11.0,11.0,11.0,11.0,11.0,12.0,12.0,12.0,12.0,12.0,13.0,13.0,13.0,13.0,13.0,14.0,14.0,14.0,14.0,14.0,15.0,15.0,15.0,15.0,15.0,16.0,16.0,16.0,16.0,16.0,17.0,17.0,17.0,17.0,17.0,18.0,18.0,18.0,18.0,18.0,19.0,19.0,19.0,19.0,19.0,20.0,20.0,20.0,20.0,20.0,21.0,21.0,21.0,21.0,21.0,22.0,22.0,22.0,22.0,22.0,23.0,23.0,23.0,23.0,23.0,24.0,24.0,24.0,24.0,24.0,25.0,25.0,25.0,25.0,25.0,26.0,26.0,26.0,26.0,26.0,27.0,27.0,27.0,27.0,27.0,28.0,28.0,28.0,28.0,28.0,29.0,29.0,29.0,29.0,29.0,30.0,30.0,30.0,30.0,30.0],
  "x": [-0.086,1.518,0.285,0.666,-0.053,-0.526,-0.294,1.021,0.8,0.073,0.664,-1.685,1.688,-0.556,-1.671,0.139,-0.697,0.799,0.758,-1.621,-1.566,-0.555,-0.584,0.217,-0.023,1.109,0.791,0.851,0.327,0.898,0.952,-0.285,0.533,0.148,-0.379,-0.452,1.361,-1.182,-1.121,1.124,-1.275,-0.97,-1.169,-0.651,-0.454,0.703,0.544,0.464,-1.175,-0.433,-0.243,0.368,0.612,0.586,0.996,0.527,0.902,0.032,-1.128,-0.119,1.156,0.234,-0.079,1.516,-0.798,-0.492,0.266,0.891,1.441,0.874,0.097,-0.643,-0.411,0.717,0.319,-0.368,-0.326,0.936,-0.694,0.828,1.192,0.335,-0.932,1.897,0.755,0.023,-0.956,0.127,0.359,1.551,-2.232,-0.281,-1.39,-1.315,0.804,0.938,-0.782,2.433,0.235,0.08,-0.424,-1.961,-1.24,0.638,-0.426,1.64,1.129,-0.027,-0.082,0.026,-1.159,2.048,0.628,-0.826,-0.775,0.078,-0.639,-0.15,0.475,1.215,0.202,0.42,0.88,-0.774,0.368,1.613,0.204,-0.053,0.309,-0.488,0.689,-0.347,0.049,1.228,0.056,-0.91,-0.322,-1.005,1.79,1.307,0.739,-1.319,-0.649,-0.416,-0.28,-0.194,-1.723,-0.125,0.465,-1.08],
  "y": [0.0,0.0,1.0,1.0,0.0,1.0,0.0,0.0,1.0,0.0,0.0,0.0,1.0,0.0,0.0,1.0,1.0,1.0,0.0,0.0,1.0,0.0,1.0,0.0,0.0,1.0,1.0,1.0,1.0,0.0,0.0,0.0,0.0,0.0,1.0,0.0,1.0,0.0,1.0,0.0,1.0,0.0,1.0,0.0,1.0,0.0,1.0,0.0,1.0,1.0,1.0,0.0,1.0,0.0,1.0,0.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,1.0,1.0,1.0,1.0,1.0,0.0,1.0,0.0,0.0,1.0,1.0,0.0,1.0,1.0,1.0,0.0,0.0,1.0,0.0,0.0,1.0,0.0,1.0,1.0,0.0,0.0,0.0,1.0,0.0,0.0,1.0,0.0,0.0,1.0,1.0,0.0,1.0,0.0,0.0,0.0,0.0,1.0,1.0,1.0,0.0,1.0,1.0,1.0,0.0,0.0,0.0,0.0,0.0,1.0,0.0,1.0,0.0,0.0,1.0,0.0,0.0,0.0,1.0,0.0,1.0,1.0,0.0,0.0,0.0,1.0,1.0,1.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,0.0,1.0,0.0,1.0]
})
let l = clogit(y ~ x, cdf, group="group")
assert(nrow(tidy(l)) == 1, "clogit tidy rows")
let dl = greeners::clogit(cdf, "y", ["x"], group="group")
assert(abs(coef(dl, "x") - coef(l, "x")) < 1e-8, "direct clogit matches global")
let p = cpoisson(y ~ x, cdf, group="group")
assert(nrow(tidy(p)) == 1, "cpoisson tidy rows")
let dp = greeners::cpoisson(cdf, "y", ["x"], group="group")
assert(abs(coef(dp, "x") - coef(p, "x")) < 1e-8, "direct cpoisson matches global")

let gdf = dataframe({
  "y": [3.0, 5.0, 4.0, 7.0, 6.0, 9.0, 8.0, 11.0, 10.0, 13.0],
  "x": [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0],
  "z1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
  "z2": [3.0, 1.0, 4.0, 2.0, 5.0, 3.0, 6.0, 4.0, 7.0, 5.0]
})
let m = gmm(y ~ x - 1, ~ z1 + z2 - 1, gdf)
assert(nrow(m.coefficients) == 1, "gmm coefficient rows")
assert(glance(m)["j_stat"][0] >= 0, "gmm J stat")
let dg = greeners::gmm(gdf, "y", ["x"], gdf, ["z1", "z2"], intercept_out=false, intercept_z=false)
assert(abs(coef(dg, "x") - coef(m, "x")) < 1e-8, "direct gmm matches global")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn greeners_series_plugins_and_global_builtins() {
    let mut session = session();
    let result = session.run(
        r#"
let df = dataframe({
  "y": [0.809,0.85,0.71,-1.276,-0.318,2.428,0.033,-1.152,0.481,3.092,0.989,-0.301,0.254,2.734,1.732,0.71,0.024,2.098,1.025,-0.318,0.956,3.922,0.797,-1.497,1.93,2.85,2.402,-0.61,0.801,3.635,1.82,-1.004],
  "x": [0.779,-0.755,0.376,0.426,-0.733,0.963,-0.326,0.197,0.032,1.638,0.978,0.873,-0.496,0.915,1.039,1.623,-1.213,-0.635,0.106,0.487,0.129,2.078,0.051,-1.414,0.817,0.312,1.852,-0.804,-0.941,0.988,0.436,-0.626]
})
let ar = autoreg(df, "y", lags=2)
assert(nrow(tidy(ar)) == 3, "autoreg tidy rows")
let dar = greeners::autoreg(df, "y", lags=2)
assert(abs(coef(dar, "y.L1") - coef(ar, "y.L1")) < 1e-8, "direct autoreg matches global")

let ad = ardl(y ~ x, df, lags=1, xlags=1)
assert(nrow(tidy(ad)) == 4, "ardl tidy rows")
let dad = greeners::ardl(df, "y", ["x"], lags=1, xlags=1)
assert(abs(coef(dad, "x1") - coef(ad, "x1")) < 1e-8, "direct ardl matches global")

let et = ets(df, "y", trend="add", seasonal="none")
assert(glance(et)["aic"][0] > 0, "ets aic")
let det = greeners::ets(df, "y", trend="add", seasonal="none")
assert(abs(glance(det)["aic"][0] - glance(et)["aic"][0]) < 1e-8, "direct ets matches global")

let de = decompose(df, "y", period=4, model="additive")
assert(glance(de)["n"][0] == 32, "decompose n")
let dde = greeners::decompose(df, "y", period=4, model="additive")
assert(glance(dde)["n"][0] == 32, "direct decompose")
let st = stl(df, "y", period=4)
let dst = greeners::stl(df, "y", period=4)
assert(glance(st)["n"][0] == 32 && glance(dst)["n"][0] == 32, "stl n")
let ms = mstl(df, "y", periods=[4])
assert(glance(ms)["n_periods"][0] == 1, "mstl periods")
let dms = greeners::mstl(df, "y", periods=[4])
assert(glance(dms)["n_periods"][0] == 1, "direct mstl")

let uc = ucm(df, "y", level="local_level", seasonal="none")
assert(glance(uc)["log_lik"][0] < 0, "ucm loglik")
let duc = greeners::ucm(df, "y", level="local_level", seasonal="none")
assert(abs(glance(duc)["log_lik"][0] - glance(uc)["log_lik"][0]) < 1e-8, "direct ucm matches global")
predict df tr = de, "trend"
predict df er = et, "residuals"
predict df mtr = ms, "trend"
predict df ulev = uc, "level"
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn greeners_regime_varma_and_locallevel_plugins() {
    let mut session = session();
    let result = session.run(
        r#"
let df = dataframe({
  "y": [0.722,0.918,0.803,1.139,0.577,1.286,1.063,0.993,0.757,0.475,0.448,-0.168,0.656,0.805,0.239,0.418,0.109,0.291,0.476,0.392,-0.308,-0.665,-0.077,-0.363,-0.767,-0.426,-0.308,-0.157,-1.018,-0.422,-0.618,-0.491,-0.816,-1.571,-0.98,-0.728,-0.406,-0.5,-0.464,-0.782,0.381,0.918,1.16,0.248,1.062,0.941,0.599,0.307,0.484,0.525,0.531,0.551,0.406,0.688,0.585,0.275,0.527,0.698,0.721,1.071,-0.595,-0.53,-0.57,-0.206,-1.021,-0.789,-0.888,-0.743,-0.737,-0.626,-0.4,-0.777,-0.777,-0.709,-0.841,-0.568,-0.927,-0.746,-0.356,-0.433],
  "x1": [0.008,0.262,0.724,0.508,0.669,0.875,0.857,0.656,1.135,1.34,1.016,1.129,0.462,0.499,0.226,0.04,-0.362,0.097,-0.326,-0.652,-0.335,-0.705,-1.107,-1.338,-0.876,-0.495,-0.794,-0.634,-0.627,-0.681,-0.256,-0.272,-0.036,0.294,0.609,0.94,0.879,0.971,1.169,1.127,0.942,0.836,1.099,0.638,0.924,0.536,0.42,0.041,-0.547,-0.244,-0.194,-0.619,-0.696,-1.155,-0.92,-1.468,-0.854,-0.985,-0.823,-0.831,-0.634,-0.664,-0.21,0.108,0.106,0.528,0.787,0.425,1.172,0.872,0.953,0.287,1.014,0.686,0.829,0.438,0.528,0.277,0.183,-0.49],
  "x2": [1.063,1.365,1.457,1.117,0.57,1.078,1.012,1.214,0.498,0.472,0.752,0.361,0.227,-0.113,0.059,-0.068,0.176,-0.471,-0.721,-0.689,-1.508,-1.176,-1.168,-1.189,-1.352,-0.877,-1.302,-1.235,-0.987,-1.024,-0.506,-1.084,-0.384,-0.274,-0.129,0.267,0.153,0.09,0.274,0.301,0.834,1.233,1.245,1.045,1.454,1.441,1.198,1.556,1.41,0.959,0.82,0.659,0.538,0.832,0.278,0.297,0.379,0.232,-0.363,0.176,-0.933,-1.296,-0.928,-1.032,-1.373,-1.424,-1.433,-1.091,-0.784,-1.37,-0.999,-1.016,-0.975,-0.702,-0.355,-0.493,-0.134,-0.476,-0.11,-0.199]
})
let m = markov(df, y, k=2, p=1)
assert(glance(m)["n_regimes"][0] == 2, "markov regimes")
let dm = greeners::markov(df, "y", k=2, p=1)
assert(abs(glance(dm)["log_lik"][0] - glance(m)["log_lik"][0]) < 1e-8, "direct markov matches global")

let ms = msauto(df, y, k=2, p=1)
assert(glance(ms)["ar_order"][0] == 1, "msauto ar order")
let dms = greeners::msauto(df, "y", k=2, p=1)
assert(abs(glance(dms)["log_lik"][0] - glance(ms)["log_lik"][0]) < 1e-8, "direct msauto matches global")

let v = varma(df, x1, x2, p=1, q=1)
assert(glance(v)["n_vars"][0] == 2, "varma n_vars")
let dv = greeners::varma(df, ["x1", "x2"], p=1, q=1)
assert(abs(glance(dv)["aic"][0] - glance(v)["aic"][0]) < 1e-8, "direct varma matches global")

let ll = kalman(df, y, model="ll")
assert(glance(ll)["sigma_obs"][0] > 0, "locallevel sigma_obs")
let dll = greeners::locallevel(df, "y")
assert(abs(glance(dll)["log_lik"][0] - glance(ll)["log_lik"][0]) < 1e-8, "direct locallevel matches global")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn greeners_ml_clustering_density_and_isotonic_plugins() {
    let mut session = session();
    let result = session.run(
        r#"
let df = dataframe({
  "x1": [1.0, 1.1, 0.9, 1.0, 5.0, 5.1, 4.9, 5.0, 10.0, 10.1, 9.9, 10.0],
  "x2": [1.0, 1.1, 1.0, 0.9, 5.0, 5.1, 5.0, 4.9, 10.0, 10.1, 10.0, 9.9]
})
let km = kmeans(df, x="x1,x2", k=3)
assert(glance(km)["n_clusters"][0] == 3, "kmeans clusters")
let dkm = greeners::kmeans(df, x="x1,x2", k=3)
assert(abs(glance(dkm)["inertia"][0] - glance(km)["inertia"][0]) < 1e-8, "direct kmeans matches global")

let db = dbscan(df, x="x1,x2", eps=2.0, minpts=3)
assert(glance(db)["n_clusters"][0] == 3, "dbscan clusters")
let ddb = greeners::dbscan(df, x="x1,x2", eps=2.0, minpts=3)
assert(glance(ddb)["n_clusters"][0] == glance(db)["n_clusters"][0], "direct dbscan matches global")

let gm = gmm_clust(df, x="x1,x2", k=3, iter=50)
assert(glance(gm)["n_clusters"][0] == 3, "gmm clusters")
let dgm = greeners::gmm_clust(df, x="x1,x2", k=3, iter=50)
assert(abs(glance(dgm)["bic"][0] - glance(gm)["bic"][0]) < 1e-8, "direct gmm_clust matches global")

let kd = kde(df, x1, bw=0.5, kernel="gaussian")
assert(glance(kd)["bandwidth"][0] == 0.5, "kde bandwidth")
let dkd = greeners::kde(df, "x1", bw=0.5, kernel="gaussian")
assert(abs(glance(dkd)["peak_x"][0] - glance(kd)["peak_x"][0]) < 1e-8, "direct kde matches global")

let iso_df = dataframe({
  "y": [1.0, 2.0, 3.0, 2.0, 4.0, 5.0, 4.0, 6.0, 7.0, 8.0],
  "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
})
let iso = isotonic(y ~ x, iso_df)
assert(glance(iso)["n_obs"][0] == 10, "isotonic observations")
let diso = greeners::isotonic(iso_df, "y", "x")
assert(abs(glance(diso)["r_squared"][0] - glance(iso)["r_squared"][0]) < 1e-8, "direct isotonic matches global")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn greeners_bart_gp_hclust_lowess_and_mice_plugins() {
    let mut session = session();
    let result = session.run(
        r#"
let df = dataframe({
  "y": [10.0, 12.0, 15.0, 18.0, 20.0, 22.0, 25.0, 28.0, 30.0, 32.0, 35.0, 38.0, 40.0, 42.0, 45.0, 48.0],
  "x1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0],
  "x2": [5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0]
})
let b = bart(y ~ x1 + x2, df, trees=10, depth=3, iter=20, burnin=5)
assert(glance(b)["n_obs"][0] == 16, "bart n")
let db = greeners::bart(df, "y", ["x1", "x2"], trees=10, depth=3, iter=20, burnin=5)
assert(glance(db)["n_obs"][0] == 16, "direct bart")

let g = gp(y ~ x1 + x2, df)
assert(glance(g)["r_squared"][0] > 0.9, "gp r2")
let dg = greeners::gp(df, "y", ["x1", "x2"])
assert(abs(glance(dg)["r_squared"][0] - glance(g)["r_squared"][0]) < 1e-8, "direct gp matches global")

let l = lowess(df, y, x1, frac=0.4, it=3)
assert(glance(l)["frac"][0] == 0.4, "lowess frac")
let dl = greeners::lowess(df, "y", "x1", frac=0.4, it=3)
assert(abs(glance(dl)["frac"][0] - glance(l)["frac"][0]) < 1e-8, "direct lowess matches global")
predict df sm = l, "smoothed"
predict df rs = l, "residuals"

let cdf = dataframe({
  "x1": [1.0, 1.1, 0.9, 1.0, 5.0, 5.1, 4.9, 5.0, 10.0, 10.1, 9.9, 10.0],
  "x2": [1.0, 1.1, 1.0, 0.9, 5.0, 5.1, 5.0, 4.9, 10.0, 10.1, 10.0, 9.9]
})
let h = hclust(cdf, x="x1,x2", linkage="ward")
assert(glance(h)["n_clusters"][0] >= 1, "hclust clusters")
let dh = greeners::hclust(cdf, x="x1,x2", linkage="ward")
assert(glance(dh)["n_clusters"][0] == glance(h)["n_clusters"][0], "direct hclust matches global")

let mdf = dataframe({
  "a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
  "b": [2.0, 4.0, 5.0, 7.0, 8.0, 10.0]
})
let mm = mice(mdf, vars=["a", "b"], m=3, iter=2)
assert(glance(mm)["n_imputations"][0] == 3, "mice imputations")
let dmm = greeners::mice(mdf, ["a", "b"], m=3, iter=2)
assert(glance(dmm)["n_imputations"][0] == 3, "direct mice")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[cfg(feature = "experimental")]
#[test]
fn greeners_spectral_plugin_and_global_builtin() {
    let mut session = session();
    let result = session.run(
        r#"
let df = dataframe({
  "x1": [1.0, 1.1, 0.9, 1.0, 5.0, 5.1, 4.9, 5.0, 10.0, 10.1, 9.9, 10.0],
  "x2": [1.0, 1.1, 1.0, 0.9, 5.0, 5.1, 5.0, 4.9, 10.0, 10.1, 10.0, 9.9]
})
let sp = spectral(df, x="x1,x2", k=3)
assert(glance(sp)["n_clusters"][0] == 3, "spectral clusters")
let dsp = greeners::spectral(df, x="x1,x2", k=3)
assert(abs(glance(dsp)["inertia"][0] - glance(sp)["inertia"][0]) < 1e-8, "direct spectral matches global")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn greeners_causal_and_survival_plugins() {
    let mut session = session();
    let result = session.run(
        r#"
let rdd = dataframe({"x": [-1.0,-0.9,-0.8,-0.7,-0.6,-0.5,-0.4,-0.3,-0.2,-0.1,0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0], "y": [0.473,0.575,0.656,0.746,0.632,0.714,0.754,0.834,0.892,0.885,3.014,2.978,3.129,3.104,3.216,3.274,3.295,3.32,3.361,3.392,3.582]})
let r = rd(y ~ x, 0.0, rdd, bw=0.5)
assert(glance(r)["n"][0] > 0, "rd n")
let dr = greeners::rd(rdd, "y", "x", 0.0, bw=0.5)
assert(abs(glance(dr)["tau"][0] - glance(r)["tau"][0]) < 1e-8, "direct rd matches global")

let fdf = dataframe({"x": [-0.923,0.343,-0.094,-0.255,0.094,0.702,-0.248,0.545,0.013,-0.878,0.678,-0.794,0.169,0.245,0.798,-0.666,0.562,-0.628,0.938,0.558,0.43,-0.833,-0.828,-0.782,-0.114,0.953,0.469,-0.325,-0.004,0.714,0.425,-0.191,0.151,-0.345,-0.628,0.93,0.918,-0.232,-0.55,0.092,0.022,0.158,-0.74,0.398,0.245,-0.248,-0.478,-0.601,-0.464,-0.853,-0.716,0.281,0.337,0.824,0.097,0.036,-0.573,0.213,-0.784,0.787,0.97,-0.488,-0.076,-0.467,0.609,0.397,-0.381,-0.251,-0.52,-0.637,0.577,0.177,0.814,-0.628,0.763,0.667,0.515,-0.214,-0.121,-0.787], "d": [0.0,1.0,0.0,0.0,1.0,1.0,1.0,1.0,1.0,0.0,1.0,0.0,0.0,1.0,1.0,0.0,1.0,0.0,1.0,0.0,1.0,1.0,0.0,0.0,1.0,1.0,0.0,0.0,0.0,1.0,1.0,0.0,1.0,0.0,0.0,1.0,1.0,0.0,0.0,1.0,0.0,1.0,0.0,1.0,1.0,0.0,1.0,1.0,0.0,0.0,0.0,1.0,1.0,1.0,1.0,1.0,0.0,1.0,0.0,1.0,1.0,0.0,0.0,1.0,1.0,1.0,0.0,0.0,0.0,0.0,1.0,1.0,1.0,0.0,1.0,1.0,1.0,0.0,0.0,0.0], "y": [0.665,3.181,1.015,0.904,3.009,3.293,2.842,3.213,2.994,0.66,3.318,0.643,1.058,3.078,3.243,0.72,3.185,0.723,3.419,1.261,3.238,2.653,0.72,0.762,3.063,3.383,1.273,0.811,0.97,3.193,3.202,1.037,2.966,0.805,0.785,3.303,3.381,0.939,0.791,3.041,1.088,2.969,0.707,3.164,3.09,0.905,2.741,2.724,0.804,0.73,0.706,3.056,3.081,3.336,2.977,2.963,0.711,3.014,0.653,3.212,3.38,0.745,0.94,2.859,3.186,3.224,0.852,0.955,0.776,0.743,3.282,3.177,3.215,0.749,3.279,3.264,3.25,0.978,0.881,0.698]})
let fr = fuzzy_rd(y ~ x, "d", 0.0, fdf)
assert(glance(fr)["is_fuzzy"][0] == 1, "fuzzy rd flag")
let dfr = greeners::fuzzy_rd(fdf, "y", "x", "d", 0.0)
assert(abs(glance(dfr)["tau"][0] - glance(fr)["tau"][0]) < 1e-8, "direct fuzzy_rd matches global")

let didf = dataframe({"treated": [0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0], "post": [0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0], "y": [2.128,2.393,2.083,2.076,1.883,1.952,1.679,2.211,3.011,3.115,3.11,2.59,2.281,2.965,2.858,2.6,3.313,3.673,3.881,3.597,3.361,3.681,3.736,3.254,6.963,6.6,6.808,6.907,6.815,6.488,6.883,6.505]})
let d = did(y ~ treated + post, didf)
assert(abs(glance(d)["att"][0] - 2.5) < 0.5, "did att")
let dd = greeners::did(didf, "y", "treated", "post")
assert(abs(glance(dd)["att"][0] - glance(d)["att"][0]) < 1e-8, "direct did matches global")

let psmf = dataframe({"treated": [1.0,0.0,1.0,0.0,1.0,0.0,0.0,1.0,0.0,1.0,1.0,0.0,1.0,1.0,0.0,0.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,1.0,1.0,1.0,0.0,1.0,0.0,1.0,1.0,1.0,1.0], "x1": [0.744,-0.996,0.282,-1.55,0.932,-0.937,-0.659,-0.177,-1.501,0.809,1.478,-0.533,1.426,-0.69,0.122,0.29,0.739,-0.449,-0.919,0.036,-0.221,-0.511,-0.504,-0.377,-0.525,-1.025,1.599,-1.77,-0.444,-0.69,-0.406,0.062,-0.689,-1.411,0.283,-0.834,1.776,-0.861,-1.018,-0.711], "y": [3.585,0.549,3.406,0.452,3.69,0.37,0.815,2.88,-0.249,3.477,3.881,0.431,3.697,2.779,1.196,1.245,3.325,0.518,0.009,1.04,1.156,0.671,0.764,0.658,1.121,0.715,3.993,-0.03,0.725,0.534,2.721,3.379,2.801,0.628,3.199,0.772,4.055,2.431,2.562,2.678]})
let p = psm(y ~ treated + x1, psmf, boot=20)
assert(glance(p)["att"][0] > 1.0, "psm att")
let dp = greeners::psm(psmf, "y", "treated", ["x1"], boot=20)
assert(abs(glance(dp)["att"][0] - glance(p)["att"][0]) < 1e-8, "direct psm matches global")

let kmf = dataframe({"time": [13.0,2.0,19.0,6.0,19.0,2.0,6.0,3.0,15.0,10.0,13.0,18.0,11.0,12.0,6.0,12.0,6.0,6.0,3.0,1.0,11.0,1.0,14.0,4.0,5.0,9.0,9.0,6.0,16.0,13.0], "event": [0.0,0.0,0.0,0.0,0.0,1.0,1.0,0.0,1.0,1.0,0.0,0.0,0.0,0.0,1.0,1.0,0.0,1.0,1.0,1.0,1.0,1.0,0.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0]})
let k = km(time, event, kmf)
assert(glance(k)["n_events"][0] > 0, "km events")
let dk = greeners::km(kmf, "time", "event")
assert(abs(glance(dk)["median_survival"][0] - glance(k)["median_survival"][0]) < 1e-8, "direct km matches global")
assert(nrow(tidy(k)) > 0, "km tidy rows")

let coxf = dataframe({"time": [1.336,1.705,1.784,1.707,1.02,2.016,1.202,0.844,1.546,1.829,1.009,1.332,1.451,1.154,1.488,1.706,1.605,1.789,0.716,1.932,1.012,1.667,1.633,1.184,1.861,2.057,1.071,1.81,1.549,2.174,2.42,2.25,0.908,2.019,1.82,1.353,1.132,1.07,2.591,1.556], "event": [1.0,0.0,1.0,1.0,1.0,1.0,0.0,0.0,0.0,0.0,0.0,1.0,1.0,0.0,0.0,1.0,0.0,0.0,0.0,1.0,1.0,1.0,0.0,1.0,0.0,0.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,0.0,0.0,0.0,0.0,1.0,1.0], "x": [-1.603,-0.781,-0.161,0.028,-1.215,0.481,-0.632,-1.037,0.705,0.934,-0.446,0.246,0.801,-2.348,-1.038,-0.735,-0.826,-0.685,-1.697,1.225,-0.421,-1.021,-0.938,-0.959,-0.23,0.973,-0.721,0.789,-0.075,1.005,1.589,0.781,-2.368,1.166,0.054,-0.261,-0.349,-0.736,2.315,-0.008]})
let c = cox(time ~ x, coxf, event="event")
assert(glance(c)["concordance"][0] > 0.0, "cox concordance")
let dc = greeners::cox(coxf, "time", "event", ["x"])
assert(abs(glance(dc)["concordance"][0] - glance(c)["concordance"][0]) < 1e-8, "direct cox matches global")
predict coxf hr = c, "hr"

let synf = dataframe({"unit": [1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,3.0,3.0,3.0,3.0,3.0,3.0,3.0,3.0,4.0,4.0,4.0,4.0,4.0,4.0,4.0,4.0], "t": [1.0,2.0,3.0,4.0,5.0,6.0,7.0,8.0,1.0,2.0,3.0,4.0,5.0,6.0,7.0,8.0,1.0,2.0,3.0,4.0,5.0,6.0,7.0,8.0,1.0,2.0,3.0,4.0,5.0,6.0,7.0,8.0], "y": [3.135,3.46,3.923,4.254,4.706,8.036,8.556,8.913,3.818,4.161,4.614,4.902,5.415,5.887,6.169,6.632,4.483,4.886,5.32,5.69,6.138,6.503,6.945,7.356,5.178,5.649,5.964,6.399,6.726,7.105,7.538,7.951]})
let s = synth("y", 1, 6, synf, id="unit", time="t")
assert(glance(s)["rmspe_pre"][0] < 1.0, "synth rmspe_pre")
let ds = greeners::synth(synf, "y", "1", 6, id="unit", time="t")
assert(abs(glance(ds)["rmspe_pre"][0] - glance(s)["rmspe_pre"][0]) < 1e-8, "direct synth matches global")
assert(nrow(tidy(s)) > 0, "synth tidy rows")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn greeners_rolling_and_recursive_plugins() {
    let mut session = session();
    let result = session.run(
        r#"
let df = dataframe({
  "Y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
  "X": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
})
let roll = rolling(Y ~ X, df, window=5)
assert(glance(roll)["window"][0] == 5, "rolling window")
assert(nrow(tidy(roll)) == 12, "rolling tidy rows")
let droll = greeners::rolling(df, "Y", ["X"], window=5)
assert(glance(droll)["window"][0] == 5, "direct rolling")
predict df rr = roll, "residuals"

let rec = recursive(Y ~ X, df)
assert(glance(rec)["n_obs"][0] == 10, "recursive n")
let drec = greeners::recursive(df, "Y", ["X"])
assert(glance(drec)["n_obs"][0] == 10, "direct recursive")
predict df rres = rec, "residuals"
predict df rc = rec, "cusum"
predict df rcs = rec, "cusum_sq"
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn greeners_gam_plugin_and_global_builtin() {
    let mut session = session();
    let result = session.run(
        r#"
let df = dataframe({
  "Y": [2.1, 3.2, 2.9, 4.1, 3.8, 5.2, 4.9, 6.1, 5.8, 7.2, 6.9, 8.1],
  "X": [1.0, 2.0, 1.0, 3.0, 2.0, 4.0, 3.0, 5.0, 4.0, 6.0, 5.0, 7.0],
  "S": [1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 5.0, 5.0, 6.0, 6.0]
})
let g = gam(Y ~ X, df, smooth="S", spline_df=4, degree=2, alpha=0.1)
assert(glance(g)["n_obs"][0] == 12, "gam n")
assert(glance(g)["n_linear"][0] == 2, "gam linear terms")
assert(glance(g)["n_smooth"][0] == 4, "gam smooth basis")
assert(glance(g)["gcv"][0] > 0.0, "gam gcv")
assert(nrow(tidy(g)) > 0, "gam tidy rows")
let dg = greeners::gam(df, "Y", ["X"], smooth="S", spline_df=4, degree=2, alpha=0.1)
assert(abs(glance(dg)["gcv_score"][0] - glance(g)["gcv_score"][0]) < 1e-8, "direct gam matches global")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn greeners_lpdid_plugin_and_global_builtin() {
    let mut session = session();
    let result = session.run(
        r#"
load "../../examples/data/lpdid_test.csv" as df
let m = lpdid(y ~ unit + time + first_treat, df, max_pre=2, max_post=3, base_period=-1, clean_control="not_yet_treated")
assert(glance(m)["n_obs"][0] > 0, "lpdid n_obs")
assert(nrow(m.event_coefficients) > 0, "lpdid event rows")
assert(nrow(m.scalar_coefficients) > 0, "lpdid scalar rows")
assert(m.fit["estimand"] == "VW", "lpdid estimand metadata")
let dm = greeners::lpdid(df, "y", "unit", "time", first_treat="first_treat", max_pre=2, max_post=3, base_period=-1, clean_control="not_yet_treated")
assert(abs(glance(dm)["n_obs"][0] - glance(m)["n_obs"][0]) < 1e-8, "direct lpdid n matches global")
assert(abs(dm.event_coefficients["coef"][0] - m.event_coefficients["coef"][0]) < 1e-8, "direct lpdid coef matches global")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn greeners_garch_plugin_and_global_builtin() {
    let mut session = session();
    let result = session.run(
        r#"
let df = dataframe({
  "r": [0.01,-0.02,0.015,-0.01,0.005,-0.03,0.02,0.012,-0.015,0.008,
        0.018,-0.022,0.011,-0.006,0.004,-0.025,0.016,0.009,-0.012,0.007,
        0.014,-0.019,0.013,-0.008,0.006,-0.028,0.019,0.01,-0.014,0.009,
        0.017,-0.021,0.012,-0.007,0.005,-0.026,0.015,0.011,-0.013,0.008]
})
let g = garch(df, r, p=1, q=1)
assert(glance(g)["n_obs"][0] == 40, "garch n")
assert(glance(g)["p"][0] == 1, "garch p")
assert(nrow(tidy(g)) == 4, "garch tidy rows")
let dg = greeners::garch(df, "r", p=1, q=1)
assert(abs(glance(dg)["aic"][0] - glance(g)["aic"][0]) < 1e-8, "direct garch matches global")
let fv = forecast_vol(g, steps=5)
assert(fv.fit["steps"] == 5, "forecast_vol steps")
let d = diagnostics(g)
assert(d["p"] == 1 && d["n"] == 40, "garch diagnostics")
let a = acf(g, lags=5)
assert(len(a) == 6, "garch acf length")
let gt = garch(df, r, p=1, q=1, dist=t)
assert(glance(gt)["n_obs"][0] == 40, "garch t dist")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn greeners_arima_plugin_and_global_builtin() {
    let mut session = session();
    let result = session.run(
        r#"
let df = dataframe({
  "y": [1.0,2.2,3.1,4.8,5.2,6.9,7.1,8.8,9.2,10.9,11.1,12.8,13.2,14.9,
        15.1,16.8,17.2,18.9,19.1,20.8,21.2,22.9,23.1,24.8,25.2,26.9,27.1,
        28.8,29.2,30.9,31.1,32.8,33.2,34.9,35.1,36.8,37.2,38.9,39.1,40.8]
})
let m = arima(df, y, p=1, d=1, q=1)
assert(glance(m)["n_obs"][0] > 0, "arima n")
assert(glance(m)["p"][0] == 1, "arima p")
assert(nrow(tidy(m)) > 0, "arima tidy rows")
let dm = greeners::arima(df, "y", p=1, d=1, q=1)
assert(abs(glance(dm)["aic"][0] - glance(m)["aic"][0]) < 1e-8, "direct arima matches global")
let f = forecast(m, steps=5)
assert(nrow(f) == 5, "arima forecast rows")
let s = sarima(df, y, p=1, d=1, q=1, P=1, D=0, Q=1, s=4)
assert(glance(s)["n_obs"][0] > 0, "sarima n")
let fs = forecast(s, steps=4)
assert(nrow(fs) == 4, "sarima forecast rows")
let d = diagnostics(m)
assert(d["model"] == "ARIMA", "arima diagnostics")
let a = acf(m, lags=5)
assert(len(a) == 6, "arima acf length")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn greeners_var_vecm_svar_plugins_and_global_builtins() {
    let mut session = session();
    let result = session.run(
        r#"
let df = dataframe({
  "y1": [1.0,1.4,1.9,2.3,2.8,3.1,3.7,4.0,4.6,4.9,5.5,5.8,6.4,6.7,7.3,7.6,
         8.2,8.5,9.1,9.4,10.0,10.3,10.9,11.2,11.8,12.1,12.7,13.0,13.6,13.9,
         14.5,14.8,15.4,15.7,16.3,16.6,17.2,17.5,18.1,18.4],
  "y2": [2.1,2.6,2.8,3.5,3.7,4.4,4.6,5.3,5.5,6.2,6.4,7.1,7.3,8.0,8.2,8.9,
         9.1,9.8,10.0,10.7,10.9,11.6,11.8,12.5,12.7,13.4,13.6,14.3,14.5,15.2,
         15.4,16.1,16.3,17.0,17.2,17.9,18.1,18.8,19.0,19.7]
})
let v = var(df, y1, y2, lags=1)
assert(glance(v)["n_vars"][0] == 2, "var n_vars")
assert(glance(v)["lags"][0] == 1, "var lags")
let ir = irf(v, steps=5)
assert(nrow(ir) == 20, "var irf rows")
let fd = fevd(v, steps=5)
assert(nrow(fd) == 20, "var fevd rows")
let vd = diagnostics(v)
assert(vd["model"] == "VAR", "var diagnostics")
let dv = greeners::var(df, ["y1", "y2"], lags=1)
assert(abs(glance(dv)["aic"][0] - glance(v)["aic"][0]) < 1e-8, "direct var matches global")

let c = vecm(df, y1, y2, lags=2, rank=1)
assert(glance(c)["rank"][0] == 1, "vecm rank")
assert(nrow(tidy(c)) > 0, "vecm tidy rows")
let cd = diagnostics(c)
assert(cd["model"] == "VECM", "vecm diagnostics")
let dc = greeners::vecm(df, ["y1", "y2"], lags=2, rank=1)
assert(abs(glance(dc)["n_obs"][0] - glance(c)["n_obs"][0]) < 1e-8, "direct vecm n matches global")

let sv = svar(df, y1, y2, lags=1)
assert(glance(sv)["n_vars"][0] == 2, "svar n_vars")
let si = sirf(sv, steps=4)
assert(nrow(si) == 16, "svar irf rows")
let sf = sfevd(sv, steps=4)
assert(nrow(sf) == 16, "svar fevd rows")
let dsv = greeners::svar(df, ["y1", "y2"], lags=1)
assert(abs(glance(dsv)["aic"][0] - glance(sv)["aic"][0]) < 1e-8, "direct svar matches global")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn greeners_panel_micro_plugins_and_global_builtins() {
    let mut session = session();
    let result = session.run(
        r#"
let df = dataframe({
  "firm": [1.0,1.0,1.0,1.0,2.0,2.0,2.0,2.0,3.0,3.0,3.0,3.0,4.0,4.0,4.0,4.0],
  "y": [0.0,5.0,8.0,12.0,0.0,3.0,7.0,10.0,2.0,6.0,9.0,11.0,0.0,4.0,8.0,13.0],
  "x": [1.0,2.0,3.0,4.0,0.5,1.5,2.5,3.5,1.0,2.0,3.0,4.0,0.8,1.8,2.8,3.8],
  "q": [5.0,6.0,7.0,5.0,6.0,7.0,5.0,6.0,7.0,5.0,6.0,7.0,5.0,6.0,7.0,5.0]
})
let pt = panel_tobit(y ~ x, df, id="firm", censor=0)
assert(glance(pt)["n_obs"][0] > 0, "panel_tobit n")
let dpt = greeners::panel_tobit(df, "y", ["x"], id="firm", censor=0)
assert(abs(glance(dpt)["log_likelihood"][0] - glance(pt)["log_likelihood"][0]) < 1e-8, "direct panel_tobit matches")

let pq = panel_qreg(y ~ x, df, id="firm", tau=0.5)
assert(glance(pq)["n_obs"][0] > 0, "panel_qreg n")
let dpq = greeners::panel_qreg(df, "y", ["x"], id="firm", tau=0.5)
assert(abs(glance(dpq)["pseudo_r2"][0] - glance(pq)["pseudo_r2"][0]) < 1e-8, "direct panel_qreg matches")

let ps = pstr(y ~ x, df, q="q", id="firm")
assert(glance(ps)["n_obs"][0] > 0, "pstr n")
let dps = greeners::pstr(df, "y", ["x"], q="q", id="firm")
assert(abs(glance(dps)["r_squared"][0] - glance(ps)["r_squared"][0]) < 1e-8, "direct pstr matches")

let pv = pvar(y ~ x, df, id="firm", lags=1)
assert(glance(pv)["lags"][0] == 1, "pvar lags")
let dpv = greeners::pvar(df, "y", ["x"], id="firm", lags=1)
assert(abs(glance(dpv)["j_stat"][0] - glance(pv)["j_stat"][0]) < 1e-8, "direct pvar matches")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[cfg(feature = "experimental")]
#[test]
fn greeners_panel_experimental_plugins_and_global_builtins() {
    let mut session = session();
    let result = session.run(
        r#"
let df = dataframe({
  "entity": [1.0,1.0,1.0,2.0,2.0,2.0,3.0,3.0,3.0],
  "period": [1.0,2.0,3.0,1.0,2.0,3.0,1.0,2.0,3.0],
  "y": [10.0,12.0,15.0,8.0,10.0,13.0,11.0,14.0,17.0],
  "x": [1.0,2.0,3.0,0.8,1.8,2.8,1.2,2.2,3.2],
  "z": [5.0,6.0,7.0,8.0,9.0,10.0,11.0,12.0,13.0]
})
let fm = fmols(y ~ x, df)
assert(glance(fm)["n_obs"][0] > 0, "fmols n")
let dfm = greeners::fmols(df, "y", ["x"])
assert(abs(glance(dfm)["r_squared"][0] - glance(fm)["r_squared"][0]) < 1e-8, "direct fmols matches")

let fc = fcoef(y ~ x, df, z="z", points=5)
assert(glance(fc)["n_points"][0] == 5, "fcoef points")
let dfc = greeners::fcoef(df, "y", ["x"], z="z", points=5)
assert(abs(glance(dfc)["r_squared"][0] - glance(fc)["r_squared"][0]) < 1e-8, "direct fcoef matches")

let aux = dataframe({"f1": [1.0,1.5,2.0], "f2": [0.5,0.8,1.2]})
let fp = fapanel(y ~ x, df, aux="aux", id="entity", period="period", factors=1)
assert(glance(fp)["n_obs"][0] == 9, "fapanel n")
let dfp = greeners::fapanel(df, aux, "y", ["x"], id="entity", period="period", factors=1)
assert(abs(glance(dfp)["r_squared"][0] - glance(fp)["r_squared"][0]) < 1e-8, "direct fapanel matches")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn greeners_misc_stats_and_filter_plugins() {
    let mut session = session();
    let result = session.run(
        r#"
let df = dataframe({
  "y": [1.0,2.0,3.0,4.0,5.0,6.0,7.0,8.0,9.0,10.0],
  "x": [2.0,4.0,5.0,4.0,5.0,7.0,8.0,9.0,10.0,12.0],
  "w": [1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0]
})
let cc = cancorr(df, xvars=["x"], yvars=["y"])
assert(glance(cc)["n_obs"][0] == 10, "cancorr n")
assert(abs(cc.wilks_lambda) >= 0.0, "cancorr lambda")
let dcc = greeners::cancorr(df, xvars=["x"], yvars=["y"])
assert(abs(glance(dcc)["wilks_lambda"][0] - glance(cc)["wilks_lambda"][0]) < 1e-8, "direct cancorr matches")

let sw = summarize_w(df, y, weight="w")
assert(abs(sw.fit["mean"] - 5.5) < 1e-8, "summarize_w mean")
let dsw = greeners::summarize_w(df, "y", weight="w")
assert(abs(glance(dsw)["mean"][0] - glance(sw)["mean"][0]) < 1e-8, "direct summarize_w matches")

let hp = hpfilter(df, y, lambda=1600)
assert(hp.trend_name == "y_trend", "hpfilter trend name")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn greeners_timeseries_diagnostic_plugins() {
    let mut session = session();
    let result = session.run(
        r#"
let df = dataframe({
  "y": [1.0,2.1,2.9,4.2,4.8,6.1,6.9,8.2,8.8,10.1,10.9,12.2,12.8,14.1,
        14.9,16.2,16.8,18.1,18.9,20.2,20.8,22.1,22.9,24.2,24.8,26.1,26.9,
        28.2,28.8,30.1],
  "x": [5.0,5.8,4.9,6.1,5.2,6.4,5.5,6.7,5.8,7.0,6.1,7.3,6.4,7.6,6.7,7.9,
        7.0,8.2,7.3,8.5,7.6,8.8,7.9,9.1,8.2,9.4,8.5,9.7,8.8,10.0]
})
let a = adf(df, y, lags=2)
assert(glance(a)["n_obs"][0] > 0, "adf n")
let da = greeners::adf(df, "y", lags=2)
assert(abs(glance(da)["statistic"][0] - glance(a)["statistic"][0]) < 1e-8, "direct adf matches")

let k = kpss(df, y, regression="c", lags=2)
assert(glance(k)["n_obs"][0] > 0, "kpss n")
let dk = greeners::kpss(df, "y", regression="c", lags=2)
assert(abs(glance(dk)["statistic"][0] - glance(k)["statistic"][0]) < 1e-8, "direct kpss matches")

let g = granger(df, y, x, lags=2)
assert(glance(g)["lags"][0] == 2, "granger lags")
let dg = greeners::granger(df, "y", "x", lags=2)
assert(abs(glance(dg)["statistic"][0] - glance(g)["statistic"][0]) < 1e-8, "direct granger matches")

let j = johansen(df, ["y", "x"], lags=1, det=0)
assert(glance(j)["n_vars"][0] == 2, "johansen vars")
let dj = greeners::johansen(df, ["y", "x"], lags=1, det=0)
assert(glance(dj)["cointegrating_rank"][0] == glance(j)["cointegrating_rank"][0], "direct johansen matches")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn greeners_ml_tree_boosting_plugins() {
    let mut session = session();
    let result = session.run(
        r#"
let df = dataframe({
  "x1": [1.0,2.0,3.0,4.0,5.0,6.0,7.0,8.0,9.0,10.0,11.0,12.0,13.0,14.0,15.0,16.0],
  "x2": [2.0,1.0,3.0,2.0,4.0,3.0,5.0,4.0,6.0,5.0,7.0,6.0,8.0,7.0,9.0,8.0],
  "y": [3.1,4.9,7.2,8.8,11.1,12.9,15.2,16.8,19.1,20.9,23.2,24.8,27.1,28.9,31.2,32.8]
})
let r = rf(y ~ x1 + x2, df, trees=20, depth=4)
assert(glance(r)["n_obs"][0] == 16, "rf n")
let dr = greeners::rf(df, "y", ["x1", "x2"], trees=20, depth=4)
assert(glance(dr)["n_trees"][0] == 20, "direct rf")

let g = gbm(y ~ x1 + x2, df, trees=20, depth=3, lr=0.1)
assert(glance(g)["n_obs"][0] == 16, "gbm n")
let dg = greeners::gbm(df, "y", ["x1", "x2"], trees=20, depth=3, lr=0.1)
assert(glance(dg)["n_trees"][0] == 20, "direct gbm")

let m = mlp(y ~ x1 + x2, df, hidden=4, epochs=20)
assert(glance(m)["n_features"][0] == 3, "mlp features")
let dm = greeners::mlp(df, "y", ["x1", "x2"], hidden=4, epochs=20)
assert(glance(dm)["n_features"][0] == 3, "direct mlp")

let q = qrf(y ~ x1 + x2, df, trees=20, depth=4, quantiles="0.2,0.8")
assert(glance(q)["n_obs"][0] == 16, "qrf n")
let dq = greeners::qrf(df, "y", ["x1", "x2"], trees=20, depth=4, quantiles="0.2,0.8")
assert(glance(dq)["n_trees"][0] == 20, "direct qrf")

let x = xgboost(y ~ x1 + x2, df, trees=20, depth=3, lr=0.1)
assert(glance(x)["n_obs"][0] == 16, "xgboost n")
let dx = greeners::xgboost(df, "y", ["x1", "x2"], trees=20, depth=3, lr=0.1)
assert(glance(dx)["n_trees"][0] == 20, "direct xgboost")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn greeners_ml_pca_and_factor_plugins() {
    let mut session = session();
    let result = session.run(
        r#"
let df = dataframe({
  "x1": [1.0,2.0,3.0,4.0,5.0,6.0,7.0,8.0],
  "x2": [2.0,1.0,4.0,3.0,6.0,5.0,8.0,7.0],
  "x3": [3.0,5.0,4.0,7.0,6.0,9.0,8.0,11.0]
})
let p = pca(df, x1, x2, x3, n=2)
assert(glance(p)["n_components"][0] == 2, "pca components")
predict df pcs = p, "pc1"
let dp = greeners::pca(df, ["x1", "x2", "x3"], n=2)
assert(glance(dp)["n_components"][0] == 2, "direct pca")

let f = factor(df, x1, x2, x3, n=2)
assert(glance(f)["n_factors"][0] == 2, "factor count")
let dfct = greeners::factor(df, ["x1", "x2", "x3"], n=2, rotation="none")
assert(glance(dfct)["n_factors"][0] == 2, "direct factor")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn greeners_system_and_factor_plugins() {
    let mut session = session();
    let result = session.run(
        r#"
let df = dataframe({
  "y1": [3.1,4.9,7.2,8.8,11.1,12.9,15.2,16.8,19.1,20.9,23.2,24.8,27.1,28.9,31.2,32.8],
  "y2": [2.2,3.1,4.8,5.9,7.3,8.1,9.8,10.9,12.2,13.1,14.8,15.9,17.3,18.1,19.8,20.9],
  "x1": [1.0,2.0,3.0,4.0,5.0,6.0,7.0,8.0,9.0,10.0,11.0,12.0,13.0,14.0,15.0,16.0],
  "x2": [2.0,1.0,3.0,2.0,4.0,3.0,5.0,4.0,6.0,5.0,7.0,6.0,8.0,7.0,9.0,8.0],
  "z1": [1.2,0.8,2.1,1.5,3.3,2.2,4.5,3.1,5.8,4.0,7.1,5.2,8.9,6.5,10.1,7.8],
  "z2": [3.0,2.0,4.0,3.0,5.0,4.0,6.0,5.0,7.0,6.0,8.0,7.0,9.0,8.0,10.0,9.0]
})
let s = sur(df, y1 ~ x1, y2 ~ x2)
assert(glance(s)["n_equations"][0] == 2, "sur equations")
let ds = greeners::sur([dataframe({"y": [1.7,2.2,4.4,3.9], "x0": [1.0,1.0,1.0,1.0], "x1": [1.0,2.0,3.0,4.0]}), dataframe({"y": [2.3,4.1,3.7,6.2], "x0": [1.0,1.0,1.0,1.0], "x1": [1.0,2.0,3.0,4.0]})], ["y1", "y2"], [["_cons", "x1"], ["_cons", "x1"]])
assert(glance(ds)["n_equations"][0] == 2, "direct sur")

let t = threesl(df, y1 ~ x1 + z1, y2 ~ x2 + z2, instruments=["z1", "z2"])
assert(glance(t)["n_equations"][0] == 2, "threesl equations")
let f = dfm(df, y1, y2, factors=1)
assert(glance(f)["n_factors"][0] == 1, "dfm factors")
predict df fac = f, "f1"
let dfct = greeners::dfm(df, ["y1", "y2"], factors=1)
assert(glance(dfct)["n_factors"][0] == 1, "direct dfm")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn greeners_peer_helper_diagnostics_and_post_estimation() {
    let mut session = session();
    let result = session.run(
        r#"
let df = dataframe({
  "y": [1.0, 2.0, 1.5, 3.0, 2.5, 4.0, 3.5, 5.0, 4.5, 6.0, 5.5, 7.0],
  "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
  "x2": [2.0, 1.0, 4.0, 3.0, 6.0, 5.0, 8.0, 7.0, 10.0, 9.0, 12.0, 11.0],
  "g": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0]
})
ttest(df, y, mu=0.0)
ttest(df, y, by=g)
ttest(df, x, y, paired=true)
anova(df, y, by="g")

let m = ols(y ~ x + x2, df)
test(m, "white")
vif(m)
leverage(m)
cooks(m)
influence(m)
ljungbox(m, lags=2)
kdensity(df, y)

proptest(5, 10, mu=0.5)
propci(5, 10, alpha=0.05)
chisq2x2(4, 2, 3, 5)
multipletests([0.01, 0.2], method="bh", alpha=0.05)
kalman(df, y, model="llt")

let wiv = weak_iv(y ~ x, ~ x2, df)
assert(wiv["k_endog"] == 1, "weak_iv k_endog")
assert(wiv["first_stage_f"][0] > 0.0, "weak_iv first-stage F")
assert(abs(wiv["cragg_donald_f"] - wiv["first_stage_f"][0]) < 1e-8, "weak_iv Cragg-Donald")

let ret = [[1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0]]
let cov = greeners::rolling_covariance(ret, 0, 4, 0.5, 252.0)
assert(len(cov["sample"]) == 2, "rolling covariance dims")
assert(abs(cov["sample"][0][0] - 420.0) < 1e-8, "rolling covariance sample value")
assert(abs(cov["ewma"][0][0] - cov["ewma"][0][0]) < 1e-12, "rolling covariance ewma finite")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}
