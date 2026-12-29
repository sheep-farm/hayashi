use hay_greeners::GreenersPlugin;
use hayashi_lang::lang::host_api::Session;

fn session() -> Session {
    let mut session = Session::new();
    session
        .register_plugin("greeners", Box::new(GreenersPlugin::new()))
        .expect("register greeners plugin");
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
