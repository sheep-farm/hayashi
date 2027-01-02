use hay_num::NumPlugin;
use hayashi_lang::lang::host_api::Session;

fn session() -> Session {
    let mut session = Session::new();
    session
        .register_plugin("num", Box::new(NumPlugin::new()))
        .expect("register num plugin");
    session
}

#[test]
fn num_linalg_solve_decompositions_and_helpers() {
    let mut session = session();
    let result = session.run(
        r#"
import("num")

let info = num::info()
assert(info["plugin"] == "hay-num", "info plugin")
assert(info["namespace"] == "num", "info namespace")
assert(info["pure_rust"], "info pure rust")
assert(info["offline"], "info offline")
assert(len(info["functions"]) == 24, "info functions count")

let A = [[4.0, 1.0], [1.0, 3.0]]
let b = [1.0, 2.0]

let s_na = num::solve(A, b)
assert(s_na["status"] == "optimal", "solve na status")
assert(s_na["backend"] == "nalgebra", "solve na backend")
assert(s_na["method"] == "lu", "solve na method")
assert(abs(s_na["x"][0] - 1.0 / 11.0) < 1e-12, "solve na x0")
assert(abs(s_na["x"][1] - 7.0 / 11.0) < 1e-12, "solve na x1")
assert(s_na["residual_norm"] < 1e-12, "solve na residual")

let s_faer = num::solve(A, b, backend="faer")
assert(s_faer["status"] == "optimal", "solve faer status")
assert(s_faer["backend"] == "faer", "solve faer backend")
assert(abs(s_faer["x"][0] - 1.0 / 11.0) < 1e-12, "solve faer x0")
assert(abs(s_faer["x"][1] - 7.0 / 11.0) < 1e-12, "solve faer x1")

let s_mat = num::solve(A, [[1.0, 0.0], [0.0, 1.0]])
assert(s_mat["n_rhs"] == 2, "solve matrix n_rhs")
let inv = num::inverse(A)
assert(abs(inv["inverse"][0][0] - 3.0 / 11.0) < 1e-12, "inverse 00")
assert(abs(inv["inverse"][0][1] + 1.0 / 11.0) < 1e-12, "inverse 01")
assert(abs(inv["inverse"][1][1] - 4.0 / 11.0) < 1e-12, "inverse 11")
assert(abs(s_mat["solution"][0][0] - inv["inverse"][0][0]) < 1e-12, "solve vs inverse")

let d = num::det(A)
assert(abs(d["det"] - 11.0) < 1e-12, "determinant")

let lu = num::lu(A)
assert(abs(lu["determinant"] - 11.0) < 1e-12, "lu determinant")
assert(lu["singular"] == false, "lu nonsingular")
let plu = num::matmul(num::transpose(lu["p"])["matrix"], lu["l"])
let rec = num::matmul(plu["matrix"], lu["u"])
assert(abs(rec["matrix"][0][0] - 4.0) < 1e-12, "lu reconstruct 00")
assert(abs(rec["matrix"][0][1] - 1.0) < 1e-12, "lu reconstruct 01")
assert(abs(rec["matrix"][1][0] - 1.0) < 1e-12, "lu reconstruct 10")
assert(abs(rec["matrix"][1][1] - 3.0) < 1e-12, "lu reconstruct 11")

let qr = num::qr(A)
assert(qr["n_rows"] == 2, "qr rows")
assert(qr["n_cols"] == 2, "qr cols")
let qr_rec = num::matmul(qr["q"], qr["r"])
assert(abs(qr_rec["matrix"][0][0] - 4.0) < 1e-10, "qr reconstruct 00")
assert(abs(qr_rec["matrix"][0][1] - 1.0) < 1e-10, "qr reconstruct 01")
assert(abs(qr_rec["matrix"][1][0] - 1.0) < 1e-10, "qr reconstruct 10")
assert(abs(qr_rec["matrix"][1][1] - 3.0) < 1e-10, "qr reconstruct 11")

let chol = num::cholesky(A)
let chol_rec = num::matmul(chol["l"], num::transpose(chol["l"])["matrix"])
assert(abs(chol_rec["matrix"][0][0] - 4.0) < 1e-12, "cholesky reconstruct 00")
assert(abs(chol_rec["matrix"][0][1] - 1.0) < 1e-12, "cholesky reconstruct 01")
assert(abs(chol_rec["matrix"][1][1] - 3.0) < 1e-12, "cholesky reconstruct 11")
assert(abs(chol["determinant"] - 11.0) < 1e-12, "cholesky determinant")

let svd = num::svd([[3.0, 0.0], [0.0, 2.0]])
assert(svd["backend"] == "faer", "svd backend")
assert(svd["rank"] == 2, "svd rank")
assert(abs(svd["s"][0] - 3.0) < 1e-10, "svd s0")
assert(abs(svd["s"][1] - 2.0) < 1e-10, "svd s1")
assert(abs(svd["condition_number"] - 1.5) < 1e-10, "svd condition")
let svd_tol = num::svd([[3.0, 0.0], [0.0, 2.0]], tol=2.5)
assert(svd_tol["rank"] == 1, "svd rank tol")

let eig = num::eigen([[2.0, 1.0], [1.0, 2.0]])
assert(abs(eig["eigenvalues"][0] - 1.0) < 1e-10, "eigenvalue 0")
assert(abs(eig["eigenvalues"][1] - 3.0) < 1e-10, "eigenvalue 1")
let eig_mid = num::matmul(eig["eigenvectors"], num::diag(eig["eigenvalues"])["matrix"])
let eig_rec = num::matmul(eig_mid["matrix"], num::transpose(eig["eigenvectors"])["matrix"])
assert(abs(eig_rec["matrix"][0][0] - 2.0) < 1e-9, "eigen reconstruct 00")
assert(abs(eig_rec["matrix"][0][1] - 1.0) < 1e-9, "eigen reconstruct 01")
assert(abs(eig_rec["matrix"][1][1] - 2.0) < 1e-9, "eigen reconstruct 11")

let pinv = num::pinv([[1.0, 2.0], [2.0, 4.0]])
assert(pinv["pinv"][0][0] > 0.0, "pinv entry")
let rank = num::rank([[1.0, 2.0], [2.0, 4.0]])
assert(rank["rank"] == 1, "rank deficient")
let cond = num::cond(A)
assert(abs(cond["cond"] - 1.9387489019317514) < 1e-9, "condition number")
let cond_s = num::cond([[3.0, 0.0], [0.0, 1.0]])
assert(abs(cond_s["cond"] - 3.0) < 1e-10, "diagonal condition number")

let lsq = num::lstsq([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]], [1.0, 2.0, 3.0])
assert(lsq["rank"] == 2, "lstsq rank")
assert(lsq["residual_norm"] < 1e-10, "lstsq residual")
assert(abs(lsq["x"][0] - 1.0) < 1e-9, "lstsq x0")
assert(abs(lsq["x"][1] - 1.0) < 1e-9, "lstsq x1")

let expm = num::matrix_exp([[0.0, 1.0], [-1.0, 0.0]])
assert(abs(expm["matrix"][0][0] - 0.5403023058681398) < 1e-10, "matrix_exp cos")
assert(abs(expm["matrix"][0][1] - 0.8414709848078965) < 1e-10, "matrix_exp sin")

assert(abs(num::dot([1.0, 2.0, 3.0], [4.0, -5.0, 6.0])["dot"] - 12.0) < 1e-12, "dot")
assert(abs(num::norm([3.0, 4.0])["norm"] - 5.0) < 1e-12, "norm l2")
assert(abs(num::norm([3.0, -4.0], p=1)["norm"] - 7.0) < 1e-12, "norm l1")
assert(abs(num::norm([3.0, -4.0], p="inf")["norm"] - 4.0) < 1e-12, "norm inf")
assert(abs(num::trace(A)["trace"] - 7.0) < 1e-12, "trace")
let outer = num::outer([1.0, 2.0], [3.0, 4.0])
assert(outer["n_rows"] == 2 && outer["n_cols"] == 2, "outer dims")
assert(abs(outer["matrix"][1][1] - 8.0) < 1e-12, "outer entry")
let tr = num::transpose([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
assert(tr["n_rows"] == 3 && tr["n_cols"] == 2, "transpose dims")
assert(abs(tr["matrix"][2][1] - 6.0) < 1e-12, "transpose entry")
let dg = num::diag([2.0, -1.0])
assert(abs(dg["matrix"][1][1] + 1.0) < 1e-12, "diag entry")

let frame = dataframe({"a": [2.0, 1.0], "b": [1.0, 2.0]})
let from_df = num::solve(frame, [3.0, 3.0])
assert(abs(from_df["x"][0] - 1.0) < 1e-12, "solve dataframe")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn num_ode_explicit_implicit_linear_and_dae() {
    let mut session = session();
    let result = session.run(
        r#"
import("num")

let rk4 = num::ode(["y1"], [1.0], 0.0, 1.0, method="rk4", points=101)
assert(rk4["status"] == "optimal", "rk4 status")
assert(rk4["backend"] == "ode_solvers", "rk4 backend")
assert(rk4["n_points"] == 101, "rk4 points")
assert(abs(rk4["final_state"][0] - 2.718281828459045) < 1e-6, "rk4 exp")

let rk4_dt = num::ode(["y1"], [1.0], 0.0, 1.0, method="rk4", dt=0.3)
assert(rk4_dt["n_points"] == 5, "rk4 dt points")
assert(abs(rk4_dt["final_time"] - 1.0) < 1e-12, "rk4 dt final time")
assert(abs(rk4_dt["final_state"][0] - 2.718281828459045) < 1e-4, "rk4 dt exp")

let trig = num::ode(["sin(pi * t)"], [0.0], 0.0, 1.0, method="rk4", points=201)
assert(abs(trig["final_state"][0] - 0.6366197723675814) < 1e-4, "ode pi constant")

let dopri = num::ode(["y1"], [1.0], 0.0, 1.0, method="dopri5", rtol=1e-8, atol=1e-10)
assert(dopri["backend"] == "ode_solvers", "dopri5 backend")
assert(abs(dopri["final_state"][0] - 2.718281828459045) < 1e-6, "dopri5 exp")
assert(abs(dopri["final_time"] - 1.0) < 1e-9, "dopri5 final time")

let dop853 = num::ode(["y1"], [1.0], 0.0, 1.0, method="dop853", rtol=1e-8, atol=1e-10)
assert(dop853["backend"] == "ode_solvers", "dop853 backend")
assert(abs(dop853["final_state"][0] - 2.718281828459045) < 1e-6, "dop853 exp")

let bdf = num::ode(["y1"], [1.0], 0.0, 1.0, method="bdf", points=51)
assert(bdf["backend"] == "diffsol", "bdf backend")
assert(bdf["n_points"] == 51, "bdf points")
assert(abs(bdf["final_state"][0] - 2.718281828459045) < 1e-4, "bdf exp")

let trbdf2 = num::ode(["y1"], [1.0], 0.0, 1.0, method="trbdf2", points=21)
assert(trbdf2["backend"] == "diffsol", "trbdf2 backend")
assert(abs(trbdf2["final_state"][0] - 2.718281828459045) < 1e-4, "trbdf2 exp")

let esdirk = num::ode(["y1"], [1.0], 0.0, 1.0, method="esdirk34", points=21)
assert(esdirk["backend"] == "diffsol", "esdirk34 backend")
assert(abs(esdirk["final_state"][0] - 2.718281828459045) < 1e-4, "esdirk34 exp")

let tsit = num::ode(["y1"], [1.0], 0.0, 1.0, method="tsit45", points=21)
assert(tsit["backend"] == "diffsol", "tsit45 backend")
assert(abs(tsit["final_state"][0] - 2.718281828459045) < 1e-4, "tsit45 exp")

let osc = num::ode(["y2", "-y1"], [1.0, 0.0], 0.0, 1.5707963267948966, method="dopri5", rtol=1e-9, atol=1e-11)
assert(abs(osc["final_state"][0]) < 1e-6, "oscillator y1")
assert(abs(osc["final_state"][1] + 1.0) < 1e-6, "oscillator y2")
assert(nrow(osc["table"]) == osc["n_points"], "ode table rows")
assert(osc["table"]["t"][0] == 0.0, "ode table first t")

let lin = num::ode_linear([[0.0, 1.0], [-1.0, 0.0]], [1.0, 0.0], 0.0, 1.5707963267948966, method="rk4", points=101)
assert(lin["status"] == "optimal", "linear ode status")
assert(abs(lin["final_state"][0]) < 1e-5, "linear ode y1")
assert(abs(lin["final_state"][1] + 1.0) < 1e-5, "linear ode y2")

let forced = num::ode_linear([[1.0]], [0.0], 0.0, 1.0, method="dopri5", forcing=[1.0], rtol=1e-8, atol=1e-10)
assert(forced["status"] == "optimal", "forced ode status")
assert(abs(forced["final_state"][0] - 1.718281828459045) < 1e-5, "forced ode solution")

let dae = num::ode_dae(["-y1", "y2 - 1.0"], [[1.0, 0.0], [0.0, 0.0]], [1.0, 1.0], 0.0, 1.0, method="bdf", points=21)
assert(dae["status"] == "optimal", "dae status")
assert(abs(dae["final_state"][0] - 0.36787944117144233) < 1e-4, "dae y1")
assert(abs(dae["final_state"][1] - 1.0) < 1e-4, "dae y2")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn num_rejects_invalid_inputs_cleanly() {
    let mut session = session();
    let singular = session.run(
        r#"
import("num")
let bad = num::solve([[1.0, 2.0], [2.0, 4.0]], [1.0, 2.0])
"#,
    );
    let error = singular.error.expect("expected singular matrix error");
    assert!(
        error.contains("singular") || error.contains("ill-conditioned"),
        "unexpected error: {error}"
    );

    let mismatch = session.run(
        r#"
let bad = num::matmul([[1.0, 2.0]], [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
"#,
    );
    let error = mismatch.error.expect("expected dimension error");
    assert!(
        error.contains("inner dimensions do not match"),
        "unexpected error: {error}"
    );

    let not_spd = session.run(
        r#"
let bad = num::cholesky([[1.0, 2.0], [2.0, 1.0]])
"#,
    );
    let error = not_spd.error.expect("expected cholesky error");
    assert!(
        error.contains("positive definite"),
        "unexpected error: {error}"
    );

    let not_sym = session.run(
        r#"
let bad = num::eigen([[1.0, 2.0], [0.0, 1.0]])
"#,
    );
    let error = not_sym.error.expect("expected symmetric eigen error");
    assert!(error.contains("symmetric"), "unexpected error: {error}");

    let asym = session.run(
        r#"
let bad = num::cholesky([[4.0, 1.0], [0.0, 4.0]])
"#,
    );
    let error = asym.error.expect("expected cholesky symmetry error");
    assert!(error.contains("symmetric"), "unexpected error: {error}");

    let faer_singular = session.run(
        r#"
import("num")
let bad = num::solve([[1.0, 2.0], [2.0, 4.0]], [1.0, 2.0], backend="faer")
"#,
    );
    let error = faer_singular.error.expect("expected faer singular error");
    assert!(
        error.contains("singular") || error.contains("ill-conditioned"),
        "unexpected error: {error}"
    );

    let bad_expr = session.run(
        r#"
let bad = num::ode(["y2"], [1.0], 0.0, 1.0, method="rk4")
"#,
    );
    let error = bad_expr.error.expect("expected RHS expression error");
    assert!(
        error.contains("unknown variable") || error.contains("equation 1"),
        "unexpected error: {error}"
    );

    let bad_span = session.run(
        r#"
let bad = num::ode(["y1"], [1.0], 1.0, 1.0)
"#,
    );
    let error = bad_span.error.expect("expected span error");
    assert!(
        error.contains("t_end must be greater than t0"),
        "unexpected error: {error}"
    );

    let bad_method = session.run(
        r#"
let bad = num::ode(["y1"], [1.0], 0.0, 1.0, method="euler")
"#,
    );
    let error = bad_method.error.expect("expected method error");
    assert!(
        error.contains("unknown method"),
        "unexpected error: {error}"
    );

    let bad_option = session.run(
        r#"
let bad = num::solve([[1.0, 0.0], [0.0, 1.0]], [1.0, 1.0], pivot=true)
"#,
    );
    let error = bad_option.error.expect("expected option error");
    assert!(
        error.contains("unknown option"),
        "unexpected error: {error}"
    );

    let bad_rhs_len = session.run(
        r#"
let bad = num::ode(["y1"], [1.0], 0.0, 1.0)
let bad2 = num::ode(["y1", "y2"], [1.0], 0.0, 1.0)
"#,
    );
    let error = bad_rhs_len.error.expect("expected RHS count error");
    assert!(
        error.contains("expected 1 equations") || error.contains("equation"),
        "unexpected error: {error}"
    );
}
