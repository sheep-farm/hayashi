use hay_optim::OptimPlugin;
use hayashi_lang::lang::host_api::Session;

fn session() -> Session {
    let mut session = Session::new();
    session
        .register_plugin("optim", Box::new(OptimPlugin::new()))
        .expect("register optim plugin");
    session
}

#[test]
fn optim_lp_milp_qp_and_statuses() {
    let mut session = session();
    let result = session.run(
        r#"
import("optim")

let info = optim::info()
assert(info["plugin"] == "hay-optim", "info plugin")
assert(info["namespace"] == "optim", "info namespace")
assert(info["pure_rust"], "info pure rust")
assert(len(info["functions"]) >= 10, "info functions")

let lp = optim::lp([3.0, 2.0], [[1.0, 1.0], [1.0, 3.0]], [4.0, 6.0], maximize=true)
assert(lp["status"] == "optimal", "lp status")
assert(abs(lp["objective"] - 12.0) < 1e-7, "lp objective")
assert(abs(lp["x"][0] - 4.0) < 1e-7, "lp x0")
assert(abs(lp["x"][1]) < 1e-7, "lp x1")
assert(len(lp["duals"]) == 2, "lp duals")
assert(lp["backend"] == "microlp", "lp backend")

let bad_lp = optim::lp([1.0, 0.0], [[1.0, 0.0], [1.0, 0.0]], [1.0, 2.0], ops="<=,>=")
assert(bad_lp["status"] == "infeasible", "lp infeasible status")
assert(bad_lp["has_solution"] == false, "lp infeasible has no solution")

let mp = optim::milp([5.0, 4.0], [[2.0, 3.0]], [12.0], maximize=true, kinds=["binary", "integer"])
assert(mp["status"] == "optimal", "milp status")
assert(abs(mp["objective"] - 17.0) < 1e-7, "milp objective")
assert(abs(mp["x"][0] - 1.0) < 1e-7, "milp x0")
assert(abs(mp["x"][1] - 3.0) < 1e-7, "milp x1")

let qp = optim::qp([[2.0, 0.0], [0.0, 2.0]], [-2.0, -4.0], [], [])
assert(qp["status"] == "optimal", "qp status")
assert(abs(qp["objective"] + 5.0) < 1e-4, "qp objective")
assert(abs(qp["x"][0] - 1.0) < 1e-4, "qp x0")
assert(abs(qp["x"][1] - 2.0) < 1e-4, "qp x1")
assert(qp["backend"] == "clarabel", "qp backend")

let qpc = optim::qp([[2.0, 0.0], [0.0, 2.0]], [-2.0, -4.0], [[1.0, 1.0]], [2.0])
assert(qpc["status"] == "optimal", "constrained qp status")
assert(abs(qpc["objective"] + 4.5) < 1e-4, "constrained qp objective")
assert(abs(qpc["x"][0] - 0.5) < 1e-4, "constrained qp x0")
assert(abs(qpc["x"][1] - 1.5) < 1e-4, "constrained qp x1")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn optim_transport_knapsack_assignment_and_networks() {
    let mut session = session();
    let result = session.run(
        r#"
import("optim")

let tr = optim::transport([10.0, 10.0], [10.0, 10.0], [[1.0, 4.0], [2.0, 3.0]], sources=["North", "South"], destinations=["East", "West"])
assert(tr["status"] == "optimal", "transport status")
assert(abs(tr["objective"] - 40.0) < 1e-7, "transport objective")
assert(nrow(tr["shipments"]) == 2, "transport shipments")
assert(tr["sources"][0] == "North", "transport source name")

let kp = optim::knapsack([60.0, 100.0, 120.0], [10.0, 20.0, 30.0], 50.0, names=["A", "B", "C"])
assert(kp["status"] == "optimal", "knapsack status")
assert(abs(kp["objective"] - 220.0) < 1e-7, "knapsack objective")
assert(kp["selected"][0] == 1, "knapsack first selected")
assert(kp["selected"][1] == 2, "knapsack second selected")
assert(kp["selected_names"][0] == "B", "knapsack selected name")
assert(abs(kp["total_weight"] - 50.0) < 1e-7, "knapsack total weight")

let asg = optim::assignment([[4.0, 1.0, 3.0], [2.0, 0.0, 5.0]])
assert(abs(asg["objective"] - 3.0) < 1e-9, "assignment objective")
assert(asg["assignment"][0] == 1, "assignment row 0")
assert(asg["assignment"][1] == 0, "assignment row 1")
assert(asg["unassigned_columns"][0] == 2, "assignment unassigned")
assert(nrow(asg["pairs"]) == 2, "assignment pairs")

let asg_max = optim::assignment([[4.0, 1.0, 3.0], [2.0, 0.0, 5.0]], maximize=true, row_names=["R1", "R2"], col_names=["C1", "C2", "C3"])
assert(abs(asg_max["objective"] - 9.0) < 1e-9, "max assignment objective")

let edges = dataframe({
  "from": ["s", "s", "a", "a", "b", "b", "c", "c", "d", "d"],
  "to": ["a", "b", "b", "c", "a", "d", "b", "t", "c", "t"],
  "capacity": [16.0, 13.0, 10.0, 12.0, 4.0, 14.0, 9.0, 20.0, 7.0, 4.0]
})
let mf = optim::max_flow(edges, "s", "t")
assert(abs(mf["max_flow"] - 23.0) < 1e-9, "max flow value")
assert(nrow(mf["flows"]) == 10, "max flow edge table")

let road = dataframe({
  "from": ["A", "B", "A", "C"],
  "to": ["B", "C", "C", "D"],
  "weight": [1.0, 2.0, 10.0, 1.0]
})
let sp = optim::shortest_path(road, "A", "D")
assert(sp["found"], "shortest path found")
assert(abs(sp["distance"] - 4.0) < 1e-9, "shortest path distance")
assert(len(sp["path"]) == 4, "shortest path length")
assert(sp["path"][1] == "B", "shortest path node")

let acts = dataframe({
  "id": ["A", "B", "C", "D"],
  "duration": [3.0, 4.0, 2.0, 1.0],
  "predecessors": ["", "A", "A", "B,C"]
})
let cp = optim::cpm(acts)
assert(abs(cp["makespan"] - 8.0) < 1e-9, "cpm makespan")
assert(len(cp["critical_path"]) == 3, "cpm critical path length")
assert(cp["critical_path"][0] == "A", "cpm critical path first")
assert(nrow(cp["activities"]) == 4, "cpm activities")

using namespace optim
assert(info()["namespace"] == "optim", "using namespace")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn optim_rejects_invalid_inputs_cleanly() {
    let mut session = session();
    let result = session.run(
        r#"
import("optim")
let bad = optim::lp([1.0, 2.0], [[1.0]], [3.0])
"#,
    );
    let error = result.error.expect("expected dimension error");
    assert!(
        error.contains("constraint row 0 has 1 coefficients, expected 2"),
        "unexpected error: {error}"
    );

    let bad_kind = session.run(
        r#"
let bad = optim::milp([1.0], [[1.0]], [1.0], kinds=["complex"])
"#,
    );
    let error = bad_kind.error.expect("expected kind error");
    assert!(
        error.contains("unknown variable kind 'complex'"),
        "unexpected error: {error}"
    );

    let bad_qp = session.run(
        r#"
let bad = optim::qp([[1.0, 2.0], [0.0, 1.0]], [1.0, 1.0], [], [])
"#,
    );
    let error = bad_qp.error.expect("expected symmetry error");
    assert!(
        error.contains("P must be symmetric"),
        "unexpected error: {error}"
    );

    let bad_cycle = session.run(
        r#"
let acts = dataframe({
  "id": ["A", "B"],
  "duration": [1.0, 1.0],
  "predecessors": ["B", "A"]
})
let cp = optim::cpm(acts)
"#,
    );
    let error = bad_cycle.error.expect("expected cycle error");
    assert!(error.contains("cycle"), "unexpected error: {error}");
}
