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

#[test]
fn optim_extended_lp_diagnostics_and_networks() {
    let mut session = session();
    let result = session.run(
        r#"
import("optim")
let info = optim::info()
assert(len(info["functions"]) >= 17, "optim functions count")

let lp = optim::lp([3.0, 2.0], [[1.0, 1.0]], [4.0], maximize=true, presolve=false, feasibility_tol=1e-8)
assert(lp["status"] == "optimal", "lp extra options status")
assert(abs(lp["objective"] - 12.0) < 1e-7, "lp extra options objective")
assert(lp["binding_constraints"][0] == 0, "lp binding constraint")
assert(len(lp["at_lower"]) >= 1, "lp active lower bound")

let sos = optim::milp([3.0, 2.0], [], [], maximize=true, lb=[0.0, 0.0], ub=[10.0, 10.0], sos1=[[0, 1]])
assert(sos["status"] == "optimal", "sos1 status")
assert(abs(sos["objective"] - 30.0) < 1e-6, "sos1 objective")
assert(abs(sos["x"][0] - 10.0) < 1e-6, "sos1 x0")
assert(abs(sos["x"][1]) < 1e-6, "sos1 x1")

let iis = optim::iis([[1.0], [1.0], [1.0]], [1.0, 2.0, 5.0], ops="<=,>=,<=")
assert(iis["status"] == "infeasible", "iis status")
assert(iis["infeasible"], "iis infeasible flag")
assert(iis["irreducible"], "iis irreducible flag")
assert(len(iis["constraints"]) == 2, "iis kept constraints")
let feasible_iis = optim::iis([[1.0], [1.0]], [1.0, 5.0], ops="<=,<=")
assert(feasible_iis["status"] == "feasible", "iis feasible status")
assert(feasible_iis["infeasible"] == false, "iis feasible flag")
assert(len(feasible_iis["constraints"]) == 0, "iis feasible constraints")

let tr = optim::transport([10.0, 10.0], [10.0, 10.0], [[1.0, 4.0], [2.0, 3.0]], capacities=[[5.0, 10.0], [10.0, 5.0]])
assert(tr["status"] == "optimal", "transport capacity status")
assert(abs(tr["objective"] - 50.0) < 1e-6, "transport capacity objective")

let flow_edges = dataframe({
  "from": ["S", "A", "S"],
  "to": ["A", "T", "T"],
  "capacity": [2.0, 2.0, 1.0],
  "cost": [1.0, 2.0, 10.0]
})
let balances = dataframe({
  "node": ["S", "A", "T"],
  "balance": [2.0, 0.0, -2.0]
})
let mcf = optim::min_cost_flow(flow_edges, balances)
assert(mcf["status"] == "optimal", "min_cost_flow status")
assert(abs(mcf["objective"] - 6.0) < 1e-6, "min_cost_flow objective")
assert(nrow(mcf["flows"]) == 3, "min_cost_flow flows table")

let unbalanced = dataframe({
  "node": ["S", "T"],
  "balance": [1.0, -2.0]
})
let bad_mcf = optim::min_cost_flow(flow_edges, unbalanced)
assert(bad_mcf["status"] == "infeasible", "unbalanced min_cost_flow status")

let clrs = dataframe({
  "from": ["s", "s", "a", "a", "b", "b", "c", "c", "d", "d"],
  "to": ["a", "b", "b", "c", "a", "d", "b", "t", "c", "t"],
  "capacity": [16.0, 13.0, 10.0, 12.0, 4.0, 14.0, 9.0, 20.0, 7.0, 4.0]
})
let cut = optim::min_cut(clrs, "s", "t")
assert(abs(cut["min_cut"] - 23.0) < 1e-9, "min_cut value")
assert(cut["source_side"][0] == "a" || cut["source_side"][0] == "b" || cut["source_side"][0] == "s" || cut["source_side"][0] == "c" || cut["source_side"][0] == "d", "min_cut source side")
assert(nrow(cut["cut_edges"]) >= 1, "min_cut edges")

let bip = dataframe({
  "from": ["L1", "L1", "L2", "L3"],
  "to": ["R1", "R2", "R1", "R1"]
})
let matching = optim::matching(bip)
assert(matching["status"] == "optimal", "matching status")
assert(matching["size"] == 2, "matching size")
assert(nrow(matching["matching"]) == 2, "matching rows")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn optim_extended_tsp_packing_and_scheduling() {
    let mut session = session();
    let result = session.run(
        r#"
import("optim")

let dist = [[0.0, 1.0, 2.0, 1.0], [1.0, 0.0, 1.0, 2.0], [2.0, 1.0, 0.0, 1.0], [1.0, 2.0, 1.0, 0.0]]
let exact = optim::tsp(dist)
assert(exact["status"] == "optimal", "tsp exact status")
assert(exact["optimal"], "tsp exact flag")
assert(abs(exact["cost"] - 4.0) < 1e-9, "tsp exact cost")
assert(len(exact["tour"]) == 4, "tsp exact tour length")
assert(exact["method"] == "held-karp", "tsp exact method")

let heuristic = optim::tsp(dist, method="heuristic")
assert(heuristic["status"] == "feasible", "tsp heuristic status")
assert(heuristic["optimal"] == false, "tsp heuristic flag")
assert(len(heuristic["tour"]) == 4, "tsp heuristic tour length")
assert(heuristic["cost"] >= 4.0 - 1e-9, "tsp heuristic cost bound")

let pack = optim::bin_packing([6.0, 5.0, 4.0, 3.0, 2.0, 1.0], 10.0)
assert(pack["status"] == "feasible", "bin_packing status")
assert(pack["n_bins"] == 3, "bin_packing bins")
assert(pack["lower_bound"] == 3, "bin_packing lower bound")
assert(len(pack["assignment"]) == 6, "bin_packing assignment length")

let shop = optim::flow_shop([[1.0, 2.0], [2.0, 1.0], [2.0, 3.0]])
assert(shop["optimal"], "flow_shop two-machine optimal")
assert(shop["method"] == "johnson", "flow_shop method")
assert(abs(shop["makespan"] - 7.0) < 1e-9, "flow_shop makespan")
assert(len(shop["sequence"]) == 3, "flow_shop sequence")

let shop3 = optim::flow_shop([[2.0, 3.0, 2.0], [4.0, 1.0, 3.0], [1.0, 2.0, 4.0]])
assert(shop3["method"] == "neh", "flow_shop NEH method")
assert(shop3["optimal"] == false, "flow_shop NEH heuristic flag")
assert(len(shop3["sequence"]) == 3, "flow_shop NEH sequence")
assert(shop3["makespan"] > 0.0, "flow_shop NEH makespan")

let cuts = optim::cutting_stock([2.0, 3.0], [2.0, 1.0], 5.0)
assert(cuts["status"] == "feasible", "cutting_stock status")
assert(cuts["n_bars"] == 2, "cutting_stock bars")
assert(cuts["lower_bound"] == 2, "cutting_stock lower bound")
assert(abs(cuts["used_length"] - 7.0) < 1e-9, "cutting_stock used length")
assert(abs(cuts["waste"] - 3.0) < 1e-9, "cutting_stock waste")
assert(nrow(cuts["cuts"]) == 3, "cutting_stock cuts table")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn optim_extended_multicriteria_routing_jobshop_and_cvar() {
    let mut session = session();
    let result = session.run(
        r#"
import("optim")

let t = optim::topsis([[1.0, 10.0], [2.0, 1.0]], benefit="+,+", names=["A", "B"])
assert(t["status"] == "optimal", "topsis status")
assert(t["ranking"][0] == 0, "topsis ranking")
assert(t["best"] == 0, "topsis best")
assert(t["ranks"][0] == 1, "topsis rank 1")
assert(t["ranks"][1] == 2, "topsis rank 2")
assert(t["scores"][0] > t["scores"][1], "topsis score order")
assert(nrow(t["table"]) == 2, "topsis table")

let vrp_dist = [[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]]
let vrp = optim::vrp(vrp_dist, [0.0, 1.0, 1.0], 2.0)
assert(vrp["status"] == "feasible", "vrp status")
assert(vrp["n_vehicles"] == 1, "vrp one vehicle")
assert(abs(vrp["total_distance"] - 3.0) < 1e-9, "vrp distance")
assert(nrow(vrp["route_table"]) == 2, "vrp route table")
let vrp2 = optim::vrp(vrp_dist, [0.0, 1.0, 1.0], 1.0)
assert(vrp2["n_vehicles"] == 2, "vrp two vehicles")
assert(abs(vrp2["total_distance"] - 4.0) < 1e-9, "vrp two-vehicle distance")

let js = optim::job_shop([[1.0, 2.0], [2.0, 1.0]])
assert(js["optimal"] == false, "job_shop heuristic flag")
assert(abs(js["makespan"] - 4.0) < 1e-9, "job_shop makespan")
assert(nrow(js["schedule"]) == 4, "job_shop schedule rows")
let js1 = optim::job_shop([[2.0], [3.0]])
assert(abs(js1["makespan"] - 5.0) < 1e-9, "job_shop single machine")
let js_order = optim::job_shop([[1.0, 2.0], [2.0, 1.0]], [[1.0, 0.0], [0.0, 1.0]])
assert(nrow(js_order["schedule"]) == 4, "job_shop custom order rows")

let cv = optim::cvar([[0.1], [-0.1]], alpha=0.5, names=["Asset"])
assert(cv["status"] == "optimal", "cvar status")
assert(abs(cv["weights"][0] - 1.0) < 1e-9, "cvar weight")
assert(abs(cv["cvar"] - 0.1) < 1e-6, "cvar value")
assert(abs(cv["expected_return"]) < 1e-9, "cvar expected return")
let cv2 = optim::cvar([[0.1, 0.0], [0.0, 0.1], [0.05, 0.05]], alpha=0.5, target_return=0.04)
assert(cv2["status"] == "optimal", "cvar target status")
assert(abs(cv2["weights"][0] + cv2["weights"][1] - 1.0) < 1e-6, "cvar weights sum")
assert(cv2["expected_return"] >= 0.04 - 1e-6, "cvar target satisfied")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn optim_extended_socp_rcpsp_and_general_matching() {
    let mut session = session();
    let result = session.run(
        r#"
import("optim")

let socp = optim::socp(
  [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
  [0.0, 0.0, 1.0],
  [[1.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
  [1.0, 0.0, 0.0, 0.0],
  cones=["zero:1", "soc:3"]
)
assert(socp["status"] == "optimal", "socp status")
assert(socp["backend"] == "clarabel", "socp backend")
assert(abs(socp["objective"] - 0.7071067811865476) < 1e-4, "socp objective")
assert(abs(socp["x"][0] - 0.5) < 1e-3, "socp x0")
assert(abs(socp["x"][1] - 0.5) < 1e-3, "socp x1")
assert(abs(socp["x"][2] - 0.7071067811865476) < 1e-3, "socp t")

let acts = dataframe({
  "id": ["A", "B", "C"],
  "duration": [2.0, 2.0, 1.0],
  "predecessors": ["", "", "A,B"],
  "crew": [1.0, 1.0, 1.0]
})
let rc = optim::rcpsp(acts, [2.0])
assert(rc["status"] == "feasible", "rcpsp status")
assert(abs(rc["makespan"] - 3.0) < 1e-9, "rcpsp capacity 2 makespan")
assert(nrow(rc["schedule"]) == 3, "rcpsp schedule rows")
let rc1 = optim::rcpsp(acts, [1.0])
assert(abs(rc1["makespan"] - 5.0) < 1e-9, "rcpsp capacity 1 makespan")

let triangle = dataframe({
  "from": ["A", "B", "C"],
  "to": ["B", "C", "A"]
})
let gm = optim::matching(triangle, general=true)
assert(gm["status"] == "optimal", "general matching status")
assert(gm["size"] == 1, "general matching size")
assert(gm["general"], "general matching flag")
assert(gm["backend"] == "petgraph", "general matching backend")
assert(nrow(gm["matching"]) == 1, "general matching rows")
let path = dataframe({
  "from": ["A", "B", "C"],
  "to": ["B", "C", "D"]
})
let pm = optim::matching(path, general=true)
assert(pm["size"] == 2, "general path matching size")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}
