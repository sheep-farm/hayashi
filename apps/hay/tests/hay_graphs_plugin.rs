use hay_graphs::GraphPlugin;
use hayashi_lang::lang::host_api::Session;

fn session() -> Session {
    let mut session = Session::new();
    session
        .register_plugin("graph", Box::new(GraphPlugin::new()))
        .expect("register graph plugin");
    session
}

#[test]
fn graph_centrality_pagerank_and_components() {
    let mut session = session();
    let result = session.run(
        r#"
import("graph")
let info = graph::info()
assert(info["plugin"] == "hay-graphs", "graph info plugin")
assert(info["namespace"] == "graph", "graph info namespace")
assert(info["pure_rust"], "graph info pure rust")
assert(len(info["functions"]) == 8, "graph functions count")

let chain = dataframe({"from": ["A", "B"], "to": ["B", "C"]})
let degree = graph::centrality(chain, measure="degree")
assert(degree["measure"] == "degree", "degree measure")
assert(nrow(degree["table"]) == 3, "degree rows")
assert(abs(degree["scores"][0] - 0.5) < 1e-9, "degree A")
assert(abs(degree["scores"][1] - 1.0) < 1e-9, "degree B")
assert(abs(degree["scores"][2] - 0.5) < 1e-9, "degree C")

let closeness = graph::centrality(chain, measure="closeness")
assert(abs(closeness["scores"][1] - 1.0) < 1e-9, "closeness B")
let betweenness = graph::centrality(chain, measure="betweenness")
assert(abs(betweenness["scores"][1] - 1.0) < 1e-9, "betweenness B")
let eigenvector = graph::centrality(chain, measure="eigenvector")
assert(nrow(eigenvector["table"]) == 3, "eigenvector rows")
assert(eigenvector["scores"][1] > eigenvector["scores"][0], "eigenvector center")

let triangle = dataframe({"from": ["A", "B", "C"], "to": ["B", "C", "A"]})
let pagerank = graph::pagerank(triangle)
assert(pagerank["status"] == "optimal", "pagerank status")
assert(abs(pagerank["scores"][0] - 0.3333333333333333) < 1e-5, "pagerank A")
assert(abs(pagerank["scores"][1] - 0.3333333333333333) < 1e-5, "pagerank B")
assert(abs(pagerank["scores"][2] - 0.3333333333333333) < 1e-5, "pagerank C")

let disconnected = dataframe({"from": ["A", "B", "D"], "to": ["B", "C", "E"]})
let components = graph::components(disconnected)
assert(components["n_components"] == 2, "components count")
assert(components["component_sizes"][0] == 3, "components size 0")
assert(components["component_sizes"][1] == 2, "components size 1")
assert(nrow(components["table"]) == 5, "components table rows")

let strong_graph = dataframe({"from": ["A", "B", "B", "C", "D"], "to": ["B", "A", "C", "D", "C"]})
let strong = graph::components(strong_graph, directed=true, strong=true)
assert(strong["n_components"] == 2, "strong components count")
assert(strong["n_nodes"] == 4, "strong components nodes")
assert(strong["strong"], "strong flag")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn graph_communities_mst_transitivity_and_toposort() {
    let mut session = session();
    let result = session.run(
        r#"
import("graph")
let two_triangles = dataframe({
  "from": ["A", "B", "C", "D", "E", "F"],
  "to": ["B", "C", "A", "E", "F", "D"]
})
let communities = graph::communities(two_triangles, seed=42, resolution=1.0)
assert(communities["status"] == "optimal", "communities status")
assert(communities["n_communities"] == 2, "communities count")
assert(communities["membership"][0] == communities["membership"][1], "community A/B")
assert(communities["membership"][1] == communities["membership"][2], "community B/C")
assert(communities["membership"][3] == communities["membership"][4], "community D/E")
assert(communities["membership"][4] == communities["membership"][5], "community E/F")
assert(communities["membership"][0] != communities["membership"][3], "communities separate")
assert(nrow(communities["table"]) == 6, "communities table rows")

let weighted = dataframe({
  "from": ["A", "B", "C", "D"],
  "to": ["B", "C", "D", "A"],
  "weight": [1.0, 1.0, 1.0, 10.0]
})
let mst = graph::spanning_tree(weighted)
assert(mst["connected"], "mst connected")
assert(abs(mst["total_weight"] - 3.0) < 1e-9, "mst weight")
assert(mst["n_edges"] == 3, "mst edges")

let triangle = dataframe({"from": ["A", "B", "C"], "to": ["B", "C", "A"]})
let transitive = graph::transitivity(triangle)
assert(abs(transitive["transitivity"] - 1.0) < 1e-9, "triangle transitivity")
let chain = dataframe({"from": ["A", "B"], "to": ["B", "C"]})
let path_transitive = graph::transitivity(chain)
assert(abs(path_transitive["transitivity"]) < 1e-9, "path transitivity")

let dag = dataframe({"from": ["A", "A", "B", "C"], "to": ["B", "C", "D", "D"]})
let topo = graph::topological_sort(dag)
assert(topo["status"] == "optimal", "toposort status")
assert(len(topo["order"]) == 4, "toposort length")
assert(topo["order"][0] == "A", "toposort first")
assert(topo["order"][3] == "D", "toposort last")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn graph_rejects_invalid_inputs_cleanly() {
    let mut session = session();
    let result = session.run(
        r#"
import("graph")
let cycle = dataframe({"from": ["A", "B"], "to": ["B", "A"]})
let bad = graph::topological_sort(cycle)
"#,
    );
    let error = result.error.expect("expected cycle error");
    assert!(error.contains("cycle"), "unexpected error: {error}");

    let self_loop = session.run(
        r#"
let loop_graph = dataframe({"from": ["A"], "to": ["A"]})
let bad = graph::transitivity(loop_graph)
"#,
    );
    let error = self_loop.error.expect("expected self-loop error");
    assert!(error.contains("self-loops"), "unexpected error: {error}");
}
