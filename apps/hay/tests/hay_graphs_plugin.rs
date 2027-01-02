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
assert(len(info["functions"]) == 21, "graph functions count")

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

#[test]
fn graph_paths_connectivity_and_cliques() {
    let mut session = session();
    let result = session.run(
        r#"
import("graph")

let weighted = dataframe({
  "from": ["A", "B", "A"],
  "to": ["B", "C", "C"],
  "weight": [1.0, 2.0, 10.0]
})
let sp = graph::shortest_paths(weighted, "A")
assert(sp["algorithm"] == "dijkstra", "shortest_paths dijkstra")
assert(abs(sp["distances"][0]) < 1e-9, "shortest_paths A")
assert(abs(sp["distances"][1] - 1.0) < 1e-9, "shortest_paths B")
assert(abs(sp["distances"][2] - 3.0) < 1e-9, "shortest_paths C")
let kp = graph::k_shortest_path(weighted, "A", "C", k=1)
assert(abs(kp["distance"] - 3.0) < 1e-9, "k_shortest_path k1")
let kp2 = graph::k_shortest_path(weighted, "A", "C", k=2)
assert(kp2["found"], "k_shortest_path k2 found")
assert(kp2["distance"] >= 3.0 - 1e-9, "k_shortest_path k2 distance")

let chain = dataframe({"from": ["A", "B"], "to": ["B", "C"]})
let dist = graph::distances(chain)
assert(abs(dist["diameter"] - 2.0) < 1e-9, "distances diameter")
assert(dist["n_nodes"] == 3, "distances nodes")

let triangle = dataframe({"from": ["A", "B", "C"], "to": ["B", "C", "A"]})
let cycles = graph::cycles(triangle)
assert(cycles["n_cycles"] == 1, "cycles count")
assert(cycles["method"] == "cycle-basis", "cycles method")
let directed_cycle = graph::cycles(triangle, directed=true)
assert(directed_cycle["n_cycles"] >= 1, "directed cycles count")
assert(directed_cycle["method"] == "johnson", "directed cycles method")

let tree = dataframe({"from": ["A", "B", "C"], "to": ["B", "C", "D"]})
let bridges = graph::bridges(tree)
assert(bridges["n_bridges"] == 3, "bridges count")
let arts = graph::articulation_points(tree)
assert(arts["n_points"] == 2, "articulation points count")
let bc = graph::biconnected(tree)
assert(bc["n_components"] == 3, "biconnected components")
assert(len(bc["articulation_points"]) == 2, "biconnected articulation")

let weighted_tree = dataframe({
  "from": ["A", "B"],
  "to": ["B", "C"],
  "weight": [2.0, 3.0]
})
let cut = graph::min_cut(weighted_tree)
assert(abs(cut["min_cut"] - 2.0) < 1e-9, "min_cut value")
assert(cut["n_nodes"] == 3, "min_cut nodes")

let cores = graph::core_number(triangle)
assert(cores["max_core"] == 2, "core_number max")
assert(cores["core_numbers"][0] == 2, "core_number triangle")

let cliques = graph::maximal_cliques(triangle)
assert(cliques["n_cliques"] == 1, "maximal_cliques count")
assert(cliques["max_size"] == 3, "maximal_cliques size")
let iso_a = dataframe({"from": ["A", "B", "C"], "to": ["B", "C", "A"]})
let iso_b = dataframe({"from": ["X", "Y", "Z"], "to": ["Y", "Z", "X"]})
assert(graph::isomorphic(iso_a, iso_b)["isomorphic"], "isomorphic triangles")
assert(graph::isomorphic(triangle, chain)["isomorphic"] == false, "not isomorphic")

let color_triangle = graph::coloring(triangle)
assert(color_triangle["n_colors"] == 3, "coloring triangle colors")
let color_chain = graph::coloring(chain)
assert(color_chain["n_colors"] == 2, "coloring chain colors")

let bip_chain = graph::bipartite(chain)
assert(bip_chain["is_bipartite"], "chain bipartite")
assert(len(bip_chain["sides"]) == 3, "bipartite sides")
let bip_triangle = graph::bipartite(triangle)
assert(bip_triangle["is_bipartite"] == false, "triangle not bipartite")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}
