# Plugin API v2 (in-process Rust contract)

Hayashi 0.3 introduces a neutral plugin contract in the `hay-plugin-api`
crate (`PLUGIN_API_VERSION = 2`). First-party Rust plugins (Greeners,
Frenchrs, etc.) implement `hay_plugin_api::Plugin` and are registered
in-process; they do not depend on Hayashi internals, Greeners result types, or
JSON/Arrow C ABI marshalling.

The existing `.so`/`.wasm` plugin loader remains supported at the outer
boundary for external plugins. Native plugins may export:

```c
uint32_t plugin_api_version(void); // must return 2
```

Legacy native plugins without the symbol are treated as ABI v1 for
compatibility.

## Contract

```rust
use hay_plugin_api::{Plugin, PluginError, PluginValue};

struct MyPlugin;

impl Plugin for MyPlugin {
    fn name(&self) -> &str { "myplugin" }
    fn version(&self) -> &str { "1.0.0" }
    fn call(
        &mut self,
        func: &str,
        args: &[PluginValue],
    ) -> Result<PluginValue, PluginError> {
        match func {
            "double" => {
                let x = args[0].as_f64().unwrap_or(f64::NAN);
                Ok(PluginValue::Float(2.0 * x))
            }
            other => Err(PluginError::new(format!("unknown function '{other}'"))),
        }
    }
}
```

Neutral values cover scalars, homogeneous Arrow arrays (`PluginValue::Array`),
named Arrow tables (`PluginTable`), lists, dicts, generic models
(`PluginModel`) and opaque plugin objects (`PluginObject`). Model results are
converted by the host into `ModelView` / `GenericModel`, so `tidy()`,
`glance()` and field access work generically. `PluginModel.summary` is the
short hover summary; `PluginModel.display` optionally carries the full
rendered table shown by the REPL/CLI.

## Registering from a host

```rust
use hayashi_lang::Interpreter;
use hayashi_lang::plugin_api::Plugin;

let mut interp = Interpreter::new();
interp.register_plugin("myplugin", Box::new(MyPlugin))?;
```

Scripts import registered namespaces as usual:

```hayashi
import("myplugin")
let x = myplugin::double(21)
```

`import("myplugin", as=mp)` aliases the registered namespace. Hosts embedding
Hayashi through `Session` can call `Session::register_plugin`; metadata is
available through `Interpreter::plugin_metadata`, and version mismatches are
rejected at registration.

Namespaces that do not bind global builtins can be enabled for unqualified
calls inside a lexical scope:

```hayashi
using namespace myplugin
let y = double(21)
```

`using namespace` requires the namespace to be registered (`import` is
optional for already-registered in-process plugins), respects local/global
builtin precedence and rejects ambiguous matches between active namespaces.

## Host extensions (`hay-econ`)

The neutral core also exposes a language-adaptation extension point separate
from numerical plugins:

```rust
use hayashi_lang::{HostContext, HostExtension};
use hayashi_lang::lang::ast::{Expr, Opt};
use hayashi_lang::lang::error::Result;
use hayashi_lang::lang::interpreter::value::Value;
use std::collections::HashMap;

struct MyExtension;

impl HostExtension for MyExtension {
    fn name(&self) -> &str { "my-extension" }
    fn builtin_names(&self) -> &'static [&'static str] { &["my_command"] }

    fn try_call(
        &self,
        host: &mut HostContext<'_>,
        func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Option<Value>> {
        if func != "my_command" { return Ok(None); }
        // Formula adaptation, helper calls and display orchestration live here.
        let _ = host;
        let _ = args;
        Ok(Some(Value::Nil))
    }
}

let mut interp = hayashi_lang::Interpreter::new();
interp.register_extension(std::sync::Arc::new(MyExtension))?;
```

`HostContext` exposes expression evaluation, formula resolution and
materialization, neutral value/helper constructors, `call_helper` (with peer
contract validation), `call_plugin` for explicit namespace calls, panel time
metadata and output capture. Extensions are checked after the
core capability groups and before user-defined functions; `Session` hosts can
use `Session::register_extension`. `HostExtension::try_exec_stmt` lets an
extension own language statements such as `predict` without changing the
neutral parser or executor.

`crates/hay-econ` is the first-party extension. It owns language-level formula
adaptation, Stock-Yogo display and orchestration for `weak_iv`,
`estat_overid` (`sargan`, `overid`, `sargan_test`), `estat_endog`
(`endog_test`, `dwh`), binary diagnostics (`estat_classification`, `lroc`,
`estat_gof`, `linktest`), OLS `influence`, `lincom`/`nlcom`, and the
`margins`/`marginsplot`, plus `vecm`, `var`, `irf`, `fevd`, `arima`/`sarima`,
`autoreg`, `ardl`, `kalman`, `forecast`, the `predict` statement, and
estimator adapters for discrete/count/robust/GLM/NLS/frontier/survival,
panel, time-series, causal, ML, spatial, cross-section and miscellaneous
statistical/filter/penalized-regression commands, and the remaining
panel/time-series estimators and diagnostics, while the numeric work stays in
the `micro_diag`, `margins_peer`, `panel_diag`, `predict`, `ols_inference`
and plugin-builtin operations. Model output builtins (`tidy`, `glance`, `coef`, `se`) and descriptive/table
commands (`describe`, `codebook`, `correlate`, `summarize`, `esttab`, etc.) are
extension adapters as well, together with the help/command metadata
catalog. Official
`hay` binaries register `EconExtension`; a third-party host can use
`hayashi-lang` with only its own plugin and extension crates.

## First-party reference: Frenchrs

`crates/hay-frenchrs` is the first in-process first-party plugin. It depends
only on `hay-plugin-api` and `frenchrs` (0.2.0) and exposes:

- `capm`;
- `markowitz_min_variance`, `markowitz_max_sharpe`,
  `markowitz_target_return`, `markowitz_efficient_frontier` / `markowitz_frontier`;
- `markowitz_prune_cardinality`;
- `portfolio_risk` and `portfolio_risk_contributions`;
- `portfolio_sort` and `double_sort` (univariate and bivariate portfolio
  sorts used by the language-level `portsort`/`doublesort` commands).

It returns generic `PluginModel` for CAPM (usable with `coef`, `se`, `tidy`,
`glance`) and neutral dict/Arrow tables for portfolio results. The host
registers it with:

```rust
use hayashi_lang::Interpreter;
use hay_frenchrs::FrenchrsPlugin;

let mut interp = Interpreter::new();
interp.register_plugin("frenchrs", Box::new(FrenchrsPlugin::new()))?;
```

## Local ML reference: hay-ml

`crates/hay-ml` is an independent, offline first-party plugin registered as
`ml` by the bundled hosts. It depends only on `hay-plugin-api`, Arrow and the
pure-Rust `smartcore` crate, and performs no network access, filesystem access
or model download. Current primitives are deterministic hashed text
embeddings, scaling/metrics, a pure-Rust MLP, KNN, decision trees and random
forests:

```hayashi
import("ml")
let v = ml::embed("Local ML in Hayashi", dims=64, ngrams=2)
let similarity = ml::cosine(v, ml::embed("local ML", dims=64, ngrams=2))
let emb = ml::embed_table(df, "text", dims=32, prefix="emb")
let m = ml::mlp_train(df, "y", ["x1", "x2"], hidden=8, epochs=300, seed=42)
let pred = ml::mlp_predict(m, df)
let minfo = ml::mlp_info(m)

let knn = ml::knn_train(df, "y", ["x1", "x2"], k=3, task="classification", scale=true)
let kpred = ml::knn_predict(knn, df)
let kinfo = ml::knn_info(knn)
let kscore = ml::knn_score(knn, df, "y")
let spec = ml::knn_export(knn)
let restored = ml::knn_import(spec)

let scaler = ml::scaler_fit(df, ["x1", "x2"])
let scaled = ml::scaler_apply(scaler, df, prefix="z_")
let z = ml::standardize(df, ["x1", "x2"])
let metrics = ml::metrics([0.0, 1.0], [0.0, 1.0], task="classification")

let tree = ml::tree_train(df, "y", ["x1", "x2"], max_depth=4, seed=42)
let tpred = ml::tree_predict(tree, df)
let forest = ml::forest_train(df, "y", ["x1", "x2"], n_trees=100, seed=42)
let fpred = ml::forest_predict(forest, df)
let fscore = ml::metrics([0.0, 1.0], [0.0, 1.0])
```

- `embed`, `embed_table`, `tokenize`, `cosine` — deterministic feature-hashing
  embeddings with optional token bigrams and L2 normalisation; `cosine`
  rejects non-finite vectors;
- `standardize`/`scale`, `scaler_fit`, `scaler_apply` — population mean/std
  standardisation; `scaler_fit` returns a neutral dict (`columns`, `means`,
  `scales`) so training statistics can be applied to new data without leakage;
- `metrics(y_true, y_pred, task="auto")` — classification (`accuracy`,
  macro precision/recall/F1, `labels`, `confusion`, `per_class` table) and
  regression (`mse`, `rmse`, `mae`, `r2`). `auto` treats integer-valued pairs
  as classification; pass `task="regression"` for integer regression targets;
- `mlp_train`, `mlp_predict`, `mlp_info` — one hidden layer, deterministic
  seed, full-batch Adam, regression or binary classification (`task="auto"`
  detects binary 0/1 targets). Weights travel in `PluginModel` extras so the
  model round-trips through the host and `glance()` reports fit metrics;
  `mlp_info` exposes task/features/fit metadata;
- `knn_train`, `knn_predict`, `knn_info`, `knn_score`, `knn_export`,
  `knn_import` — k-nearest-neighbours backed by `smartcore` 0.10.2
  (Apache-2.0). `scale=true` standardises features using training means/scales;
  automatic task detection treats integer-valued labels with 2–20 classes as
  classification (override with `task="regression"` or `task="classification"`).
  `knn_score` computes metrics against a y column; `knn_export` returns a
  neutral dict (training matrix, labels, parameters, scaler) and `knn_import`
  rebuilds the smartcore model in-process;
- `tree_train`, `tree_predict`, `tree_info`, `tree_export`, `tree_import` —
  smartcore decision tree classification/regression with `max_depth`,
  `min_samples_leaf`, `min_samples_split`, `criterion`
  (`gini`/`entropy`/`classification_error`) and `seed`;
- `forest_train`, `forest_predict`, `forest_info`, `forest_export`,
  `forest_import` — smartcore random forest classification/regression adding
  `n_trees` and `max_features` (`sqrt`/`all`/count/fraction), with the same
  tree options and deterministic `seed`.

The plugin is local and offline by design: it is a domain primitive suitable
for static binaries and WASM, not a loader for external model files. KNN,
tree and forest models have explicit neutral export/import; MLP weights
round-trip through `PluginModel`.

## Operations research reference: hay-optim

`crates/hay-optim` is an independent in-process first-party plugin registered as
`optim` by the bundled hosts. Its numerical dependencies are pure Rust only:
`microlp` (LP/MILP), `clarabel` (convex conic/QP) and `petgraph` (graphs). It
performs no network access, filesystem access or external solver invocation.

```hayashi
import("optim")
let sol = optim::lp([3.0, 2.0], [[1.0, 1.0], [1.0, 3.0]], [4.0, 6.0], maximize=true)
let qp = optim::qp([[2.0, 0.0], [0.0, 2.0]], [-2.0, -4.0], [[1.0, 1.0]], [2.0])
let iis = optim::iis([[1.0], [1.0]], [1.0, 2.0], ops="<=,>=")
let plan = optim::transport([10.0, 10.0], [10.0, 10.0], [[1.0, 4.0], [2.0, 3.0]])
let mcf = optim::min_cost_flow(edges, balances)
let bag = optim::knapsack([60.0, 100.0, 120.0], [10.0, 20.0, 30.0], 50.0)
let asg = optim::assignment([[4.0, 1.0, 3.0], [2.0, 0.0, 5.0]])
let match = optim::matching(bip_edges)
let flow = optim::max_flow(edges, "s", "t")
let cut = optim::min_cut(edges, "s", "t")
let path = optim::shortest_path(roads, "A", "D")
let tour = optim::tsp(distances)
let bins = optim::bin_packing([6.0, 5.0, 4.0], 10.0)
let schedule = optim::cpm(activities)
let shop = optim::flow_shop(processing_times)
```

- `lp(c, A, b, ...)` — linear program over objective vector `c`, constraint
  matrix `A` (list of rows or numeric DataFrame) and right-hand side `b`.
  Options: `maximize`/`sense`, `ops` (`"<=,>=,="`, default all `<=`),
  `lb`/`ub` (default `0`/`+inf`), `names`, `time_limit`, `mip_gap`,
  `node_limit`, `presolve`, `int_tol`, `feasibility_tol`, `prune_epsilon`.
  Results include `duals`, `reduced_costs`, `slacks`, `binding_constraints`,
  `at_lower` and `at_upper`;
- `milp(...)` — same as `lp` plus `kinds`
  (`continuous`/`integer`/`binary`, default all continuous; binaries are
  fixed to `[0,1]`) and `sos1`/`sos2` lists of variable-index sets (each
  member needs finite `lb` and `ub`);
- `iis(A, b, ...)` — deletion-filter irreducible infeasible subset of linear
  constraints, using the same `ops`, `lb`, `ub` and solver options as `lp`.
  Returns `status`, `infeasible`, `irreducible`, `constraints` (0-based kept
  indices), `removed`, `n_constraints` and `n_kept`;
- `qp(P, q, A, b, ...)` — convex minimization `1/2 x'Px + q'x` subject to
  linear constraints and bounds (Clarabel); supports `ops`, `lb`, `ub`,
  `names`, `time_limit` and `max_iter`. `P` must be symmetric and only
  minimization is accepted;
- `transport(supply, demand, costs, ...)` — balanced or surplus-supply
  transportation problem; supports `sources`, `destinations`, optional
  per-route `capacities` matrix, `maximize`/`sense` and solver limits.
  Returns `shipments` table, `flow` matrix, names and objective;
- `min_cost_flow(edges, balances, ...)` — minimum-cost flow on a directed
  network. `edges` has `from`, `to`, `capacity`, `cost` columns; `balances`
  has `node`, `balance` (positive supply, negative demand); total balance must
  be zero. Returns `flows` table (`from`, `to`, `capacity`, `cost`, `flow`),
  `node_names`, objective cost and solver metadata;
- `knapsack(values, weights, capacity, ...)` — 0/1 knapsack returning
  `selected` indices, `selected_names` (when `names` is supplied),
  `total_weight` and `objective`;
- `bin_packing(items, capacity, ...)` — deterministic first-fit-decreasing
  heuristic returning `assignment` (bin index per item), `n_bins`,
  `bin_loads`, `lower_bound` (ceil(total/capacity)) and `optimal=false`;
- `assignment(costs, ...)` — rectangular minimum/maximum-cost assignment via
  the Hungarian algorithm (`rows <= columns`); supports `row_names`,
  `col_names` and `maximize`/`sense`. Returns `assignment`,
  `unassigned_columns` and `pairs`;
- `matching(edges, ...)` — maximum-cardinality matching from a table with
  `from`/`to` columns (configurable option names), bipartite by default;
  `general=true` uses petgraph maximum matching on a general graph and returns
  `nodes` plus matched pairs. Returns `matching` table, `size` and side counts;
- `topsis(matrix, ...)` — TOPSIS multi-criteria ranking of alternatives
  (rows) over criteria (columns); options `weights` (default equal),
  `benefit` (`+,+,-` or booleans, default all benefit) and `names`. Returns
  closeness `scores`, `ranking`, `ranks`, `best`, normalized weights and a
  result table;
- `max_flow(edges, source, sink, ...)` — Dinic maximum flow on a directed
  graph given as a table with `from`, `to` and `capacity` columns
  (configurable option names). Returns `max_flow` and per-edge `flows`;
  `min_cut(edges, source, sink, ...)` returns `min_cut`, `source_side`,
  `sink_side` and `cut_edges`;
- `shortest_path(edges, source, target, ...)` — non-negative shortest path on
  a directed (or `directed=false`) weighted table; returns `found`, `distance`
  and `path`;
- `tsp(costs, ...)` — closed travelling-salesman tour on a square cost matrix;
  `method="auto"|"exact"|"heuristic"` (`held-karp` exact up to 16 nodes,
  nearest-neighbour + 2-opt on symmetric matrices otherwise), optional
  `start`. Returns `tour`, `cost`, `optimal`, `method` and `n`;
- `vrp(distances, demands, capacity)` — capacitated vehicle routing with a
  symmetric node-0 depot distance matrix and Clarke-Wright savings; returns
  `routes`, `route_table`, `route_loads`, `n_vehicles`, `total_distance` and
  heuristic metadata;
- `socp(P, q, A, b, cones, ...)` — convex second-order cone program
  `min 1/2 x'Px + q'x` s.t. `A x + s = b`, `s` in cones given as
  `"zero:n"`, `"nonnegative:n"` / `"soc:n"` tokens (`cones=` named option is
  also accepted); supports `time_limit`, `max_iter`, `names`;
- `cvar(returns, ...)` — minimum-CVaR long-only portfolio LP over a
  scenarios×assets return matrix (Rockafellar-Uryasev formulation); options
  `alpha` (default `0.95`), `target_return` and `names`. Returns `weights`,
  `cvar`, `var`, `expected_return`, `alpha` and solver metadata;
- `cpm(activities, ...)` — PERT/CPM critical-path analysis. Expects `id`,
  `duration` and `predecessors` (comma/semicolon separated ids) columns by
  default; returns `makespan`, `activities` (`earliest_start`,
  `earliest_finish`, `latest_start`, `latest_finish`, `slack`, `critical`)
  and `critical_path`;
- `flow_shop(processing, ...)` — permutation flow-shop scheduling on a
  jobs×machines matrix; Johnson's exact rule for two machines, deterministic
  NEH heuristic for more machines (`method="auto"|"johnson"|"neh"`). Returns
  `sequence`, `makespan`, `optimal`, `method`, `n_jobs` and `n_machines`;
- `job_shop(processing [, order])` — job-shop scheduling with an optional
  per-job machine-order matrix (natural order by default), earliest-start list
  scheduling; returns `schedule` (`job`, `operation`, `machine`, `start`,
  `finish`), `makespan` and heuristic metadata;
- `rcpsp(activities, capacities, ...)` — resource-constrained project
  scheduling using serial schedule generation; activity table has `id`,
  `duration`, `predecessors` and resource-demand columns (`resources=[...]`
  selects columns, otherwise all other numeric columns). Returns `schedule`,
  `makespan`, `resources` and `capacities`;
- `cutting_stock(lengths, demands, stock_length)` — 1D cutting-stock heuristic
  (first-fit decreasing over piece types); returns `cuts` table, `n_bars`,
  `lower_bound`, `used_length`, `waste` and heuristic metadata;
- `info()` — plugin version, pure-Rust backends and function list.

Every solver returns a neutral dict with `status` (`optimal`, `feasible`,
`infeasible`, `unbounded` or `interrupted`), `termination`, `has_solution`,
`objective` / `x` (or `Nil`/empty when there is no solution) and backend
metadata. Linear programs also report `duals`, `reduced_costs` and `slacks`;
the domain functions add their own tables and fields. Infeasible and
unbounded models are returned as solver statuses rather than runtime errors;
malformed inputs raise plugin errors. Remaining roadmap items include SDP
(Clarabel's SDP feature requires native BLAS/LAPACK and is intentionally not
enabled in the pure-Rust build), exact LP sensitivity ranges beyond
duals/reduced-costs/active-set diagnostics, a named model builder/warm starts,
and richer discrete-event/queueing simulation.

## Graph analytics reference: hay-graphs

`crates/hay-graphs` is an independent in-process first-party plugin registered
as `graph` by the bundled hosts. Its dependencies are pure Rust
(`petgraph`, `rustworkx-core` and `leiden-rs`) and it performs no network or
filesystem access. Edge inputs are tables with `from`/`to` columns
(configurable via `from=`/`to=`); an optional `weight` column is used
automatically by `pagerank`, `communities` and `spanning_tree` when present.

```hayashi
import("graph")
let degree = graph::centrality(edges, measure="degree")
let close = graph::centrality(edges, measure="closeness", directed=false)
let rank = graph::pagerank(edges, directed=true, damping=0.85)
let comps = graph::components(edges, directed=true, strong=true)
let comms = graph::communities(edges, seed=42, resolution=1.0)
let mst = graph::spanning_tree(edges)
let trans = graph::transitivity(edges)
let order = graph::topological_sort(dag_edges)
let sp = graph::shortest_paths(edges, "A")
let dist = graph::distances(edges)
let ksp = graph::k_shortest_path(edges, "A", "D", k=2)
let cyc = graph::cycles(edges, directed=true)
let bridges = graph::bridges(edges)
let arts = graph::articulation_points(edges)
let cut = graph::min_cut(weighted_edges)
let cores = graph::core_number(edges)
let bc = graph::biconnected(edges)
let cliques = graph::maximal_cliques(edges)
let iso = graph::isomorphic(edges_a, edges_b)
let colors = graph::coloring(edges)
let bip = graph::bipartite(edges)
```

- `centrality(edges, measure="degree", directed=false, ...)` — `degree`,
  `closeness`, `betweenness` or `eigenvector` centrality. Supports
  `normalized`, `include_endpoints`, `wf_improved` (closeness), `max_iter` and
  `tolerance` (eigenvector). Returns a `table` (`node`, `score`), `scores`,
  `nodes` and graph metadata;
- `pagerank(edges, directed=true, damping=0.85, max_iter=100)` — unweighted
  PageRank via `petgraph::algo::page_rank`; returns `table`, `scores`,
  `iterations` and `damping`;
- `components(edges, directed=false, strong=false)` — connected components
  (undirected/weak) or strongly connected components for directed graphs;
  returns `table` (`node`, `component`), `membership`, `component_sizes` and
  `n_components`;
- `communities(edges, directed=false, resolution=1.0, seed=42, quality="modularity")`
  — Leiden community detection with `modularity`, `cpm`, `rbconfiguration` or
  `rber` quality, `max_iterations` and `epsilon`; returns `table`,
  `membership`, `n_communities`, `quality` and parameters;
- `spanning_tree(edges)` — minimum spanning forest via `petgraph` Kruskal;
  returns `tree` (`from`, `to`, `weight`), `total_weight`, `n_edges`,
  `connected` and `n_components`;
- `transitivity(edges, directed=false)` — global transitivity (simple graphs
  without self-loops or parallel edges); returns `transitivity`;
- `topological_sort(edges)` — DAG topological order (`order`), raising an
  error if the graph contains a cycle;
- `shortest_paths(edges, source, ...)` — single-source distances using
  `dijkstra` or `bellman_ford` (`algorithm="auto"|"dijkstra"|"bellman_ford"`);
  optional `weight` column (auto-used if present), `directed=true` default;
  returns `table`, `distances`, `reachable`, `algorithm` and graph metadata;
- `distances(edges, ...)` — unweighted all-pairs distance matrix via
  `rustworkx-core`, with `null_value` for unreachable nodes and `diameter`;
- `k_shortest_path(edges, source, target, k=1, ...)` — k-th shortest walk
  cost via `petgraph` `k_shortest_path` (non-negative weights);
- `cycles(edges, directed=false, method="auto"|"basis"|"johnson")` —
  fundamental cycle basis (undirected) or Johnson simple cycles (directed);
- `bridges(edges)` / `articulation_points(edges)` — bridges and cut vertices
  of an undirected simple graph (`rustworkx-core`);
- `min_cut(edges)` — global undirected minimum cut via Stoer-Wagner
  (`rustworkx-core`); weights must be non-negative integers (default 1);
- `core_number(edges, directed=false)` — k-core number per node;
- `biconnected(edges)` — biconnected edge components with component labels
  and articulation points;
- `maximal_cliques(edges)` — maximal cliques via `petgraph` Bron-Kerbosch;
- `isomorphic(edges_a, edges_b, directed=false)` — syntactic graph
  isomorphism via `petgraph` VF2;
- `coloring(edges, method="dsatur"|"greedy", directed=false)` — node coloring
  via `petgraph` DSATUR or `rustworkx-core` greedy coloring;
- `bipartite(edges, directed=false)` — bipartiteness and 2-coloring via
  `rustworkx-core`;
- `info()` — plugin version, pure-Rust backends and function list.

All graph functions return neutral dicts/tables with `status`, graph sizes and
`backend` metadata. `centrality`, `transitivity`, connected/weak components,
shortest paths, distances, cycles, bridges, articulation points, global cuts,
core numbers, biconnected components, bipartite coloring and greedy coloring
use `rustworkx-core`; `pagerank`, strong components, spanning trees,
topological sorting, k-shortest paths, cliques, isomorphism, DSATUR coloring
and undirected strong/pruning utilities use `petgraph`; `communities` uses
`leiden-rs`.


## Geospatial analytics reference: hay-geo

`crates/hay-geo` is an independent in-process first-party plugin registered
as `geo` by the bundled hosts. Its dependencies are pure Rust (`geo`,
`geo-traits`, `rstar`, `geojson`, `wkt`, `wkb` and `h3o`) and it performs no
network or filesystem access. Geometry arguments are strings in WKT, GeoJSON
or WKB hex; `format="auto"` detects the encoding (use `format="wkt"`,
`"geojson"` or `"wkb"` to force one). Point-table inputs use `x`/`y` (or
`lon`/`lat`) columns with an optional `id` column, configurable via `x_col=`,
`y_col=` and `id_col=`.

```hayashi
import("geo")
let parsed = geo::parse("POLYGON((0 0, 4 0, 4 4, 0 4, 0 0))")
let as_wkb = geo::convert(parsed["wkt"], to="wkb_hex")
let area = geo::area(parsed["wkt"])
let length = geo::length(parsed["wkt"], method="haversine")
let distance = geo::distance("POINT(-52.3 -31.7)", "POINT(-51.3 -31.7)", method="geodesic")
let center = geo::centroid("POINT(1 2)")
let box = geo::bbox(parsed["wkt"])
let intersects = geo::predicate(parsed["wkt"], "POINT(2 2)", relation="contains")
let closest = geo::closest_point("LINESTRING(0 0, 10 0)", 5.0, 3.0)
let mid = geo::interpolate("LINESTRING(0 0, 10 0)", 0.5)
let bearing = geo::bearing("POINT(0 0)", "POINT(1 0)")
let destination = geo::destination("POINT(0 0)", 90.0, 111.0, unit="km")
let buffered = geo::buffer("POINT(0 0)", distance=1.0)
let hull = geo::convex_hull(parsed["wkt"])
let simplified = geo::simplify("LINESTRING(0 0, 5 0.1, 10 0)", tolerance=1.0)
let clipped = geo::overlay(left_polygon, right_polygon, op="intersection")

let nearest = geo::nearest(points, 0.0, 0.0, k=2)
let nearby = geo::radius_search(points, 0.0, 0.0, 2.0)
let window = geo::bbox_query(points, 0.0, 0.0, 3.0, 4.0)

let cell = geo::h3_index(-31.765, -52.337, resolution=9)
let details = geo::h3_cell(cell["cell"])
let neighbors = geo::h3_neighbors(cell["cell"], k=1)
let ring = geo::h3_ring(cell["cell"], k=1)
let path = geo::h3_path(cell["cell"], ring["cells"][0])
let parent = geo::h3_parent(cell["cell"], 8)
let children = geo::h3_children(parent["cell"], 9)
let tiled = geo::h3_polygon(polygon_wkt, resolution=7)
```

- `parse(geometry, format="auto")` — parse WKT/GeoJSON/WKB hex and return
  `geometry_type`, `dimension`, `is_empty`, `is_valid`, `n_coords`, `wkt`,
  `geojson`, `wkb_hex`, `bbox` and `centroid`;
- `convert(geometry, to="wkt"|"geojson"|"wkb_hex")` — geometry interchange;
  returns `text` plus `format` and `geometry_type`;
- `area(geometry, method="planar"|"geodesic")` — planar unsigned area
  (`square_units`) or Karney geodesic area on the ellipsoid (`m2`, plus
  `area_km2`);
- `length(geometry, method="planar"|"haversine"|"geodesic")` — line/ring
  length in coordinate units or meters;
- `distance(a, b, method="euclidean"|"haversine"|"geodesic")` — planar
  geometry distance, or spherical/ellipsoidal distance between POINT
  geometries;
- `centroid(geometry)` / `bbox(geometry)` — centroid coordinates (`x`, `y`,
  `point`) and bounding box (`min_x`, `min_y`, `max_x`, `max_y`, `width`,
  `height`, `bbox`);
- `predicate(a, b, relation="intersects")` — DE-9IM predicate with
  `intersects`, `disjoint`, `contains`, `within`, `covers`, `coveredby`,
  `equal`, `contains_properly`, `touches`, `crosses` or `overlaps`;
- `closest_point(geometry, x, y)` — closest point on the geometry to the
  query point (`x`, `y`, `point`, `distance`, `relation`);
- `interpolate(geometry, fraction=0.5, method="planar")` — point at a ratio
  along a `LINESTRING`/`LINE` using planar, haversine or geodesic metrics;
- `bearing(a, b, method="haversine"|"geodesic")` — initial bearing in degrees
  between two POINT geometries;
- `destination(origin, bearing, distance, method="haversine"|"geodesic", unit="m"|"km")`
  — destination POINT from a bearing and distance;
- `buffer(geometry, distance=1.0)` — planar buffer returning a `MultiPolygon`;
- `convex_hull(geometry)` — convex hull polygon;
- `simplify(geometry, tolerance=1.0)` — Ramer–Douglas–Peucker simplification
  (`tolerance` in geometry units); returns the simplified geometry and
  before/after coordinate counts;
- `overlay(a, b, op="union"|"intersection"|"difference"|"xor")` — polygon
  boolean operations (`overlay` also accepts `operation=`);
- `nearest(points, x, y, k=1)` — k nearest points from a point table via an
  rstar R-tree, returning `table` (`id`, `x`, `y`, `distance`), `ids`,
  `distances` and `n_results`;
- `radius_search(points, x, y, radius)` — points within an Euclidean radius
  in coordinate units, sorted by distance;
- `bbox_query(points, min_x, min_y, max_x, max_y)` — points inside an
  axis-aligned rectangle;
- `h3_index(lat, lng, resolution=9)` — H3 cell containing a latitude/longitude
  (degrees), with center, area, pentagon flag and boundary geometry fields;
- `h3_cell(cell)` — H3 cell metadata (`cell`, `resolution`, center `lat`/`lng`,
  `area_km2`, `area_m2`, `is_pentagon` and WKT/GeoJSON/WKB boundary);
- `h3_neighbors(cell, k=1)` — grid disk with distances (`cells`, `distances`,
  `n_cells`);
- `h3_ring(cell, k=1)` — hollow ring at grid distance `k`;
- `h3_path(start, end)` — grid path cells and grid distance between two cells
  at the same resolution;
- `h3_parent(cell, resolution=0)` — parent cell at a coarser resolution;
- `h3_children(cell, resolution=parent+1)` — child cells at a finer
  resolution (limited to 100,000 cells per call);
- `h3_polygon(geometry, resolution=7, mode="centroid"|"boundary"|"intersects"|"covers")`
  — H3 coverage of a polygon/multipolygon in lon/lat degrees;
- `info()` — plugin version, pure-Rust backends and function list.

All geometry/measure functions return neutral dicts with `status`,
`geometry_type`, geometry/result metadata where relevant and `backend` (`geo`, `rstar`
or `h3o`). Planar operations assume projected coordinates when metric
distances/areas matter; use `method="haversine"`/`"geodesic"` or
`method="geodesic"` for lon/lat data. Planar `distance` supports full geometry
pairs, while non-planar `distance` methods require POINT geometries.

## Numerical linear algebra and ODE reference: hay-num

`crates/hay-num` is an independent in-process first-party plugin registered
as `num` by the bundled hosts. Its dependencies are pure Rust (`nalgebra`,
`faer`, `diffsol`, `ode_solvers` and `meval`) and it performs no network or
filesystem access. Matrix inputs are list-of-rows (`[[4.0, 1.0], [1.0, 3.0]]`)
or numeric `DataFrame`s; vector inputs are lists, series or one-column frames.
Unknown options, non-finite inputs, dimension mismatches and singular systems
return explicit plugin errors.

```hayashi
import("num")
let a = [[4.0, 1.0], [1.0, 3.0]]
let b = [1.0, 2.0]
let sol = num::solve(a, b)
let sol_faer = num::solve(a, b, backend="faer")
let lsq = num::lstsq([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]], [1.0, 2.0, 3.0])
let lu = num::lu(a)
let qr = num::qr(a)
let chol = num::cholesky(a)
let svd = num::svd(a)
let eig = num::eigen([[2.0, 1.0], [1.0, 2.0]])
let pinv = num::pinv(a)
let expm = num::matrix_exp([[0.0, 1.0], [-1.0, 0.0]])

let rk = num::ode(["y1"], [1.0], 0.0, 1.0, method="rk4", points=101)
let dopri = num::ode(["y1"], [1.0], 0.0, 1.0, method="dopri5", rtol=1e-8)
let stiff = num::ode(["y2", "-y1"], [1.0, 0.0], 0.0, 1.5707963, method="bdf", points=41)
let forced = num::ode_linear([[1.0]], [0.0], 0.0, 1.0, forcing=[1.0])
let dae = num::ode_dae(["-y1", "y2 - 1.0"], [[1.0, 0.0], [0.0, 0.0]], [1.0, 1.0], 0.0, 1.0, method="bdf")
```

- `solve(a, b, backend="nalgebra"|"faer")` — solve `A X = B` by LU, with
  `b` a vector or matrix (`x` for vector RHS, `solution`, `residual_norm`,
  `method`, `backend`, `n_vars`, `n_rhs`);
- `lstsq(a, b, tol=...)` — minimum-norm least squares via SVD, returning
  `x`/`solution`, `residual_norm`, `rank`, `singular_values` and `tol`;
- `inverse(a)` — dense inverse (`inverse`), failing on singular matrices;
- `det(a)` — determinant;
- `lu(a)` — LU with partial pivoting (`l`, `u`, `p`, `determinant`, `singular`);
  the factors satisfy `P * A = L * U`;
- `qr(a)` — Householder QR (`q`, `r`, `n_rows`, `n_cols`);
- `cholesky(a)` — symmetric positive-definite Cholesky factor `l` and
  `determinant`;
- `svd(a, tol=...)` — full SVD via faer (`u`, non-increasing `s`, `vt`,
  `rank`, `condition_number`);
- `eigen(a)` — real-symmetric eigendecomposition (`eigenvalues` ascending,
  `eigenvectors` as columns), rejecting non-symmetric input;
- `pinv(a, tol=...)` / `rank(a, tol=...)` / `cond(a)` — SVD-based
  pseudoinverse, rank and 2-norm condition number;
- `matrix_exp(a)` — dense matrix exponential via nalgebra;
- `matmul(a, b)`, `transpose(a)`, `trace(a)`, `diag(d)` — matrix helpers;
- `dot(a, b)`, `norm(x, p=2)`, `outer(a, b)` — vector helpers; `p` accepts a
  numeric `p >= 1` or `"1"`, `"2"` and `"inf"`/`"infinity"`;
- `ode(rhs, y0, t0, t_end, method="dopri5", rtol=1e-6, atol=1e-8, points=101, dt=...)`
  — integrate `y' = f(t, y)`. `rhs` is a list of expression strings in `t`
  (or `time`), `y1..yn` (`y` is accepted for one state), built-in constants
  (`pi`, `e`) and standard functions (`sin`, `cos`, `exp`, `ln`, `sqrt`,
  `abs`, `atan2`, `min`, `max`, ...). Explicit methods `rk4`, `dopri5` and
  `dop853` use `ode_solvers`; adaptive/implicit methods `tsit45`, `trbdf2`,
  `esdirk34` and `bdf` use `diffsol`. `points` sets the dense output grid for
  `diffsol` methods and the default RK4 grid; `dt` caps the RK4 step (the
  final step is clamped to `t_end`) or sets the initial step for adaptive
  methods. Returns `table` (`t`, `y1..yn`), `times`, `states`, `final_state`,
  `final_time`, `n_points`, `n_states`, `method`, `backend`, `rtol`, `atol`,
  `t0` and `t_end`;
- `ode_linear(a, y0, t0, t_end, forcing=[...], method=..., ...)` — integrate
  `y' = A y + b` without expression parsing, with option validation;
- `ode_dae(rhs, mass, y0, t0, t_end, method="bdf", ...)` — integrate
  `M y' = f(t, y)` with a square mass matrix using implicit diffsol methods
  (`bdf`, `trbdf2`, `esdirk34`); explicit methods are rejected;
- `info()` — plugin version, pure-Rust backends and function list.

Dense linear algebra results include `backend` (`nalgebra` or `faer`).
Expression right-hand sides are differentiated for implicit solvers with a
central finite-difference Jacobian-vector product, while linear systems use
the exact matrix-vector product. Explicit methods report the solver's accepted
time points; use `points` with `diffsol` methods when a fixed output grid is
required.

## First-party reference: Greeners

`crates/hay-greeners` is the in-process Greeners plugin slice. Its first model
is `ols`:

```hayashi
import("greeners")
let m = greeners::ols(df, "y", ["x1", "x2"], "HC1")
coef(m, "x1")
se(m, "x1")
```

`greeners::ols` accepts a DataFrame plus y-column and optional regressor-column
list / covariance type (empty list = all numeric columns except y), or a
numeric y vector and a numeric x table/list. It returns a generic
`PluginModel`, so `coef`, `se`, `tidy`, `glance` and model field access work
uniformly.

`greeners::fmb` exposes Fama-MacBeth cross-sectional regressions:

```hayashi
let m = greeners::fmb(panel, "excess", ["cons_beta"], "cc_t", 0)
coef(m, "cons_beta")
```

Arguments are `(table, y_col, x_cols, time_col [, nw_lags])`; the result is a
generic `FamaMacBethResult` model with periods/observations/Newey-West lag fit
metadata.

`greeners::iv` exposes 2SLS/IV (`IvResult`):

```hayashi
let m = greeners::iv(df, "y", ["x"], ["z1", "z2"], cov="HC1")
coef(m, "x")
```

Arguments are `(table, y_col, x_cols, instrument_cols [, cov_type])`; named
options accept `cov`/`cov_type`, `intercept`, `instr_intercept`, `cluster`,
`cluster2` and `nw`/`nw_lags`.

`greeners::logit` and `greeners::probit` expose binary MLE models
(`BinaryResult`):

```hayashi
let m = greeners::logit(df, "y", ["x1", "x2"])
coef(m, "x1")
```

Arguments are `(table, y_col, x_cols)`; named options accept `intercept`,
`intercept_only` and `terms`. The model carries coefficients, `z`/p-values,
`log_likelihood`, `pseudo_r2`, fitted probabilities, design matrix and the
`kind`/`y` metadata used by margins and binary diagnostics.

`greeners::wls` exposes weighted least squares (`OlsResult`):

```hayashi
let m = greeners::wls(df, "y", ["x"], weights="w", cov="HC1")
```

Arguments are `(table, y_col, x_cols)`; `weights` is required and accepts the
same covariance/cluster options as OLS.

`greeners::qreg` exposes quantile regression (`QuantileResult`):

```hayashi
let m = greeners::qreg(df, "y", ["x"], tau=0.5, boot=20)
```

Arguments are `(table, y_col, x_cols)`; named options accept `tau`, `boot`,
`intercept`, `intercept_only` and `terms`.

`greeners::fe` and `greeners::re` expose fixed/random effects panel models
(`PanelResult` / `ReResult`):

```hayashi
let mfe = greeners::fe(df, "y", ["x1", "x2"], id="firm")
let mre = greeners::re(df, "y", ["x1", "x2"], id="firm")
```

`fe` accepts `id` (required), `terms` and the OLS covariance/cluster/Newey-West
options; `re` accepts `id` (required), `terms`, `intercept` and
`intercept_only`.

`greeners::gee`, `greeners::xtlogit`, `greeners::xtprobit`,
`greeners::xtpoisson` and `greeners::xtgee` expose GEE/panel GLM models
(`GeeResult`), and `greeners::glm` exposes generalized linear models
(`GlmResult`):

```hayashi
let m = greeners::xtlogit(df, "y", ["x1", "x2"], id="firm")
let g = greeners::glm(df, "y", ["x1", "x2"], family="poisson")
```

GEE functions accept `id` (required), `family`, `corr`, `terms`, `intercept`
and `intercept_only`. `glm` accepts `family` (gaussian, binomial, poisson,
gamma, inverse_gaussian, negbin, tweedie), `link`, `alpha`, `power`, `terms`,
`intercept` and the OLS covariance/cluster/Newey-West options.

`greeners::gam` exposes generalized additive models (`GamResult`):

```hayashi
let g = greeners::gam(df, "y", ["x1"], smooth="s1", spline_df=8, degree=3)
```

`gam` accepts `smooth` (string or list of columns), `spline_df`, `degree`,
`alpha`, `power`, `family`, `link`, `terms`, `intercept` and
`intercept_only`. GCV, EDF, scale, iteration count and linear/smooth term
counts travel in `fit`; convergence status travels in extras.

`greeners::poisson` and `greeners::nbreg` (alias `negbin`) expose count models
(`PoissonResult` / `NegBinResult`):

```hayashi
let m = greeners::poisson(df, "y", ["x1", "x2"])
let n = greeners::nbreg(df, "y", ["x1", "x2"], cov="HC1")
```

Both accept `terms`, `intercept`, `intercept_only` and the OLS covariance/
cluster/Newey-West options.

`greeners::ologit` and `greeners::oprobit` (top-level `ologit`/`oprobit`)
expose ordered models (`OrderedResult`):

```hayashi
let m = greeners::ologit(df, "y", ["x1", "x2"])
```

They accept `terms`; thresholds are exposed as `_cutN` rows in `tidy()`,
`margins()` reads the design matrix/cutpoints from model extras, and
prediction supports `xb`, `yhat`, `pr` and `prN`.

`greeners::mlogit` (`mlogit`) exposes multinomial logit (`MNLogitResult`):
`tidy()` returns `term` + `outcome` columns, extra `category_*` tables are
available on the model, and `greeners::zip` / `greeners::zinb` (`zip`/`zinb`)
expose zero-inflated count models (`ZeroInflatedResult`) with `count_*` and
`inflate_*` coefficients, optional `inflate=[...]`, and prediction kinds
`count`/`mu`/`fitted`/`pr0`.

`greeners::rlm` (`rlm`), `greeners::betareg` (`betareg`) and
`greeners::glsar` (`glsar`) expose robust linear (`RlmResult`), beta
regression (`BetaResult`) and GLS-AR (`GlsarResult`) models. RLM accepts
`norm` and covariance/cluster/Newey-West options; beta regression accepts
`link` (`logit`, `probit`, `cloglog`) and prediction kinds `pr`/`mu`/`fitted`;
GLSAR accepts `ar`/`lags` and `iter`.

`greeners::tobit` (`tobit`) exposes lower-censored Tobit MLE (`TobitResult`)
with the censorship limit in `ll`; `greeners::heckman` (`heckman`) exposes
the two-step Heckman model (`HeckmanResult`). The host passes outcome and
selection equations as separate tables/column lists to the plugin, which
returns outcome coefficients as the main model, selection coefficients as an
extra table, and rho/delta/sigma metadata for DAP, glance and `esttab`.

`greeners::mixed` (`mixed`/`mixedlm`) exposes the mixed-effects linear model
(`MixedResult`) with `id` (required) and optional `re=[...]` random slopes;
random effects are exposed as the `random_effects` extra table and fit
metadata (`log_lik`, `aic`, `bic`, `var_resid`, `n_groups`) supports
`glance()`, DAP, `ic()` and `esttab()` (`MixedLM`).

`greeners::adf`, `greeners::kpss`, `greeners::pp`, `greeners::za`,
`greeners::granger`, `greeners::engle_granger` and `greeners::johansen` expose
unit-root, causality and cointegration diagnostics with formatted display and
statistic/critical-value tables in generic plugin models.

`greeners::cancorr`, `greeners::summarize_w`, `greeners::hpfilter`,
`greeners::bkfilter` and `greeners::cffilter` expose canonical correlation,
weighted descriptive statistics and band-pass filters; filter result models
carry trend/cycle series in extras and the host inserts the new DataFrame
columns before returning the model.

`greeners::nls_exp`, `greeners::nls_power`, `greeners::nls_logistic`,
`greeners::nls_cobb_douglas` and `greeners::nls_ces` expose nonlinear least
squares with plugin-side starting-value validation, prediction functions and
coefficient/residual/fit tables.

`greeners::eventstudy`, `greeners::double_ml`, `greeners::synthdid`,
`greeners::cuped`, `greeners::dml_crossfit`, `greeners::bsc` and
`greeners::causal_impact` expose the remaining causal estimators with event/
effect tables, tilde/weight/path arrays and fit metadata in generic plugin
models.

`greeners::sfa_production`/`sfa_cost`, experimental `greeners::bayes_sfa_production`/`bayes_sfa_cost` and `greeners::bayes_lm` expose the stochastic-frontier and Bayesian linear estimators; posterior/coefficient tables, efficiency vectors and fit metadata travel in generic plugin models.

`greeners::spatial_panel_sar`, `greeners::spatial_panel_sem`,
`greeners::spatial_durbin`, `greeners::spatial_durbin_error`,
`greeners::spatial_sar` and `greeners::spatial_sem` expose the experimental
spatial panel and cross-section estimators; the host converts the `w=W`
matrix and formula table into neutral plugin inputs and the plugin returns
effect/fit tables in generic models.

`greeners::panel_tobit`, `greeners::panel_heckman`, `greeners::panel_qreg`,
`greeners::pstr`, `greeners::pvar`, plus experimental `greeners::fmols`,
`greeners::fcoef`, `greeners::mfvar` and `greeners::fapanel` expose the
micro-panel and panel-time-series estimators. Formula/table inputs are
materialized by the host and converted inside the plugin; coefficient tables,
regime/factor tables, matrices and fit metadata travel in generic model
fields/extras.

`greeners::be`, `greeners::pcse`, `greeners::xtgls`, `greeners::feiv`,
`greeners::ab`, `greeners::sysgmm` and `greeners::pthresh` expose the
remaining panel estimators. They take the materialized table plus dependent
and regressor column names and `id` required, plus `time` where applicable;
`xtgls` accepts `panels=hetero|corr`, `ab`/`sysgmm` accept `lags` and `step`,
`feiv` takes outcome and instrument tables separately, and `pthresh` accepts
`q` and `id`. Results are generic plugin models (`BetweenResult`, `PcseResult`,
`PanelGlsResult`, `FE2SLSResult`, `AbResult`, `SysGmmResult`,
`ThresholdResult`) with fit metadata for `glance()`, DAP, prediction where
meaningful, and `esttab` labels (`Between`, `PCSE`, `XTGLS-H/C`, `FE-IV`,
`AB-GMM`, `SysGMM`; panel threshold remains print-only).

`greeners::clogit`, `greeners::cpoisson` and `greeners::cmnlogit` expose
conditional-choice models (`ConditionalResult`) with `group` required (and
`alts` for `cmnlogit`); fixed effects are absorbed and unconditional
prediction stays unsupported. `greeners::gmm` exposes linear GMM
(`GmmResult`) taking outcome and instrument tables separately, with intercept
flags and J-statistic/overidentification metadata in fit/extras.

`greeners::midas`, `greeners::tvp`, `greeners::setar`, `greeners::modwt`,
`greeners::copula`, `greeners::nardl`, `greeners::dcc_garch`,
`greeners::msvar`, `greeners::favar`, `greeners::johansen_break`,
`greeners::tvp_var`, `greeners::qvar`, `greeners::tvar`, `greeners::bvar`,
`greeners::tvcopula`, `greeners::sv` and `greeners::hawkes` expose the
remaining micro time-series estimators. Their coefficient/regime/volatility
tables, 3-D tensor lists and fit metadata travel in generic plugin models.

`greeners::autoreg`, `greeners::ardl`, `greeners::ets` (`ets`/`ses`/`hwes`),
`greeners::decompose`, `greeners::stl`, `greeners::mstl` and `greeners::ucm`
expose the first time-series batch. Forecast/decomposition components (level,
trend, seasonal, residual, observed, MSTL indexed seasonal components) travel
as model extras; prediction reads them for `fitted`/`residuals`/`trend`/
`seasonal`/`level`/`seasonalN` kinds, and tidy/glance/esttab labels preserve
`AutoReg`, `ARDL`, `ETS`, `Decomp`, `MSTL` and `UCM` behavior.

`greeners::markov` (`markov`), `greeners::msauto` (`msauto`),
`greeners::varma` (`varma`) and `greeners::locallevel` (used by `kalman`
`model="ll"`) expose regime-switching and VARMA/state-space models. Transition/
probability matrices and regime parameters travel as tables/dicts; prediction
reads regime probabilities from extras (`regime`, `regimeN`), while VARMA
remains print/diagnostic-only.

`greeners::kmeans`, `greeners::dbscan`, `greeners::gmm_clust`, `greeners::kde`
and `greeners::isotonic` expose clustering, density and isotonic estimators
with labels/centroids/responsibilities/support/density/block arrays in model
extras and fit metadata for `glance()` and DAP expansion.

Panel bootstrap/specification/diagnostic helpers (`bootse`, `bootstrap` pairs,
`gqtest`, `bphet`, `bptest`, `bplm`, `wooldridge`, `pesaran`, `mundlak`,
`abtest`, `ftest_fe`, `lrtest`, `akaike_weights`, `hausman_robust`,
`ftest_robust`) delegate their numeric work to a `panel_diag` peer operation on
`GreenersPlugin`, receiving arrays/matrices/ids and unpacking neutral dict
results while the host keeps display formatting.

`GreenersPlugin` also exposes peer operations for host helpers that are not
builtins: `stats_helper` (t-tests, ANOVA/MANOVA, collinearity, KDE), `ts_diag`
(time-series diagnostics, normality/moment tests, proportions,
multipletests), `micro_diag` (IV/binary/influence diagnostics), `margins_peer`
(AME for logit/probit/count models) and `state_space` (Kalman LLT). The host
keeps all display formatting and model/DataFrame assembly, passing neutral
arrays/matrices and unpacking dict results. Column transforms, scalar math and
regex helpers live in the neutral core (`helpers/transforms.rs`) and therefore
work even when no plugin is registered. The plugin handlers are split
internally by domain (`micro_models`, `panel_models`, `timeseries_models`,
`cross_section`, `ml_models`, `peer_helpers`); `lib.rs` contains only the
`Plugin` implementation, dispatch and shared helpers.

Core no longer contains direct Greeners calls, a direct Greeners dependency,
a global `[patch.crates-io]` override or Greeners-branded feature flags: its
features are neutral capabilities (`ols`, `glm`, `panel`, `timeseries`,
`bayesian`, `causal`, `ml`, `spatial`, `survival`, `imputation`,
`diagnostics`), and `hay-greeners` depends on its pinned Greeners revision
directly.

`greeners::sur`, `greeners::threesl` and `greeners::dfm` expose system and
dynamic-factor models; equation tables are packaged by the host into neutral
tables, while flattened/system-R² views, equation name metadata and DFM factor
series travel through generic plugin models (DFM factor prediction reads the
factor extras).

`greeners::mice_chained`, `greeners::reg_path`, `greeners::qrf_inf`,
`greeners::tsne`, `greeners::umap`, `greeners::biplot`, `greeners::pca` and
`greeners::factor` expose imputation, regularization paths, quantile-forest
inference and dimension-reduction estimators; scores/loadings/embeddings and
path/importance tables travel in generic plugin models, and PCA prediction
reads score columns from model extras.

`greeners::lstm`, `greeners::causalforest`, `greeners::grf`,
`greeners::conformal`, `greeners::transformer`, `greeners::dr_learner`,
`greeners::tmle` and `greeners::orf` expose the sequence/causal-ML batch;
prediction/forecast/CATE/propensity/EIF arrays, importance tables and fit
metadata travel in generic plugin models.

`greeners::rf`, `greeners::gbm`, `greeners::mlp`, `greeners::qrf` and
`greeners::xgboost` expose the first ML tree/neural batch. Fitted/OOB series,
quantile prediction tables, feature-importance tables and fit metadata travel
in generic plugin models.

`greeners::bart` (`bart`), `greeners::gp` (`gp`), `greeners::hclust`
(`hclust`), `greeners::spectral` (`spectral`, experimental), `greeners::lowess`
(`lowess`) and `greeners::mice` (`mice`) expose the remaining ML/nonparametric
and imputation estimators. Fitted/SD series, variable-inclusion/merge tables,
spectral matrices, LOWESS smoothed/residual series and MICE imputed datasets
travel in model fields/extras; LOWESS prediction supports `smoothed`/
`residuals`.

`greeners::rd`, `greeners::fuzzy_rd`, `greeners::psm`, `greeners::synth`,
`greeners::did`, `greeners::km` and `greeners::cox` expose causal and survival
estimators. Balance/weight/component tables and survival curves travel in model
extras; Cox prediction supports `loghr`/`xb` and `hr`/`hazard`, and KM/PSM
retain their special tidy layouts through generic model handling.

`greeners::rolling` (`rolling`) and `greeners::recursive` (`recursive`) expose
rolling and recursive least squares. Coefficient histories and R² history or
CUSUM series travel in extras; rolling tidy keeps the long `(date, term)`
layout, and prediction exposes rolling residuals and recursive residuals/CUSUM.

`greeners::var`, `greeners::vecm` and `greeners::svar` expose multivariate
time-series models (`VarResult`, `VecmResult`, `SVarResult`). Reduced-form VAR
coefficients, residual covariance, VECM alpha/beta/gamma matrices and
eigenvalues, and SVAR A/B matrices travel as generic model fields/extras;
`irf`/`fevd` and `sirf`/`sfevd` call plugin tensor helpers that return the
`steps × k × k` tensor and variable metadata, preserving the host tables.
`greeners::arima` (`arima`) and `greeners::sarima` (`sarima`) expose ARIMA /
SARIMA models (`ArimaResult`). Coefficient names, inference arrays, residuals
and fit metadata (`sigma2`, `aic`, `bic`, `log_lik`, order and seasonal order)
populate the generic model; `forecast` delegates to the plugin forecast helper
so prediction retains the original/differenced series state. Internal
`_`-prefixed extras are hidden from model field expansion and DAP.
`greeners::garch`, `greeners::egarch` and `greeners::gjrgarch` expose
GARCH-family volatility models (`GarchResult`). Conditional variance and
standardized residual series travel in extras; `forecast_vol` calls the
plugin forecast helper, and residual-based commands (`ljungbox`, `jb`,
`archtest`, `acf`, `pacf`, `diagnostics`) read the standardized residuals
through the generic model view.
`greeners::lpdid` (`lpdid`) exposes local-projections difference-in-differences.
The event-study and scalar coefficient tables travel in extras
(`event_coefficients`, `scalar_coefficients`) together with the metadata `fit`
dict, while the horizon estimates also populate the generic coefficient table.

## Opaque objects

For domains whose structures are not naturally scalars, tables or models
(meshes, sparse matrices, solver states, CAD documents, ...), a plugin can
return a `PluginObject` handle:

```rust
use hay_plugin_api::{PluginObject, PluginValue};

let object = PluginObject::new("mesh", std::sync::Mutex::new(mesh));
Ok(PluginValue::Object(object))
```

The host stores the handle and passes it unchanged to later plugin calls; only
the plugin downcasts its payload with `PluginObject::downcast_ref::<T>()`. The
payload must be `Send + Sync`, and shared handles use `Arc` semantics (use
interior mutability for mutable state). Opaque objects are in-process only;
external C ABI/WASM plugins cannot exchange them.

## Bundled host plugins

The bundled hosts (`hay`, `hay-run`, `hay-server`, `hay-kernel`) register
`GreenersPlugin` under `greeners`, `FrenchrsPlugin` under `frenchrs`,
`MlPlugin` under `ml`, `OptimPlugin` under `optim`, `GraphPlugin` under
`graph`, `GeoPlugin` under `geo` and `NumPlugin` under `num` at startup.
Embedding hosts using `Session::new()` /
`Interpreter::new()` choose whether to call `register_plugin` themselves.

## Global builtin bindings

A plugin may back a top-level Hayashi builtin through `Plugin::builtins`:

```rust
use hay_plugin_api::{Plugin, PluginBuiltin, PluginValue};

impl Plugin for MyPlugin {
    fn builtins(&self) -> &'static [PluginBuiltin] {
        &[PluginBuiltin {
            name: "fmb",
            function: "fmb",
        }]
    }
    // ...
}
```

The host routes the global `fmb(...)` builtin to the registered plugin
function while still owning language-level formula materialization. The host
passes a neutral table plus column names; the plugin performs estimation.
Conflicting bindings from two different namespaces are rejected at
registration, and unregistering the plugin removes the binding (builtins that
require a plugin then return an explicit error).
## Core data boundary

Core runtime tables and formulas use the neutral `hay-data` crate
(`hay_data::DataFrame`, `hay_data::Column`, `hay_data::Formula`) instead of
Greeners types. Plugin adapters convert between `hay_data` tables and
`PluginTable` directly inside the plugin layer; there is no core
`greeners_bridge` adapter anymore, and `scripts/check_core_neutrality.sh`
rejects direct Greeners data/formula references in core code.

`GreenersPlugin` binds `fmb`, `ols`, `iv`, `logit`, `probit`, `wls`, `qreg`,
`fe`, `re`, `gee`, `xtlogit`, `xtprobit`, `xtpoisson`, `xtgee`, `glm`, `gam`,
`poisson`, `nbreg`, `ologit`, `oprobit`, `mlogit`, `zip`, `zinb`, `rlm`,
`betareg`, `glsar`, `tobit`, `heckman`, `mixed`, `be`, `pcse`, `xtgls`,
`feiv`, `ab`, `sysgmm`, `pthresh`, `clogit`, `cpoisson`, `cmnlogit`, `gmm`, `autoreg`, `ardl`, `ets`, `decompose`,
`stl`, `mstl`, `ucm`, `markov`, `msauto`, `varma`, `locallevel`, `kmeans`, `dbscan`, `gmm_clust`,
`kde`, `isotonic`, `bart`, `gp`, `hclust`, `spectral`, `lowess`, `mice`,
`rd`, `fuzzy_rd`, `psm`, `synth`, `did`, `km`, `cox`, `lpdid`, `rolling`,
`recursive`, `garch`, `egarch`, `gjrgarch`, `arima`, `sarima`, `var`,
`vecm`, `svar`, `panel_tobit`, `panel_heckman`, `panel_qreg`, `pstr`, `pvar`,
`fmols`, `fcoef`, `mfvar`, `fapanel`, `midas`, `tvp`, `setar`, `modwt`,
`copula`, `nardl`, `dcc_garch`, `msvar`, `favar`, `johansen_break`, `tvp_var`,
`qvar`, `tvar`, `bvar`, `tvcopula`, `sv`, `hawkes`, `spatial_panel_sar`,
`spatial_panel_sem`, `spatial_durbin`, `spatial_durbin_error`, `spatial_sar`,
`spatial_sem`, `sfa_production`, `sfa_cost`, `bayes_sfa_production`,
`bayes_sfa_cost`, `bayes_lm`, `eventstudy`, `double_ml`, `synthdid`, `cuped`,
`dml_crossfit`, `bsc`, `causal_impact`, `nls_exp`, `nls_power`, `nls_logistic`,
`nls_cobb_douglas`, `nls_ces`, `cancorr`, `summarize_w`, `hpfilter`,
`bkfilter`, `cffilter`, `adf`, `kpss`, `pp`, `za`, `granger`, `engle_granger`,
`johansen`, `rf`, `gbm`, `mlp`, `qrf`, `xgboost`, `lstm`, `causalforest`,
`grf`, `conformal`, `transformer`, `dr_learner`, `tmle`, `orf`,
`mice_chained`, `reg_path`, `qrf_inf`, `tsne`, `umap`, `biplot`, `pca`,
`factor`, `sur`, `threesl` and `dfm` in this way, so registering it makes the corresponding
namespace calls and top-level builtins use the in-process plugin. Top-level
OLS, IV, binary, WLS, quantile, panel, GEE, GLM, GAM and count builtins return
generic plugin models directly; there are no core fallbacks, so embedding
hosts that use `Session::new()`/`Interpreter::new()` must register
`GreenersPlugin` to make those builtins available. Post-estimation and
diagnostics consume the models through `ModelView`/`OlsView`/`BinaryView`.

`PluginModel.design_matrix` carries X in term order for diagnostics and
post-estimation (and is exposed as `ModelView.x` on the host). `OlsView`
rebuilds Wald/t/F tests and delta-method `nlcom` from `ModelView` (parameters,
standard errors, sigma, residual df and design matrix), so these commands do
not require a concrete Greeners result type.

## Project kernels

For project-scale workloads the first-party plugins expose compiled Rust
kernels instead of requiring interpreted loops in Hayashi scripts:

- `greeners::rolling_covariance(data, window_start, window_len, lambda=0.94, annualization=252.0)`
  returns `sample` and `ewma` covariance matrices (list of numeric columns).
- `GreenersPlugin` peer operation `predict` (`binary`, `ordered`, `beta`,
  `zero_inflated`, `cox`) evaluates model-specific prediction formulas from
  neutral design matrices and model extras and returns a numeric `values`
  array; the host only builds the design matrices and inserts columns.
- `GreenersPlugin` peer operation `margins_peer` `ame_ordered` computes
  category-specific probability marginal effects for ordered logit/probit
  models from slope coefficients, thresholds and the evaluation matrix.
- `GreenersPlugin` peer operations `margins_peer` `ame_logit_mle` and
  `ame_probit_mle` compute the observed-information covariance and marginal
  effects (with `at=` evaluation matrices) for logit/probit models inside the
  plugin; the host only formats the returned table.
- `GreenersPlugin` peer operation `micro_diag` op `weak_iv` performs the
  first-stage partial F tests and Cragg-Donald Wald F from neutral matrices;
  the host keeps formula parsing, Stock-Yogo table and display formatting.
- `GreenersPlugin` peer operation `ols_inference` (`t_test`, `f_test`,
  `wald_test`, `delta`) performs OLS homoskedastic covariance and Wald/t/F/
  delta-method inference using neutral arrays; the core `OlsView` only exposes
  model data and formatting.
- `frenchrs::rolling_capm_expected_returns(data, benchmark, risk_free, window_start, window_len, rf_form, erp, mode)`
  returns rolling expected returns (`mode="capm"` or `"historical"`).
- `frenchrs::walk_forward_markowitz(...)` executes the complete walk-forward
  Markowitz loop (CAPM expectations, sample/EWMA covariance, cardinality
  pruning, drift, turnover, costs and risk summary) and returns neutral
  `performance`, `summary`, `weights_history`, `rebalance_log`,
  `latest_weights` tables plus a text report.

All accept neutral numeric columns/tables and return neutral lists/tables
without C ABI/JSON boundaries.

## Library kernels

Generic project primitives live in the domain libraries, not in the plugin
or project JSON:

- Greeners: `greeners::covariance::CovarianceEstimator` — sample/EWMA
  covariance and correlation, windowed and rolling, over observations×assets
  panels.
- Frenchrs: `frenchrs::RollingCAPM` — windowed/rolling CAPM betas and expected
  returns; `frenchrs::PortfolioMechanics` — weight drift (log/simple returns),
  turnover and transaction costs.

`hay-greeners` and `hay-frenchrs` only adapt neutral Hayashi tables/values to
these Rust APIs. Higher-level orchestration such as a specific walk-forward
Markowitz workflow remains a plugin/example composition rather than a Frenchrs
library API.

## Host packaging

`hayashi-lang` is the core library: lexer/parser/runtime, neutral data types,
DAP/server/session APIs and the plugin registry. It has no dependency on
Greeners, Frenchrs, `hay-greeners`, `hay-frenchrs`, `hay-ml`, `hay-optim`,
`hay-graphs`, `hay-geo` or `hay-num`. The official Hayashi product binaries
live in `apps/hay` (`hay-cli`) and assemble the single binary by depending on
`hayashi-lang` plus `hay-greeners`, `hay-frenchrs`, `hay-ml`, `hay-optim`,
`hay-graphs`, `hay-geo` and `hay-num`, registering them at startup.

A third-party host can use the core directly with its own built-in plugin:

```toml
[dependencies]
hayashi-lang = { version = "0.3.0-dev", default-features = false }
my-sim-plugin = { path = "../my-sim-plugin" }
```

```rust
let mut session = hayashi_lang::lang::host_api::Session::new();
session.register_plugin("sim", Box::new(my_sim_plugin::SimPlugin::new()))?;
```

No Greeners/Frenchrs crates are pulled into that build. New plugins should use
their own namespace (`sim::...`); Greeners is the historical exception that
also binds global builtins.

## Formal contracts

`hay_plugin_api::contracts` is the single source of truth for the boundary
between the host and first-party plugins:

- `PEER_RECORD_SPECS` declares every peer helper operation (`stats_helper`,
  `ts_diag`, `micro_diag`, `margins_peer`, `state_space`, `panel_diag`) with
  either an exact record field set or the raw numeric-array shape used by
  ACF/PACF. The host validates responses in `call_greeners_helper` and
  `call_panel_helper`, so missing/extra keys or wrong shapes fail explicitly.
- `MODEL_EXTRA_SCHEMAS` declares the host-visible extras per model family
  (`OlsResult`, `BinaryResult`, `OrderedResult`, `GarchResult`, `VarResult`,
  `MarkovSwitchingResult`, `PcaResult`, `FactorResult`, `DFMResult`,
  rolling/recursive, etc.) with field types and required/optional status.
  `plugin_model_to_value` checks them when a plugin model crosses the host
  boundary. Plugin-private extras not read by the host stay allowed.
- Transcript-compatible transport remains `PluginValue::Dict` for API v2, but
  keys/types are no longer informal: both sides share the compiled schema.

## Named options

Plugins receive named call options through `Plugin::call_with_options`
(`BTreeMap<String, PluginValue>`). Hayashi evaluates named arguments and
passes them alongside positional arguments; external C ABI/WASM plugins keep
the positional-only fallback.

```hayashi
greeners::ols(df, "y", ["x1", "x2"], cov="HC1")
greeners::fmb(df, "y", ["x"], time="t", nw=0)
frenchrs::capm(asset, market, rf, cov="HC1")
frenchrs::markowitz_max_sharpe(mu, cov, rf, max_weight=0.7)
frenchrs::portfolio_risk(returns, rf, 252.0, confidence_level=0.95)
```

Options are validated per function; unknown option names return a plugin
error. Constraint options for Markowitz accept `lower_bounds`/`lower`,
`upper_bounds`/`upper`, `budget`, `min_weight`, `max_weight`; `prune_cardinality`
accepts `max_positions` and `tracking_error_target`/`te_target`.

## Design rules

- Plugin crates depend on `hay-plugin-api`, not on `hayashi-lang`.
- In-process plugins implement `Send`. `Plugin::clone_box` opts into worker
  copies used by `parallel for`; uncloneable plugins are not propagated to
  worker interpreters.
- The host owns all conversions; plugins never see Hayashi `Value` or Greeners
  `DataFrame`/result structs.
- Large numeric data uses Arrow arrays/tables (no JSON per element on the
  in-process path).
- Bump `PLUGIN_API_VERSION` on any breaking change to the contract.
