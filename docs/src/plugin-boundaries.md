# Plugin Boundaries and Contribution Policy

Hayashi 0.3 is designed as a small, neutral host runtime with independent
domain plugins. The first-party `ml` and `optim` plugins provide a practical
baseline for education, exploratory research and small-to-medium professional
work, but they are deliberately **not** intended to exhaust the fields of
machine learning or operations research.

New capabilities belong in independent plugins or optional backends. This
keeps the core auditable, the default binary portable, and the surface area
maintainable as the ecosystem grows.

## Core boundary

`hayashi-lang` is the neutral core. It must not learn domain concepts such as
models, solvers, estimators, criteria, optimisers or financial instruments.

Core code owns only generic host concerns:

- lexer, parser, runtime and standard language builtins;
- neutral values and tables (`hay-data`, `hay-plugin-api`);
- plugin registration, namespaces, lexical `using namespace`, aliases and
  metadata;
- session/server/DAP/REPL infrastructure and output capture.

A change belongs in the core only if it is generic to every plugin. If it
requires the core to know what a regression, a tree, a solver or a constraint
is, it belongs in a plugin instead.

`hay-plugin-api` v2 is the stable boundary between the host and domain code.
Breaking changes to the contract require a deliberate API version bump and a
migration path.

## First-party plugin scope

First-party plugins are curated reference integrations, not attempts to clone
scikit-learn, OR-Tools or a full numerical computing stack. The current
baseline is:

- `greeners` — econometric estimators and diagnostics;
- `frenchrs` — asset pricing and portfolio analysis;
- `ml` — local classical ML: deterministic text embeddings, scaling, metrics,
  MLP, KNN, decision trees and random forests, with neutral model
  export/import;
- `optim` — operations research: LP/MILP, QP/SOCP, transport and network
  flows, assignment/matching, packing/cutting, TSP/VRP, CPM/flow-shop/
  job-shop/RCPSP, TOPSIS and CVaR;
- `graph` — graph analytics: centrality, PageRank, components, Leiden
  communities, spanning forests, paths/distances, cycles, cuts, biconnected
  components, cliques, isomorphism, coloring and topological sorting;
- `geo` — geospatial analytics: WKT/GeoJSON/WKB geometry interchange,
  measures, spatial predicates, buffers/hulls/overlays, rstar point queries
  and H3 hexagonal indexing;
- `num` — numerical linear algebra and ODE/DAE solvers: solve/lstsq,
  factorisations (LU/QR/Cholesky/SVD/eigen), matrix exponentials and vector
  helpers, plus explicit RK/Dopri, stiff implicit BDF/TR-BDF2/ESDIRK and
  differential-algebraic integration.

A healthy working ceiling is roughly 25–30 public functions per plugin. The
existing `ml` and `optim` plugins are already near that ceiling. Further
growth should prefer:

1. replacing or refining an existing function;
2. adding a capability only for a recurring, documented user need;
3. splitting a new domain into its own plugin;
4. exposing a specialised backend behind an optional feature.

## Default build and dependency rules

The default first-party build must remain:

- **pure Rust** for every default dependency;
- **offline** — no network, filesystem or model download in domain plugins by
  default;
- **WASM-compatible** for the default plugin set;
- **static-link friendly** — no C/C++/Fortran build scripts, BLAS/LAPACK,
  CUDA or external solver processes;
- **one binary + hash** as the distribution and audit unit.

Specialised backends such as HiGHS, SCIP, CBC, native LAPACK or GPU runtimes
may be added only as explicit optional plugins or feature flags. They must not
change the default dependency tree, binary size or security model. Plugins
whose native feature requires C/C++ toolchains (for example Clarabel's SDP
support) stay outside the pure-Rust default.

Dynamic `.so`/`.wasm` loading remains an outer-boundary extension mechanism; it
is not the security contract for bundled functionality.

## Extending the ecosystem

Third-party and new first-party plugins are welcome in separate crates. A new
plugin should:

1. depend on `hay-plugin-api` (and neutral Arrow/data crates as needed), not
   on `hayashi-lang` internals, Greeners or Frenchrs;
2. use a unique namespace and expose functions through `Plugin::call` /
   `call_with_options`;
3. avoid global builtin bindings unless there is a strong compatibility
   reason (Greeners is the historical exception);
4. validate inputs and return clear errors instead of panicking;
5. document exact vs heuristic behaviour, scale limits and numerical
   assumptions;
6. include unit/integration tests and, where relevant, property or benchmark
   tests;
7. keep the default build pure Rust and offline.

Good areas for independent plugins include:

- `hay-sim` — discrete-event simulation, queueing, Markov chains, Monte Carlo;
- `hay-llm` — local model runtime with weights outside the default binary;
- forecasting/time-series extensions beyond the current core/Greeners set;
- graph algorithms and network analysis beyond `optim`'s core;
- optional solver adapters behind feature flags (`highs`, `scip`, etc.);
- domain-specific libraries (energy, logistics, health, public policy).

Plugin authors choose their own dependencies. The project does not prescribe
crates to users; it only requires that default first-party code satisfies the
boundary rules above.

## When to say no

A contribution or feature request should be refused, or redirected to a
separate plugin/feature, when it:

- adds domain knowledge to the core;
- makes a native toolchain, BLAS/LAPACK, GPU or solver subprocess a default
  requirement;
- grows the default binary or build time disproportionately for a niche use;
- duplicates an existing function with overlapping semantics;
- wraps a dependency only because the dependency happens to have the function,
  without a concrete user workflow;
- cannot be documented and tested within the contributor's maintenance budget;
- requires an unstable/abandoned crate in the default plugin set.

## Quality hardening for the current scope

Before expanding breadth, the most valuable work is depth:

- benchmark suites on public small/medium instances for `optim`;
- property and invariant tests for heuristics (feasibility, capacity, precedence,
  permutation validity, cost consistency);
- numerical edge-case tests for LP/MILP/QP/SOCP and ML training/prediction;
- explicit documentation of exact algorithms versus heuristics and their
  scale limits;
- reproducible examples and performance/size budgets for the default binary.

## Current status

The first-party `ml`, `optim`, `graph`, `geo` and `num` plugins are
intentionally frozen at their current surface for now. Further work should
focus on quality, documentation, benchmarks and optional backends; new domains
should arrive as independent plugins. See also:

- [Plugin API v2](./plugin-api-v2.md);
- [Trust Model](./trust-model.md);
- `crates/hay-plugin-api`, `crates/hay-ml`, `crates/hay-optim`,
  `crates/hay-graphs`, `crates/hay-geo`, `crates/hay-num`;
- `scripts/check_core_neutrality.sh`.
