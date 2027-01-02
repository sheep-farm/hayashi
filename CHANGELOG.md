# Changelog

All notable changes to Hayashi are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/).

## [Unreleased]

### Added

- **Local ML plugin (`hay-ml`):** new first-party in-process plugin registered
  as `ml` in `hay`, `hay-run`, `hay-server` and `hay-kernel`. It provides
  offline, deterministic pure-Rust primitives without network, filesystem or
  model weights: text embeddings (`ml::embed`, `ml::embed_table`,
  `ml::tokenize`, `ml::cosine`) and a tiny MLP trainer/predictor
  (`ml::mlp_train`, `ml::mlp_predict`) for regression or binary
  classification. The model weights round-trip through `PluginModel` extras
  and `glance()` reports fit metrics. `ml::knn_train`, `ml::knn_predict` and
  `ml::knn_info` add k-nearest-neighbours models backed by the crates.io
  `smartcore` crate through an opaque `PluginObject` handle, proving a
  first-party built-in plugin can wrap a third-party Rust AI library without
  leaking its types into the core or `hay-plugin-api`.
- **Operations research plugin (`hay-optim`):** new first-party in-process
  plugin registered as `optim` in `hay`, `hay-run`, `hay-server` and
  `hay-kernel`, with pure-Rust dependencies only (`microlp`, `clarabel`,
  `petgraph`). It provides `optim::lp` and `optim::milp` (bounds, constraint
  operators, duals, reduced costs, slacks, time/MIP/node limits),
  `optim::qp` (convex conic QP via Clarabel), `optim::transport`,
  `optim::knapsack`, `optim::assignment` (Hungarian), `optim::max_flow`
  (Dinic), `optim::shortest_path`, `optim::cpm` (PERT/CPM critical path) and
  `optim::info`. It performs no network access, filesystem access or external
  solver invocation.
- **Expanded local ML plugin (`hay-ml`):** adds standardisation helpers
  (`ml::standardize`/`ml::scale`, `ml::scaler_fit`, `ml::scaler_apply`),
  classification/regression metrics (`ml::metrics`), KNN feature scaling,
  automatic multiclass label detection, `ml::knn_score`, neutral
  `ml::knn_export`/`ml::knn_import` round-tripping, `ml::mlp_info`,
  `ml::info`, and smartcore decision trees/random forests
  (`ml::tree_train`/`tree_predict`/`tree_info`,
  `ml::forest_train`/`forest_predict`/`forest_info`).
- **Expanded operations research plugin (`hay-optim`):** adds
  `optim::iis` (irreducible infeasible subset), `optim::min_cost_flow`,
  `optim::min_cut`, bipartite `optim::matching`, `optim::tsp` (Held-Karp
  exact / nearest-neighbour+2-opt), `optim::bin_packing` (first-fit
  decreasing), `optim::flow_shop` (Johnson exact for two machines / NEH),
  per-route `transport` capacities, LP/MILP SOS1/SOS2 and solver tolerance
  controls, and LP result diagnostics (`binding_constraints`, active bounds).
- **Further ML/OR expansion:** `ml::tree_export`/`tree_import` and
  `ml::forest_export`/`forest_import` complete neutral model round-tripping;
  `hay-optim` adds `optim::topsis`, `optim::vrp` (Clarke-Wright savings),
  `optim::job_shop`, `optim::rcpsp` (serial SGS), `optim::cutting_stock`,
  `optim::cvar` (Rockafellar-Uryasev minimum-CVaR LP), `optim::socp`
  (Clarabel zero/nonnegative/second-order cones), and
  `optim::matching(..., general=true)` via petgraph maximum matching.
- **Graph analytics plugin (`hay-graphs`):** new independent first-party
  plugin registered as `graph` in `hay`, `hay-run`, `hay-server` and
  `hay-kernel`. Pure-Rust dependencies (`petgraph`, `rustworkx-core`,
  `leiden-rs`). It provides `graph::centrality` (degree, closeness,
  betweenness, eigenvector), `graph::pagerank` (petgraph), `graph::components`
  (connected/weak/strong), `graph::communities` (Leiden modularity/CPM/
  RBConfiguration/RBER), `graph::spanning_tree`, `graph::transitivity`,
  `graph::topological_sort` and `graph::info`, with no network or filesystem
  access. Extended with `graph::shortest_paths`, `graph::distances`,
  `graph::k_shortest_path`, `graph::cycles`, `graph::bridges`,
  `graph::articulation_points`, `graph::min_cut`, `graph::core_number`,
  `graph::biconnected`, `graph::maximal_cliques`, `graph::isomorphic`,
  `graph::coloring` and `graph::bipartite`.
- **Geospatial analytics plugin (`hay-geo`):** new independent first-party
  plugin registered as `geo` in `hay`, `hay-run`, `hay-server` and
  `hay-kernel`. Pure-Rust dependencies (`geo`, `geo-traits`, `rstar`,
  `geojson`, `wkt`, `wkb`, `h3o`). It provides WKT/GeoJSON/WKB parsing and
  conversion (`geo::parse`, `geo::convert`), measures and predicates
  (`geo::area`, `geo::length`, `geo::distance`, `geo::centroid`, `geo::bbox`,
  `geo::predicate`, `geo::closest_point`, `geo::interpolate`, `geo::bearing`,
  `geo::destination`), geometry operations (`geo::buffer`, `geo::convex_hull`,
  `geo::simplify`, `geo::overlay`), rstar point-table queries (`geo::nearest`,
  `geo::radius_search`, `geo::bbox_query`) and H3 indexing (`geo::h3_index`,
  `geo::h3_cell`, `geo::h3_neighbors`, `geo::h3_ring`, `geo::h3_path`,
  `geo::h3_parent`, `geo::h3_children`, `geo::h3_polygon`, plus `geo::info`),
  with no network or filesystem access.
- **Numerical linear algebra and ODE plugin (`hay-num`):** new independent
  first-party in-process plugin registered as `num` in `hay`, `hay-run`,
  `hay-server` and `hay-kernel`. Pure-Rust dependencies (`nalgebra`, `faer`,
  `diffsol`, `ode_solvers`, `meval`), no network or filesystem access. It
  provides dense linear algebra (`solve` with nalgebra/faer backends, `lstsq`,
  `inverse`, `det`, `lu`, `qr`, `cholesky`, `svd`, symmetric `eigen`, `pinv`,
  `rank`, `cond`, `matrix_exp`, `matmul`, `dot`, `norm`, `transpose`, `trace`,
  `outer`, `diag`) and ODE/DAE integration (`ode` with expression right-hand
  sides and explicit `rk4`/`dopri5`/`dop853` or implicit
  `tsit45`/`trbdf2`/`esdirk34`/`bdf` methods, `ode_linear`, `ode_dae`), plus
  `info`.
- **Host API capture lock:** concurrent `Session::run` calls in one process no
  longer lose captured stdout/stderr output; the process-wide descriptor
  redirect is serialized, and the `data_generate` smoke test is active again.
- **`using namespace` for plugin namespaces:** scripts can add
  `using namespace <ns>` to enable unqualified calls like `capm(...)` for a
  registered plugin namespace, with lexical scoping, local/global builtin
  precedence, clear unknown-namespace errors and explicit ambiguity detection.


- **Plugin API v2 (architecture 0.3.0-dev):** new neutral `hay-plugin-api`
  crate (`PLUGIN_API_VERSION = 2`) for in-process Rust plugins. The contract
  exposes scalar/list/dict values, Arrow-backed arrays/tables and generic
  models without depending on Hayashi, Greeners or Frenchrs result types.
  Hosts register plugins with `Interpreter::register_plugin` /
  `Session::register_plugin`; scripts import registered namespaces with
  `import("namespace")` (and optional `as=`). Plugin metadata and API version
  are checked at registration. Native `.so` plugins may export
  `plugin_api_version()` (legacy plugins without it remain ABI v1).
- `tests/plugin_api_v2.rs` covers in-process registration, aliasing, tables,
  Arrow/list values, generic models (`tidy`/`glance`/field access), metadata
  and error propagation.
- `docs/src/plugin-api-v2.md` documents the new contract.
- **Generic model access builtins:** `coef(model, term)` and
  `se(model, term)` extract a single coefficient/standard error from any model
  exposing `ModelView` (including in-process plugin models) or from `tidy()`
  DataFrames/dicts. Dedicated model wrappers (`OlsModel`, `BinaryModel`, PCA,
  Factor, DFM, SUR, 3SLS, Penalized) now expose `to_model_view()` uniformly.
- **List ordering builtins:** `order(list [, descending=true])` and its alias
  `argsort(list)` return stable sorting indices for lists and Series. Supports
  `descending`/`decreasing`/`desc` options.
- **First-party in-process plugin (`crates/hay-frenchrs`):** `FrenchrsPlugin`
  implements `hay-plugin-api` v2 without depending on Hayashi internals. It
  exposes CAPM (generic model), Markowitz min-variance/max-Sharpe/target-return/
  efficient frontier, cardinality pruning, portfolio risk metrics and risk
  contributions through neutral values/Arrow tables. Integration tests in
  `tests/hay_frenchrs_plugin.rs` register the plugin and exercise the full
  Hayashi → plugin → Frenchrs path without native `.so`/JSON marshalling.

- **First-party in-process Greeners plugin slice (`crates/hay-greeners`):**
  `GreenersPlugin` implements `hay-plugin-api` v2 and exposes `ols` over
  neutral DataFrame/array inputs, returning a generic `PluginModel` with
  coefficients, standard errors, test statistics, p-values, confidence
  intervals, fit statistics, residuals and fitted values. Supports formula-free
  column selection, empty regressor list (all numeric columns except y), vector
  `y` + matrix/table `x` form, and `ols`/`nonrobust`/`HC1`-`HC4` covariance
  types. Integration tests register both first-party plugins in-process.

- **Greeners plugin Fama-MacBeth (`fmb`):** `greeners::fmb(table, y_col,
  x_cols, time_col [, nw_lags])` exposes Greeners Fama-MacBeth two-pass
  regressions as a generic `FamaMacBethResult` model with fit metadata
  (`n_periods`, `n_obs_total`, `nw_lags`).
- **Named plugin options:** `hay-plugin-api` and the in-process bridge pass
  named options (`cov="HC1"`, `time="t"`, `nw=0`, `max_weight=0.7`,
  `confidence_level=0.95`, Markowitz constraint keys) via
  `Plugin::call_with_options`; unknown options are rejected. Greeners and
  Frenchrs plugins validate and accept these options.
- **Global builtin bindings:** plugins declare top-level builtins via
  `Plugin::builtins` (`PluginBuiltin { name, function }`). `GreenersPlugin`
  binds `fmb` to the in-process Fama-MacBeth implementation; the host keeps
  formula materialization and falls back to the legacy path when no plugin is
  registered or after the plugin is unregistered. `PluginModel.display`
  separates the full rendered model table from the short `summary`.
- **Bundled first-party plugins in the hosts:** `hay`, `hay-run`,
  `hay-server` and `hay-kernel` register `GreenersPlugin` and `FrenchrsPlugin`
  in-process on startup, so `greeners::...`, `frenchrs::...` and the
  plugin-backed `fmb(...)` builtin work without installing `.so` packages.
- **Opaque plugin objects:** `PluginValue::Object(PluginObject)` adds
  in-process handles for domain structures beyond tables/models (meshes,
  sparse matrices, solver states). The host stores and returns handles
  unchanged; plugins downcast their own payloads.
- **Global `ols` runs through the Greeners plugin:** `GreenersPlugin` now
  supports named `intercept`, `terms`, `cluster`, `cluster2` and `nw` options,
  returns the design matrix in `PluginModel.design_matrix`, and binds the
  top-level `ols` builtin. The host keeps a transitional `OlsModel` view for
  existing post-estimation/downcast consumers while estimation runs in the
  plugin; the legacy path remains as fallback. Fixed residual/fitted
  truncation in the plugin model adapter.
- **Post-estimation decoupled from `OlsModel`:** added `OlsView`, which
  extracts the OLS surface (design matrix, residuals, parameters, sigma,
  residual df, fit statistics and covariance/inference labels) from
  `ModelView`. Diagnostics and post-estimation commands (`test`, `testparm`,
  `nlcom`, `lincom`, `esttab`, `predict`, `influence`, `leverage`, `cooks`,
  `vif`, `white`, `reset`, `bgodfrey`, `cusumtest`, `harveycollier`, `ic`,
  `akaike_weights`, `lrtest`, `ftest_robust`, `bootse`, `gqtest`, `bphet`,
  exports, etc.) now accept both plugin `GenericModel` and legacy `OlsModel`.
  The transitional `OlsModel` wrapper was removed: top-level `ols` returns
  the plugin model directly. The generic model adapter now exposes legacy
  fields (`coef`, `params`, `se`, `std_err`, `t`, `p`, `r_squared`, residuals
  and fitted Series) and in-sample `predict` support for transformed or
  categorical designs.
- **Removed `OlsModel` and dead Greeners value variants:** `Value::OlsResult`
  and `Value::BinaryResult` were dead variants and are gone. Legacy WLS now
  uses the same generic model shape as the plugin; top-level `ols` has no
  core fallback and requires `GreenersPlugin`. All OLS consumers (including
  DAP/tidy/glance/host JSON) use `ModelView`.
- **Plugin worker cloning:** the in-process `Plugin` contract is `Send` and
  exposes `clone_box`. `parallel for` clones cloneable plugins and copies the
  builtin routing table into worker interpreters, so plugin-backed builtins
  (`ols`, `fmb`) work inside parallel loops.
- **IV/2SLS plugin and generic IV model:** `greeners::iv` and the global
  `iv(...)` builtin now run through `GreenersPlugin` (named options
  `cov`, `intercept`, `instr_intercept`, `cluster`, `cluster2`, `nw`), with no
  core fallback. Removed the `Value::IvResult` variant; `diagnostics()` and
  post-estimation consume `IvResult` through `ModelView`. Weak-IV, Sargan and
  endogeneity formula-based tests continue to use Greeners directly.
- **Logit/probit plugin and generic binary model:** `greeners::logit`,
  `greeners::probit`, `logit(...)` and `probit(...)` now run through
  `GreenersPlugin` with named options `intercept`, `intercept_only` and
  `terms`. Removed the `BinaryModel` wrapper; added `BinaryView` over
  `ModelView` for margins, marginsplot, classification, ROC/AUC, Hosmer-Lemeshow
  and linktest. Binary metadata (`kind`, `y`, design matrix, fitted
  probabilities) travels through the neutral plugin model. Removed the unused
  formula-name helper (`model_meta`).
- **WLS plugin:** `greeners::wls` and global `wls(...)` now run through
  `GreenersPlugin` with `weights` plus the OLS covariance/cluster/Newey-West
  options; the core WLS fallback and the legacy result-to-generic helper were
  removed. OLS/WLS model construction is shared inside the plugin.
- **Quantile regression plugin:** `greeners::qreg` and global `qreg(...)`
  now run through `GreenersPlugin` (`tau`, `boot`, `intercept`,
  `intercept_only`, `terms`). Removed the `Value::QuantileResult` variant and
  its DAP/tidy/glance/esttab/predict special cases; models flow through
  `ModelView`, with `esttab` preserving the `QReg(τ=...)` label.
- **Panel FE/RE plugin:** `greeners::fe`, `greeners::re`, `fe(...)` and
  `re(...)` now run through `GreenersPlugin`. FE accepts covariance/cluster/
  Newey-West options; RE supports intercept terms. Removed the
  `Value::PanelResult` and `Value::ReResult` variants, their DAP/tidy/glance/
  plugin serialization arms, and the legacy `predict_panel_vals`/
  `predict_re_vals` special cases. Hausman tests, diagnostics, `ftest_robust`,
  `esttab` (`FE`/`RE` labels) and prediction consume generic `ModelView`.
- **GEE/panel-GLM and GLM plugins:** `gee`, `xtlogit`, `xtprobit`,
  `xtpoisson`, `xtgee` and `glm` now run through `GreenersPlugin`. Removed
  `Value::GeeResult` and `Value::GlmResult` plus their DAP/tidy/glance/plugin
  serialization/prediction special cases. GLM prediction kinds and residual
  arrays travel through plugin extras; `esttab` keeps the `GEE` and
  `GLM(Family)` labels.
- **Poisson/NegBin plugin:** `poisson`, `nbreg`/`negbin` and their
  `greeners::` namespace forms now run through `GreenersPlugin`. Removed
  `Value::PoissonResult` and `Value::NegBinResult`; margins use the generic
  `ModelView` design matrix and coefficient vector, prediction uses fitted
  counts from the plugin model, and `esttab` keeps `Poisson`/`NegBin` labels.
- **Dead model variants cleanup:** removed unused `Value::SurResult`,
  `Value::PcaResult`, `Value::FactorResult`, `Value::DFMResult`,
  `Value::ThreeSLSResult` and `Value::PenalizedResult` variants (those models
  are already stored as `Value::Model`) and their dead tidy/glance/DAP/plugin
  paths.
- **Ordered logit/probit plugin:** `ologit`/`oprobit` and their
  `greeners::` namespace forms now run through `GreenersPlugin`. Removed
  `Value::OrderedResult`; `margins()` and prediction consume the generic
  `ModelView` design matrix and extras (cutpoints, category count, model name),
  and thresholds appear as `_cutN` coefficients in `tidy()`.
- **Multinomial and zero-inflated plugins:** `mlogit`, `zip` and `zinb` plus
  their `greeners::` namespace forms now run through `GreenersPlugin`. Removed
  `Value::MNLogitResult` and `Value::ZeroInflatedResult`; `tidy()` keeps the
  `outcome` column for multinomial models via model extras, DAP/field access
  gains `category_*`/`count_coefficients`/`inflate_coefficients` tables, and
  ZIP/ZINB prediction reads count/inflate coefficients from extras.
- **Generic model JSON:** `GenericModel` (the generic `ModelView` adapter used
  by plugin-backed estimators) now implements `to_json()`, exposing model type,
  terms, coefficients, standard errors, test statistics, p-values, `n`, fit
  statistics and a `stats` map for plugin arguments and JSON inspection.
- **Robust, beta and GLS-AR plugins:** `rlm`, `betareg` and `glsar` plus their
  `greeners::` namespace forms now run through `GreenersPlugin`. Removed
  `Value::RlmResult`, `Value::BetaResult` and `Value::GlsarResult`; model
  views, tidy/glance, DAP, esttab labels and prediction use generic models,
  with beta link metadata and GLSAR residuals carried through the model view.
- **Neutral core data types:** added the `hay-data` crate with Hayashi-owned
  `DataFrame`, `Column`, `Formula`, `DataFrameBuilder` and inference types.
  `Value::DataFrame`, I/O, DAP helpers, host API, plugin adapters and formula
  materialization no longer use `greeners::DataFrame`/`Formula`; a temporary
  `greeners_bridge` converts only at the remaining legacy estimator boundaries.
  Added `scripts/check_core_neutrality.sh` to keep new core code off Greeners
  data types.
- **Tobit/Heckman plugins:** `tobit` and `heckman` now run through
  `GreenersPlugin`. Removed `Value::TobitResult` and `Value::HeckmanResult`;
  tidy/glance/DAP/prediction use generic plugin models, `esttab` keeps the
  `_sigma`/`_lambda` rows and Heckman selection coefficients travel as an
  extra model table.
- **MixedLM plugin:** `mixed`/`mixedlm` now runs through `GreenersPlugin`.
  Removed `Value::MixedResult`; fixed effects are the main coefficients,
  random effects travel as the `random_effects` extra table, and
  tidy/glance/DAP/prediction/ic/esttab use the generic model view.
- **Panel plugins:** `be`, `pcse`, `xtgls`, `feiv`, `ab`, `sysgmm` and
  `pthresh` now run through `GreenersPlugin`. Removed `Value::BetweenResult`,
  `Value::PcseResult`, `Value::PanelGlsResult`, `Value::FE2SLSResult`,
  `Value::AbResult`, `Value::SysGmmResult` and `Value::ThresholdResult`;
  design matrices and fit/diagnostic metadata travel through generic models,
  DAP/prediction use generic views, and `esttab` keeps the panel labels while
  panel threshold stays print-only.
- **Conditional-choice and GMM plugins:** `clogit`, `cpoisson`, `cmnlogit`
  and `gmm` now run through `GreenersPlugin`. Removed
  `Value::ConditionalResult` and `Value::GmmResult`; coefficient names, design
  matrices and J-test/overidentification/group metadata travel through generic
  models, DAP/esttab labels preserve the estimator names, and conditional
  models keep their explicit no-prediction guard.
- **First time-series plugin batch:** `autoreg`, `ardl`, `ets`, `decompose`,
  `stl`, `mstl` and `ucm` now run through `GreenersPlugin`. Removed
  `Value::AutoRegResult`, `Value::ArdlResult`, `Value::EtsResult`,
  `Value::DecompResult`, `Value::MstlResult` and `Value::UCResult`; residual/
  fitted series and decomposition/state components travel as model fields and
  extras, and prediction supports the same component kinds via generic guards.
- **Regime/VARMA/state-space plugins:** `markov`, `msauto`, `varma` and
  `locallevel` now run through `GreenersPlugin`. Removed `Value::MarkovResult`,
  `Value::MSARResult`, `Value::VarmaResult` and `Value::LocalLevelResult`;
  transition/probability matrices and filtered/smoothed states travel as
  model tables/extras, and regime prediction reads the extra probability
  columns.
- **ML clustering/density/isotonic plugins:** `kmeans`, `dbscan`, `gmm_clust`,
  `kde` and `isotonic` now run through `GreenersPlugin`. Removed
  `Value::KmeansResult`, `Value::DbscanResult`, `Value::GmmClusteringResult`,
  `Value::KdeResult` and `Value::IsotonicResult`; labels, centroids,
  covariances/responsibilities, support/density and isotonic blocks travel in
  model extras with generic fit metadata.
- **ML nonparametric/imputation plugins:** `bart`, `gp`, `hclust`, `spectral`,
  `lowess` and `mice` now run through `GreenersPlugin`. Removed
  `Value::BartResult`, `Value::GpResult`, `Value::HierarchicalResult`,
  `Value::SpectralResult`, `Value::LowessResult` and `Value::MiceResult`;
  fitted/uncertainty series, inclusion/merge/spectral tables, LOWESS components
  and imputed datasets travel in model fields/extras, with LOWESS prediction
  through the generic model guard.
- **Causal and survival plugins:** `rd`, `fuzzy_rd`, `psm`, `synth`, `did`,
  `km` and `cox` now run through `GreenersPlugin`. Removed `Value::RdResult`,
  `Value::PsmResult`, `Value::SynthResult`, `Value::DidResult`,
  `Value::KMResult` and `Value::CoxResult`; balance/weight/curve tables travel
  in extras, KM/PSM keep special tidy layouts, Cox prediction uses the generic
  model guard, and `synth` no longer needs the Greeners DataFrame bridge.
- **Rolling/recursive plugins:** `rolling` and `recursive` now run through
  `GreenersPlugin`. Removed `Value::RollingResult` and
  `Value::RecursiveLSResult`; coefficient histories, R² history and CUSUM
  series travel in extras, rolling keeps its long tidy layout, and prediction
  exposes rolling/recursive residuals and CUSUM/CUSUM-squares.
- **GAM plugin:** `gam` now runs through `GreenersPlugin`. Removed
  `Value::GamResult`; smooth basis construction, family/link handling and fit
  statistics live in the plugin, GCV/EDF fit stats stay available through the
  generic model path, and convergence status travels in extras.
- **Neutral core, no bridge:** `lpdid` now runs through `GreenersPlugin`, and
  the remaining pooled-OLS/FE diagnostics and Fama-MacBeth paths consume
  neutral tables/plugin models. Deleted `src/lang/greeners_bridge.rs`; core has
  no direct Greeners DataFrame/Formula conversion anymore.
- **GARCH plugin:** `garch`, `egarch` and `gjrgarch` now run through
  `GreenersPlugin`. Removed `Value::GarchResult`; conditional variance and
  standardized residuals travel in extras, forecast volatility and residual
  diagnostics use the generic model/plugin peer paths, and fit metadata stays
  available to `glance()`, `lrtest` and DAP.
- **ARIMA plugin:** `arima` and `sarima` now run through `GreenersPlugin`.
  Removed `Value::ArimaResult`; coefficient/inference data and residuals use
  the generic model, `forecast` calls a plugin peer helper retaining the
  original/differenced series state, and residual diagnostics read the model
  through `ModelView`.
- **VAR/VECM/SVAR plugin:** `var`, `vecm` and `svar` now run through
  `GreenersPlugin`. Removed `Value::VarResult`, `Value::VecmResult` and
  `Value::SVarResult`; coefficient/matrix metadata and fit stats travel in
  generic models/extras, while IRF/FEVD/SIRF/SFEVD reconstruct tensors from
  plugin peer helpers and diagnostics consume the neutral model view.
- **Micro-panel plugin batch:** `panel_tobit`, `panel_heckman`, `panel_qreg`,
  `pstr`, `pvar` and the experimental `fmols`, `fcoef`, `mfvar` and `fapanel`
  now run through `GreenersPlugin`, returning generic plugin models with
  coefficient/matrix extras and fit metadata instead of core-side Greeners
  calls and `ModelResult` packaging.
- **Micro time-series plugin batch:** `midas`, `tvp`, `setar`, `modwt`,
  `copula`, `nardl`, `dcc_garch`, `msvar`, `favar`, `johansen_break`,
  `tvp_var`, `qvar`, `tvar`, `bvar`, `tvcopula`, `sv` and `hawkes` now run
  through `GreenersPlugin`, with tensor/list/table metadata exposed through
  generic plugin models.
- **Spatial plugin batch:** experimental `spatial_panel_sar`/`sem`,
  `spatial_durbin`, `spatial_durbin_error` and `spatial_sar`/`sem` now run
  through `GreenersPlugin`; weight-matrix parsing and effect/fit tables are
  handled through the plugin model layer.
- **Production/Bayesian plugin batch:** `sfa_production`/`sfa_cost`,
  experimental `bayes_sfa_production`/`bayes_sfa_cost` and `bayes_lm` now run
  through `GreenersPlugin` with posterior/coefficient tables and fit metadata.
- **Causal plugin batch:** `eventstudy`, `double_ml`, `synthdid`, `cuped`,
  `dml_crossfit`, `bsc` and `causal_impact` now run through `GreenersPlugin`,
  with covariance parsing moved into the plugin for event study and all
  downstream tables/arrays carried through generic models.
- **NLS plugin:** `nls_exp`, `nls_power`, `nls_logistic`, `nls_cobb_douglas`
  and `nls_ces` now run through `GreenersPlugin` with native prediction
  functions, residual/fitted series and convergence metadata.
- **Stats/filter plugin batch:** `cancorr`, `summarize_w`, `hpfilter`,
  `bkfilter` and `cffilter` now run through `GreenersPlugin`; filter models
  expose trend/cycle series in extras while the host maintains DataFrame
  column insertion behavior.
- **Time-series diagnostic plugin batch:** `adf`, `kpss`, `pp`, `za`,
  `granger`, `engle_granger` and `johansen` now run through `GreenersPlugin`
  with display formatting, critical-value tables and matrix outputs preserved.
- **ML tree/boosting plugin batch:** `rf`, `gbm`, `mlp`, `qrf` and `xgboost`
  now run through `GreenersPlugin`, with fitted/OOB/importance/quantile outputs
  and fit metadata exposed through generic plugin models.
- **Sequence/causal ML plugin batch:** `lstm`, `causalforest`, `grf`,
  `conformal`, `transformer`, `dr_learner`, `tmle` and `orf` now run through
  `GreenersPlugin` with forecast/CATE/propensity/EIF/importance outputs in
  generic models.
- **ML dimension-reduction/imputation plugin batch:** `mice_chained`,
  `reg_path`, `qrf_inf`, `tsne`, `umap`, `biplot`, `pca` and `factor` now run
  through `GreenersPlugin`; PCA prediction is handled generically from score
  extras, and `estimators_micro/ml.rs` has no remaining direct Greeners
  estimator calls.
- **System/dynamic-factor plugin batch:** `sur`, `threesl` and `dfm` now run
  through `GreenersPlugin` using neutral equation tables; removed the legacy
  typed `SurModel`/`PcaModel`/`FactorModel`/`DFMModel`/`ThreeSLSModel`
  wrappers from `models.rs`, and added generic DFM prediction from factor
  extras.
- **Panel diagnostics peer helpers:** bootstrap/specification/panel-test
  computations now go through the `panel_diag` peer operation on
  `GreenersPlugin`, removing direct Greeners bootstrap, OLS-pooled,
  specification-test and panel-diagnostic calls from `estimators_panel.rs` and
  `panel_diagnostics.rs` (only a distribution helper call remains).
- **Neutral core statistics helpers:** distribution CDF/PDF/quantiles now use
  local `statrs` wrappers in core, dense matrix inverses use a neutral host
  helper, and the dead typed regression expansion helpers were removed.
  Column transformations (`row*`, `rank`, `cumsum`, `standardize`, `group`,
  `apply*`, regex vector/scalar ops) and scalar math are implemented as neutral
  core helpers (`helpers/transforms.rs`), so they work without any plugin
  registered.
- **Statistics, diagnostics, margins and state-space peer helpers:**
  t-tests/ANOVA/MANOVA/collinearity/KDE, OLS and time-series diagnostics
  (Ljung-Box, leverage, Cook's D, VIF, condition number, White, RESET,
  Jarque-Bera, Breusch-Godfrey, ARCH, ACF/PACF, CUSUM, normality tests,
  moments, Harvey-Collier), proportions/multipletests, IV/binary/influence
  diagnostics, marginal effects and Kalman LLT now delegate to `stats_helper`,
  `ts_diag`, `micro_diag`, `margins_peer` and `state_space` peer operations.
  The core crate no longer declares a direct Greeners dependency; Greeners is
  reached only through the `hay-greeners` plugin crate.
- **Neutral core feature flags:** renamed the `greeners-*` Cargo features to
  capability names (`ols`, `glm`, `panel`, `timeseries`, `bayesian`, `causal`,
  `ml`, `spatial`, `survival`, `imputation`, `diagnostics`) throughout the
  manifest and `#[cfg]` gates. The root manifest no longer carries a Greeners
  dependency or `[patch.crates-io]` override; `hay-greeners` depends on its
  pinned Greeners revision directly. `check_core_neutrality.sh` now rejects
  direct API references, Greeners-branded feature flags, direct dependencies
  and global patches in the core manifest.
- **GreenersPlugin internal module split:** handlers moved out of the 17k-line
  `lib.rs` into `micro_models`, `panel_models`, `timeseries_models`,
  `cross_section`, `ml_models` and `peer_helpers`; `lib.rs` keeps the plugin
  trait/dispatch and shared neutral helpers.

- **Rolling project kernels:** `greeners::rolling_covariance(data, window_start,
  window_len [, lambda, annualization])` computes sample and EWMA covariance
  matrices in Rust; `frenchrs::rolling_capm_expected_returns(data, benchmark,
  risk_free, window_start, window_len, rf_form, erp, mode)` computes rolling
  CAPM (or historical) expected returns; `frenchrs::walk_forward_markowitz(...)`
  runs the full monthly rebalance/step/turnover/prune/risk loop in Rust and
  returns neutral tables for performance, summary, weights history, rebalance
  log and latest weights. The dynamic Studio project now calls the
  walk-forward kernel with numerically identical outputs and a large runtime
  reduction in the debug build (~40 s -> ~22 s; release measurement pending).

- **Formal plugin contracts (`hay_plugin_api::contracts`):** peer helper
  responses are registered in a central `RecordSpec` schema table (exact field
  sets, or numeric-array shape for ACF/PACF) and validated at the host boundary;
  model families declare formal host-visible extra schemas (`ExtraField` with
  required/type checks) validated when a plugin model crosses into the host.
  Typed kernels (`rolling_covariance`, `rolling_capm_expected_returns`,
  `walk_forward_markowitz`) and report outputs are covered by the contract
  module; plugin-private extras remain allowed outside declared host fields.

- **Generic kernels promoted to Greeners/Frenchrs:** Greeners gained
  `greeners::covariance::CovarianceEstimator` (sample/EWMA covariance and
  correlation, windowed and rolling estimators over observations×assets
  panels). Frenchrs gained `RollingCAPM` (windowed/rolling CAPM betas and
  expected returns) and `PortfolioMechanics` (weight drift in log/simple
  returns, turnover and transaction costs). The Hayashi plugins now delegate
  `rolling_covariance`, `rolling_capm_expected_returns` and the walk-forward
  plugin internals to these library APIs; project-specific walk-forward
  orchestration stays in the plugin, not in Frenchrs. `hay-frenchrs` tracks
  Frenchrs `main` pinned in `Cargo.lock` (commit `707b870`) and `hay-greeners`
  tracks Greeners `dev` (commit `f3234ea`).

- **Workspace split (core vs product app):** `hayashi-lang` is now a
  workspace package containing the neutral core library only; it no longer
  depends on `hay-greeners`, `hay-frenchrs`, Greeners or Frenchrs. The official
  binaries (`hay`, `hay-run`, `hay-server`, `hay-kernel`) moved to the
  `apps/hay` (`hay-cli`) package, which depends on the core and registers the
  first-party plugins at startup. Third-party hosts can depend on
  `hayashi-lang` (optionally `default-features = false`) plus their own plugin
  crate without compiling first-party econometrics plugins. The single-binary
  `hay` distribution is unchanged, and `crates/hay-plugin-api` contract
  versions remain compatible.

- **Help/command metadata moved to `hay-econ`:** the `help()` command, help
  text corpus and command metadata index now live in
  `crates/hay-econ/src/help_docs.rs`, `command_metadata.rs` and
  `descriptive.rs`; the core `src/lang/help.rs` and `src/lang/commands/`
  modules were removed.
- **Descriptive/table language moved to `hay-econ`:** `describe`, `codebook`,
  `format`, `duplicates`, `label`, `correlate`/`pwcorr`, `summarize`,
  `eststo`/`estclear` and `esttab` now live in
  `crates/hay-econ/src/descriptive.rs`; the core `descriptive_lang` module
  keeps only generic control/import/plugin/help machinery.
- **Model output builtins moved to `hay-econ`:** `tidy`, `glance`, `coef` and
  `se` now live in `crates/hay-econ/src/output.rs`; the core `builtins/tidy.rs`,
  `glance.rs` and `model_access.rs` modules were removed.
- **Remaining panel/time-series estimators moved to `hay-econ`:** the core
  `estimators_panel`, `estimators_panel/panel_diagnostics`,
  `estimators_panel/rolling_recursive` and `estimators_timeseries` modules now
  live in `crates/hay-econ/src/legacy_estimators.rs` behind an
  `EstimatorHost` wrapper. Bootstrap/bootse, panel tests and estimators
  (`fe`/`re`/`be`, GMM/system-GMM/FE-IV/PCSE/XT-GLS, Hausman, SUR, rolling/
  recursive), GARCH/VARMA/STL/MSTL/UCM/DFM/SVAR/3SLS, time-series
  diagnostics, normality/functional-form tests and proportion tests are now
  language-layer orchestration in `hay-econ`; the core no longer contains
  any `estimators_*.rs` module.
- **Miscellaneous estimator adapters moved to `hay-econ`:** ETS/pthresh,
  descriptive/weighted stats, tabstat/xtsum, nonparametric tests,
  business-cycle filters, ridge/lasso/elasticnet, unit-root/cointegration
  tests and `xtset` now live in `crates/hay-econ/src/misc.rs`.
  `PenalizedModel` moved to `crates/hay-econ/src/penalized.rs`, and the core
  no longer contains `estimators_misc.rs` or the `models.rs` wrapper.
- **Finance adapters and portfolio-sort kernels moved out of the core:**
  `fmb`/`portsort`/`doublesort` language adaptation, DataFrame column
  assembly and option parsing moved to `crates/hay-econ/src/finance.rs`;
  portfolio-sort and double-sort calculations now run in
  `FrenchrsPlugin` (`frenchrs::portfolio_sort`, `frenchrs::double_sort`) with
  neutral array inputs and generic models. `HostContext` gained
  `call_plugin` and `panel_time`, and plugin extras now take precedence over
  generic field aliases (`se`, `t`). The core `estimators_micro` directory was
  removed entirely.
- **Cross-section estimator adapters moved to `hay-econ`:** `ols`/`reg`/
  `regress`, `iv`, `qreg`, `wls`, `testparm`, `anova` and `manova` now live in
  `crates/hay-econ/src/cross_section.rs`; the core `estimators_micro` module
  no longer contains their formula/options adaptation. Extension builtin
  aliases were also cleaned so cfg feature names cannot shadow commands.
- **Panel, time-series, causal and ML estimator adapters moved to `hay-econ`:**
  panel commands (`panel_tobit`, `panel_heckman`, `panel_qreg`, `fmols`,
  `pstr`, `pvar`, `fcoef`, `mfvar`, `fapanel`), time-series commands
  (`midas`, `tvp`, `setar`, `msvar`, `favar`, `johansen_break`, `tvp_var`,
  `qvar`, `modwt`, `copula`, `nardl`, `dcc_garch`, `tvar`, `bvar`,
  `tvcopula`, `sv`, `hawkes`), causal/ML wrappers (`rd`, `psm`, `synth`,
  `did`, `eventstudy`, `double_ml`, `rf`, `gbm`, `mlp`, `qrf`,
  `xgboost`, clustering/density/PCA/factor and related commands) now live in
  separate `hay-econ` modules. The core `estimators_micro` directory keeps only
  the residual cross-section/finance adapters.
- **Estimator language adapters moved to `hay-econ`:** discrete-choice and
  count wrappers (`logit`, `probit`, `heckman`, `tobit`, `poisson`, `nbreg`,
  `ologit`, `oprobit`, `mlogit`, `xtlogit`/`xtprobit`/`xtpoisson`/`xtgee`,
  `zip`/`zinb`), robust/GLM wrappers (`rlm`, `gee`, `mixed`, `glsar`,
  `betareg`, `glm`), nonlinear least squares (`nls_*`), frontier/bayesian
  linear (`sfa_*`, `bayes_*`), survival (`km`, `cox`) and spatial
  (`spatial_sar`/`spatial_sem`, `spatial_durbin`, `spatial_panel_sar`) moved
  out of the core into `crates/hay-econ`. Formula adaptation and plugin option assembly
  stay in the extension; the core keeps generic formula materialization and
  plugin dispatch.
- **`predict` statement moved to `hay-econ`:** the core gained a generic
  `HostExtension::try_exec_stmt` hook and no longer contains model-specific
  prediction dispatch (`predict_model_values` or any `predict_*_generic`
  helper). `crates/hay-econ/src/predict.rs` owns DataFrame design assembly,
  kind parsing and delegation to the `predict` plugin peer operation, while
  the neutral core keeps only the statement syntax and the generic `Model`
  trait fallback.
- **Remaining post-estimation orchestration moved to `hay-econ`:** `vecm`,
  `var`, `irf`, `fevd`, `arima`/`sarima`, `autoreg`, `ardl`, `kalman` and
  `forecast` now live in `crates/hay-econ/src/timeseries.rs`; the core
  `post_estimation_ts` module was removed. Argument/formula adaptation,
  DataFrame assembly and display are in the extension, while plugin calls and
  tensor helpers stay behind `HostContext`.
- **`lincom`/`nlcom` moved to `hay-econ`:** linear and delta-method
  nonlinear post-estimation orchestration, coefficient-name binding,
  numerical gradients and display now live in `crates/hay-econ`; the core
  keeps only the neutral OLS inference helper calls.
- **Margins moved to `hay-econ`:** `margins()` and `marginsplot()` language
  orchestration, option parsing (`dydx`, `at_`, `threshold`, `groups`,
  `width`), DataFrame assembly and display moved out of the core into
  `crates/hay-econ/src/margins.rs`. Numerical work stays in the plugin peer
  operations (`margins_peer` and `predict`).
- **Generic host extension point and `hay-econ` crate:** the neutral core now
  exposes `HostExtension`/`HostContext` so hosts can register language-level
  commands without the core depending on econometrics adapters. The new
  `crates/hay-econ` crate implements `EconExtension` and owns formula
  adaptation, Stock-Yogo display and orchestration for `weak_iv`,
  `estat_overid` (`sargan`/`overid`) and `estat_endog` (`dwh`/`endog_test`),
  calling the existing `micro_diag` plugin helpers. Binary diagnostics
  (`estat_classification`, `lroc`, `estat_gof`, `linktest`) and OLS
  `influence` moved to the same extension, removing the core diagnostics
  module. Official `hay` binaries register `EconExtension`; third-party hosts
  can register their own extension alongside plugins while keeping core builds
  plugin-free.
- **Binary diagnostic probabilities moved to Greeners plugin:** the `predict`
  peer operation gained `binary` (logit/probit link evaluation from neutral
  design matrix and parameters), so classification, ROC/AUC and
  Hosmer-Lemeshow diagnostics no longer evaluate link functions in the core.
- **Model-specific predictions moved to Greeners plugin:** ordered,
  beta-regression, zero-inflated and Cox prediction formulas now run through
  the new `predict` peer operation (`ordered`, `beta`, `zero_inflated`, `cox`)
  from neutral design matrices and model-view extras; the host keeps
  DataFrame design assembly, kind dispatch and column insertion.

- **Ordered margins moved to Greeners plugin:** ordered logit/probit
  probability marginal effects are computed by the `margins_peer`
  `ame_ordered` operation from the slope coefficients, thresholds and design
  matrix; the host keeps only layout and output formatting.

- **Binary MLE margins moved to Greeners plugin:** the core no longer
  computes observed-information covariance matrices for logit/probit models.
  New `margins_peer` operations `ame_logit_mle` and `ame_probit_mle` receive
  the model design matrix, response and evaluation matrix, rebuild the
  covariance inside the plugin and return neutral marginal effects with
  normal z/p-values; `margins()` and `marginsplot()` only assemble arguments
  and format results.

- **Weak-IV diagnostics moved to Greeners plugin:** `weak_iv()` no longer
  builds first-stage projections, residual covariance or the Cragg-Donald
  statistic in the core. The new `micro_diag` `weak_iv` operation receives the
  exogenous, instrument and endogenous matrices and returns the first-stage
  F/p-values and Cragg-Donald Wald F; the host keeps formula parsing, display
  formatting and the Stock-Yogo reference table.

- **OLS inference moved to Greeners plugin:** `OlsView` no longer computes
  homoskedastic covariance, t/F/Wald tests or delta-method standard errors in
  the core. A new `greeners` peer operation (`ols_inference`, schemas for
  `t_test`, `f_test`, `wald_test`, `delta`) receives neutral design-matrix,
  parameter and restriction values and uses Greeners linear algebra and
  distributions. `lincom`, `nlcom`, `test`, `testparm` and panel Wald tests
  keep the same behavior while the core keeps only model-view extraction and
  formatting.

### Changed

- `Cargo.lock` now resolves the Greeners `dev` patch at `dc5ca4e` (which
  includes the STL smoothing repair, the statistical inference contracts, the
  repaired `cffilter` and the PSD projection for indefinite two-way clustered
  covariance). This is a deliberate numerical bump: `cffilter` now computes
  the asymmetric Christiano-Fitzgerald random-walk filter and Greeners rejects
  degenerate designs that previously produced silent singular or rank-deficient
  fits; affected tests now use non-degenerate fixtures.
- Pinned the Greeners facade to `=2.0.0` and added `--locked` to `cargo clippy`
  and `cargo test` in CI, so a Greeners release (including a numerical fix) can
  only reach Hayashi through a deliberate bump instead of a lockfile resolution.

### Security

- Cleared the 2026 RustSec advisories that had turned the `advisories` job red:
  `rustls` now resolves to 0.23.46, `rustls-webpki` to 0.103.16, `tokio` to
  1.54.1 and `webpki-roots` to 1.0.11. Delivering the remaining fixes required
  migrating `ureq` 2 → 3, `parquet`/`arrow` 59 → 60, `calamine` 0.35 → 0.37 and
  `rust_xlsxwriter` 0.95 → 0.101, which brings `zip` 9.1.2, `zstd` 0.14.3 and
  `quick-xml` 0.42. The ureq migration keeps the pinned-resolver guard that
  stops a validated download URL from rebinding to a private address.

### Fixed

- `cffilter` / `cf_filter` / `christiano_fitzgerald` no longer return the
  symmetric-weight, mean-subtracted series that releases up to and including
  0.2.10-1 produced (#148). Every observation, endpoints included, now matches
  statsmodels on the new `cffilter_macrodata` validation case, with and without
  drift. The known-bug notices in the runtime help, `KNOWN_GAPS.md` and both
  books are replaced by a version note.
- `bayes_lm` now passes only predictor columns to Greeners (which adds its own
  intercept) and labels the intercept as `const`, fixing its coefficient and
  covariance tables under the stricter dimension checks.
- Restored plugin-model compatibility fields and labels used by the validation
  suite: `coefficients` now exposes the full `variable/coef/std_err/t/p_value`
  table, `ucm`/`reg_path`/`rolling`/`gmm_clust` keep their legacy field layouts,
  `tidy()` returns structured fields for coefficient-less diagnostic results
  such as Granger and Zivot-Andrews, and `zip`/`zinb`/`mlogit` display `const`
  intercept labels.
- Two-way clustered fixed-effects covariance now projects finite-sample
  indefinite Cameron-Gelbach-Miller matrices to positive semidefinite by
  clipping negative eigenvalues; validation references and the
  `panel_fe_twoway_cluster_wagepan` case follow the same contract.
- `stl_airpassengers` now passes against statsmodels after the Greeners STL
  repair, so the validation manifest records it as passing.
- `import("greeners", as=alias)` now updates builtin ownership so peer helper
  calls continue to resolve on aliased plugin namespaces.
- The validation workflow installs `renv` from the CRAN archive instead of the
  current release directory, so the pinned 1.2.4 tarball keeps resolving after
  CRAN moved it to `Archive/renv/`.

## [0.2.10] — 2026-08-20

### Changed

- Bumped `greeners` to `2.0.0` and shipped it as a local facade crate under
  `crates/greeners`, resolved from `Cargo.lock`. Removed the external Greeners
  checkout script and CI steps. This includes fixes for MLP (Adam optimizer),
  NARDL lag handling, PSTR grid search, SAR/SEM log-likelihood, spatial Durbin
  overflow, NLS CES normalisation, Panel Tobit variable names, and GEE sandwich
  standard errors.

### Validation

- The strict validation audit records 234 cases across 115 implemented estimators: 219 `pass` and 15 `not-supported`. The previous 9 `fail` and 2 `blocked` cases are now passing with Greeners 2.0.0.
- Added `decompose_simulated`, `ucm_simulated`, `cancorr_simulated`, `bplm_wagepan`, `chamberlain_wagepan`, `nls_exp_simulated`, `nls_power_simulated`, `nls_logistic_simulated`, `nls_cobb_douglas_simulated`, `copula_simulated`, `spatial_sar_simulated`, `spatial_sem_simulated`, `xtlogit_simulated`, `xtprobit_simulated`, `xtpoisson_simulated`, `modwt_simulated`, `did_simulated`, `qreg_simulated`, `synthdid_simulated`, and finalised coverage for estimators previously marked as unvalidated in #128.
- Estimators with single-language or algorithm-matched references: `bplm` (Python), `cancorr` (Python), `chamberlain` (Python), `decompose` (Python), `ucm` (Python), `clogit` (R), `kalman` (R), `tobit` (R), `cpoisson` (Python), `elasticnet` (Python), `feiv` (Python), `garch` (Python), `lpdid` (Python), `three_sls` (Python), `varma` (Python).
- Thin or convention-sensitive coverage remains for `kalman`, `svar` (Cholesky), `sysgmm`, `pcse`, and `xtgls`.

### Added

- **VS Code debugger: structured model expansion**. When debugging a `.hay` script, model results now expand in the Variables panel with a short summary and child nodes: `coefficients` (DataFrame), `fit` (Dict), and per-parameter Series (`params`, `std_errors`, `test_values`, `p_values`, `conf_lower`, `conf_upper`). Supported for OLS, IV/2SLS, panel estimators (`fe`, `re`, `pcse`, `xtgls`, `feiv`), binary choice (`logit`, `probit`), count data (`poisson`, `nbreg`), `tobit`, `ordered`, `mnlogit`, `zip`/`zinb`, `glm`, `rlm`, `qreg`, `gmm`, `ab`, `sysgmm`, `glsar`, `mixed`, `sur`, and `3sls`. Requires the VS Code extension and `hay dap` in `PATH`.
- **`acf()` / `pacf()`**: return autocorrelation / partial autocorrelation values as a list. Accept a DataFrame + column name, or a model (OLS/GARCH/ARIMA — uses residuals). Complements the existing `acfplot`/`pacfplot` ASCII visualizations.
- **`cusumtest(model)`**: CUSUM test for structural stability (Brown, Durbin, Evans 1975). Uses recursive residuals and checks if the cumulative sum stays within 5% significance bounds. Supports OLS models.
- **`akaike_weights(m1, m2, ...)`**: returns Akaike weights as a dict `{model_name: weight}` for programmatic model comparison. Supports OLS, logit/probit, Poisson, NegBin, Tobit, Ordered, Mixed, and Zero-Inflated models. Prints a summary table with AIC, ΔAIC, and weights.
- **`lrtest(m_restricted, m_unrestricted)`**: likelihood-ratio test for nested models. Computes LR = -2(ln L_r - ln L_u) ~ chi²(df) and prints statistic, p-value, df, and verdict. Supports any estimator that reports a log-likelihood: OLS, logit/probit, Poisson, NegBin, Tobit, Ordered, Mixed, Zero-Inflated, GLM, GARCH, ARIMA. Errors if models are not nested in the expected direction (unrestricted must have more parameters than restricted).
- **`estat_overid(endog_formula, instrument_formula, df)`**: Sargan / Hansen J overidentification test for IV/2SLS. Tests H0: instruments are exogenous. Computes Sargan = n × R² from regression of IV residuals on instruments, distributed as chi²(L - K). Only applicable when overidentified (L > K). Aliases: `sargan`, `overid`.
- **`estat_endog(endog_formula, instrument_formula, df)`**: Durbin-Wu-Hausman endogeneity test. Tests H0: endogenous regressors are exogenous (OLS is consistent). Uses the augmented regression approach (adds first-stage residuals to structural equation, F-test on their significance). If rejected, IV is needed; if not, OLS is preferred. Aliases: `dwh`, `endog_test`.
- **`estat_classification(model, threshold=0.5)`**: classification table for logit/probit. Computes the 2×2 confusion matrix at the given threshold and reports sensitivity (recall), specificity, and overall correct rate. Alias: `classification`.
- **`lroc(model)`**: ROC curve and AUC for logit/probit. Computes the area under the ROC curve using the rank-based Wilcoxon-Mann-Whitney statistic. Also reports the Gini coefficient (2·AUC − 1). Aliases: `roc`, `estat_roc`.
- **`estat_gof(model, groups=10)`**: Hosmer-Lemeshow goodness-of-fit test for logit/probit. Divides observations into `groups` deciles based on predicted probabilities and compares observed vs expected counts via chi²(g − 2). H0: model fits adequately. Aliases: `hosmer_lemeshow`, `hltest`.
- **`linktest(model)`**: specification error detection for logit/probit (Stata's `linktest`). Re-estimates the model using the linear predictor ŷ = Xβ and ŷ² as the only regressors. If the coefficient on ŷ² is significant (p < 0.05), there is a specification error — wrong link function or functional form. H0: model is correctly specified.
- **`xtlogit(y ~ x1 + x2, df, id="group_col" [, corr=exchangeable])`**: panel logit via GEE (population-averaged). Supports correlation structures: independence, exchangeable (default), ar1, unstructured. Wrapper over `gee()` with `family=binomial, link=logit`.
- **`xtprobit(y ~ x1 + x2, df, id="group_col" [, corr=exchangeable])`**: panel probit via GEE. Wrapper over `gee()` with `family=binomial, link=probit`.
- **`xtpoisson(y ~ x1 + x2, df, id="group_col" [, corr=exchangeable])`**: panel Poisson via GEE. Wrapper over `gee()` with `family=poisson, link=log`.
- **`eventstudy(y ~ event_time + controls, df [, ref=-1, min=-5, max=5, cov=HC1])`**: event study (dynamic DiD with leads and lags). Constructs event-time dummies for each period relative to the event, excluding the reference period, and runs OLS. Reports coefficients, standard errors, t-stats, and p-values for each event time. Aliases: `event_study`, `es`.
- **`lroc` enhanced**: now includes ASCII ROC curve plot in addition to AUC and Gini. The curve shows TPR vs FPR at all thresholds, with the diagonal (random classifier) for reference.
- **`nls_exp` / `nls_power` / `nls_logistic` / `nls_cobb_douglas` / `nls_ces`**: nonlinear least squares estimation via Levenberg-Marquardt with numerical gradients. Supports common functional forms: exponential (y = a·exp(b·x)), power (y = a·x^b), logistic (y = a/(1+exp(-b·(x-c)))), Cobb-Douglas production (y = a·x1^b1·x2^b2), and CES production (y = a·(b1·x1^ρ + b2·x2^ρ)^(1/ρ)). Requires `start=[...]` option with starting values. Optional `max_iter` and `tol` control convergence.
- **`marginsplot(model)`**: ASCII plot of average marginal effects (AME) for logit/probit models. Horizontal bar chart with 95% confidence intervals and zero reference line. Alias: `margins_plot`.
- **`spatial_sar(y ~ x, df, w=W)`**: Spatial Autoregressive model (y = ρWy + Xβ + ε). Maximum likelihood estimation with grid search + golden section for ρ. W is a row-standardized spatial weights matrix provided as a list of lists. Reports ρ, β, standard errors, t-stats, p-values, R², and log-likelihood.
- **`spatial_sem(y ~ x, df, w=W)`**: Spatial Error Model (y = Xβ + u, u = λWu + ε). FGLS estimation with spatial error autocorrelation. Same W format as SAR.
- **`double_ml(y ~ d + x1 + x2, df [, folds=5, poly=2])`**: Double/debiased machine learning (Chernozhukov et al. 2018). Partially linear model Y = θ·D + g(X) + ε. K-fold cross-fitting with polynomial expansion nuisance models. First RHS variable is the treatment, rest are controls. Reports θ, SE, t, p, 95% CI. Alias: `dml`.
- **`sfa_production(y ~ x1 + x2, df)`**: Stochastic production frontier (y = α + β'x + v − u). Half-normal inefficiency (u ≥ 0). MLE via grid search + golden section over λ = σ_u/σ_v. Reports σ_v, σ_u, λ, γ, mean technical efficiency, and per-observation TE (Jondrow et al. 1982). Alias: `frontier`.
- **`sfa_cost(y ~ x1 + x2, df)`**: Stochastic cost frontier (y = α + β'x + v + u). Same estimation as production but with reversed skewness.
- **`panel_tobit(y ~ x1 + x2, df, id="firm" [, censor=0])`**: Panel Tobit with random effects. y_it = max(censor, x_it'β + α_i + ε_it). EM-style MLE with variance components (σ_α, σ_ε) estimated from panel structure. Reports β, SE, t, p, ρ (ICC), log-likelihood.
- **`panel_heckman(y ~ x1 + x2, df, sel="z ~ w1 + w2", id="firm")`**: Panel Heckman (selection with random effects). Two-step: probit selection + OLS outcome with inverse Mills ratio (IMR). Cluster-robust SE. Reports ρ (corr between selection and outcome errors), σ_α, σ_ν.
- **`spatial_panel_sar(y ~ x1 + x2, df, w=W, id="entity")`**: Spatial panel SAR with fixed effects. y_it = ρ·W·y_it + x_it'β + μ_i + ε_it. Within transformation (demean by entity) + grid search for ρ. W can be n×n or n_entities×n_entities (auto-expanded to block diagonal).
- **`spatial_panel_sem(y ~ x1 + x2, df, w=W, id="entity")`**: Spatial panel SEM with fixed effects. y_it = x_it'β + μ_i + u_it, u_it = λ·W·u_it + ε_it. Same W format as SAR panel.
- **`bayes_sfa_production(y ~ x1 + x2, df [, burn=1000, draws=2000])`**: Bayesian stochastic production frontier via MCMC (Gibbs sampler). y = α + β'x + v − u. Half-normal inefficiency. Priors: β ~ N(0,100), σ_v² ~ IG(2,2), σ_u² ~ IG(2,2). Reports posterior means, SDs, 95% credible intervals. Alias: `bayes_frontier`.
- **`bayes_sfa_cost(y ~ x1 + x2, df [, burn=1000, draws=2000])`**: Bayesian stochastic cost frontier via MCMC. y = α + β'x + v + u. Same priors and output as production.
- **`midas(y ~ x, df [, freq=3, lags=12, poly=2])`**: Mixed Data Sampling regression (Ghysels et al. 2004). Regresses a low-frequency variable (e.g., quarterly GDP) on a high-frequency variable (e.g., monthly industrial production) via Almon polynomial weighting. NLS estimation with grid search + Newton refinement on γ. freq = frequency ratio, lags = number of high-frequency lags, poly = Almon polynomial degree.
- **`tvp(y ~ x1 + x2, df)`**: Time-Varying Parameter regression via Kalman filter. y_t = x_t'β_t + ε_t, β_t = β_{t-1} + η_t. MLE for σ_ε and σ_η via grid search + golden section. Reports smoothed β_t estimates (first, middle, last period).
- **`setar(y ~ 1, df [, order=2, delay=1])`**: Self-Exciting Threshold Autoregressive model. Two regimes split by y_{t-delay} threshold (estimated by minimizing RSS via grid search). order = AR order per regime, delay = threshold lag. Reports separate coefficients, SE, t, p for each regime.
- **`panel_qreg(y ~ x1 + x2, df, id="firm" [, tau=0.5])`**: Panel quantile regression with fixed effects (Koenker 2004). Within transformation (demean by entity) + standard quantile regression on demeaned data. tau = quantile level. Alias: `panel_quantile`.
- **`msvar(y1 ~ y2, df [, regimes=2, lags=1])`**: Markov-Switching VAR with K regimes. y_t = μ_{s_t} + A·y_{t-1} + ε_t, ε_t ~ N(0, Σ_{s_t}). EM (Baum-Welch) estimation with forward-backward algorithm. Reports transition matrix, regime-specific intercepts/covariances, filtered and smoothed regime probabilities. Alias: `ms_var`.
- **`favar(y1 ~ y2 + y3, df, observed="rate" [, factors=2, lags=1, irf=0])`**: Factor-Augmented VAR (Bernanke et al. 2005). Two-step: PCA factors from large panel + VAR on [F, R] where R is observed policy variable. Reports factor loadings, variance explained, VAR coefficients, and optional IRF.
- **`spatial_durbin(y ~ x1 + x2, df, w=W, id="entity")`**: Spatial Durbin Model (panel, fixed effects). y = ρ·W·y + X·β + W·X·θ + FE + ε. Nests SAR (θ=0) and SLX (ρ=0). Within transformation + grid search for ρ. Reports direct effects (β) and indirect/spillover effects (θ). Alias: `sdm`.
- **`johansen_break(y1 ~ y2, df [, lags=1, breaks=[50]])`**: Johansen cointegration test with structural breaks. Shift dummies at specified break points. Trace and Lambda-max statistics with break-adjusted critical values. Reports eigenvalues, cointegrating vectors, and selected cointegration rank.
- **`tvp_var(y1 ~ y2, df [, lags=1])`**: Time-Varying Parameter VAR via Kalman filter. All VAR coefficients evolve as random walks: y_t = Z_t'·B_t + ε_t, B_t = B_{t-1} + η_t. MLE for Σ and Q via grid search + golden section. Reports smoothed time-varying coefficients B_t.
- **`spatial_durbin_error(y ~ x1 + x2, df, w=W, id="entity")`**: Spatial Durbin Error Model (panel, fixed effects). y = X·β + W·X·θ + FE + u, u = λ·W·u + ε. Combines SLX (spatially lagged X) with SEM (spatial error autocorrelation). Reports direct (β) and indirect (θ) effects, λ. Alias: `sdem`.
- **`fmols(y ~ x1 + x2, df)`**: Fully Modified OLS (Phillips & Hansen 1990). Nonparametric correction for endogeneity and serial correlation in cointegrating regressions. Bartlett kernel long-run covariance with Newey-West automatic bandwidth. Reports α, β, SE, t, p, Ω.
- **`qvar(y1 ~ y2, df [, lags=1, tau=0.5, boot=100])`**: Quantile VAR — equation-by-equation quantile regression. Captures quantile-specific dynamics (e.g., recession vs expansion). tau = quantile level, boot = bootstrap replications for SE. Reports per-equation coefficients, SE, t, p, pseudo R². Alias: `quantile_var`.
- **`pstr(y ~ x1 + x2, df, q="transition_var", id="entity")`**: Panel Smooth Transition Regression (fixed effects). y = μ_i + β₀'x + β₁'x·g(q;γ,c) + ε where g(q) = 1/(1+exp(-γ(q-c))) is the logistic transition function. Grid search over (γ, c). Reports β₀ (linear regime), β₁ (nonlinear regime), γ, c.
- **`modwt(df, var [, scales=4])`**: Maximal Overlap Discrete Wavelet Transform (Haar wavelet). Decomposes a time series into multi-scale components (time-frequency analysis). Reports wavelet/scaling coefficients, energy per scale, detail and smooth components. Unlike DWT, MODWT does not decimate.
- **`copula(y1 ~ y2, df [, type="gaussian"])`**: Copula-based dependence modeling via Sklar's theorem. Supports Gaussian, Clayton, Gumbel, and Frank copulas. Two-step estimation: empirical CDF margins + copula parameter MLE. Reports Kendall's tau, Spearman's rho, copula parameter, AIC/BIC.
- **`nardl(y ~ x, df [, lags=1])`**: Nonlinear ARDL (Shin, Yu & Greenwood-Nimmo 2014). Asymmetric cointegration: decomposes x into positive/negative partial sums. Conditional ECM with long-run multipliers (β⁺, β⁻) and short-run asymmetric coefficients. Wald tests for long-run and short-run asymmetry.
- **`pvar(y1 ~ y2, df, id="entity" [, lags=1])`**: Panel VAR via GMM (Holtz-Eakin, Newey & Rosen 1988). Arellano-Bond style: lagged levels as instruments for first-differenced equations. Per-equation coefficients, J-test for overidentifying restrictions. Alias: `panel_var`.
- **`fcoef(y ~ x1 + x2, df, z="moderator" [, points=20])`**: Functional coefficient model (Hastie & Tibshirani 1993). Local linear kernel regression: coefficients vary smoothly with moderator z. Gaussian kernel, Silverman bandwidth. Reports coefficients at evaluation points. Alias: `functional_coef`.
- **`dcc_garch(y1 ~ y2, df)`**: DCC-GARCH (Engle 2002). Dynamic Conditional Correlation. Two-step: univariate GARCH(1,1) per series + DCC for time-varying correlation matrix. Reports DCC α/β, GARCH params, conditional volatilities, dynamic correlation matrices. Alias: `dcc`.
- **`tvar(y1 ~ y2, df, q="threshold_var" [, lags=1, delay=1])`**: Threshold VAR (Tong 1978, Tsay 1998). Regime switching via threshold variable: different VAR coefficients in low/high regimes. Grid search over threshold c (percentiles of q) and delay d. Reports per-regime coefficients, residual covariances, RSS, AIC/BIC. Alias: `threshold_var`.
- **`bvar(y1 ~ y2, df [, lags=1, lambda1=0.1, lambda2=0.2, lambda3=1.0])`**: Bayesian VAR with Minnesota prior (Litterman 1986). Random walk prior: shrinks own lags toward 1, cross lags toward 0. Conjugate Normal prior + Normal likelihood → closed-form posterior. λ₁=own lag tightness, λ₂=cross lag, λ₃=higher lag decay. Alias: `bayesian_var`.
- **`mfvar(df_low, y_low1, ..., df_high, y_high1, ... [, agg=3, lags=1])`**: Mixed-Frequency VAR (Foroni, Ghysels & Marcellino 2013). Combines low-freq + high-freq variables via MIDAS exponential Almon aggregation. Grid search over Almon θ to minimize variance. agg=high-freq periods per low-freq period. Alias: `mixed_freq_var`.
- **`tvcopula(y1 ~ y2, df [, type="gaussian"])`**: Time-varying copula (Patton 2006). GARCH-like dynamics for copula parameter: θₜ = g(a + b·θₜ₋₁ + c·ψₜ₋₁). type: gaussian, clayton, gumbel. Grid search over (a, b, c). Reports θ path, Kendall's τ path, dynamics parameters. Alias: `tv_copula`.
- **`sv(df, var [, iter=100])`**: Stochastic Volatility (Taylor 1986, Harvey-Ruiz-Shephard 1994). Latent log-volatility AR(1) process: yₜ = exp(hₜ/2)·εₜ, hₜ = μ + φ·(hₜ₋₁ − μ) + ηₜ. Quasi-MCMC via single-site Metropolis-Hastings on hₜ. Reports μ, φ (persistence), σ_η (vol-of-vol), conditional volatility path. Alias: `stochastic_vol`.
- **`fapanel(y ~ x1 + x2, df, aux="aux_df", id="entity", period="period" [, factors=2])`**: Factor-augmented panel regression (Giannone-Lenza-Primiceri style). Two-step: (1) PCA factors from auxiliary panel via power iteration with deflation, (2) FE (within) regression on traditional regressors + factors. Reports β (regressors), γ (factors), R². Alias: `fa_panel`.
- **`hawkes(df, time_var [, T=100])`**: Hawkes self-exciting point process (Hawkes 1971). Intensity λ(t) = μ + Σ α·exp(−β·(t−tᵢ)). Grid search MLE over (μ, α, β) with stationarity constraint α/β < 1. Reports branching ratio η = α/β, intensity at event times, AIC/BIC.
- **`rf(y ~ x1 + x2, df [, trees=100, depth=10])`**: Random Forest regression (Breiman 2001). Ensemble of CART decision trees with bootstrap sampling (bagging) + random feature subsampling (mtry = √k). MSE-based split criterion. Reports feature importance (impurity decrease), in-sample R², OOB R². Alias: `random_forest`.
- **`gbm(y ~ x1 + x2, df [, trees=100, lr=0.1, depth=3, subsample=1.0])`**: Gradient Boosting regression (Friedman 2001). Sequential additive model of shallow regression trees fit to pseudo-residuals. Shrinkage (lr) for regularization. Stochastic subsampling optional. Reports feature importance, in-sample R². Alias: `gradient_boosting`.
- **`mlp(y ~ x1 + x2, df [, hidden=10, lr=0.01, epochs=200])`**: Multilayer Perceptron (Rumelhart-Hinton-Williams 1986). Single hidden layer, sigmoid activation. Backpropagation with momentum (0.9). Xavier initialization. Standardized internally. Reports weight statistics, final MSE, R². Alias: `neural_net`.
- **`synthdid(df, y_var, treated_var, treatment_period, unit="col", period="col")`**: Synthetic DiD (Arkhangelsky et al. 2021). Combines synthetic control + DiD. Unit weights via OLS on pre-period outcomes. Time weights on pre-periods. Placebo/permutation SE. Reports ATT, unit/time weights, synthetic control path. Alias: `synthetic_did`.
- **`cuped(y ~ x, df, treated="treated_var")`**: CUPED (Deng-Xu-Kohavi-Walker 2013). Adjusts A/B test outcome using pre-treatment covariate: Y_adj = Y − θ·(X − X̄), θ = Cov(Y,X)/Var(X). Reduces variance, tighter CIs. Reports adjusted vs unadjusted effect, variance reduction, 95% CI.
- **`qrf(y ~ x1 + x2, df [, quantiles="0.1,0.5,0.9", trees=100, depth=10])`**: Quantile Regression Forest (Meinshausen 2006). Stores all leaf responses instead of just the mean. Computes weighted empirical CDF across all trees for conditional quantile estimation. Reports OOB R² (median), feature importance, quantile predictions. Alias: `quantile_forest`.
- **`xgboost(y ~ x1 + x2, df [, trees=100, lr=0.3, depth=6, lambda=1.0, alpha=0.0, gamma=0.0, subsample=1.0, colsample=1.0])`**: XGBoost (Chen & Guestrin 2016). L1/L2 regularized gradient boosting with Newton (second-order) splits. gamma=leaf penalty, lambda=L2, alpha=L1. Row/column subsampling. Feature importance via cumulative gain. Alias: `xgb`.
- **`dml_crossfit(y ~ d, df, x="x1,x2" [, folds=5])`**: Double ML with cross-fitting (Chernozhukov et al. 2018). Partially linear model: Y = θ·D + g(X) + ε. K-fold cross-fitting: nuisance functions g(X) and m(X) estimated on training folds, residuals computed on held-out fold. θ via OLS of Y-residuals on D-residuals. Reports causal effect, SE, CI, nuisance MSE. Alias: `dml_cf`.
- **`bsc(df, y_var, control_vars, treatment_period [, prior=1.0])`**: Bayesian Synthetic Control (Brodersen et al. 2015, Scott 2019). Conjugate Normal-Inverse-Gamma posterior. Ridge-like prior on weights. Weaker prior on treatment effect. Reports τ (posterior mean), credible interval (t-distribution), weights, counterfactual path, cumulative effect. Alias: `bayesian_sc`.
- **`lstm(df, var [, hidden=10, seqlen=10, lr=0.01, epochs=100, forecast=5])`**: LSTM recurrent neural network (Hochreiter & Schmidhuber 1997). Single-layer LSTM with forget/input/candidate/output gates. Truncated BPTT training. Standardized internally. Reports fitted values, multi-step forecast, MSE, R², final hidden/cell state.
- **`causalforest(y ~ treated, df, x="x1,x2" [, trees=100, depth=5])`**: Causal Forest (Wager & Athey 2018). Honest causal trees for heterogeneous treatment effects (HTE). Split sample: one half for splitting, one half for leaf effect estimation. Splitting criterion maximizes variance of treatment effects across leaves. Reports ATE, CATE distribution, feature importance, heterogeneity SD. Alias: `causal_forest`.
- **`grf(y ~ treated, df, x="x1,x2" [, trees=100, depth=5])`**: Generalized Random Forest (Athey, Tibshirani & Wager 2019). Doubly-robust CATE with local centering. AIPW estimator for ATE. Pseudo-outcome regression for CATE. Propensity and outcome regression via OLS. Reports ATE, CATE, CI, propensity, outcome regression. Alias: `generalized_rf`.
- **`conformal(y ~ x1 + x2, df [, alpha=0.1, calib=0.3])`**: Conformal Prediction (Vovk, Gammerman & Shafer 2005). Distribution-free prediction intervals with finite-sample coverage guarantee. Split conformal with OLS base predictor. Reports prediction intervals, conformal quantile, empirical coverage, calibration scores. Alias: `conformal_pred`.
- **`transformer(df, var [, d_model=8, seqlen=10, lr=0.001, epochs=100, forecast=5])`**: Transformer (Vaswani et al. 2017). Single-head, single-layer encoder for time series. Scaled dot-product attention. Sinusoidal positional encoding. ReLU feed-forward. Reports fitted values, multi-step forecast, MSE, R². Alias: `transformer_ts`.
- **`dr_learner(y ~ treated, df, x="x1,x2" [, folds=3])`**: DR-Learner (Kennedy 2023). Doubly-robust CATE via pseudo-outcome regression. Cross-fitting for nuisance functions. DR pseudo-outcome: AIPW-based. Reports ATE, CATE, CI, propensity, outcome regression, CATE coefficients. Alias: `drlearner`.
- **`bart(y ~ x1 + x2, df [, trees=20, depth=3, iter=100, burnin=20])`**: BART (Chipman, George & McCulloch 2010). Bayesian Additive Regression Trees. Sum-of-trees with Bayesian shrinkage. Gibbs sampling for σ². Variable inclusion proportions. Reports fitted values, posterior σ², R², MSE. Alias: `bayesian_trees`.
- **`gp(y ~ x1 + x2, df)`**: Gaussian Process Regression (Rasmussen & Williams 2006). Squared Exponential (RBF) kernel. Grid search MLE for hyperparameters (length scale, signal variance, noise). Reports fitted values with uncertainty, log marginal likelihood. Alias: `gaussian_process`.
- **`tmle(y ~ treated, df, w="c1,c2")`**: TMLE (van der Laan & Rubin 2006). Targeted Maximum Likelihood Estimation. Doubly-robust ATE via targeting step. Initial Q(W) and g(W) via OLS. Clever covariate H. Fluctuation epsilon. EIF-based SE. Reports ATE, SE, CI, epsilon, initial ATE, propensity, Q*, EIF.
- **`orf(y ~ treated, df, x="x1,x2", w="c1,c2" [, trees=50, depth=5])`**: Orthogonal Random Forest (Oprescu, Syrgkanis & Wu 2019). Doubly-robust CATE via orthogonalization + forest. Residualize T and Y w.r.t. confounders W. Forest on residualized signals. Reports ATE, CATE, CI, feature importance. Alias: `orthogonal_forest`.
- **`spectral(df, x="x1,x2", k=3 [, sigma=auto])`**: Spectral Clustering (Ng, Jordan & Weiss 2002). Clustering via eigenstructure of similarity graph. Gaussian kernel affinity. Normalized graph Laplacian. K smallest eigenvectors. K-means in eigenspace. Reports labels, eigenvalues, inertia. Alias: `spectral_clustering`.
- **`isotonic(y ~ x, df [, decreasing])`**: Isotonic Regression (Barlow et al. 1972). Monotone regression via Pool Adjacent Violators Algorithm (PAVA). Non-decreasing by default; use `decreasing` for non-increasing. Reports fitted values, step function, R², MSE. Alias: `isotonic_reg`.
- **`causal_impact(df, y_var, controls="c1,c2", period=N)`**: Causal Impact (Brodersen, Gallus, Henderson & Orban 2015). Bayesian structural time series for counterfactual prediction. OLS on pre-treatment + local level state. Reports avg effect, cumulative effect, CIs, P(effect>0), counterfactual path. Alias: `causalimpact`.
- **`mice_chained(df, vars="x1,x2,x3" [, m=5, iter=10])`**: MICE (van Buuren & Groothuis-Oudshoorn 2011). Multiple imputation by chained equations. Iterative regression imputation. Rubin's rules for pooling. Reports imputed data, pooled mean, variance, FMI. Alias: `mice_eq`.
- **`kmeans(df, x="x1,x2", k=3)`**: K-Means Clustering (MacQueen 1967, Lloyd 1982). K-means++ initialization. Lloyd's algorithm. Reports labels, centroids, inertia, between/total SS, % explained. Alias: `k_means`.
- **`bayes_lm(y ~ x1 + x2, df)`**: Bayesian Linear Regression with conjugate Normal-Inverse-Gamma prior. Closed-form posterior. Weak default prior. Reports posterior mean, SD, 95% credible intervals, P(coef>0), σ², log marginal likelihood, R². Alias: `bayesian_lm`.
- **`dbscan(df, x="x1,x2", eps=1.0, minpts=5)`**: DBSCAN (Ester, Kriegel, Sander & Xu 1996). Density-based clustering. Groups points in high-density regions, marks low-density as noise. No need to specify k. Finds arbitrary-shaped clusters. Reports labels, clusters, noise points, core points. Alias: `dbscan_clust`.
- **`gmm_clust(df, x="x1,x2", k=3 [, iter=100, tol=1e-6])`**: GMM Clustering (Dempster, Laird & Rubin 1977). Gaussian mixture via EM. Probabilistic cluster assignment. Reports labels, means, covariances, weights, log-likelihood, BIC, AIC. Alias: `gmm_clustering`.
- **`reg_path(y ~ x1 + x2, df, type="lasso" [, alpha=1.0, nlambda=50])`**: Regularization Path (Efron & Hastie 2004; Zou & Hastie 2005). Ridge/Lasso/ElasticNet coefficient paths. Coordinate descent. BIC-based optimal lambda selection. Reports paths, optimal lambda, selected variables. Alias: `regpath`.
- **`qrf_inf(y ~ x1 + x2, df, q="0.1,0.5,0.9" [, boot=100, trees=100, depth=10, conf=0.95])`**: QRF Inference (Meinshausen 2006; Athey, Tibshirani & Wager 2019). Quantile Regression Forest with bootstrap CIs. Pointwise bands. Coverage diagnostics. Reports quantile estimates, CIs, OOB R², feature importance. Alias: `qrf_inference`.
- **`hclust(df, x="x1,x2" [, linkage="ward", cut=auto])`**: Hierarchical Clustering (Ward 1963; Johnson 1967). Agglomerative. Linkage: ward, single, complete, average. Builds dendrogram. Reports merges, labels at cut, cophenetic correlation. Alias: `hierarchical`.
- **`tsne(df, x="x1,x2" [, perplexity=30, iter=500, lr=200])`**: t-SNE (van der Maaten & Hinton 2008). Nonlinear dimensionality reduction for visualization. Gaussian high-D affinities. Student-t low-D. KL divergence minimization. Reports 2D embedding, KL divergence, cost history. Alias: `t_sne`.
- **`umap(df, x="x1,x2" [, neighbors=15, iter=300])`**: UMAP (McInnes, Healy & Melville 2018). Uniform Manifold Approximation and Projection. k-NN graph + fuzzy simplicial set. Cross-entropy optimization. Preserves local and global structure. Reports embedding, loss history.
- **`biplot(df, x="x1,x2,x3" [, type="symmetric"])`**: PCA Biplot (Gabriel 1971). Simultaneous visualization of observations (scores) and variables (loadings). Types: form, covariance, symmetric. Reports scores, loadings, explained variance, ASCII biplot. Alias: `pca_biplot`.
- **`hausman_robust(fe_model, re_model)`**: Robust Hausman Test (Cameron-Trivedi 2005; Wooldridge 2010). Compares FE vs RE using robust covariance of coefficient differences. Valid under heteroskedasticity and clustering. Reports Chi2, df, p-value, beta differences. Alias: `hausman_r`.
- **`ftest_robust(model [, vars="x1,x2"])`**: Robust F-Test (Wooldridge 2010). Joint significance test using Wald statistic with robust covariance. Tests H0: all specified coefficients are zero. Default: all slopes. Reports Wald Chi2, F-stat, p-values (F and Chi2). Alias: `f_robust`.
- **`tidy()` extended to 18 more model types**: now supports VAR, VECM, SystemGMM, FE2SLS, PCSE, PanelGLS, GLSAR, RecursiveLS, Cox, Conditional, GAM, Mixed, ZeroInflated, AutoReg, ARDL, DiD, Threshold, ETS, LocalLevel — in addition to all previously supported types.
- **`glance()` extended to 18 more model types**: now supports VAR, VECM, SystemGMM, FE2SLS, PCSE, PanelGLS, GLSAR, RecursiveLS, Cox, Conditional, GAM, Mixed, ZeroInflated, AutoReg, ARDL, DiD, Threshold, ETS, LocalLevel — in addition to all previously supported types.

- **`tidy()` extended to all model types**: now supports IV, logit/probit, panel FE/RE, GMM, Poisson, NegBin, GLM, Quantile, Tobit, Heckman, Ordered, Arellano-Bond, Penalized (ridge/lasso/elasticnet), RLM, Beta, GEE, ARIMA, and GARCH — in addition to the existing OLS and Rolling support. Returns a DataFrame with `variable`, `coef`, `std_err`, `t` (or `z`), `p_value`, `conf_low`, `conf_high`.
- **`glance()` extended to all model types**: returns model fit statistics as a DataFrame. Available keys vary by model type: `r2`, `adj_r2`, `pseudo_r2`, `n`, `f_stat`, `prob_f`, `aic`, `bic`, `log_lik`, `sigma`, `j_stat`, `j_p_value`, `df_overid`, `sigma_u`, `sigma_e`, `theta`, `tau`, `alpha`, `rho`, `delta`, `deviance`, `qic`, `n_entities`, `n_groups`, `n_censored`, `sigma2`.
- **`names(df)` builtin**: returns DataFrame column names as a list of strings.
- **Model serialization for native plugins**: `value_to_json` now serializes model results (`OlsResult`, `IvResult`, `BinaryResult`, `PanelResult`, `ReResult`, `GmmResult`, `PoissonResult`, `NegBinResult`, `GlmResult`, `QuantileResult`, `TobitResult`, `HeckmanResult`, `OrderedResult`, `AbResult`, `PenalizedResult`, `RlmResult`, `BetaResult`, `GeeResult`, `ArimaResult`, `GarchResult`) as JSON dicts with `__model_type__`, `variable`, `coef`, `std_err`, `p_value`, and fit statistics — instead of `null`. Enables native plugins (e.g. haytex) to consume model data directly.
- **Safe modes for `hay dist-update`**:
  - `hay dist-update --help` prints subcommand-specific help without network access.
  - `hay dist-update --check` reports whether a newer release is available without downloading or replacing the binary.
  - `hay dist-update --nightly` downloads and installs the latest nightly build from the `dev` branch (pre-release, may be unstable). Nightly builds are generated daily via GitHub Actions for Linux, macOS, and Windows.
  - Unknown flags and unexpected positional arguments fail fast.
  - Argument parser covered by focused unit tests.
- **Plugin compatibility check**: plugins can declare a minimum Hayashi version in a `hayashi.toml` file at the repo root (`min_version = "0.2.9"`). During `hay install`, the file is fetched and the version is compared. If the current Hayashi version is lower, installation is refused with a clear message. Pre-release suffixes (`-dev`, `-rc`) are ignored in the comparison, so `0.2.9-dev` satisfies `min_version = "0.2.9"`.
- **English-only user-facing output**: all comments, error messages, and printed strings in the Rust source tree translated to English. Mathematical notation (`×`, `ŷ`, `Ŷ`, `H₀`, `κ`, etc.) is preserved.
- **Interpreter decomposition**: `src/lang/interpreter.rs` split into focused submodules:
  - `execution.rs` — statement execution
  - `eval_expr.rs` — expression evaluation
  - `dispatch.rs` — function-call dispatcher
  - `helpers.rs` — shared static utilities
  - `value.rs` — `Value` type
  - `models.rs` — model wrappers
  - `panel_diagnostics.rs`, `rolling_recursive.rs`, `aggregation.rs`, `timeseries_models.rs` — grouped estimator logic
  - `interpreter.rs` reduced from ~4,800 lines to ~680 lines.
- **`for` loop index/value binding**: `for i, v in list { ... }` binds the element index to `i` and the value to `v`. `for k, v in dict { ... }` binds each key/value pair. Dict iteration requires two variables.
- **`parallel for` construct**: concurrent variant of `for` that runs iterations across threads via `std::thread::scope`. Each iteration's return value (last expression or explicit `return`) is collected into a list. Can be used as an expression (`let results = parallel for t in tickers, threads=8 { ... }`) or as a statement (`parallel for t in tickers { ... }` — result stored in the iteration variable). Optional `threads=N` parameter limits the number of worker threads (default: `available_parallelism()`). Each thread gets its own interpreter with a snapshot of the outer environment (send-safe values only).
- **`rbind()` builtin**: concatenates a list of DataFrames vertically in a single pass in Rust. `nil` entries are silently skipped — useful when combining results from `parallel for` where some iterations return `nil`. Example: `let all = rbind(results)`.
- **`dataframe()` accepts `Series`**: the `dataframe()` constructor now accepts `Value::Series` directly as column values (in addition to `Value::List`), extracting the underlying values automatically.
- **`try/catch/finally`**: `finally { ... }` block now runs regardless of whether the try succeeded, failed, or executed `return`/`break`/`continue`. Errors or control flow inside `finally` take precedence.
- **`hay install` with version**: `hay install user/repo [version]` installs a specific release. `version` may be `latest`, `v1.2.3`, or `1.2.3`.
- **`hay list` shows versions**: installed plugins now display their version from `.metadata.json`.
- **`match` as contextual keyword**: `match` now works as a regular identifier (`let match = 1`) and still starts a match expression when followed by a scrutinee and brace (`let r = match x { ... }`).
- **README smoke test**: `scripts/readme_smoke.hay` exercises the main features documented in `README.md` and is run by the test suite.
- **`list_files()` builtin**: `list_files(dir)` and `list_files(dir, pattern)` return a sorted list of file paths, enabling dynamic batch processing of datasets.
- **`columns=` and `where=` options for `load`**: push column projection and row filtering down to the data source, avoiding loading the full dataset into RAM. Supported by Parquet (Arrow `ProjectionMask` + `RowFilter` — filter evaluated during row-group scan), SQLite and ODBC (`SELECT cols FROM t WHERE pred`, validated against `PRAGMA table_info`), CSV/TSV (projection in read loop, row-by-row predicate), DTA (projection in `read_record`, row-by-row predicate), and Excel (projection after `worksheet_range`, row filter on cells). JSON is not yet supported. `where=` accepts a Hayashi expression of the form `column OP literal` combined with `&&`, `||`, `!`, and `in [...]` — parsed by the Hayashi parser and normalized into a `RowPredicate` enum (`src/lang/predicate.rs`). `query=` cannot be combined with `columns=` or `where=`. On a 837 MB / 30 M-row Parquet file, `columns=[ticker, date, adj_close], where="ticker == \"AAPL\""` reduced peak RAM from ~7.5 GB (eager full load) to ~4 MB.
- **Row group pruning by statistics in Parquet**: before applying `RowFilter`, the loader reads per-row-group min/max statistics from the Parquet metadata and skips row groups where the `where=` predicate cannot possibly match. This is done via `RowPredicate::can_match(&dyn GroupBounds)`, which evaluates the predicate conservatively against `(min, max)` bounds per column. On a 799 MB / 30 M-row / 8 292-row-group Parquet file sorted by ticker, `where="ticker == \"AAPL\""` pruned 8 291 of 8 292 row groups, reducing load time from ~62 s (full scan) to ~312 ms (212× faster) with ~60 MB peak RSS. SQLite with a `(ticker, date)` B-tree index remains faster for point lookups (~42 ms, ~26 MB RSS) due to direct seek without metadata overhead, but Parquet with pruning is superior for full-column analytics.

### Changed

- **`quietly(expr)` deprecated**: the functional form is marked deprecated and will be removed in a future release. Use `quietly on` / `quietly off` instead. README and `help(quietly)` updated to reflect this.
- **Validation runner exit semantics**: `validation/run.py` now returns a non-zero exit code when cases are `blocked`, unless `--allow-blocked` is passed.
- **`data_source` field added to validation cases**: book-based simulated cases (e.g. `var_book`) are explicitly tagged as `dgp`.

### Fixed

- **Parquet timestamp/date columns rendered as `PrimitiveArray<Timestamp(µs)>`**: Arrow temporal types (`Timestamp(s|ms|µs|ns, tz)`, `Date32`, `Date64`) loaded from Parquet were falling through the catch-all branch of `append_as_string`, which formatted the whole Arrow array via `{:?}` instead of each row's value. The loader now converts each value via `arrow::temporal_conversions` to a `NaiveDateTime` and formats it as ISO 8601 (`YYYY-MM-DD` when the time component is midnight, otherwise `YYYY-MM-DDTHH:MM:SS`). Date/time columns are stored as Hayashi strings; to extract components use `generate df ano = substr(date, 0, 4)` (vectorial, works in `generate`), or use the scalar builtin `date("YYYY-MM-DD")` to convert a single ISO date string to a Unix timestamp.
- **CSV export column order**: `DataFrame::to_csv` no longer sorts columns alphabetically. Column insertion order is preserved via `IndexMap` (replacing `HashMap`). Affects all CSV/JSON exports and display functions.
- **`append()` losing string columns**: `get_string()` now handles `Categorical` columns (previously returned error, causing `append()` to produce empty strings for any column with repeated values — e.g. dates, tickers, sectors).
- **Plugin resolution on Windows**: `HOME` now falls back to `USERPROFILE`. `resolve_import` also searches the executable's directory (`exe_dir/`, `exe_dir/plugins/`, `exe_dir/.hay/plugins/`). `HAYASHI_PATH` uses `;` as separator on Windows.
- **Validation workflow**: repaired malformed `.github/workflows/validation.yml`, added `../Greeners` checkout, and switched R dependency installation to use `validation/DESCRIPTION`.
- **Clippy warnings**: fixed `empty_line_after_doc_comments`, `too_many_arguments`, and `needless_range_loop` warnings.
- **`tobit_mroz` tracking**: marked as needing isolated intercept-difference investigation and linked to issue #42.

### Removed

### Internal / CI

- `cargo fmt` run across the Rust source tree.
- Validation workflow temporarily set to `workflow_dispatch` only until the baseline is clean.

## [0.2.6] — 2026-08-25

### Added

- **Hybrid plugin system** (`import`): Hayashi now supports three plugin tiers in a single unified `HayashiPlugin` trait:
  - **Native Rust** (`.so`/`.dll` via `libloading`): plugins export `extern "C"` functions, args/return values are exchanged as JSON strings
  - **WebAssembly** (`.wasm` via `wasmi`): sandboxed plugins expose `alloc`/`dealloc`/function exports; args serialized to JSON written into guest memory, result packed as `i64` (`high 32 bits = ptr`, `low 32 bits = len`)
  - **Script** (`.hay`): existing interpreted plugin tier, unchanged
  - Bidirectional `value_to_json` / `json_to_value` helpers for all Hayashi value types (Float, Int, Bool, Str, List, Dict, DataFrame)
  - Book chapters updated in EN and PT-BR to document the new import model
- **Pipe placeholder `_`**: `df |> ols(lw ~ yos, _)` passes the piped value into an arbitrary argument position, not just the first. Works in any expression context.
- **`ttest` option `unequal=false`**: explicitly request a pooled (equal-variance) t-test. Default remains Welch (unequal variances). Documented in book chapters and command reference.
- Expanded empirical validation programme to 40 cases: activated 21 existing cases and added 6 new cases for ridge, elasticnet, nbreg, oprobit, mlogit, and SUR.
- Added parametric-bootstrap standard errors for VECM and enabled inference in the Hayashi VECM handler.
- Added validation matrix section to Appendix C of both English and Portuguese books.
- Added empirical validation subsections to Chapters 33, 35, 38, and 39 in both languages.

### Fixed

- **Non-numeric columns in `generate` and estimators**: `get_col_f64` and `eval_col_expr` now call `col.to_float()` instead of hard-failing on Boolean and Categorical columns. Previously, running `ols` or `generate` on a DataFrame loaded from JSON/CSV with boolean columns would panic or raise a type error.
- **Hardened URL downloads** (security, contributed by Charles Shaw):
  - Reject `localhost`, `ip6-localhost`, `ip6-loopback`, and `.localhost` hostnames before connecting
  - Reject all private, loopback, link-local, and unspecified IPv4/IPv6 addresses (SSRF prevention)
  - Custom resolver validates resolved IPs against the same allowlist (DNS rebinding prevention)
  - `redirects(0)` prevents redirect-based bypass
  - 30-second connection timeout and 100 MB download size limit enforced
- **EGARCH/GJRGARCH function signatures** corrected in the quick reference appendix (EN and PT-BR books)
- Fixed all Clippy warnings in Hayashi and Greeners; `cargo clippy -- -D warnings` now passes in both repos.
- Updated `argmin` and `argmin-math` in Greeners to resolve `RUSTSEC-2024-0384` (unmaintained `instant` dependency).
- Installed missing R packages (`glmnet`, `systemfit`, `jsonlite`, `MatchIt`, `rdrobust`, `sampleSelection`) so the validation runner now exercises both R and Python references where available.

### Changed

- **`ttest` calculations delegated to Greeners**: the interpreter no longer implements the t-statistic, degrees of freedom, and p-value arithmetic inline. All computation now goes through `greeners::ttest`, keeping the interpreter as a thin dispatcher.

### Removed

- **Unused `anyhow` dependency** removed from `Cargo.toml` (contributed by Charles Shaw)

### Internal / CI

- Format check (`cargo fmt --check`) and Windows smoke test restored to CI pipeline (contributed by Charles Shaw)
- Dead code warnings silenced in `ttest` dispatch path
- Empirical validation runner now uses both R and Python references; documentation updated to reflect the change.
- All 40 validation cases pass; `hay validate` reports overall status `pass`.

## [0.2.3] — 2026-06-25

### Added

- **`codebook(df)`**: detailed variable description — type, unique values, missing, range, percentiles
- **`swilk(df, var)`**: Shapiro-Wilk normality test (Royston 1995, 3 ≤ n ≤ 5000)
- **`sfrancia(df, var)`**: Shapiro-Francia normality test (Royston 1993, 5 ≤ n ≤ 5000)
- **`sktest(df, var)`**: Skewness/Kurtosis tests (Jarque-Bera + D'Agostino)
- **`mutate(df, col1=expr1, col2=expr2)`**: generate multiple columns at once, pipe-friendly
- **`group_by(df, by, stat, vars...)`**: pipe-friendly aggregation by group
- **`pivot_longer(df, stubs=[], i=, j=)`**: expressive wide-to-long reshape
- **`pivot_wider(df, i=, j=, values=)`**: expressive long-to-wide reshape
- **`select()`**: alias for `keep`, natural in pipe chains
- **`generate()` as function call**: `generate(df, col=expr)` works in pipes, modifies in-place
- **`print()` multi-arg**: `print(a, b, c, sep=", ", end="")` with separator and line ending
- **`summarize()` returns dict**: silent when captured (`let s = summarize(df, x)`), prints when standalone
- **`resolve_var_list()`**: 16 commands now accept bare, string, variable, and list-of-strings for column names
- **Pipe assigns back**: standalone `df |> f()` modifies `df`; `let r = df |> f()` preserves `df`
- **Error messages**: source line preview with `^`, Levenshtein "did you mean?", stack traces for nested functions, `expected X, got Y` type mismatch
- **`Expr::Pipe`**: AST node preserves pipe source for assign-back semantics

### Fixed

- Keywords followed by `(` now parse as function calls (e.g. `generate(df, col=expr)`)
- Parser line numbers: correctly track lines after newlines
- `MomentHelpers` now exported from Greeners (was missing from lib.rs)

## [0.2.2] — 2026-06-24

### Added

- **`%` (modulo operator)**: `10 % 3` → `1`, works on int and float, including inside `generate`
- **`**` (power alias)**: alternative to `^` for users coming from Python/JS (`2 ** 10` → `1024`)
- **Compound assignment**: `+=`, `-=`, `*=`, `/=`, `%=` desugar to `x = x op expr`
- **`gmm()`**: generic two-step efficient GMM with Hansen J-test for overidentification
- **`cmnlogit()`**: conditional multinomial logit (McFadden's choice model)
- **`help(about)`**: project info derived from Cargo.toml (version, license, author, repo)
- **`help(license)`**: GPL-3.0 notice derived from Cargo.toml metadata
- **README badges**: license, Rust edition, version, crates.io, CI status

### Fixed

- **Formula parsing unified**: all 53 estimators now accept both bare formulas (`y ~ x1 + x2`) and string formulas (`"y ~ x1 + x2"`), enabling dynamic formula composition

## [0.2.1] — 2026-06-24

### Fixed

- **Scalar math functions**: `sqrt()`, `abs()`, `ln()`, `exp()`, `pow()`, `log2()`, `log10()`, `sin()`, `cos()`, `tan()`, `ceil()`, `floor()`, `round()`, `sign()`, `factorial()`, `normalden()`, `invnormal()`, `mod()`, `atan2()`, `max()`, `min()`, `comb()` now work as standalone expressions (previously only worked inside `generate`)

## [0.2.0] — 2026-06-24

### Breaking Changes

- **Extension**: `.hy` → `.hay` (avoids conflict with [hylang.org](https://hylang.org))
- **Binary**: `hayashi` → `hay`
- **Directory**: `exemplos/` → `examples/`, filenames in English
- **`push`/`pop`**: now mutate in-place (like Python/JS/Rust), previously returned new list
- **`import`**: now namespaced by default (`import("mod")` → `mod::func()`)
- **History file**: `.hayashi_history` → `.hay_history`

### Added

- **CI/CD** (GitHub Actions): `cargo fmt` + `cargo clippy` + `cargo test` on Linux/macOS/Windows; release workflow builds stripped binaries for 4 targets on tag push
- **Namespaces**: `import("mod")` → `mod::func()`, `import("mod", as=alias)` → `alias::func()`, `import("mod", only=["f"])` → `f()` direct access. Parser supports `::` (ColonColon token)
- **REPL improvements**: tab completion for keywords + env variables, syntax highlighting (keywords blue, strings green, numbers yellow, comments gray), colored `hay>` prompt, fish-style history hints
- **Date/time**: `date("YYYY-MM-DD")` and `datetime("YYYY-MM-DD HH:MM:SS")` return Unix timestamps; `generate df Y = year(col)`, `month()`, `day()`, `hour()`, `minute()`, `second()`, `dow()` extract components from DateTime columns or float timestamps
- **Collinearity detection**: `linalg::drop_collinear` (QR-based) across 9 estimators (OLS, IV, Logit, Probit, GLM, Poisson, NegBin, MNLogit, GMM). Stata-style display: `(omitted)` inline in coefficient table + `note:` in footer
- **Pipe with closures**: `value |> |x| x * 3` works in expressions and inside `generate`
- **`eval_col_expr` accesses env**: `generate` and `filter` resolve user-defined functions and scalar variables (e.g., `filter(df, ts >= cutoff)` where `cutoff` is a `let`)
- **Opts accept variables**: `cov=my_var` resolves variable; falls back to string if undefined (so `cov=robust` still works)
- **`esttab` accepts lists**: `esttab(models)` where `models` is built with `push` in a loop
- **`Expr::Apply`** AST node for closure application via pipe
- **VS Code extension 0.2.0**: `.hay` extension, f-string highlighting, 46 estimators, datetime/namespace/pipe/`::` operator support
- **Author metadata**: Cargo.toml and README

### Fixed

- **Stack overflow on Windows/macOS**: main thread spawns with 32 MB stack (debug builds use ~10x more stack per frame)
- **Cross-platform tests**: `std::env::temp_dir()` replaces hardcoded `/tmp/` paths (Windows `os error 3`)
- **Package manager**: `hay install user/repo` uses correct `user/repo/` directory structure

### Changed

- **Greeners** (1.4.5-dev): `Arc<Column>` COW for zero-copy `select`/`drop`/`keep`/`rename`; `omitted_vars` now `Vec<(usize, String)>` for positional display; `x_clean` field on `OlsResult`
- **Parser**: opt values parsed as full expressions (not forced to `Expr::Str`); bare identifiers fall back to string on undefined variable
- **`maybe_filter_df`**: now `&mut self` (eval_col_expr needs env access)
- Test count: 387 → 389
- Example count: 59 → 60

## [0.1.0] — 2026-06-15

Initial release.

- 46 estimators: OLS, IV, Logit, Probit, Poisson, NegBin, Tobit, Heckman, FE, RE, Arellano-Bond, System GMM, ARIMA, GARCH, VAR, VECM, Lasso, Ridge, DID, RD, Cox, Fama-MacBeth, and more
- Stata-like syntax with modern language features (closures, pipe, match, f-strings, try/catch)
- 8 I/O formats: CSV, TSV, JSON, DTA, Excel, Parquet, SQLite, ODBC
- Plugin system: auto-load, package manager (`hay install user/repo`), URL import
- Post-estimation: test, nlcom, margins, bootstrap, esttab, vif, hausman, predict
- VS Code extension with syntax highlighting
- 387 tests, 59 examples, ~110 help topics
- 100% Rust — no C, no Fortran, no system BLAS/LAPACK
