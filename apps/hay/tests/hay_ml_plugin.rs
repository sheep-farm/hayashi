use hay_ml::MlPlugin;
use hayashi_lang::lang::host_api::Session;

fn session() -> Session {
    let mut session = Session::new();
    session
        .register_plugin("ml", Box::new(MlPlugin::new()))
        .expect("register ml plugin");
    session
        .register_extension(std::sync::Arc::new(hay_econ::EconExtension::new()))
        .expect("register hay-econ extension");
    session
}

#[test]
fn ml_local_embeddings_and_cosine() {
    let mut session = session();
    let metadata = session.interp.plugin_metadata("ml").unwrap();
    assert_eq!(metadata.name, "ml");
    assert_eq!(metadata.api_version, 2);
    assert!(metadata.version.starts_with("0.3.0"));

    let result = session.run(
        r#"
import("ml")

let tokens = ml::tokenize("Hello, Local ML!")
assert(len(tokens) == 3, "token count")

let v = ml::embed("Local ML in Hayashi", dims=16, ngrams=2)
assert(len(v) == 16, "embedding length")
assert(abs(ml::cosine(v, v) - 1.0) < 1e-9, "self cosine")
assert(ml::cosine(v, ml::embed("completely unrelated words", dims=16, ngrams=2)) < 0.5, "different texts")

let df = dataframe({
  "id": ["a", "b"],
  "text": ["alpha beta", "gamma delta"]
})
let emb = ml::embed_table(df, "text", dims=8, ngrams=2, prefix="e")
assert(nrow(emb) == 2, "embedding table rows")
assert(len(emb.e_7) == 2, "embedding table columns")
let alpha = ml::embed("alpha beta", dims=8, ngrams=2)
let gamma = ml::embed("gamma delta", dims=8, ngrams=2)
assert(abs(emb.e_0[0] - alpha[0]) < 1e-12, "table matches single embedding")
assert(abs(emb.e_7[1] - gamma[7]) < 1e-12, "second table row matches")

using namespace ml
let plain = embed("using namespace works", dims=8)
assert(len(plain) == 8, "using namespace embedding")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn ml_local_mlp_regression_and_classification() {
    let mut session = session();
    let result = session.run(
        r#"
import("ml")

let regression_df = dataframe({
  "x1": [-2.0, -1.0, 0.0, 1.0, 2.0],
  "x2": [1.0, 0.0, -1.0, 2.0, -2.0],
  "y": [-4.0, -1.0, 2.0, 1.0, 7.0]
})
// y = 2*x1 - x2 + 1 exactly
let reg = ml::mlp_train(regression_df, "y", ["x1", "x2"], hidden=0, epochs=600, lr=0.05, seed=7)
assert(glance(reg)["r2"][0] > 0.999, "regression r2")
assert(glance(reg)["rmse"][0] < 1e-3, "regression rmse")
let pred = ml::mlp_predict(reg, regression_df)
assert(nrow(pred) == 5, "prediction rows")
assert(abs(pred.prediction[0] + 4.0) < 1e-2, "first prediction")
assert(abs(pred.prediction[4] - 7.0) < 1e-2, "last prediction")

let classification_df = dataframe({
  "x1": [-2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0],
  "x2": [0.5, -0.5, 0.0, 1.0, -1.0, 0.5, -0.5, 0.0],
  "y": [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]
})
let clf = ml::mlp_train(classification_df, "y", ["x1", "x2"], hidden=4, epochs=600, lr=0.05, seed=3, task="classification")
assert(glance(clf)["accuracy"][0] >= 0.99, "classification accuracy")
let prob = ml::mlp_predict(clf, classification_df)
assert(nrow(prob) == 8, "classification prediction rows")
assert(prob.probability[0] < 0.5, "negative class probability")
assert(prob.probability[7] > 0.5, "positive class probability")
assert(prob.prediction[0] == 0.0, "negative class label")
assert(prob.prediction[7] == 1.0, "positive class label")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn ml_rejects_invalid_inputs_cleanly() {
    let mut session = session();
    let result = session.run(
        r#"
import("ml")
let bad = ml::embed("x", dims=0)
"#,
    );
    let error = result.error.expect("expected dimension error");
    assert!(
        error.contains("dims must be between 1 and 4096"),
        "unexpected error: {error}"
    );

    let bad_task = session.run(
        r#"
let df = dataframe({"x": [1.0, 2.0, 3.0], "y": [0.0, 1.0, 2.0]})
let m = ml::mlp_train(df, "y", ["x"], task="classification")
"#,
    );
    let error = bad_task
        .error
        .expect("expected classification target error");
    assert!(
        error.contains("classification requires y values in {0, 1}"),
        "unexpected error: {error}"
    );
}

#[test]
fn ml_smartcore_knn_backend_converses_with_language() {
    let mut session = session();
    let result = session.run(
        r#"
import("ml")

let train = dataframe({
  "x1": [-2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0],
  "x2": [0.5, -0.5, 0.0, 1.0, -1.0, 0.5, -0.5, 0.0],
  "y": [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]
})
let clf = ml::knn_train(train, "y", ["x1", "x2"], k=3, task="classification")
let info = ml::knn_info(clf)
assert(info["backend"] == "smartcore", "backend is smartcore")
assert(info["task"] == "classification", "info task")
assert(info["k"] == 3, "info k")
assert(info["n_train"] == 8, "info n_train")
assert(info["n_features"] == 2, "info n_features")

let pred = ml::knn_predict(clf, train)
assert(nrow(pred) == 8, "classification prediction rows")
assert(pred.prediction[0] == 0.0, "first class")
assert(pred.prediction[7] == 1.0, "last class")
assert(pred.probability[0] < 0.5, "first probability")
assert(pred.probability[7] > 0.5, "last probability")

let reg_df = dataframe({
  "x": [0.0, 1.0, 2.0, 3.0],
  "y": [1.0, 3.0, 5.0, 7.0]
})
let reg = ml::knn_train(reg_df, "y", ["x"], k=2, task="regression", weight="distance", algorithm="linear")
assert(ml::knn_info(reg)["backend"] == "smartcore", "regression backend")
let reg_pred = ml::knn_predict(reg, reg_df)
assert(nrow(reg_pred) == 4, "regression prediction rows")
assert(abs(reg_pred.prediction[0] - 1.0) < 1e-9, "first regression prediction")
assert(abs(reg_pred.prediction[3] - 7.0) < 1e-9, "last regression prediction")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn ml_scaling_metrics_and_knn_extras() {
    let mut session = session();
    let result = session.run(
        r#"
import("ml")
let info = ml::info()
assert(info["plugin"] == "hay-ml", "ml info plugin")
assert(info["namespace"] == "ml", "ml info namespace")
assert(info["pure_rust"], "ml info pure rust")

let df = dataframe({"x": [1.0, 2.0, 3.0], "y": [10.0, 20.0, 30.0]})
let scaler = ml::scaler_fit(df, ["x", "y"])
assert(abs(scaler["means"][0] - 2.0) < 1e-9, "scaler mean x")
assert(abs(scaler["means"][1] - 20.0) < 1e-9, "scaler mean y")
let z = ml::scaler_apply(scaler, df)
assert(abs(z["x"][0] + 1.224744871391589) < 1e-6, "scaler apply x0")
assert(abs(z["y"][2] - 1.224744871391589) < 1e-6, "scaler apply y2")
let z2 = ml::standardize(df, ["x"], prefix="z_")
assert(abs(z2["z_x"][2] - 1.224744871391589) < 1e-6, "standardize prefix")

let cm = ml::metrics([0.0, 1.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0])
assert(cm["task"] == "classification", "metrics classification task")
assert(abs(cm["accuracy"] - 0.75) < 1e-9, "metrics accuracy")
assert(abs(cm["f1_macro"] - (0.8 + 0.6666666666666666) / 2.0) < 1e-6, "metrics macro f1")
assert(nrow(cm["per_class"]) == 2, "metrics per class rows")
assert(len(cm["confusion"]) == 2, "metrics confusion rows")

let rm = ml::metrics([1.0, 2.0, 3.0], [1.0, 2.0, 4.0], task="regression")
assert(rm["task"] == "regression", "metrics regression task")
assert(abs(rm["mse"] - 1.0 / 3.0) < 1e-9, "metrics mse")
assert(abs(rm["rmse"] - 0.5773502691896257) < 1e-6, "metrics rmse")
assert(abs(rm["mae"] - 1.0 / 3.0) < 1e-9, "metrics mae")
assert(abs(rm["r2"] - 0.5) < 1e-9, "metrics r2")

let multi = dataframe({
  "x": [0.0, 0.1, 1.0, 1.1, 2.0, 2.1],
  "y": [0.0, 0.0, 1.0, 1.0, 2.0, 2.0]
})
let knn = ml::knn_train(multi, "y", ["x"], k=1)
assert(ml::knn_info(knn)["task"] == "classification", "knn auto multiclass task")
let pred = ml::knn_predict(knn, multi)
assert(nrow(pred) == 6, "knn multiclass prediction rows")
assert(abs(pred.prediction[0]) < 1e-9, "knn multiclass label 0")
let score = ml::knn_score(knn, multi, "y")
assert(abs(score["accuracy"] - 1.0) < 1e-9, "knn score accuracy")

let scaled_train = dataframe({
  "a": [1.0, 2.0, 3.0, 4.0],
  "b": [100.0, 100.0, 200.0, 200.0],
  "y": [0.0, 0.0, 1.0, 1.0]
})
let k1 = ml::knn_train(scaled_train, "y", ["a", "b"], k=1, scale=true)
assert(ml::knn_info(k1)["scale"], "knn scale flag")
let spec = ml::knn_export(k1)
let k2 = ml::knn_import(spec)
let p1 = ml::knn_predict(k1, scaled_train)
let p2 = ml::knn_predict(k2, scaled_train)
assert(abs(p1.prediction[0] - p2.prediction[0]) < 1e-9, "knn export/import prediction 0")
assert(abs(p1.prediction[3] - p2.prediction[3]) < 1e-9, "knn export/import prediction 3")
assert(abs(p2.prediction[3] - 1.0) < 1e-9, "knn scaled prediction")

let reg_df = dataframe({"x": [0.0, 1.0, 2.0, 3.0], "y": [1.0, 3.0, 5.0, 7.0]})
let mlp = ml::mlp_train(reg_df, "y", ["x"], hidden=2, epochs=10, seed=42)
let mlp_info = ml::mlp_info(mlp)
assert(mlp_info["backend"] == "builtin-mlp", "mlp info backend")
assert(mlp_info["task"] == "regression", "mlp info task")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn ml_trees_and_forests_converse_with_language() {
    let mut session = session();
    let result = session.run(
        r#"
import("ml")

let clf_df = dataframe({
  "x1": [-2.0, -1.0, 0.5, 1.0, 1.5, 2.0],
  "x2": [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
  "y": [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
})
let tree = ml::tree_train(clf_df, "y", ["x1", "x2"], max_depth=3, seed=42)
let tinfo = ml::tree_info(tree)
assert(tinfo["backend"] == "smartcore", "tree backend")
assert(tinfo["model"] == "tree", "tree model")
assert(tinfo["task"] == "classification", "tree task")
let tpred = ml::tree_predict(tree, clf_df)
assert(nrow(tpred) == 6, "tree prediction rows")
assert(abs(tpred.prediction[0]) < 1e-9, "tree first class")
assert(tpred.probability[0] < 0.5, "tree first probability")
let tree_spec = ml::tree_export(tree)
let tree_restored = ml::tree_import(tree_spec)
let tpred2 = ml::tree_predict(tree_restored, clf_df)
assert(abs(tpred.prediction[0] - tpred2.prediction[0]) < 1e-9, "tree export/import prediction")
assert(abs(tpred.probability[0] - tpred2.probability[0]) < 1e-9, "tree export/import probability")

let forest = ml::forest_train(clf_df, "y", ["x1", "x2"], n_trees=15, max_depth=3, seed=42)
let finfo = ml::forest_info(forest)
assert(finfo["model"] == "forest", "forest model")
assert(finfo["n_trees"] == 15, "forest n_trees")
let fpred = ml::forest_predict(forest, clf_df)
assert(nrow(fpred) == 6, "forest prediction rows")
assert(fpred.probability[0] < 0.5, "forest first probability")
let forest_spec = ml::forest_export(forest)
let forest_restored = ml::forest_import(forest_spec)
let fpred2 = ml::forest_predict(forest_restored, clf_df)
assert(abs(fpred.prediction[0] - fpred2.prediction[0]) < 1e-9, "forest export/import prediction")
assert(abs(fpred.probability[0] - fpred2.probability[0]) < 1e-9, "forest export/import probability")

let reg_df = dataframe({
  "x": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
  "y": [0.0, 1.0, 4.0, 9.0, 16.0, 25.0]
})
let reg_tree = ml::tree_train(reg_df, "y", ["x"], task="regression", max_depth=4, seed=42)
assert(ml::tree_info(reg_tree)["task"] == "regression", "regression tree task")
let reg_pred = ml::tree_predict(reg_tree, reg_df)
assert(nrow(reg_pred) == 6, "regression tree rows")
let reg_tree_restored = ml::tree_import(ml::tree_export(reg_tree))
let reg_pred2 = ml::tree_predict(reg_tree_restored, reg_df)
assert(abs(reg_pred2.prediction[0] - reg_pred.prediction[0]) < 1e-9, "regression tree export/import")

let reg_forest = ml::forest_train(reg_df, "y", ["x"], task="regression", n_trees=10, max_depth=4, seed=42)
assert(ml::forest_info(reg_forest)["task"] == "regression", "regression forest task")
let rf_pred = ml::forest_predict(reg_forest, reg_df)
assert(nrow(rf_pred) == 6, "regression forest rows")
let reg_forest_restored = ml::forest_import(ml::forest_export(reg_forest))
let rf_pred2 = ml::forest_predict(reg_forest_restored, reg_df)
assert(abs(rf_pred2.prediction[0] - rf_pred.prediction[0]) < 1e-9, "regression forest export/import")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}
