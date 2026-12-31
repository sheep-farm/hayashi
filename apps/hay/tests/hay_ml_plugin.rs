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
