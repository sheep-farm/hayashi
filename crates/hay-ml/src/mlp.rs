//! Tiny offline multilayer perceptron: one hidden layer, deterministic seed,
//! full-batch Adam, regression or binary classification.
//!
//! Weights live in the returned `PluginModel` extras, so the model survives the
//! host's `Value::Model` round-trip and can be passed back to `mlp_predict`.

use hay_plugin_api::{PluginModel, PluginTable, PluginValue};
use std::collections::BTreeMap;

use crate::{
    arg, as_text, numeric_column, numeric_vec, option_f64, option_u64, option_usize,
    reject_unknown_options, string_list,
};

const FORMAT: &str = "hay-ml-mlp-v1";
const MAX_HIDDEN: usize = 512;
const MAX_EPOCHS: usize = 100_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Task {
    Regression,
    Classification,
}

impl Task {
    fn as_str(self) -> &'static str {
        match self {
            Self::Regression => "regression",
            Self::Classification => "classification",
        }
    }

    fn parse(value: &str) -> Result<Option<Self>, String> {
        match value.to_ascii_lowercase().as_str() {
            "auto" => Ok(None),
            "regression" | "reg" => Ok(Some(Self::Regression)),
            "classification" | "class" | "binary" => Ok(Some(Self::Classification)),
            other => Err(format!(
                "mlp_train: task '{other}' unknown (use auto, regression or classification)"
            )),
        }
    }
}

struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / ((1_u64 << 53) as f64)
    }
}

fn sigmoid(value: f64) -> f64 {
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let exp = value.exp();
        exp / (1.0 + exp)
    }
}

struct Mlp {
    task: Task,
    feature_names: Vec<String>,
    means: Vec<f64>,
    scales: Vec<f64>,
    y_mean: f64,
    y_scale: f64,
    hidden: usize,
    w1: Vec<f64>,
    b1: Vec<f64>,
    w2: Vec<f64>,
    b2: f64,
}

impl Mlp {
    fn hidden_forward(&self, x: &[f64]) -> (Vec<f64>, f64) {
        let hidden = self.hidden;
        let dim = x.len();
        let mut activations = vec![0.0_f64; hidden];
        for j in 0..hidden {
            let mut sum = self.b1[j];
            for k in 0..dim {
                sum += self.w1[j * dim + k] * x[k];
            }
            activations[j] = sum.tanh();
        }
        let mut output = self.b2;
        for j in 0..hidden {
            output += self.w2[j] * activations[j];
        }
        (activations, output)
    }

    fn forward_standardized(&self, x: &[f64]) -> (Vec<f64>, f64) {
        if self.hidden == 0 {
            let mut output = self.b2;
            for (weight, value) in self.w2.iter().zip(x) {
                output += weight * value;
            }
            (Vec::new(), output)
        } else {
            self.hidden_forward(x)
        }
    }

    fn normalize_features(&self, row: &[f64]) -> Vec<f64> {
        row.iter()
            .enumerate()
            .map(|(index, value)| (value - self.means[index]) / self.scales[index])
            .collect()
    }

    fn predict_one(&self, row: &[f64]) -> (f64, f64) {
        let standardized = self.normalize_features(row);
        let (_, output) = self.forward_standardized(&standardized);
        match self.task {
            Task::Regression => {
                let prediction = self.y_mean + self.y_scale * output;
                (prediction, f64::NAN)
            }
            Task::Classification => {
                let probability = sigmoid(output);
                let label = if probability >= 0.5 { 1.0 } else { 0.0 };
                (label, probability)
            }
        }
    }
}

fn norm_features(rows: &[Vec<f64>], features: usize) -> (Vec<f64>, Vec<f64>) {
    let count = rows.len() as f64;
    let mut means = vec![0.0_f64; features];
    for row in rows {
        for (j, value) in row.iter().enumerate() {
            means[j] += value;
        }
    }
    for mean in &mut means {
        *mean /= count;
    }
    let mut scales = vec![0.0_f64; features];
    for row in rows {
        for (j, value) in row.iter().enumerate() {
            scales[j] += (value - means[j]).powi(2);
        }
    }
    for scale in &mut scales {
        *scale = (*scale / count).sqrt();
        if *scale < 1e-12 {
            *scale = 1.0;
        }
    }
    (means, scales)
}

fn adam_step(
    params: &mut [f64],
    grads: &[f64],
    first_moment: &mut [f64],
    second_moment: &mut [f64],
    learning_rate: f64,
    l2: f64,
    timestep: f64,
) {
    let beta1: f64 = 0.9;
    let beta2: f64 = 0.999;
    let epsilon = 1e-8;
    let correction1 = 1.0 - beta1.powf(timestep);
    let correction2 = 1.0 - beta2.powf(timestep);
    for index in 0..params.len() {
        let gradient = grads[index] + l2 * params[index];
        first_moment[index] = beta1 * first_moment[index] + (1.0 - beta1) * gradient;
        second_moment[index] = beta2 * second_moment[index] + (1.0 - beta2) * gradient * gradient;
        let m_hat = first_moment[index] / correction1;
        let v_hat = second_moment[index] / correction2;
        params[index] -= learning_rate * m_hat / (v_hat.sqrt() + epsilon);
    }
}

fn build_model(model: &Mlp, fit_metrics: Vec<(&str, f64)>) -> PluginModel {
    let summary = format!(
        "ML-MLP({}, hidden={}, n={})",
        model.task.as_str(),
        model.hidden,
        fit_metrics
            .iter()
            .find(|(key, _)| *key == "n_obs")
            .map(|(_, value)| *value as usize)
            .unwrap_or(0)
    );
    let mut display = format!(
        "\n{:=^72}\n  Local ML-MLP  |  task: {}  |  hidden: {}\n",
        " AI ",
        model.task.as_str(),
        model.hidden
    );
    for (key, value) in &fit_metrics {
        display.push_str(&format!("  {:<16} {:.6}\n", key, value));
    }
    display.push_str(&format!("{:=^72}", ""));
    let mut result = PluginModel::new("MlMlpResult", summary).with_display(display);
    for (key, value) in fit_metrics {
        result.fit.insert(key.to_string(), value);
    }
    result
        .extras
        .insert("format".into(), PluginValue::Text(FORMAT.into()));
    result
        .extras
        .insert("task".into(), PluginValue::Text(model.task.as_str().into()));
    result.extras.insert(
        "feature_names".into(),
        PluginValue::string_array(model.feature_names.clone()),
    );
    result.extras.insert(
        "means".into(),
        PluginValue::float_array(model.means.clone()),
    );
    result.extras.insert(
        "scales".into(),
        PluginValue::float_array(model.scales.clone()),
    );
    result
        .extras
        .insert("y_mean".into(), PluginValue::Float(model.y_mean));
    result
        .extras
        .insert("y_scale".into(), PluginValue::Float(model.y_scale));
    result
        .extras
        .insert("hidden".into(), PluginValue::Int(model.hidden as i64));
    result
        .extras
        .insert("w1".into(), PluginValue::float_array(model.w1.clone()));
    result
        .extras
        .insert("b1".into(), PluginValue::float_array(model.b1.clone()));
    result
        .extras
        .insert("w2".into(), PluginValue::float_array(model.w2.clone()));
    result
        .extras
        .insert("b2".into(), PluginValue::Float(model.b2));
    result
}

pub(crate) fn handle_mlp_train(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["hidden", "epochs", "lr", "seed", "task", "l2"])?;
    let table = arg(args, 0, "data")?
        .as_table()
        .ok_or_else(|| "mlp_train: first argument must be a DataFrame/table".to_string())?;
    let y_name = as_text(arg(args, 1, "y column")?, "y column")?;
    let feature_names = string_list(arg(args, 2, "x columns")?, "x columns")?;
    if feature_names.is_empty() {
        return Err("mlp_train: x columns cannot be empty".into());
    }
    let hidden = option_usize(options, "hidden", 8)?;
    if hidden > MAX_HIDDEN {
        return Err(format!("mlp_train: hidden must be at most {MAX_HIDDEN}"));
    }
    let epochs = option_usize(options, "epochs", 300)?;
    if epochs == 0 || epochs > MAX_EPOCHS {
        return Err(format!(
            "mlp_train: epochs must be between 1 and {MAX_EPOCHS}"
        ));
    }
    let learning_rate = option_f64(options, "lr", 0.03)?;
    if !learning_rate.is_finite() || learning_rate <= 0.0 {
        return Err("mlp_train: lr must be a positive finite number".into());
    }
    let l2 = option_f64(options, "l2", 0.0)?;
    if !l2.is_finite() || l2 < 0.0 {
        return Err("mlp_train: l2 must be a non-negative finite number".into());
    }
    let seed = if options.contains_key("seed") {
        option_u64(options, "seed", 42)?
    } else {
        // `set_seed()` appends the interpreter seed as a trailing argument.
        match args.get(3) {
            Some(value) if value.as_i64().is_some() => value.as_i64().unwrap() as u64,
            Some(value) if value.as_f64().is_some() => {
                let raw = value.as_f64().unwrap();
                if raw.is_finite() && raw >= 0.0 {
                    raw as u64
                } else {
                    42
                }
            }
            _ => 42,
        }
    };
    let requested_task = match options.get("task") {
        Some(value) => Task::parse(as_text(value, "task")?)?,
        None => None,
    };
    let rows = table.num_rows();
    if rows == 0 {
        return Err("mlp_train: table has no rows".into());
    }

    let mut y = numeric_column(table, y_name)?;
    if y.iter().any(|value| !value.is_finite()) {
        return Err(format!(
            "mlp_train: y column '{y_name}' contains non-finite values"
        ));
    }
    let mut feature_columns = Vec::with_capacity(feature_names.len());
    for name in &feature_names {
        let column = numeric_column(table, name)?;
        if column.iter().any(|value| !value.is_finite()) {
            return Err(format!(
                "mlp_train: feature column '{name}' contains non-finite values"
            ));
        }
        feature_columns.push(column);
    }
    let task = match requested_task {
        Some(task) => task,
        None => {
            let binary = y.iter().all(|value| {
                (value - value.round()).abs() <= 1e-12 && (*value == 0.0 || *value == 1.0)
            });
            if binary {
                Task::Classification
            } else {
                Task::Regression
            }
        }
    };
    if task == Task::Classification
        && y.iter()
            .any(|value| (value - value.round()).abs() > 1e-12 || (*value != 0.0 && *value != 1.0))
    {
        return Err("mlp_train: classification requires y values in {0, 1}".into());
    }

    let features = feature_names.len();
    let mut rows_x = Vec::with_capacity(rows);
    for row in 0..rows {
        rows_x.push(
            feature_columns
                .iter()
                .map(|column| column[row])
                .collect::<Vec<f64>>(),
        );
    }
    let (means, scales) = norm_features(&rows_x, features);
    let normalized_x: Vec<Vec<f64>> = rows_x
        .iter()
        .map(|row| {
            row.iter()
                .enumerate()
                .map(|(index, value)| (value - means[index]) / scales[index])
                .collect()
        })
        .collect();

    let (y_mean, y_scale, normalized_y) = match task {
        Task::Classification => (0.0, 1.0, y.clone()),
        Task::Regression => {
            let count = y.len() as f64;
            let mean = y.iter().sum::<f64>() / count;
            let variance = y.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / count;
            let mut scale = variance.sqrt();
            if scale < 1e-12 {
                scale = 1.0;
            }
            let normalized = y
                .iter()
                .map(|value| (value - mean) / scale)
                .collect::<Vec<f64>>();
            (mean, scale, normalized)
        }
    };
    y.clear();

    let mut rng = Rng::new(seed);
    let limit1 = if hidden > 0 {
        (6.0 / (features + hidden) as f64).sqrt()
    } else {
        0.0
    };
    let mut w1 = vec![0.0_f64; hidden * features];
    for weight in &mut w1 {
        *weight = (rng.next_f64() * 2.0 - 1.0) * limit1;
    }
    let mut b1 = vec![0.0_f64; hidden];
    let limit2 = if hidden > 0 {
        (6.0 / (hidden + 1) as f64).sqrt()
    } else {
        (6.0 / (features + 1) as f64).sqrt()
    };
    let output_fan = if hidden > 0 { hidden } else { features };
    let mut w2 = vec![0.0_f64; output_fan];
    for weight in &mut w2 {
        *weight = (rng.next_f64() * 2.0 - 1.0) * limit2;
    }
    let mut b2 = 0.0_f64;

    let mut first_w1 = vec![0.0_f64; w1.len()];
    let mut second_w1 = vec![0.0_f64; w1.len()];
    let mut first_b1 = vec![0.0_f64; b1.len()];
    let mut second_b1 = vec![0.0_f64; b1.len()];
    let mut first_w2 = vec![0.0_f64; w2.len()];
    let mut second_w2 = vec![0.0_f64; w2.len()];
    let mut first_b2 = [0.0_f64; 1];
    let mut second_b2 = [0.0_f64; 1];

    let mut model = Mlp {
        task,
        feature_names: feature_names.clone(),
        means: means.clone(),
        scales: scales.clone(),
        y_mean,
        y_scale,
        hidden,
        w1: w1.clone(),
        b1: b1.clone(),
        w2: w2.clone(),
        b2,
    };

    for epoch in 0..epochs {
        let mut gw1 = vec![0.0_f64; w1.len()];
        let mut gb1 = vec![0.0_f64; b1.len()];
        let mut gw2 = vec![0.0_f64; w2.len()];
        let mut gb2 = 0.0_f64;
        let count = rows as f64;
        for (row_index, x) in normalized_x.iter().enumerate() {
            let target = normalized_y[row_index];
            let (activations, output) = model.forward_standardized(x);
            let delta_output = match task {
                Task::Regression => 2.0 * (output - target) / count,
                Task::Classification => (sigmoid(output) - target) / count,
            };
            if hidden > 0 {
                gb2 += delta_output;
                for j in 0..hidden {
                    gw2[j] += delta_output * activations[j];
                    let hidden_delta =
                        model.w2[j] * delta_output * (1.0 - activations[j] * activations[j]);
                    gb1[j] += hidden_delta;
                    for k in 0..features {
                        gw1[j * features + k] += hidden_delta * x[k];
                    }
                }
            } else {
                gb2 += delta_output;
                for k in 0..features {
                    gw2[k] += delta_output * x[k];
                }
            }
        }
        let timestep = (epoch + 1) as f64;
        adam_step(
            &mut w1,
            &gw1,
            &mut first_w1,
            &mut second_w1,
            learning_rate,
            l2,
            timestep,
        );
        adam_step(
            &mut b1,
            &gb1,
            &mut first_b1,
            &mut second_b1,
            learning_rate,
            0.0,
            timestep,
        );
        adam_step(
            &mut w2,
            &gw2,
            &mut first_w2,
            &mut second_w2,
            learning_rate,
            l2,
            timestep,
        );
        adam_step(
            std::slice::from_mut(&mut b2),
            std::slice::from_ref(&gb2),
            &mut first_b2,
            &mut second_b2,
            learning_rate,
            0.0,
            timestep,
        );
        model.w1.copy_from_slice(&w1);
        model.b1.copy_from_slice(&b1);
        model.w2.copy_from_slice(&w2);
        model.b2 = b2;
    }

    let mut fit_metrics = vec![
        ("n_obs", rows as f64),
        ("n_features", features as f64),
        ("hidden", hidden as f64),
        ("epochs", epochs as f64),
        ("lr", learning_rate),
        ("l2", l2),
        ("seed", seed as f64),
    ];
    match task {
        Task::Regression => {
            let mut sse = 0.0_f64;
            let mut normalized_mse = 0.0_f64;
            let mean_y = y_mean;
            for (row_index, x) in rows_x.iter().enumerate() {
                let standard = model.normalize_features(x);
                let (_, output) = model.forward_standardized(&standard);
                let prediction = y_mean + y_scale * output;
                sse += (prediction - (y_mean + y_scale * normalized_y[row_index])).powi(2);
                let target = normalized_y[row_index];
                normalized_mse += (output - target).powi(2);
            }
            let sst: f64 = normalized_y
                .iter()
                .map(|value| (value * y_scale + y_mean - mean_y).powi(2))
                .sum();
            let r2 = if sst > 1e-12 { 1.0 - sse / sst } else { 0.0 };
            fit_metrics.push(("rmse", (sse / rows as f64).sqrt()));
            fit_metrics.push(("loss", normalized_mse / rows as f64));
            fit_metrics.push(("r2", r2));
        }
        Task::Classification => {
            let mut bce = 0.0_f64;
            let mut correct = 0usize;
            for (row_index, x) in rows_x.iter().enumerate() {
                let standard = model.normalize_features(x);
                let (_, output) = model.forward_standardized(&standard);
                let probability = sigmoid(output).clamp(1e-12, 1.0 - 1e-12);
                let target = normalized_y[row_index];
                bce += -(target * probability.ln() + (1.0 - target) * (1.0 - probability).ln());
                let predicted = if probability >= 0.5 { 1.0 } else { 0.0 };
                if (predicted - target).abs() < 0.5 {
                    correct += 1;
                }
            }
            fit_metrics.push(("loss", bce / rows as f64));
            fit_metrics.push(("accuracy", correct as f64 / rows as f64));
        }
    }

    Ok(PluginValue::Model(build_model(&model, fit_metrics)))
}

fn extra_values<'a>(model: &'a PluginModel, key: &str) -> Result<&'a PluginValue, String> {
    model
        .extras
        .get(key)
        .ok_or_else(|| format!("mlp_predict: model is missing '{key}'"))
}

fn extra_text<'a>(model: &'a PluginModel, key: &str) -> Result<&'a str, String> {
    extra_values(model, key)?
        .as_str()
        .ok_or_else(|| format!("mlp_predict: model field '{key}' must be text"))
}

fn extra_numeric(model: &PluginModel, key: &str) -> Result<Vec<f64>, String> {
    numeric_vec(extra_values(model, key)?, key)
}

fn extra_f64(model: &PluginModel, key: &str) -> Result<f64, String> {
    extra_values(model, key)?
        .as_f64()
        .ok_or_else(|| format!("mlp_predict: model field '{key}' must be numeric"))
}

fn extract_model(value: &PluginValue) -> Result<Mlp, String> {
    let model = match value {
        PluginValue::Model(model) => model,
        _ => return Err("mlp_predict: first argument must be an ml::mlp_train model".into()),
    };
    if extra_text(model, "format")? != FORMAT {
        return Err("mlp_predict: unsupported model format".into());
    }
    let task = Task::parse(extra_text(model, "task")?)?
        .ok_or_else(|| "mlp_predict: model task cannot be auto".to_string())?;
    let feature_names = string_list(extra_values(model, "feature_names")?, "feature_names")?;
    let means = extra_numeric(model, "means")?;
    let scales = extra_numeric(model, "scales")?;
    let hidden = extra_f64(model, "hidden")?.round() as usize;
    let w1 = extra_numeric(model, "w1")?;
    let b1 = extra_numeric(model, "b1")?;
    let w2 = extra_numeric(model, "w2")?;
    let b2 = extra_f64(model, "b2")?;
    let y_mean = extra_f64(model, "y_mean")?;
    let y_scale = extra_f64(model, "y_scale")?;
    let features = feature_names.len();
    if features == 0
        || means.len() != features
        || scales.len() != features
        || scales
            .iter()
            .any(|&scale| !scale.is_finite() || scale == 0.0)
    {
        return Err("mlp_predict: invalid feature metadata in model".into());
    }
    let expected_w2 = if hidden > 0 { hidden } else { features };
    if w2.len() != expected_w2 {
        return Err("mlp_predict: invalid output weights in model".into());
    }
    if hidden > 0 && (w1.len() != hidden * features || b1.len() != hidden) {
        return Err("mlp_predict: invalid hidden weights in model".into());
    }
    if hidden == 0 && (!w1.is_empty() || !b1.is_empty()) {
        return Err("mlp_predict: invalid linear weights in model".into());
    }
    Ok(Mlp {
        task,
        feature_names,
        means,
        scales,
        y_mean,
        y_scale,
        hidden,
        w1,
        b1,
        w2,
        b2,
    })
}

pub(crate) fn handle_mlp_predict(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &[])?;
    if args.len() < 2 {
        return Err("mlp_predict: expected (model, table)".into());
    }
    let model = extract_model(&args[0])?;
    let table = args[1]
        .as_table()
        .ok_or_else(|| "mlp_predict: second argument must be a DataFrame/table".to_string())?;
    let rows = table.num_rows();
    let mut columns = Vec::with_capacity(model.feature_names.len());
    for name in &model.feature_names {
        let column = numeric_column(table, name)?;
        if column.iter().any(|value| !value.is_finite()) {
            return Err(format!(
                "mlp_predict: feature column '{name}' contains non-finite values"
            ));
        }
        columns.push(column);
    }
    let mut predictions = Vec::with_capacity(rows);
    let mut probabilities = vec![f64::NAN; rows];
    for row in 0..rows {
        let values = columns
            .iter()
            .map(|column| column[row])
            .collect::<Vec<f64>>();
        let (prediction, probability) = model.predict_one(&values);
        predictions.push(prediction);
        probabilities[row] = probability;
    }
    let output = match model.task {
        Task::Regression => vec![("prediction".to_string(), predictions)],
        Task::Classification => vec![
            ("probability".to_string(), probabilities),
            ("prediction".to_string(), predictions),
        ],
    };
    let table = PluginTable::from_f64_columns(output).map_err(|error| error.to_string())?;
    Ok(PluginValue::Table(table))
}

pub(crate) fn handle_mlp_info(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &[])?;
    let value = arg(args, 0, "model")?;
    let plugin_model = match value {
        PluginValue::Model(model) => model,
        _ => return Err("mlp_info: argument must be an ml::mlp_train model".into()),
    };
    let model = extract_model(value)?;
    let fit = PluginValue::Dict(
        plugin_model
            .fit
            .iter()
            .map(|(key, value)| (key.clone(), PluginValue::Float(*value)))
            .collect(),
    );
    Ok(PluginValue::dict(vec![
        ("backend", PluginValue::Text("builtin-mlp".into())),
        ("format", PluginValue::Text(FORMAT.into())),
        ("task", PluginValue::Text(model.task.as_str().into())),
        (
            "feature_names",
            PluginValue::string_array(model.feature_names.clone()),
        ),
        (
            "n_features",
            PluginValue::Int(model.feature_names.len() as i64),
        ),
        ("hidden", PluginValue::Int(model.hidden as i64)),
        ("fit", fit),
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn random_stream_is_deterministic() {
        let mut a = Rng::new(7);
        let mut b = Rng::new(7);
        for _ in 0..8 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
    }

    #[test]
    fn sigmoid_is_stable_at_extremes() {
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-15);
        assert!(sigmoid(1000.0).is_finite());
        assert!(sigmoid(-1000.0).is_finite());
    }
}
