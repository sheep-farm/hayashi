//! Permutation flow-shop scheduling: Johnson's exact rule for two machines
//! and the deterministic NEH heuristic for more machines.

use crate::util::{
    arg, numeric_matrix, option_string, reject_unknown_options, require_finite_matrix,
};
use hay_plugin_api::PluginValue;
use std::collections::BTreeMap;

fn makespan(processing: &[Vec<f64>], sequence: &[usize]) -> f64 {
    let machines = processing.first().map(Vec::len).unwrap_or(0);
    let mut completion = vec![0.0f64; machines];
    for &job in sequence {
        for machine in 0..machines {
            if machine == 0 {
                completion[0] += processing[job][0];
            } else {
                completion[machine] =
                    completion[machine].max(completion[machine - 1]) + processing[job][machine];
            }
        }
    }
    completion.last().copied().unwrap_or(0.0)
}

fn johnson(processing: &[Vec<f64>]) -> Vec<usize> {
    let jobs = processing.len();
    let last_machine = processing[0].len() - 1;
    let mut remaining: Vec<usize> = (0..jobs).collect();
    let mut front = Vec::with_capacity(jobs);
    let mut back = Vec::with_capacity(jobs);
    while !remaining.is_empty() {
        let mut best_position = 0usize;
        let mut best_value = f64::INFINITY;
        let mut best_first = true;
        for (position, &job) in remaining.iter().enumerate() {
            let first = processing[job][0];
            let last = processing[job][last_machine];
            let (value, on_first) = if first <= last {
                (first, true)
            } else {
                (last, false)
            };
            if value < best_value - 1e-12 {
                best_value = value;
                best_position = position;
                best_first = on_first;
            }
        }
        let job = remaining.remove(best_position);
        if best_first {
            front.push(job);
        } else {
            back.push(job);
        }
    }
    front.extend(back.into_iter().rev());
    front
}

fn neh(processing: &[Vec<f64>]) -> Vec<usize> {
    let jobs = processing.len();
    let totals: Vec<f64> = processing
        .iter()
        .map(|row| row.iter().sum::<f64>())
        .collect();
    let mut order: Vec<usize> = (0..jobs).collect();
    order.sort_by(|&a, &b| {
        totals[b]
            .partial_cmp(&totals[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    let mut sequence = Vec::with_capacity(jobs);
    for job in order {
        let mut best_sequence = None;
        let mut best_value = f64::INFINITY;
        for position in 0..=sequence.len() {
            let mut candidate = sequence.clone();
            candidate.insert(position, job);
            let value = makespan(processing, &candidate);
            if value < best_value - 1e-12 {
                best_value = value;
                best_sequence = Some(candidate);
            }
        }
        sequence = best_sequence.expect("at least one insertion position");
    }
    sequence
}

pub(crate) fn handle_flow_shop(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["method"])?;
    let processing = numeric_matrix(arg(args, 0, "processing")?, "processing")?;
    if processing.is_empty() || processing[0].is_empty() {
        return Err("flow_shop: processing-time matrix cannot be empty".into());
    }
    let machines = processing[0].len();
    for (job_index, row) in processing.iter().enumerate() {
        if row.len() != machines {
            return Err(format!(
                "flow_shop: job {job_index} has {} machine times, expected {machines}",
                row.len()
            ));
        }
    }
    require_finite_matrix(&processing, "processing")?;
    if let Some((job, machine, value)) = processing
        .iter()
        .enumerate()
        .flat_map(|(job_index, row)| {
            row.iter()
                .enumerate()
                .map(move |(machine_index, value)| (job_index, machine_index, *value))
        })
        .find(|(_, _, value)| *value < 0.0)
    {
        return Err(format!(
            "flow_shop: processing[{job},{machine}] must be non-negative, got {value}"
        ));
    }
    let method = option_string(options, "method")?
        .unwrap_or_else(|| "auto".into())
        .to_ascii_lowercase();
    let jobs = processing.len();
    let (sequence, optimal, method_name) = match (method.as_str(), machines) {
        ("johnson", 2) => (johnson(&processing), true, "johnson"),
        ("johnson", _) => {
            return Err("flow_shop: johnson method requires exactly 2 machines".into())
        }
        ("neh", _) => (neh(&processing), false, "neh"),
        ("auto", 1) => ((0..jobs).collect(), true, "single-machine"),
        ("auto", 2) => (johnson(&processing), true, "johnson"),
        ("auto", _) => (neh(&processing), false, "neh"),
        ("single-machine", 1) => ((0..jobs).collect(), true, "single-machine"),
        (other, _) => {
            return Err(format!(
                "flow_shop: method '{other}' unknown (use auto, johnson or neh)"
            ))
        }
    };
    let value = makespan(&processing, &sequence);
    Ok(PluginValue::dict(vec![
        (
            "status",
            PluginValue::Text(if optimal { "optimal" } else { "feasible" }.into()),
        ),
        ("optimal", PluginValue::Bool(optimal)),
        ("method", PluginValue::Text(method_name.into())),
        (
            "sequence",
            PluginValue::int_array(sequence.iter().map(|&job| job as i64).collect::<Vec<_>>()),
        ),
        ("makespan", PluginValue::Float(value)),
        ("n_jobs", PluginValue::Int(jobs as i64)),
        ("n_machines", PluginValue::Int(machines as i64)),
        ("backend", PluginValue::Text("builtin-flow-shop".into())),
    ]))
}
