//! Job-shop scheduling with an explicit per-job machine order, using a
//! deterministic earliest-start list-scheduling heuristic.

use crate::util::{arg, numeric_matrix, reject_unknown_options, require_finite_matrix};
use arrow::array::{ArrayRef, Float64Array, Int64Array};
use hay_plugin_api::{PluginTable, PluginValue};
use std::collections::BTreeMap;
use std::sync::Arc;

fn validate_order(
    order: &[Vec<f64>],
    jobs: usize,
    machines: usize,
) -> Result<Vec<Vec<usize>>, String> {
    if order.len() != jobs {
        return Err(format!(
            "job_shop: order has {} rows, expected {jobs} jobs",
            order.len()
        ));
    }
    let mut converted = Vec::with_capacity(jobs);
    for (job, row) in order.iter().enumerate() {
        if row.len() != machines {
            return Err(format!(
                "job_shop: order row {job} has {} entries, expected {machines} machines",
                row.len()
            ));
        }
        let mut seen = vec![false; machines];
        let mut machines_order = Vec::with_capacity(machines);
        for (step, value) in row.iter().enumerate() {
            if !value.is_finite() || (value - value.round()).abs() > 1e-12 {
                return Err(format!(
                    "job_shop: order[{job},{step}] must be an integer machine index"
                ));
            }
            let machine = value.round();
            if machine < 0.0 || machine >= machines as f64 {
                return Err(format!(
                    "job_shop: order[{job},{step}]={machine} out of range 0..{}",
                    machines - 1
                ));
            }
            let machine = machine as usize;
            if seen[machine] {
                return Err(format!(
                    "job_shop: job {job} visits machine {machine} more than once"
                ));
            }
            seen[machine] = true;
            machines_order.push(machine);
        }
        converted.push(machines_order);
    }
    Ok(converted)
}

pub(crate) fn handle_job_shop(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &[])?;
    let processing = numeric_matrix(arg(args, 0, "processing")?, "processing")?;
    if processing.is_empty() || processing[0].is_empty() {
        return Err("job_shop: processing-time matrix cannot be empty".into());
    }
    let jobs = processing.len();
    let machines = processing[0].len();
    for (job, row) in processing.iter().enumerate() {
        if row.len() != machines {
            return Err(format!(
                "job_shop: job {job} has {} machine times, expected {machines}",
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
            "job_shop: processing[{job},{machine}] must be non-negative, got {value}"
        ));
    }
    let order = if let Some(order_value) = args.get(1) {
        if matches!(order_value, PluginValue::Nil) {
            None
        } else {
            let matrix = numeric_matrix(order_value, "order")?;
            require_finite_matrix(&matrix, "order")?;
            Some(validate_order(&matrix, jobs, machines)?)
        }
    } else {
        None
    };
    let machine_order: Vec<Vec<usize>> =
        order.unwrap_or_else(|| (0..jobs).map(|_| (0..machines).collect()).collect());

    let total_operations = jobs * machines;
    let mut next_operation = vec![0usize; jobs];
    let mut job_ready = vec![0.0f64; jobs];
    let mut machine_ready = vec![0.0f64; machines];
    let mut operations: Vec<(usize, usize, usize, f64, f64)> = Vec::with_capacity(total_operations);
    while operations.len() < total_operations {
        let mut best_job = None;
        let mut best_start = f64::INFINITY;
        let mut best_machine = 0usize;
        for job in 0..jobs {
            let step = next_operation[job];
            if step >= machines {
                continue;
            }
            let machine = machine_order[job][step];
            let start = job_ready[job].max(machine_ready[machine]);
            if start < best_start - 1e-12 {
                best_start = start;
                best_job = Some(job);
                best_machine = machine;
            }
        }
        let Some(job) = best_job else {
            break;
        };
        let step = next_operation[job];
        let duration = processing[job][step];
        let finish = best_start + duration;
        operations.push((job, step, best_machine, best_start, finish));
        job_ready[job] = finish;
        machine_ready[best_machine] = finish;
        next_operation[job] += 1;
    }
    operations.sort_by_key(|&(job, step, _, _, _)| (job, step));
    let makespan = operations
        .iter()
        .map(|&(_, _, _, _, finish)| finish)
        .fold(0.0f64, f64::max);
    let columns: Vec<(String, ArrayRef)> = vec![
        (
            "job".into(),
            Arc::new(Int64Array::from(
                operations
                    .iter()
                    .map(|&(job, _, _, _, _)| job as i64)
                    .collect::<Vec<_>>(),
            )) as ArrayRef,
        ),
        (
            "operation".into(),
            Arc::new(Int64Array::from(
                operations
                    .iter()
                    .map(|&(_, step, _, _, _)| step as i64)
                    .collect::<Vec<_>>(),
            )) as ArrayRef,
        ),
        (
            "machine".into(),
            Arc::new(Int64Array::from(
                operations
                    .iter()
                    .map(|&(_, _, machine, _, _)| machine as i64)
                    .collect::<Vec<_>>(),
            )) as ArrayRef,
        ),
        (
            "start".into(),
            Arc::new(Float64Array::from(
                operations
                    .iter()
                    .map(|&(_, _, _, start, _)| start)
                    .collect::<Vec<_>>(),
            )) as ArrayRef,
        ),
        (
            "finish".into(),
            Arc::new(Float64Array::from(
                operations
                    .iter()
                    .map(|&(_, _, _, _, finish)| finish)
                    .collect::<Vec<_>>(),
            )) as ArrayRef,
        ),
    ];
    let table = PluginTable::try_new(columns).map_err(|error| format!("job_shop: {error}"))?;
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("feasible".into())),
        ("optimal", PluginValue::Bool(false)),
        (
            "method",
            PluginValue::Text("earliest-start-list-scheduling".into()),
        ),
        ("makespan", PluginValue::Float(makespan)),
        ("schedule", PluginValue::Table(table)),
        ("n_jobs", PluginValue::Int(jobs as i64)),
        ("n_machines", PluginValue::Int(machines as i64)),
        ("backend", PluginValue::Text("builtin-job-shop".into())),
    ]))
}
