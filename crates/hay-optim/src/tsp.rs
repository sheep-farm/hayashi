//! Travelling-salesman heuristic and exact Held-Karp solver (closed tour).

use crate::util::{
    arg, numeric_matrix, option_string, option_usize, reject_unknown_options, require_finite_matrix,
};
use hay_plugin_api::PluginValue;
use std::collections::BTreeMap;

const EXACT_LIMIT: usize = 16;

fn validate_cost_matrix(costs: &[Vec<f64>]) -> Result<usize, String> {
    if costs.is_empty() {
        return Err("tsp: cost matrix cannot be empty".into());
    }
    let n = costs.len();
    for (row_index, row) in costs.iter().enumerate() {
        if row.len() != n {
            return Err(format!(
                "tsp: cost matrix must be square (row {row_index} has {} entries, expected {n})",
                row.len()
            ));
        }
    }
    require_finite_matrix(costs, "costs")?;
    Ok(n)
}

fn tour_cost(costs: &[Vec<f64>], tour: &[usize]) -> f64 {
    let n = tour.len();
    if n <= 1 {
        return 0.0;
    }
    (0..n)
        .map(|index| costs[tour[index]][tour[(index + 1) % n]])
        .sum()
}

fn rotate_to_start(mut tour: Vec<usize>, start: usize) -> Vec<usize> {
    if let Some(position) = tour.iter().position(|&node| node == start) {
        tour.rotate_left(position);
    }
    tour
}

fn held_karp(costs: &[Vec<f64>]) -> Result<(Vec<usize>, f64), String> {
    let n = costs.len();
    if n == 1 {
        return Ok((vec![0], 0.0));
    }
    if n - 1 > 20 {
        return Err("tsp: exact solver supports at most 21 nodes".into());
    }
    let m = n - 1;
    let states = 1usize << m;
    let mut dp = vec![f64::INFINITY; states * m];
    let mut parent = vec![usize::MAX; states * m];
    for node in 0..m {
        dp[(1usize << node) * m + node] = costs[0][node + 1];
    }
    for mask in 1usize..states {
        for last in 0..m {
            let current = dp[mask * m + last];
            if !current.is_finite() {
                continue;
            }
            let from_node = last + 1;
            for next in 0..m {
                if mask & (1usize << next) != 0 {
                    continue;
                }
                let next_mask = mask | (1usize << next);
                let candidate = current + costs[from_node][next + 1];
                let index = next_mask * m + next;
                if candidate < dp[index] - 1e-12 {
                    dp[index] = candidate;
                    parent[index] = last;
                }
            }
        }
    }
    let full = states - 1;
    let mut best_value = f64::INFINITY;
    let mut best_last = 0usize;
    for last in 0..m {
        let total = dp[full * m + last] + costs[last + 1][0];
        if total < best_value {
            best_value = total;
            best_last = last;
        }
    }
    if !best_value.is_finite() {
        return Err("tsp: failed to find a tour".into());
    }
    let mut reversed = Vec::with_capacity(m);
    let mut mask = full;
    let mut last = best_last;
    while mask != 0 {
        reversed.push(last + 1);
        let previous = parent[mask * m + last];
        mask &= !(1usize << last);
        last = previous;
    }
    reversed.reverse();
    let mut tour = Vec::with_capacity(n);
    tour.push(0);
    tour.extend(reversed);
    Ok((tour, best_value))
}

fn is_symmetric(costs: &[Vec<f64>]) -> bool {
    let n = costs.len();
    for i in 0..n {
        for j in (i + 1)..n {
            let tolerance = 1e-9 * costs[i][j].abs().max(costs[j][i].abs()).max(1.0);
            if (costs[i][j] - costs[j][i]).abs() > tolerance {
                return false;
            }
        }
    }
    true
}

fn nearest_neighbor(costs: &[Vec<f64>], start: usize) -> Vec<usize> {
    let n = costs.len();
    let mut visited = vec![false; n];
    let mut tour = Vec::with_capacity(n);
    let mut current = start;
    visited[current] = true;
    tour.push(current);
    for _ in 1..n {
        let mut next = None;
        let mut best = f64::INFINITY;
        for candidate in 0..n {
            if !visited[candidate] && costs[current][candidate] < best {
                best = costs[current][candidate];
                next = Some(candidate);
            }
        }
        let Some(next) = next else {
            break;
        };
        visited[next] = true;
        tour.push(next);
        current = next;
    }
    tour
}

fn two_opt(costs: &[Vec<f64>], mut tour: Vec<usize>) -> Vec<usize> {
    let n = tour.len();
    if n < 4 {
        return tour;
    }
    let mut improved = true;
    let mut passes = 0usize;
    while improved && passes < n.saturating_mul(20).max(50) {
        improved = false;
        passes += 1;
        for i in 0..n.saturating_sub(1) {
            for j in (i + 2)..n {
                if i == 0 && j == n - 1 {
                    continue;
                }
                let before = if j == n - 1 {
                    costs[tour[i]][tour[i + 1]] + costs[tour[j]][tour[0]]
                } else {
                    costs[tour[i]][tour[i + 1]] + costs[tour[j]][tour[j + 1]]
                };
                let after = if j == n - 1 {
                    costs[tour[i]][tour[j]] + costs[tour[i + 1]][tour[0]]
                } else {
                    costs[tour[i]][tour[j]] + costs[tour[i + 1]][tour[j + 1]]
                };
                if after < before - 1e-12 {
                    tour[i + 1..=j].reverse();
                    improved = true;
                }
            }
        }
    }
    tour
}

pub(crate) fn handle_tsp(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["method", "start"])?;
    let costs = numeric_matrix(arg(args, 0, "costs")?, "costs")?;
    let n = validate_cost_matrix(&costs)?;
    let start = option_usize(options, "start", 0)?;
    if start >= n {
        return Err(format!(
            "tsp: start index {start} out of range 0..{}",
            n - 1
        ));
    }
    let method = option_string(options, "method")?
        .unwrap_or_else(|| "auto".into())
        .to_ascii_lowercase();
    let use_exact = match method.as_str() {
        "auto" => n <= EXACT_LIMIT,
        "exact" | "held-karp" | "held_karp" => {
            if n > EXACT_LIMIT {
                return Err(format!(
                    "tsp: exact solver supports at most {EXACT_LIMIT} nodes; use method=\"heuristic\""
                ));
            }
            true
        }
        "heuristic" | "nn" | "2opt" | "2-opt" => false,
        other => {
            return Err(format!(
                "tsp: method '{other}' unknown (use auto, exact or heuristic)"
            ))
        }
    };
    let (tour, cost, optimal, method_name) = if use_exact {
        let (tour, cost) = held_karp(&costs)?;
        (
            rotate_to_start(tour, start),
            cost,
            true,
            "held-karp".to_string(),
        )
    } else {
        let tour = nearest_neighbor(&costs, start);
        let (tour, method_name) = if is_symmetric(&costs) {
            (two_opt(&costs, tour), "nearest-neighbor+2opt".to_string())
        } else {
            (tour, "nearest-neighbor".to_string())
        };
        let cost = tour_cost(&costs, &tour);
        (tour, cost, false, method_name)
    };
    Ok(PluginValue::dict(vec![
        (
            "status",
            PluginValue::Text(if optimal { "optimal" } else { "feasible" }.into()),
        ),
        ("optimal", PluginValue::Bool(optimal)),
        ("method", PluginValue::Text(method_name)),
        (
            "tour",
            PluginValue::int_array(tour.iter().map(|&node| node as i64).collect()),
        ),
        ("cost", PluginValue::Float(cost)),
        ("n", PluginValue::Int(n as i64)),
        ("backend", PluginValue::Text("builtin-tsp".into())),
    ]))
}
