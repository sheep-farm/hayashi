//! Capacitated vehicle routing heuristic: Clarke-Wright parallel savings.

use crate::util::{
    arg, numeric_matrix, numeric_vec, reject_unknown_options, require_finite, require_finite_matrix,
};
use arrow::array::{ArrayRef, Int64Array};
use hay_plugin_api::{PluginTable, PluginValue};
use std::collections::BTreeMap;
use std::sync::Arc;

pub(crate) fn handle_vrp(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &[])?;
    let distances = numeric_matrix(arg(args, 0, "distances")?, "distances")?;
    if distances.is_empty() {
        return Err("vrp: distance matrix cannot be empty".into());
    }
    let n = distances.len();
    if n < 2 {
        return Err("vrp: at least one customer (2 nodes including depot) is required".into());
    }
    for (row_index, row) in distances.iter().enumerate() {
        if row.len() != n {
            return Err(format!(
                "vrp: distance matrix must be square (row {row_index} has {} entries, expected {n})",
                row.len()
            ));
        }
    }
    require_finite_matrix(&distances, "distances")?;
    for i in 0..n {
        if distances[i][i].abs() > 1e-9 {
            return Err(format!("vrp: distance[{i},{i}] must be zero"));
        }
        for j in (i + 1)..n {
            if (distances[i][j] - distances[j][i]).abs()
                > 1e-9 * distances[i][j].abs().max(distances[j][i].abs()).max(1.0)
            {
                return Err(format!(
                    "vrp: distance matrix must be symmetric (d[{i},{j}] != d[{j},{i}])"
                ));
            }
        }
    }
    for (i, row) in distances.iter().enumerate() {
        for (j, &value) in row.iter().enumerate() {
            if value < 0.0 {
                return Err(format!(
                    "vrp: distance[{i},{j}] must be non-negative, got {value}"
                ));
            }
        }
    }
    let demands = numeric_vec(arg(args, 1, "demands")?, "demands")?;
    if demands.len() != n {
        return Err(format!(
            "vrp: demands has {} entries, expected {n} nodes",
            demands.len()
        ));
    }
    require_finite(&demands, "demands")?;
    if demands[0].abs() > 1e-9 {
        return Err("vrp: depot demand (node 0) must be zero".into());
    }
    if let Some((index, value)) = demands
        .iter()
        .enumerate()
        .skip(1)
        .find(|(_, value)| **value < 0.0)
    {
        return Err(format!(
            "vrp: demands[{index}] must be non-negative, got {value}"
        ));
    }
    let capacity = arg(args, 2, "capacity")?
        .as_f64()
        .ok_or_else(|| "vrp: capacity must be numeric".to_string())?;
    if !capacity.is_finite() || capacity <= 0.0 {
        return Err("vrp: capacity must be a finite positive number".into());
    }
    if let Some((index, value)) = demands
        .iter()
        .enumerate()
        .skip(1)
        .find(|(_, value)| **value > capacity + 1e-12)
    {
        return Err(format!(
            "vrp: demand of customer {index} ({value}) exceeds capacity {capacity}"
        ));
    }

    let mut routes: Vec<Option<Vec<usize>>> = vec![None; n - 1];
    let mut route_of = vec![0usize; n];
    let mut loads = vec![0.0f64; n - 1];
    for customer in 1..n {
        routes[customer - 1] = Some(vec![customer]);
        route_of[customer] = customer - 1;
        loads[customer - 1] = demands[customer];
    }
    let mut savings: Vec<(f64, usize, usize)> = Vec::new();
    for i in 1..n {
        for j in (i + 1)..n {
            let saving = distances[0][i] + distances[0][j] - distances[i][j];
            if saving > 1e-12 {
                savings.push((saving, i, j));
            }
        }
    }
    savings.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.1.cmp(&b.1))
            .then(a.2.cmp(&b.2))
    });
    for (_, i, j) in savings {
        let ri = route_of[i];
        let rj = route_of[j];
        if ri == rj || routes[ri].is_none() || routes[rj].is_none() {
            continue;
        }
        if loads[ri] + loads[rj] > capacity + 1e-9 {
            continue;
        }
        let is_endpoint = |route: &[usize], node: usize| {
            route.first() == Some(&node) || route.last() == Some(&node)
        };
        {
            let route_i = routes[ri].as_ref().expect("route");
            let route_j = routes[rj].as_ref().expect("route");
            if !is_endpoint(route_i, i) || !is_endpoint(route_j, j) {
                continue;
            }
        }
        let mut route_i = routes[ri].take().expect("route");
        let mut route_j = routes[rj].take().expect("route");
        if route_i.first() == Some(&i) {
            route_i.reverse();
        }
        if route_j.last() == Some(&j) {
            route_j.reverse();
        }
        route_i.extend(route_j);
        for &node in &route_i {
            route_of[node] = ri;
        }
        loads[ri] += loads[rj];
        loads[rj] = 0.0;
        routes[ri] = Some(route_i);
    }
    let mut final_routes: Vec<Vec<usize>> = Vec::new();
    let mut final_loads: Vec<f64> = Vec::new();
    for (index, route) in routes.into_iter().enumerate() {
        if let Some(route) = route {
            if !route.is_empty() {
                final_loads.push(loads[index]);
                final_routes.push(route);
            }
        }
    }
    let mut total_distance = 0.0;
    let mut route_values: Vec<PluginValue> = Vec::with_capacity(final_routes.len());
    let mut table_route = Vec::new();
    let mut table_stop = Vec::new();
    let mut table_node = Vec::new();
    for (route_index, route) in final_routes.iter().enumerate() {
        let mut distance = distances[0][route[0]];
        for pair in route.windows(2) {
            distance += distances[pair[0]][pair[1]];
        }
        distance += distances[*route.last().expect("non-empty")][0];
        total_distance += distance;
        route_values.push(PluginValue::int_array(
            route.iter().map(|&node| node as i64).collect::<Vec<_>>(),
        ));
        for (stop, &node) in route.iter().enumerate() {
            table_route.push(route_index as i64);
            table_stop.push(stop as i64);
            table_node.push(node as i64);
        }
    }
    let route_table = PluginTable::try_new(vec![
        (
            "route".into(),
            Arc::new(Int64Array::from(table_route)) as ArrayRef,
        ),
        (
            "stop".into(),
            Arc::new(Int64Array::from(table_stop)) as ArrayRef,
        ),
        (
            "node".into(),
            Arc::new(Int64Array::from(table_node)) as ArrayRef,
        ),
    ])
    .map_err(|error| format!("vrp: {error}"))?;
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("feasible".into())),
        ("optimal", PluginValue::Bool(false)),
        ("method", PluginValue::Text("clarke-wright-savings".into())),
        ("routes", PluginValue::List(route_values)),
        ("route_table", PluginValue::Table(route_table)),
        ("route_loads", PluginValue::float_array(final_loads)),
        ("n_vehicles", PluginValue::Int(final_routes.len() as i64)),
        ("total_distance", PluginValue::Float(total_distance)),
        ("n_nodes", PluginValue::Int(n as i64)),
        ("backend", PluginValue::Text("builtin-vrp".into())),
    ]))
}
