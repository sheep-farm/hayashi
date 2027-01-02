//! Point-table spatial queries backed by rstar R-trees.

use crate::util::{
    arg, numeric_arg, option_usize, parse_points_table, points_result_table,
    reject_unknown_options, selected_values,
};
use hay_plugin_api::PluginValue;
use rstar::primitives::GeomWithData;
use rstar::{RTree, AABB};
use std::collections::BTreeMap;

fn build_tree(xs: &[f64], ys: &[f64]) -> RTree<GeomWithData<[f64; 2], usize>> {
    let elements: Vec<GeomWithData<[f64; 2], usize>> = xs
        .iter()
        .zip(ys.iter())
        .enumerate()
        .map(|(index, (&x, &y))| GeomWithData::new([x, y], index))
        .collect();
    RTree::bulk_load(elements)
}

pub(crate) fn handle_nearest(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["x_col", "y_col", "id_col", "k"])?;
    let table = arg(args, 0, "points")?
        .as_table()
        .ok_or_else(|| "nearest: first argument must be a DataFrame/table".to_string())?;
    let points = parse_points_table(table, options, "nearest")?;
    let query_x = numeric_arg(args, 1, "x")?;
    let query_y = numeric_arg(args, 2, "y")?;
    let k = option_usize(options, "k", 1)?;
    if k == 0 {
        return Err("nearest: k must be positive".into());
    }
    let tree = build_tree(&points.xs, &points.ys);
    let query = [query_x, query_y];
    let mut indices = Vec::new();
    let mut distances = vec![0.0; points.xs.len()];
    for (item, distance_squared) in tree.nearest_neighbor_iter_with_distance_2(query).take(k) {
        indices.push(item.data);
        distances[item.data] = distance_squared.sqrt();
    }
    let ids = selected_values(&points.ids, &indices);
    let distance_values = selected_values(&distances, &indices);
    let result_table = points_result_table(
        &points.ids,
        &points.xs,
        &points.ys,
        Some(&distances),
        &indices,
    )?;
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("optimal".into())),
        ("table", PluginValue::Table(result_table)),
        ("ids", PluginValue::string_array(ids)),
        ("distances", PluginValue::float_array(distance_values)),
        ("n_results", PluginValue::Int(indices.len() as i64)),
        ("k", PluginValue::Int(k as i64)),
        ("x", PluginValue::Float(query_x)),
        ("y", PluginValue::Float(query_y)),
        ("metric", PluginValue::Text("euclidean".into())),
        ("backend", PluginValue::Text("rstar".into())),
    ]))
}

pub(crate) fn handle_radius_search(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["x_col", "y_col", "id_col"])?;
    let table = arg(args, 0, "points")?
        .as_table()
        .ok_or_else(|| "radius_search: first argument must be a DataFrame/table".to_string())?;
    let points = parse_points_table(table, options, "radius_search")?;
    let query_x = numeric_arg(args, 1, "x")?;
    let query_y = numeric_arg(args, 2, "y")?;
    let radius = numeric_arg(args, 3, "radius")?;
    if radius < 0.0 {
        return Err("radius_search: radius must be non-negative".into());
    }
    let tree = build_tree(&points.xs, &points.ys);
    let mut matches: Vec<(usize, f64)> = tree
        .locate_within_distance([query_x, query_y], radius * radius)
        .map(|item| {
            let dx = points.xs[item.data] - query_x;
            let dy = points.ys[item.data] - query_y;
            (item.data, (dx * dx + dy * dy).sqrt())
        })
        .collect();
    matches.sort_by(|a, b| {
        a.1.total_cmp(&b.1)
            .then_with(|| points.ids[a.0].cmp(&points.ids[b.0]))
    });
    let indices: Vec<usize> = matches.iter().map(|&(index, _)| index).collect();
    let mut distances = vec![0.0; points.xs.len()];
    for &(index, distance) in &matches {
        distances[index] = distance;
    }
    let ids = selected_values(&points.ids, &indices);
    let distance_values: Vec<f64> = matches.iter().map(|&(_, distance)| distance).collect();
    let result_table = points_result_table(
        &points.ids,
        &points.xs,
        &points.ys,
        Some(&distances),
        &indices,
    )?;
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("optimal".into())),
        ("table", PluginValue::Table(result_table)),
        ("ids", PluginValue::string_array(ids)),
        ("distances", PluginValue::float_array(distance_values)),
        ("n_results", PluginValue::Int(indices.len() as i64)),
        ("radius", PluginValue::Float(radius)),
        ("x", PluginValue::Float(query_x)),
        ("y", PluginValue::Float(query_y)),
        ("metric", PluginValue::Text("euclidean".into())),
        ("backend", PluginValue::Text("rstar".into())),
    ]))
}

pub(crate) fn handle_bbox_query(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["x_col", "y_col", "id_col"])?;
    let table = arg(args, 0, "points")?
        .as_table()
        .ok_or_else(|| "bbox_query: first argument must be a DataFrame/table".to_string())?;
    let points = parse_points_table(table, options, "bbox_query")?;
    let min_x = numeric_arg(args, 1, "min_x")?;
    let min_y = numeric_arg(args, 2, "min_y")?;
    let max_x = numeric_arg(args, 3, "max_x")?;
    let max_y = numeric_arg(args, 4, "max_y")?;
    if min_x > max_x || min_y > max_y {
        return Err("bbox_query: min coordinates must not exceed max coordinates".into());
    }
    let tree = build_tree(&points.xs, &points.ys);
    let envelope = AABB::from_corners([min_x, min_y], [max_x, max_y]);
    let mut indices: Vec<usize> = tree
        .locate_in_envelope(envelope)
        .map(|item| item.data)
        .collect();
    indices.sort_unstable();
    let ids = selected_values(&points.ids, &indices);
    let result_table = points_result_table(&points.ids, &points.xs, &points.ys, None, &indices)?;
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("optimal".into())),
        ("table", PluginValue::Table(result_table)),
        ("ids", PluginValue::string_array(ids)),
        ("n_results", PluginValue::Int(indices.len() as i64)),
        (
            "bbox",
            PluginValue::float_array(vec![min_x, min_y, max_x, max_y]),
        ),
        ("backend", PluginValue::Text("rstar".into())),
    ]))
}
