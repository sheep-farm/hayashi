//! Geometry construction and transformation operations (geo).

use crate::util::{
    geometry_arg, geometry_result_with, geometry_type_name, option_f64, option_string,
    reject_unknown_options,
};
use geo::{
    BooleanOps, Buffer, ConvexHull, Geometry, GeometryCollection, MultiPolygon, Polygon, Simplify,
};
use hay_plugin_api::PluginValue;
use std::collections::BTreeMap;

fn simplify_geometry(geometry: &Geometry<f64>, tolerance: f64) -> Geometry<f64> {
    match geometry {
        Geometry::Point(point) => Geometry::Point(*point),
        Geometry::Line(line) => Geometry::Line(*line),
        Geometry::MultiPoint(multi) => Geometry::MultiPoint(multi.clone()),
        Geometry::LineString(line_string) => Geometry::LineString(line_string.simplify(tolerance)),
        Geometry::MultiLineString(multi) => Geometry::MultiLineString(multi.simplify(tolerance)),
        Geometry::Polygon(polygon) => Geometry::Polygon(polygon.simplify(tolerance)),
        Geometry::MultiPolygon(multi) => Geometry::MultiPolygon(multi.simplify(tolerance)),
        Geometry::Rect(rect) => Geometry::Polygon(rect.to_polygon().simplify(tolerance)),
        Geometry::Triangle(triangle) => {
            Geometry::Polygon(triangle.to_polygon().simplify(tolerance))
        }
        Geometry::GeometryCollection(collection) => {
            Geometry::GeometryCollection(GeometryCollection::new_from(
                collection
                    .0
                    .iter()
                    .map(|item| simplify_geometry(item, tolerance))
                    .collect(),
            ))
        }
    }
}

fn to_multipolygon(geometry: &Geometry<f64>, what: &str) -> Result<MultiPolygon<f64>, String> {
    match geometry {
        Geometry::Polygon(polygon) => Ok(MultiPolygon::new(vec![polygon.clone()])),
        Geometry::MultiPolygon(multi) => Ok(multi.clone()),
        Geometry::Rect(rect) => Ok(MultiPolygon::new(vec![rect.to_polygon()])),
        Geometry::Triangle(triangle) => Ok(MultiPolygon::new(vec![triangle.to_polygon()])),
        Geometry::GeometryCollection(collection) => {
            let mut polygons = Vec::new();
            for item in &collection.0 {
                polygons.extend(to_multipolygon(item, what)?.0);
            }
            Ok(MultiPolygon::new(polygons))
        }
        other => Err(format!(
            "{what}: expected a polygon or multipolygon geometry, got {}",
            geometry_type_name(other)
        )),
    }
}

pub(crate) fn handle_buffer(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["format", "distance"])?;
    let geometry = geometry_arg(args, 0, "geometry", options, "buffer")?;
    let distance = option_f64(options, "distance", 1.0)?;
    if !distance.is_finite() {
        return Err("buffer: distance must be finite".into());
    }
    let buffered: MultiPolygon<f64> = geometry.buffer(distance);
    let result = Geometry::MultiPolygon(buffered);
    geometry_result_with(
        &result,
        "buffer",
        "geo",
        vec![("distance", PluginValue::Float(distance))],
    )
}

pub(crate) fn handle_convex_hull(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["format"])?;
    let geometry = geometry_arg(args, 0, "geometry", options, "convex_hull")?;
    let hull: Polygon<f64> = geometry.convex_hull();
    let result = Geometry::Polygon(hull);
    geometry_result_with(
        &result,
        "convex_hull",
        "geo",
        vec![(
            "input_geometry_type",
            PluginValue::Text(geometry_type_name(&geometry).into()),
        )],
    )
}

pub(crate) fn handle_simplify(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["format", "tolerance"])?;
    let geometry = geometry_arg(args, 0, "geometry", options, "simplify")?;
    let tolerance = option_f64(options, "tolerance", 1.0)?;
    if !tolerance.is_finite() || tolerance < 0.0 {
        return Err("simplify: tolerance must be finite and non-negative".into());
    }
    let before = geo::CoordsIter::coords_count(&geometry);
    let simplified = simplify_geometry(&geometry, tolerance);
    geometry_result_with(
        &simplified,
        "simplify",
        "geo",
        vec![
            ("tolerance", PluginValue::Float(tolerance)),
            ("n_coords_before", PluginValue::Int(before as i64)),
        ],
    )
}

pub(crate) fn handle_overlay(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["format", "op", "operation"])?;
    let a = geometry_arg(args, 0, "a", options, "overlay")?;
    let b = geometry_arg(args, 1, "b", options, "overlay")?;
    let op = option_string(options, "op")?
        .or(option_string(options, "operation")?)
        .unwrap_or_else(|| "union".into())
        .trim()
        .to_ascii_lowercase();
    let pa = to_multipolygon(&a, "overlay")?;
    let pb = to_multipolygon(&b, "overlay")?;
    let result = match op.as_str() {
        "union" => pa.union(&pb),
        "intersection" | "intersect" => pa.intersection(&pb),
        "difference" => pa.difference(&pb),
        "xor" | "symmetric_difference" => pa.xor(&pb),
        other => {
            return Err(format!(
                "overlay: unknown operation '{other}' (use union, intersection, difference or xor)"
            ))
        }
    };
    let geometry = Geometry::MultiPolygon(result);
    geometry_result_with(
        &geometry,
        "overlay",
        "geo",
        vec![("op", PluginValue::Text(op))],
    )
}
