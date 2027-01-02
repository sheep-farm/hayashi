//! Geometry measures, predicates and coordinate queries (geo).

use crate::util::{
    geometry_arg, geometry_result_with, geometry_type_name, numeric_arg, option_f64, option_string,
    reject_unknown_options,
};
use geo::algorithm::line_measures::{Euclidean, Geodesic, Haversine};
use geo::{
    Area, Bearing, BoundingRect, Centroid, Closest, ClosestPoint, Destination, Distance,
    GeodesicArea, Geometry, InterpolateLine, Length, LineString, Point, Relate,
};
use hay_plugin_api::PluginValue;
use std::collections::BTreeMap;

fn metric_length(line: &LineString<f64>, method: &str) -> Result<f64, String> {
    match method {
        "planar" | "euclidean" => Ok(Euclidean.length(line)),
        "haversine" => Ok(Haversine.length(line)),
        "geodesic" => Ok(Geodesic.length(line)),
        other => Err(format!(
            "unknown length method '{other}' (use planar, haversine or geodesic)"
        )),
    }
}

fn geometry_length(geometry: &Geometry<f64>, method: &str) -> Result<f64, String> {
    match geometry {
        Geometry::Point(_) | Geometry::MultiPoint(_) => Ok(0.0),
        Geometry::Line(line) => metric_length(&LineString::from(*line), method),
        Geometry::LineString(line_string) => metric_length(line_string, method),
        Geometry::MultiLineString(multi) => multi
            .0
            .iter()
            .try_fold(0.0, |total, line| Ok(total + metric_length(line, method)?)),
        Geometry::Polygon(polygon) => {
            let mut total = metric_length(polygon.exterior(), method)?;
            for interior in polygon.interiors() {
                total += metric_length(interior, method)?;
            }
            Ok(total)
        }
        Geometry::MultiPolygon(multi) => {
            let mut total = 0.0;
            for polygon in &multi.0 {
                total += metric_length(polygon.exterior(), method)?;
                for interior in polygon.interiors() {
                    total += metric_length(interior, method)?;
                }
            }
            Ok(total)
        }
        Geometry::GeometryCollection(collection) => {
            collection.0.iter().try_fold(0.0, |total, item| {
                Ok(total + geometry_length(item, method)?)
            })
        }
        Geometry::Rect(rect) => metric_length(rect.to_polygon().exterior(), method),
        Geometry::Triangle(triangle) => metric_length(triangle.to_polygon().exterior(), method),
    }
}

fn require_point(geometry: &Geometry<f64>, what: &str) -> Result<Point<f64>, String> {
    match geometry {
        Geometry::Point(point) => Ok(*point),
        other => Err(format!(
            "{what}: geometry must be a POINT, got {}",
            geometry_type_name(other)
        )),
    }
}

pub(crate) fn handle_area(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["format", "method"])?;
    let geometry = geometry_arg(args, 0, "geometry", options, "area")?;
    let method = option_string(options, "method")?
        .unwrap_or_else(|| "planar".into())
        .trim()
        .to_ascii_lowercase();
    let (value, unit) = match method.as_str() {
        "planar" | "euclidean" => (geometry.unsigned_area(), "square_units"),
        "geodesic" => (geometry.geodesic_area_unsigned(), "m2"),
        other => {
            return Err(format!(
                "area: unknown method '{other}' (use planar or geodesic)"
            ))
        }
    };
    let mut fields = vec![
        ("area", PluginValue::Float(value)),
        ("unit", PluginValue::Text(unit.into())),
        ("method", PluginValue::Text(method)),
    ];
    if unit == "m2" {
        fields.push(("area_km2", PluginValue::Float(value / 1_000_000.0)));
    }
    geometry_result_with(&geometry, "area", "geo", fields)
}

pub(crate) fn handle_length(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["format", "method"])?;
    let geometry = geometry_arg(args, 0, "geometry", options, "length")?;
    let method = option_string(options, "method")?
        .unwrap_or_else(|| "planar".into())
        .trim()
        .to_ascii_lowercase();
    let value = geometry_length(&geometry, &method).map_err(|error| format!("length: {error}"))?;
    let unit = if method == "planar" || method == "euclidean" {
        "coordinate_units"
    } else {
        "m"
    };
    geometry_result_with(
        &geometry,
        "length",
        "geo",
        vec![
            ("length", PluginValue::Float(value)),
            ("unit", PluginValue::Text(unit.into())),
            ("method", PluginValue::Text(method)),
        ],
    )
}

pub(crate) fn handle_distance(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["format", "method"])?;
    let a = geometry_arg(args, 0, "a", options, "distance")?;
    let b = geometry_arg(args, 1, "b", options, "distance")?;
    let method = option_string(options, "method")?
        .unwrap_or_else(|| "euclidean".into())
        .trim()
        .to_ascii_lowercase();
    let (value, unit) = match method.as_str() {
        "euclidean" | "planar" => (Euclidean.distance(&a, &b), "coordinate_units"),
        "haversine" => {
            let (pa, pb) = (
                require_point(&a, "distance")?,
                require_point(&b, "distance")?,
            );
            (Haversine.distance(pa, pb), "m")
        }
        "geodesic" => {
            let (pa, pb) = (
                require_point(&a, "distance")?,
                require_point(&b, "distance")?,
            );
            (Geodesic.distance(pa, pb), "m")
        }
        other => {
            return Err(format!(
                "distance: unknown method '{other}' (use euclidean, haversine or geodesic)"
            ))
        }
    };
    let mut fields = vec![
        ("status", PluginValue::Text("optimal".into())),
        ("distance", PluginValue::Float(value)),
        ("unit", PluginValue::Text(unit.into())),
        ("method", PluginValue::Text(method)),
        (
            "geometry_type_a",
            PluginValue::Text(geometry_type_name(&a).into()),
        ),
        (
            "geometry_type_b",
            PluginValue::Text(geometry_type_name(&b).into()),
        ),
    ];
    if unit == "m" {
        fields.push(("distance_km", PluginValue::Float(value / 1000.0)));
    }
    fields.push(("backend", PluginValue::Text("geo".into())));
    Ok(PluginValue::dict(fields))
}

pub(crate) fn handle_centroid(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["format"])?;
    let geometry = geometry_arg(args, 0, "geometry", options, "centroid")?;
    let point = geometry
        .centroid()
        .ok_or_else(|| "centroid: geometry has no centroid".to_string())?;
    geometry_result_with(
        &geometry,
        "centroid",
        "geo",
        vec![
            ("x", PluginValue::Float(point.x())),
            ("y", PluginValue::Float(point.y())),
            (
                "point",
                PluginValue::float_array(vec![point.x(), point.y()]),
            ),
        ],
    )
}

pub(crate) fn handle_bbox(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["format"])?;
    let geometry = geometry_arg(args, 0, "geometry", options, "bbox")?;
    let rect = geometry
        .bounding_rect()
        .ok_or_else(|| "bbox: geometry has no bounding rectangle".to_string())?;
    let min = rect.min();
    let max = rect.max();
    geometry_result_with(
        &geometry,
        "bbox",
        "geo",
        vec![
            ("min_x", PluginValue::Float(min.x)),
            ("min_y", PluginValue::Float(min.y)),
            ("max_x", PluginValue::Float(max.x)),
            ("max_y", PluginValue::Float(max.y)),
            ("width", PluginValue::Float(max.x - min.x)),
            ("height", PluginValue::Float(max.y - min.y)),
            (
                "bbox",
                PluginValue::float_array(vec![min.x, min.y, max.x, max.y]),
            ),
        ],
    )
}

pub(crate) fn handle_predicate(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["format", "relation"])?;
    let a = geometry_arg(args, 0, "a", options, "predicate")?;
    let b = geometry_arg(args, 1, "b", options, "predicate")?;
    let relation = option_string(options, "relation")?
        .unwrap_or_else(|| "intersects".into())
        .trim()
        .to_ascii_lowercase();
    let matrix = a.relate(&b);
    let result = match relation.as_str() {
        "intersects" => matrix.is_intersects(),
        "disjoint" => matrix.is_disjoint(),
        "contains" => matrix.is_contains(),
        "within" => matrix.is_within(),
        "covers" => matrix.is_covers(),
        "coveredby" | "covered_by" => matrix.is_coveredby(),
        "equal" | "equals" | "topologically_equal" => matrix.is_equal_topo(),
        "contains_properly" => matrix.is_contains_properly(),
        "touches" => matrix.is_touches(),
        "crosses" => matrix.is_crosses(),
        "overlaps" => matrix.is_overlaps(),
        other => {
            return Err(format!(
                "predicate: unknown relation '{other}' (use intersects, disjoint, contains, within, covers, coveredby, equal, contains_properly, touches, crosses or overlaps)"
            ))
        }
    };
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("optimal".into())),
        ("relation", PluginValue::Text(relation)),
        ("result", PluginValue::Bool(result)),
        (
            "geometry_type_a",
            PluginValue::Text(geometry_type_name(&a).into()),
        ),
        (
            "geometry_type_b",
            PluginValue::Text(geometry_type_name(&b).into()),
        ),
        ("backend", PluginValue::Text("geo".into())),
    ]))
}

pub(crate) fn handle_closest_point(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["format"])?;
    let geometry = geometry_arg(args, 0, "geometry", options, "closest_point")?;
    let x = numeric_arg(args, 1, "x")?;
    let y = numeric_arg(args, 2, "y")?;
    let query = Point::new(x, y);
    let (point, relation) = match geometry.closest_point(&query) {
        Closest::Intersection(point) => (point, "intersection"),
        Closest::SinglePoint(point) => (point, "single_point"),
        Closest::Indeterminate => {
            return Err("closest_point: closest point is indeterminate".into())
        }
    };
    let distance = Euclidean.distance(query, point);
    geometry_result_with(
        &geometry,
        "closest_point",
        "geo",
        vec![
            ("x", PluginValue::Float(point.x())),
            ("y", PluginValue::Float(point.y())),
            (
                "point",
                PluginValue::float_array(vec![point.x(), point.y()]),
            ),
            ("distance", PluginValue::Float(distance)),
            ("relation", PluginValue::Text(relation.into())),
        ],
    )
}

pub(crate) fn handle_interpolate(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["format", "method", "fraction"])?;
    let geometry = geometry_arg(args, 0, "geometry", options, "interpolate")?;
    let fraction = match args.get(1) {
        Some(value) => value
            .as_f64()
            .ok_or_else(|| "interpolate: fraction must be numeric".to_string())?,
        None => option_f64(options, "fraction", 0.5)?,
    };
    if !fraction.is_finite() {
        return Err("interpolate: fraction must be finite".into());
    }
    let method = option_string(options, "method")?
        .unwrap_or_else(|| "planar".into())
        .trim()
        .to_ascii_lowercase();
    let line = match &geometry {
        Geometry::LineString(line) => line.clone(),
        Geometry::Line(line) => LineString::from(*line),
        other => {
            return Err(format!(
                "interpolate: geometry must be a LINESTRING or LINE, got {}",
                geometry_type_name(other)
            ))
        }
    };
    let point: Option<Point<f64>> = match method.as_str() {
        "planar" | "euclidean" => Euclidean.point_at_ratio_from_start(&line, fraction),
        "haversine" => Haversine.point_at_ratio_from_start(&line, fraction),
        "geodesic" => Geodesic.point_at_ratio_from_start(&line, fraction),
        other => {
            return Err(format!(
                "interpolate: unknown method '{other}' (use planar, haversine or geodesic)"
            ))
        }
    };
    let point = point
        .ok_or_else(|| "interpolate: could not interpolate a point along the line".to_string())?;
    geometry_result_with(
        &geometry,
        "interpolate",
        "geo",
        vec![
            ("x", PluginValue::Float(point.x())),
            ("y", PluginValue::Float(point.y())),
            (
                "point",
                PluginValue::float_array(vec![point.x(), point.y()]),
            ),
            ("fraction", PluginValue::Float(fraction)),
            ("method", PluginValue::Text(method)),
        ],
    )
}

pub(crate) fn handle_bearing(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["format", "method"])?;
    let a = geometry_arg(args, 0, "a", options, "bearing")?;
    let b = geometry_arg(args, 1, "b", options, "bearing")?;
    let pa = require_point(&a, "bearing")?;
    let pb = require_point(&b, "bearing")?;
    let method = option_string(options, "method")?
        .unwrap_or_else(|| "haversine".into())
        .trim()
        .to_ascii_lowercase();
    let value = match method.as_str() {
        "haversine" => Haversine.bearing(pa, pb),
        "geodesic" => Geodesic.bearing(pa, pb),
        other => {
            return Err(format!(
                "bearing: unknown method '{other}' (use haversine or geodesic)"
            ))
        }
    };
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("optimal".into())),
        ("bearing", PluginValue::Float(value)),
        ("unit", PluginValue::Text("degrees".into())),
        ("method", PluginValue::Text(method)),
        ("backend", PluginValue::Text("geo".into())),
    ]))
}

pub(crate) fn handle_destination(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["format", "method", "unit"])?;
    let origin = geometry_arg(args, 0, "origin", options, "destination")?;
    let point = require_point(&origin, "destination")?;
    let bearing = numeric_arg(args, 1, "bearing")?;
    let distance = numeric_arg(args, 2, "distance")?;
    if distance < 0.0 {
        return Err("destination: distance must be non-negative".into());
    }
    let method = option_string(options, "method")?
        .unwrap_or_else(|| "haversine".into())
        .trim()
        .to_ascii_lowercase();
    let unit = option_string(options, "unit")?
        .unwrap_or_else(|| "m".into())
        .trim()
        .to_ascii_lowercase();
    let meters = match unit.as_str() {
        "m" | "meter" | "meters" => distance,
        "km" | "kilometer" | "kilometers" => distance * 1000.0,
        other => return Err(format!("destination: unknown unit '{other}' (use m or km)")),
    };
    let destination = match method.as_str() {
        "haversine" => Haversine.destination(point, bearing, meters),
        "geodesic" => Geodesic.destination(point, bearing, meters),
        other => {
            return Err(format!(
                "destination: unknown method '{other}' (use haversine or geodesic)"
            ))
        }
    };
    let geometry = Geometry::Point(destination);
    geometry_result_with(
        &geometry,
        "destination",
        "geo",
        vec![
            ("x", PluginValue::Float(destination.x())),
            ("y", PluginValue::Float(destination.y())),
            ("bearing", PluginValue::Float(bearing)),
            ("distance", PluginValue::Float(distance)),
            ("distance_m", PluginValue::Float(meters)),
            ("unit", PluginValue::Text(unit)),
            ("method", PluginValue::Text(method)),
        ],
    )
}
