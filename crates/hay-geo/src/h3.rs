//! H3 hexagonal indexing operations (h3o).

use crate::util::{
    arg, geometry_arg, geometry_metadata_fields, geometry_type_name, numeric_arg, option_string,
    option_usize, reject_unknown_options,
};
use geo::{Geometry, MultiPolygon, Polygon};
use h3o::geom::{ContainmentMode, TilerBuilder};
use h3o::{CellIndex, LatLng, Resolution};
use hay_plugin_api::PluginValue;
use std::collections::BTreeMap;

fn parse_resolution(
    options: &BTreeMap<String, PluginValue>,
    key: &str,
    default: usize,
) -> Result<Resolution, String> {
    let value = option_usize(options, key, default)?;
    let value_u8 = u8::try_from(value)
        .map_err(|_| format!("option '{key}' must be a resolution between 0 and 15"))?;
    Resolution::try_from(value_u8)
        .map_err(|_| format!("option '{key}' must be a resolution between 0 and 15"))
}

fn parse_cell(value: &PluginValue, what: &str) -> Result<CellIndex, String> {
    match value {
        PluginValue::Text(text) => text
            .trim()
            .parse::<CellIndex>()
            .map_err(|error| format!("{what}: invalid H3 cell '{}': {error}", text.trim())),
        PluginValue::Int(raw) if *raw >= 0 => CellIndex::try_from(*raw as u64)
            .map_err(|error| format!("{what}: invalid H3 cell {raw}: {error}")),
        _ => Err(format!("{what}: expected an H3 cell string")),
    }
}

fn cell_fields(cell: CellIndex, what: &str) -> Result<Vec<(&'static str, PluginValue)>, String> {
    let center = LatLng::from(cell);
    let boundary: MultiPolygon = cell.into();
    let geometry = Geometry::MultiPolygon(boundary);
    let mut fields = vec![
        ("cell", PluginValue::Text(cell.to_string())),
        (
            "resolution",
            PluginValue::Int(i64::from(u8::from(cell.resolution()))),
        ),
        ("lat", PluginValue::Float(center.lat())),
        ("lng", PluginValue::Float(center.lng())),
        ("area_km2", PluginValue::Float(cell.area_km2())),
        ("area_m2", PluginValue::Float(cell.area_m2())),
        ("is_pentagon", PluginValue::Bool(cell.is_pentagon())),
    ];
    fields.extend(geometry_metadata_fields(&geometry, what)?);
    Ok(fields)
}

fn cells_result(cells: &[CellIndex]) -> Vec<(&'static str, PluginValue)> {
    let names: Vec<String> = cells.iter().map(ToString::to_string).collect();
    vec![
        ("cells", PluginValue::string_array(names)),
        ("n_cells", PluginValue::Int(cells.len() as i64)),
    ]
}

pub(crate) fn handle_h3_index(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["resolution"])?;
    let lat = numeric_arg(args, 0, "lat")?;
    let lng = numeric_arg(args, 1, "lng")?;
    if !(-90.0..=90.0).contains(&lat) {
        return Err("h3_index: latitude must be between -90 and 90".into());
    }
    if !(-180.0..=180.0).contains(&lng) {
        return Err("h3_index: longitude must be between -180 and 180".into());
    }
    let resolution = parse_resolution(options, "resolution", 9)?;
    let latlng = LatLng::new(lat, lng).map_err(|error| format!("h3_index: {error}"))?;
    let cell = latlng.to_cell(resolution);
    let mut fields = vec![
        ("status", PluginValue::Text("optimal".into())),
        ("input_lat", PluginValue::Float(lat)),
        ("input_lng", PluginValue::Float(lng)),
    ];
    fields.extend(cell_fields(cell, "h3_index")?);
    fields.push(("backend", PluginValue::Text("h3o".into())));
    Ok(PluginValue::dict(fields))
}

pub(crate) fn handle_h3_cell(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &[])?;
    let cell = parse_cell(arg(args, 0, "cell")?, "h3_cell")?;
    let mut fields = vec![("status", PluginValue::Text("optimal".into()))];
    fields.extend(cell_fields(cell, "h3_cell")?);
    fields.push(("backend", PluginValue::Text("h3o".into())));
    Ok(PluginValue::dict(fields))
}

pub(crate) fn handle_h3_neighbors(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["k"])?;
    let cell = parse_cell(arg(args, 0, "cell")?, "h3_neighbors")?;
    let k = option_usize(options, "k", 1)?;
    let k_u32 = u32::try_from(k).map_err(|_| "h3_neighbors: k is too large".to_string())?;
    let mut entries: Vec<(CellIndex, u32)> = cell.grid_disk_distances::<Vec<_>>(k_u32);
    entries.sort_by(|a, b| {
        a.1.cmp(&b.1)
            .then_with(|| a.0.to_string().cmp(&b.0.to_string()))
    });
    let cells: Vec<CellIndex> = entries.iter().map(|&(cell, _)| cell).collect();
    let distances: Vec<i64> = entries
        .iter()
        .map(|&(_, distance)| i64::from(distance))
        .collect();
    let mut fields = vec![
        ("status", PluginValue::Text("optimal".into())),
        ("cell", PluginValue::Text(cell.to_string())),
        (
            "resolution",
            PluginValue::Int(i64::from(u8::from(cell.resolution()))),
        ),
        ("k", PluginValue::Int(k as i64)),
        ("distances", PluginValue::int_array(distances)),
    ];
    fields.extend(cells_result(&cells));
    fields.push(("backend", PluginValue::Text("h3o".into())));
    Ok(PluginValue::dict(fields))
}

pub(crate) fn handle_h3_ring(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["k"])?;
    let cell = parse_cell(arg(args, 0, "cell")?, "h3_ring")?;
    let k = option_usize(options, "k", 1)?;
    let k_u32 = u32::try_from(k).map_err(|_| "h3_ring: k is too large".to_string())?;
    let mut cells: Vec<CellIndex> = cell.grid_ring::<Vec<_>>(k_u32);
    cells.sort_by_key(|candidate| candidate.to_string());
    let mut fields = vec![
        ("status", PluginValue::Text("optimal".into())),
        ("cell", PluginValue::Text(cell.to_string())),
        (
            "resolution",
            PluginValue::Int(i64::from(u8::from(cell.resolution()))),
        ),
        ("k", PluginValue::Int(k as i64)),
    ];
    fields.extend(cells_result(&cells));
    fields.push(("backend", PluginValue::Text("h3o".into())));
    Ok(PluginValue::dict(fields))
}

pub(crate) fn handle_h3_path(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &[])?;
    let start = parse_cell(arg(args, 0, "start")?, "h3_path")?;
    let end = parse_cell(arg(args, 1, "end")?, "h3_path")?;
    if start.resolution() != end.resolution() {
        return Err("h3_path: start and end cells must have the same resolution".into());
    }
    let path: Vec<CellIndex> = start
        .grid_path_cells::<Vec<_>>(end)
        .map_err(|error| format!("h3_path: cannot compute grid path: {error}"))?;
    let distance = start
        .grid_distance(end)
        .map_err(|error| format!("h3_path: cannot compute grid distance: {error}"))?;
    let mut fields = vec![
        ("status", PluginValue::Text("optimal".into())),
        ("start", PluginValue::Text(start.to_string())),
        ("end", PluginValue::Text(end.to_string())),
        (
            "resolution",
            PluginValue::Int(i64::from(u8::from(start.resolution()))),
        ),
        ("distance", PluginValue::Int(i64::from(distance))),
    ];
    fields.extend(cells_result(&path));
    fields.push(("backend", PluginValue::Text("h3o".into())));
    Ok(PluginValue::dict(fields))
}

pub(crate) fn handle_h3_parent(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["resolution"])?;
    let cell = parse_cell(arg(args, 0, "cell")?, "h3_parent")?;
    let current = cell.resolution();
    let target = match args.get(1) {
        Some(value) => {
            let raw = value
                .as_i64()
                .ok_or_else(|| "h3_parent: resolution must be an integer".to_string())?;
            let raw = u8::try_from(raw)
                .map_err(|_| "h3_parent: resolution must be between 0 and 15".to_string())?;
            Resolution::try_from(raw)
                .map_err(|_| "h3_parent: resolution must be between 0 and 15".to_string())?
        }
        None => parse_resolution(options, "resolution", 0)?,
    };
    if target > current {
        return Err(
            "h3_parent: parent resolution must not be finer than the cell resolution".into(),
        );
    }
    let parent = cell
        .parent(target)
        .ok_or_else(|| "h3_parent: parent cell does not exist".to_string())?;
    let mut fields = vec![
        ("status", PluginValue::Text("optimal".into())),
        ("source_cell", PluginValue::Text(cell.to_string())),
        (
            "source_resolution",
            PluginValue::Int(i64::from(u8::from(current))),
        ),
        (
            "target_resolution",
            PluginValue::Int(i64::from(u8::from(target))),
        ),
    ];
    fields.extend(cell_fields(parent, "h3_parent")?);
    fields.push(("backend", PluginValue::Text("h3o".into())));
    Ok(PluginValue::dict(fields))
}

pub(crate) fn handle_h3_children(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["resolution"])?;
    let cell = parse_cell(arg(args, 0, "cell")?, "h3_children")?;
    let default_resolution = usize::from(u8::from(cell.resolution())) + 1;
    let target = match args.get(1) {
        Some(value) => {
            let raw = value
                .as_i64()
                .ok_or_else(|| "h3_children: resolution must be an integer".to_string())?;
            let raw = u8::try_from(raw)
                .map_err(|_| "h3_children: resolution must be between 0 and 15".to_string())?;
            Resolution::try_from(raw)
                .map_err(|_| "h3_children: resolution must be between 0 and 15".to_string())?
        }
        None => parse_resolution(options, "resolution", default_resolution)?,
    };
    let current = cell.resolution();
    if target <= current {
        return Err("h3_children: target resolution must be finer than the cell resolution".into());
    }
    let count = cell.children_count(target);
    if count > 100_000 {
        return Err(format!(
            "h3_children: {count} children exceed the 100000 cell safety limit"
        ));
    }
    let mut cells: Vec<CellIndex> = cell.children(target).collect();
    cells.sort_by_key(|candidate| candidate.to_string());
    let mut fields = vec![
        ("status", PluginValue::Text("optimal".into())),
        ("cell", PluginValue::Text(cell.to_string())),
        (
            "source_resolution",
            PluginValue::Int(i64::from(u8::from(current))),
        ),
        ("resolution", PluginValue::Int(i64::from(u8::from(target)))),
    ];
    fields.extend(cells_result(&cells));
    fields.push(("backend", PluginValue::Text("h3o".into())));
    Ok(PluginValue::dict(fields))
}

fn collect_polygons(geometry: &Geometry<f64>, what: &str) -> Result<Vec<Polygon<f64>>, String> {
    match geometry {
        Geometry::Polygon(polygon) => Ok(vec![polygon.clone()]),
        Geometry::MultiPolygon(multi) => Ok(multi.0.clone()),
        Geometry::Rect(rect) => Ok(vec![rect.to_polygon()]),
        Geometry::Triangle(triangle) => Ok(vec![triangle.to_polygon()]),
        Geometry::GeometryCollection(collection) => {
            let mut polygons = Vec::new();
            for item in &collection.0 {
                polygons.extend(collect_polygons(item, what)?);
            }
            Ok(polygons)
        }
        other => Err(format!(
            "{what}: expected a polygon or multipolygon geometry, got {}",
            geometry_type_name(other)
        )),
    }
}

pub(crate) fn handle_h3_polygon(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["format", "resolution", "mode"])?;
    let geometry = geometry_arg(args, 0, "geometry", options, "h3_polygon")?;
    let resolution = parse_resolution(options, "resolution", 7)?;
    let mode = option_string(options, "mode")?
        .unwrap_or_else(|| "centroid".into())
        .trim()
        .to_ascii_lowercase();
    let (containment, mode_name) = match mode.as_str() {
        "centroid" | "contains_centroid" => (ContainmentMode::ContainsCentroid, "centroid"),
        "boundary" | "contains_boundary" => (ContainmentMode::ContainsBoundary, "boundary"),
        "intersects" | "intersects_boundary" => (ContainmentMode::IntersectsBoundary, "intersects"),
        "covers" => (ContainmentMode::Covers, "covers"),
        other => {
            return Err(format!(
                "h3_polygon: unknown mode '{other}' (use centroid, boundary, intersects or covers)"
            ))
        }
    };
    let polygons = collect_polygons(&geometry, "h3_polygon")?;
    if polygons.is_empty() {
        return Err("h3_polygon: geometry has no polygon to tile".into());
    }
    let mut tiler = TilerBuilder::new(resolution)
        .containment_mode(containment)
        .build();
    for polygon in polygons {
        tiler
            .add(polygon)
            .map_err(|error| format!("h3_polygon: invalid polygon: {error}"))?;
    }
    let mut cells: Vec<CellIndex> = tiler.into_coverage().collect();
    cells.sort_by_key(|candidate| candidate.to_string());
    cells.dedup();
    let mut fields = vec![
        ("status", PluginValue::Text("optimal".into())),
        (
            "geometry_type",
            PluginValue::Text(geometry_type_name(&geometry).into()),
        ),
        (
            "resolution",
            PluginValue::Int(i64::from(u8::from(resolution))),
        ),
        ("mode", PluginValue::Text(mode_name.into())),
    ];
    fields.extend(cells_result(&cells));
    fields.push(("backend", PluginValue::Text("h3o".into())));
    Ok(PluginValue::dict(fields))
}
