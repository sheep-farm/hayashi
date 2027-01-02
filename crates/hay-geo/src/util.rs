//! Shared argument, geometry-format and table helpers for `hay-geo`.

use arrow::array::{Array, ArrayRef, BooleanArray, Float64Array, Int64Array, StringArray};
use geo::dimensions::Dimensions;
use geo::{BoundingRect, Centroid, CoordsIter};
use geo::{Geometry, HasDimensions, Point, Validation};
use geo_traits::to_geo::ToGeoGeometry;
use hay_plugin_api::{PluginTable, PluginValue};
use std::collections::BTreeMap;
use std::str::FromStr;
use std::sync::Arc;
use wkt::ToWkt;

pub(crate) fn arg<'a>(
    args: &'a [PluginValue],
    index: usize,
    name: &str,
) -> Result<&'a PluginValue, String> {
    args.get(index)
        .ok_or_else(|| format!("missing argument '{name}'"))
}

pub(crate) fn reject_unknown_options(
    options: &BTreeMap<String, PluginValue>,
    allowed: &[&str],
) -> Result<(), String> {
    for key in options.keys() {
        if !allowed.iter().any(|allowed_key| *allowed_key == key) {
            return Err(format!("unknown option '{key}'"));
        }
    }
    Ok(())
}

pub(crate) fn option_usize(
    options: &BTreeMap<String, PluginValue>,
    key: &str,
    default: usize,
) -> Result<usize, String> {
    match options.get(key) {
        None | Some(PluginValue::Nil) => Ok(default),
        Some(PluginValue::Int(value)) if *value >= 0 => Ok(*value as usize),
        Some(PluginValue::Float(value)) if value.is_finite() && *value >= 0.0 => {
            Ok(*value as usize)
        }
        Some(PluginValue::Text(text)) => text
            .trim()
            .parse::<usize>()
            .map_err(|_| format!("option '{key}' must be a non-negative integer")),
        Some(_) => Err(format!("option '{key}' must be a non-negative integer")),
    }
}

pub(crate) fn option_f64(
    options: &BTreeMap<String, PluginValue>,
    key: &str,
    default: f64,
) -> Result<f64, String> {
    match options.get(key) {
        None | Some(PluginValue::Nil) => Ok(default),
        Some(value) => value
            .as_f64()
            .ok_or_else(|| format!("option '{key}' must be numeric")),
    }
}

pub(crate) fn option_string(
    options: &BTreeMap<String, PluginValue>,
    key: &str,
) -> Result<Option<String>, String> {
    match options.get(key) {
        None | Some(PluginValue::Nil) => Ok(None),
        Some(value) => value
            .as_str()
            .map(|text| Some(text.to_string()))
            .ok_or_else(|| format!("option '{key}' must be a string")),
    }
}

pub(crate) fn numeric_arg(args: &[PluginValue], index: usize, name: &str) -> Result<f64, String> {
    let value = arg(args, index, name)?
        .as_f64()
        .ok_or_else(|| format!("{name} must be numeric"))?;
    if !value.is_finite() {
        return Err(format!("{name} must be finite"));
    }
    Ok(value)
}

fn column_f64(name: &str, array: &ArrayRef) -> Result<Vec<f64>, String> {
    if let Some(values) = array.as_any().downcast_ref::<Float64Array>() {
        return Ok((0..values.len())
            .map(|index| {
                if values.is_null(index) {
                    f64::NAN
                } else {
                    values.value(index)
                }
            })
            .collect());
    }
    if let Some(values) = array.as_any().downcast_ref::<Int64Array>() {
        return Ok((0..values.len())
            .map(|index| {
                if values.is_null(index) {
                    f64::NAN
                } else {
                    values.value(index) as f64
                }
            })
            .collect());
    }
    if let Some(values) = array.as_any().downcast_ref::<BooleanArray>() {
        return Ok((0..values.len())
            .map(|index| {
                if values.is_null(index) {
                    f64::NAN
                } else if values.value(index) {
                    1.0
                } else {
                    0.0
                }
            })
            .collect());
    }
    Err(format!(
        "column '{name}' must be numeric (Arrow type {:?})",
        array.data_type()
    ))
}

pub(crate) fn numeric_column(table: &PluginTable, name: &str) -> Result<Vec<f64>, String> {
    let array = table
        .column(name)
        .ok_or_else(|| format!("column '{name}' not found in DataFrame"))?;
    column_f64(name, array)
}

pub(crate) fn string_column(table: &PluginTable, name: &str) -> Result<Vec<String>, String> {
    let array = table
        .column(name)
        .ok_or_else(|| format!("column '{name}' not found in DataFrame"))?;
    if let Some(values) = array.as_any().downcast_ref::<StringArray>() {
        return Ok((0..values.len())
            .map(|index| {
                if values.is_null(index) {
                    String::new()
                } else {
                    values.value(index).to_string()
                }
            })
            .collect());
    }
    if let Some(values) = array.as_any().downcast_ref::<Int64Array>() {
        return Ok((0..values.len())
            .map(|index| {
                if values.is_null(index) {
                    String::new()
                } else {
                    values.value(index).to_string()
                }
            })
            .collect());
    }
    if let Some(values) = array.as_any().downcast_ref::<Float64Array>() {
        return Ok((0..values.len())
            .map(|index| {
                if values.is_null(index) {
                    String::new()
                } else {
                    format!("{}", values.value(index))
                }
            })
            .collect());
    }
    Err(format!(
        "column '{name}' must be a string column (Arrow type {:?})",
        array.data_type()
    ))
}

fn decode_wkb_hex(text: &str) -> Result<Vec<u8>, String> {
    let cleaned: String = text.chars().filter(|ch| !ch.is_whitespace()).collect();
    let cleaned = cleaned
        .strip_prefix("0x")
        .or_else(|| cleaned.strip_prefix("0X"))
        .unwrap_or(&cleaned);
    if cleaned.is_empty() {
        return Err("empty WKB hex string".into());
    }
    if !cleaned.len().is_multiple_of(2) {
        return Err("WKB hex string must have an even number of digits".into());
    }
    if !cleaned.chars().all(|ch| ch.is_ascii_hexdigit()) {
        return Err("WKB hex string contains a non-hexadecimal character".into());
    }
    let bytes = cleaned.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.as_chunks::<2>().0 {
        let hi = (pair[0] as char)
            .to_digit(16)
            .ok_or_else(|| "invalid hex digit".to_string())?;
        let lo = (pair[1] as char)
            .to_digit(16)
            .ok_or_else(|| "invalid hex digit".to_string())?;
        out.push(((hi << 4) | lo) as u8);
    }
    Ok(out)
}

fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

fn parse_wkt(text: &str) -> Result<Geometry<f64>, String> {
    let wkt = wkt::Wkt::<f64>::from_str(text).map_err(|error| format!("invalid WKT: {error}"))?;
    Geometry::<f64>::try_from(wkt).map_err(|error| format!("invalid WKT geometry: {error}"))
}

fn parse_geojson(text: &str) -> Result<Geometry<f64>, String> {
    let geojson =
        geojson::GeoJson::from_str(text).map_err(|error| format!("invalid GeoJSON: {error}"))?;
    Geometry::<f64>::try_from(geojson).map_err(|error| format!("invalid GeoJSON geometry: {error}"))
}

fn parse_wkb_hex(text: &str) -> Result<Geometry<f64>, String> {
    let bytes = decode_wkb_hex(text)?;
    let wkb = wkb::reader::read_wkb(&bytes).map_err(|error| format!("invalid WKB: {error}"))?;
    wkb.try_to_geometry()
        .ok_or_else(|| "WKB geometry is empty or unsupported".to_string())
}

fn detect_format(text: &str) -> &'static str {
    let trimmed = text.trim();
    if trimmed.starts_with('{') || trimmed.starts_with('[') {
        return "geojson";
    }
    let compact: String = trimmed.chars().filter(|ch| !ch.is_whitespace()).collect();
    let compact = compact
        .strip_prefix("0x")
        .or_else(|| compact.strip_prefix("0X"))
        .unwrap_or(&compact);
    if compact.len() >= 10
        && compact.len().is_multiple_of(2)
        && (compact.starts_with('0') || compact.starts_with('1'))
        && compact.chars().all(|ch| ch.is_ascii_hexdigit())
    {
        "wkb"
    } else {
        "wkt"
    }
}

pub(crate) fn parse_geometry(
    text: &str,
    format: Option<&str>,
    what: &str,
) -> Result<Geometry<f64>, String> {
    let format = format.unwrap_or("auto").trim().to_ascii_lowercase();
    let detected = if format == "auto" || format.is_empty() {
        detect_format(text)
    } else {
        format.as_str()
    };
    let geometry = match detected {
        "wkt" => parse_wkt(text),
        "geojson" | "json" => parse_geojson(text),
        "wkb" | "wkb_hex" | "hex" => parse_wkb_hex(text),
        other => Err(format!(
            "unknown geometry format '{other}' (use auto, wkt, geojson or wkb)"
        )),
    }
    .map_err(|error| format!("{what}: {error}"))?;
    for coord in geometry.coords_iter() {
        if !coord.x.is_finite() || !coord.y.is_finite() {
            return Err(format!("{what}: geometry coordinates must be finite"));
        }
    }
    Ok(geometry)
}

pub(crate) fn geometry_arg(
    args: &[PluginValue],
    index: usize,
    name: &str,
    options: &BTreeMap<String, PluginValue>,
    what: &str,
) -> Result<Geometry<f64>, String> {
    let text = arg(args, index, name)?
        .as_str()
        .ok_or_else(|| format!("{what}: {name} must be a geometry string"))?;
    let format = option_string(options, "format")?;
    parse_geometry(text, format.as_deref(), what)
}

pub(crate) fn geometry_type_name(geometry: &Geometry<f64>) -> &'static str {
    match geometry {
        Geometry::Point(_) => "Point",
        Geometry::Line(_) => "Line",
        Geometry::LineString(_) => "LineString",
        Geometry::Polygon(_) => "Polygon",
        Geometry::MultiPoint(_) => "MultiPoint",
        Geometry::MultiLineString(_) => "MultiLineString",
        Geometry::MultiPolygon(_) => "MultiPolygon",
        Geometry::GeometryCollection(_) => "GeometryCollection",
        Geometry::Rect(_) => "Rect",
        Geometry::Triangle(_) => "Triangle",
    }
}

pub(crate) fn to_geojson_string(geometry: &Geometry<f64>) -> String {
    let value = geojson::GeometryValue::from(geometry);
    geojson::Geometry::from(value).to_string()
}

pub(crate) fn to_wkb_hex(geometry: &Geometry<f64>) -> Result<String, String> {
    let mut bytes = Vec::new();
    let options = wkb::writer::WriteOptions {
        endianness: wkb::Endianness::LittleEndian,
    };
    wkb::writer::write_geometry(&mut bytes, geometry, &options)
        .map_err(|error| format!("failed to encode WKB: {error}"))?;
    Ok(encode_hex(&bytes))
}

pub(crate) fn geometry_metadata_fields(
    geometry: &Geometry<f64>,
    what: &str,
) -> Result<Vec<(&'static str, PluginValue)>, String> {
    let bbox = geometry
        .bounding_rect()
        .map(|rect| vec![rect.min().x, rect.min().y, rect.max().x, rect.max().y])
        .unwrap_or_default();
    let centroid = geometry
        .centroid()
        .map(|point: Point<f64>| vec![point.x(), point.y()])
        .unwrap_or_default();
    let dimension = match geometry.dimensions() {
        Dimensions::Empty | Dimensions::ZeroDimensional => 0,
        Dimensions::OneDimensional => 1,
        Dimensions::TwoDimensional => 2,
    };
    Ok(vec![
        (
            "geometry_type",
            PluginValue::Text(geometry_type_name(geometry).into()),
        ),
        ("dimension", PluginValue::Int(dimension)),
        ("is_empty", PluginValue::Bool(geometry.is_empty())),
        ("is_valid", PluginValue::Bool(geometry.is_valid())),
        ("n_coords", PluginValue::Int(geometry.coords_count() as i64)),
        ("wkt", PluginValue::Text(geometry.wkt_string())),
        ("geojson", PluginValue::Text(to_geojson_string(geometry))),
        (
            "wkb_hex",
            PluginValue::Text(to_wkb_hex(geometry).map_err(|error| format!("{what}: {error}"))?),
        ),
        ("bbox", PluginValue::float_array(bbox)),
        ("centroid", PluginValue::float_array(centroid)),
    ])
}

pub(crate) fn geometry_result_with(
    geometry: &Geometry<f64>,
    what: &str,
    backend: &str,
    extras: Vec<(&'static str, PluginValue)>,
) -> Result<PluginValue, String> {
    let mut fields = vec![("status", PluginValue::Text("optimal".into()))];
    fields.extend(geometry_metadata_fields(geometry, what)?);
    fields.extend(extras);
    fields.push(("backend", PluginValue::Text(backend.into())));
    Ok(PluginValue::dict(fields))
}

pub(crate) struct PointsTable {
    pub ids: Vec<String>,
    pub xs: Vec<f64>,
    pub ys: Vec<f64>,
}

fn choose_column(
    table: &PluginTable,
    requested: Option<String>,
    candidates: &[&str],
    fallback: &str,
) -> String {
    requested.unwrap_or_else(|| {
        candidates
            .iter()
            .find(|name| table.column(name).is_some())
            .copied()
            .unwrap_or(fallback)
            .to_string()
    })
}

pub(crate) fn parse_points_table(
    table: &PluginTable,
    options: &BTreeMap<String, PluginValue>,
    what: &str,
) -> Result<PointsTable, String> {
    if table.num_rows() == 0 {
        return Err(format!("{what}: points table has no rows"));
    }
    let x_name = choose_column(
        table,
        option_string(options, "x_col")?,
        &["x", "lon", "lng", "longitude"],
        "x",
    );
    let y_name = choose_column(
        table,
        option_string(options, "y_col")?,
        &["y", "lat", "latitude"],
        "y",
    );
    let xs = numeric_column(table, &x_name).map_err(|error| format!("{what}: {error}"))?;
    let ys = numeric_column(table, &y_name).map_err(|error| format!("{what}: {error}"))?;
    if xs.len() != ys.len() {
        return Err(format!("{what}: x and y columns must have equal length"));
    }
    for (index, (&x, &y)) in xs.iter().zip(ys.iter()).enumerate() {
        if !x.is_finite() || !y.is_finite() {
            return Err(format!(
                "{what}: point in row {} has non-finite coordinates",
                index + 1
            ));
        }
    }
    let id_name = match option_string(options, "id_col")? {
        Some(name) => Some(name),
        None if table.column("id").is_some() => Some("id".to_string()),
        None => None,
    };
    let ids = match id_name {
        Some(name) => string_column(table, &name).map_err(|error| format!("{what}: {error}"))?,
        None => (0..xs.len()).map(|index| index.to_string()).collect(),
    };
    if ids.len() != xs.len() {
        return Err(format!("{what}: id column has a different row count"));
    }
    Ok(PointsTable { ids, xs, ys })
}

pub(crate) fn points_result_table(
    ids: &[String],
    xs: &[f64],
    ys: &[f64],
    distances: Option<&[f64]>,
    indices: &[usize],
) -> Result<PluginTable, String> {
    let id_values: Vec<String> = indices.iter().map(|&index| ids[index].clone()).collect();
    let x_values: Vec<f64> = indices.iter().map(|&index| xs[index]).collect();
    let y_values: Vec<f64> = indices.iter().map(|&index| ys[index]).collect();
    let mut columns: Vec<(String, ArrayRef)> = vec![
        (
            "id".into(),
            Arc::new(StringArray::from(id_values)) as ArrayRef,
        ),
        (
            "x".into(),
            Arc::new(Float64Array::from(x_values)) as ArrayRef,
        ),
        (
            "y".into(),
            Arc::new(Float64Array::from(y_values)) as ArrayRef,
        ),
    ];
    if let Some(distances) = distances {
        let distance_values: Vec<f64> = indices.iter().map(|&index| distances[index]).collect();
        columns.push((
            "distance".into(),
            Arc::new(Float64Array::from(distance_values)) as ArrayRef,
        ));
    }
    PluginTable::try_new(columns).map_err(|error| format!("failed to build result table: {error}"))
}

pub(crate) fn selected_values<T: Clone>(values: &[T], indices: &[usize]) -> Vec<T> {
    indices.iter().map(|&index| values[index].clone()).collect()
}
