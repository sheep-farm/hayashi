//! Geospatial analytics plugin for Hayashi.
//!
//! The crate is an independent in-process plugin registered as `geo` by the
//! bundled hosts. It depends on neutral Arrow/plugin types plus pure-Rust
//! geospatial crates (`geo`, `rstar`, `geojson`, `wkt`, `wkb` and `h3o`); it
//! performs no network or filesystem access.
//!
//! Namespace: `geo`. Functions:
//! - `parse`, `convert` — WKT/GeoJSON/WKB geometry interchange;
//! - `area`, `length`, `distance`, `centroid`, `bbox`, `predicate`,
//!   `closest_point`, `interpolate`, `bearing`, `destination` — measures and
//!   spatial predicates;
//! - `buffer`, `convex_hull`, `simplify`, `overlay` — geometry operations;
//! - `nearest`, `radius_search`, `bbox_query` — point-table queries via rstar;
//! - `h3_index`, `h3_cell`, `h3_neighbors`, `h3_ring`, `h3_path`, `h3_parent`,
//!   `h3_children`, `h3_polygon` — H3 hexagonal indexing via h3o;
//! - `info` — plugin/backends metadata.

use crate::util::{
    geometry_arg, geometry_result_with, geometry_type_name, option_string, reject_unknown_options,
};
use hay_plugin_api::{Plugin, PluginError, PluginValue};
use std::collections::BTreeMap;
use wkt::ToWkt;

mod h3;
mod measure;
mod ops;
mod spatial;
mod util;

/// Geospatial analytics in-process plugin.
#[derive(Default)]
pub struct GeoPlugin;

impl GeoPlugin {
    pub fn new() -> Self {
        Self
    }
}

impl Plugin for GeoPlugin {
    fn name(&self) -> &str {
        "geo"
    }

    fn version(&self) -> &str {
        env!("CARGO_PKG_VERSION")
    }

    fn description(&self) -> Option<&str> {
        Some("Geospatial analytics: geometry IO, measures, predicates, overlays, rstar point queries and H3 indexing")
    }

    fn clone_box(&self) -> Option<Box<dyn Plugin>> {
        Some(Box::new(Self))
    }

    fn call(&mut self, func: &str, args: &[PluginValue]) -> Result<PluginValue, PluginError> {
        self.call_with_options(func, args, &BTreeMap::new())
    }

    fn call_with_options(
        &mut self,
        func: &str,
        args: &[PluginValue],
        options: &BTreeMap<String, PluginValue>,
    ) -> Result<PluginValue, PluginError> {
        let result = match func {
            "info" => handle_info(options),
            "parse" => handle_parse(args, options),
            "convert" => handle_convert(args, options),
            "area" => measure::handle_area(args, options),
            "length" => measure::handle_length(args, options),
            "distance" => measure::handle_distance(args, options),
            "centroid" => measure::handle_centroid(args, options),
            "bbox" => measure::handle_bbox(args, options),
            "predicate" => measure::handle_predicate(args, options),
            "closest_point" => measure::handle_closest_point(args, options),
            "interpolate" => measure::handle_interpolate(args, options),
            "bearing" => measure::handle_bearing(args, options),
            "destination" => measure::handle_destination(args, options),
            "buffer" => ops::handle_buffer(args, options),
            "convex_hull" => ops::handle_convex_hull(args, options),
            "simplify" => ops::handle_simplify(args, options),
            "overlay" => ops::handle_overlay(args, options),
            "nearest" => spatial::handle_nearest(args, options),
            "radius_search" => spatial::handle_radius_search(args, options),
            "bbox_query" => spatial::handle_bbox_query(args, options),
            "h3_index" => h3::handle_h3_index(args, options),
            "h3_cell" => h3::handle_h3_cell(args, options),
            "h3_neighbors" => h3::handle_h3_neighbors(args, options),
            "h3_ring" => h3::handle_h3_ring(args, options),
            "h3_path" => h3::handle_h3_path(args, options),
            "h3_parent" => h3::handle_h3_parent(args, options),
            "h3_children" => h3::handle_h3_children(args, options),
            "h3_polygon" => h3::handle_h3_polygon(args, options),
            other => Err(format!("unknown function '{other}'")),
        };
        result.map_err(PluginError::new)
    }
}

fn handle_parse(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["format"])?;
    let geometry = geometry_arg(args, 0, "geometry", options, "parse")?;
    geometry_result_with(&geometry, "parse", "geo", Vec::new())
}

fn handle_convert(
    args: &[PluginValue],
    options: &BTreeMap<String, PluginValue>,
) -> Result<PluginValue, String> {
    reject_unknown_options(options, &["format", "to"])?;
    let geometry = geometry_arg(args, 0, "geometry", options, "convert")?;
    let to = option_string(options, "to")?
        .unwrap_or_else(|| "wkt".into())
        .trim()
        .to_ascii_lowercase();
    let (canonical, text) = match to.as_str() {
        "wkt" => ("wkt", geometry.wkt_string()),
        "geojson" | "json" => ("geojson", util::to_geojson_string(&geometry)),
        "wkb" | "wkb_hex" | "hex" => (
            "wkb_hex",
            util::to_wkb_hex(&geometry).map_err(|error| format!("convert: {error}"))?,
        ),
        other => {
            return Err(format!(
                "convert: unknown target format '{other}' (use wkt, geojson or wkb_hex)"
            ))
        }
    };
    Ok(PluginValue::dict(vec![
        ("status", PluginValue::Text("optimal".into())),
        ("format", PluginValue::Text(canonical.into())),
        ("text", PluginValue::Text(text)),
        (
            "geometry_type",
            PluginValue::Text(geometry_type_name(&geometry).into()),
        ),
        ("backend", PluginValue::Text("geo".into())),
    ]))
}

fn handle_info(options: &BTreeMap<String, PluginValue>) -> Result<PluginValue, String> {
    reject_unknown_options(options, &[])?;
    Ok(PluginValue::dict(vec![
        ("plugin", PluginValue::Text("hay-geo".into())),
        ("namespace", PluginValue::Text("geo".into())),
        ("version", PluginValue::Text(env!("CARGO_PKG_VERSION").into())),
        (
            "description",
            PluginValue::Text(
                "Geospatial analytics: geometry IO, measures, predicates, overlays, rstar point queries and H3 indexing"
                    .into(),
            ),
        ),
        ("pure_rust", PluginValue::Bool(true)),
        ("offline", PluginValue::Bool(true)),
        (
            "backends",
            PluginValue::string_array(vec![
                "geo".into(),
                "rstar".into(),
                "geojson".into(),
                "wkt".into(),
                "wkb".into(),
                "h3o".into(),
            ]),
        ),
        (
            "functions",
            PluginValue::string_array(vec![
                "info".into(),
                "parse".into(),
                "convert".into(),
                "area".into(),
                "length".into(),
                "distance".into(),
                "centroid".into(),
                "bbox".into(),
                "predicate".into(),
                "closest_point".into(),
                "interpolate".into(),
                "bearing".into(),
                "destination".into(),
                "buffer".into(),
                "convex_hull".into(),
                "simplify".into(),
                "overlay".into(),
                "nearest".into(),
                "radius_search".into(),
                "bbox_query".into(),
                "h3_index".into(),
                "h3_cell".into(),
                "h3_neighbors".into(),
                "h3_ring".into(),
                "h3_path".into(),
                "h3_parent".into(),
                "h3_children".into(),
                "h3_polygon".into(),
            ]),
        ),
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn info_lists_geo_functions() {
        let mut plugin = GeoPlugin::new();
        let info = plugin.call("info", &[]).expect("info should succeed");
        let dict = info.as_dict().expect("info is a dict");
        assert_eq!(dict["namespace"].as_str(), Some("geo"));
        assert_eq!(dict["functions"].as_array().unwrap().len(), 28);
    }
}
