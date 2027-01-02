use hay_geo::GeoPlugin;
use hayashi_lang::lang::host_api::Session;

fn session() -> Session {
    let mut session = Session::new();
    session
        .register_plugin("geo", Box::new(GeoPlugin::new()))
        .expect("register geo plugin");
    session
}

#[test]
fn geo_io_measures_and_predicates() {
    let mut session = session();
    let result = session.run(
        r#"
import("geo")
let info = geo::info()
assert(info["plugin"] == "hay-geo", "geo info plugin")
assert(info["namespace"] == "geo", "geo info namespace")
assert(info["pure_rust"], "geo info pure rust")
assert(len(info["functions"]) == 28, "geo functions count")

let square = "POLYGON((0 0, 4 0, 4 4, 0 4, 0 0))"
let parsed = geo::parse(square)
assert(parsed["geometry_type"] == "Polygon", "parse type")
assert(parsed["dimension"] == 2, "parse dimension")
assert(parsed["is_valid"], "parse valid")
assert(parsed["is_empty"] == false, "parse non-empty")
assert(abs(parsed["bbox"][0]) < 1e-9, "parse bbox min")
assert(abs(parsed["centroid"][0] - 2.0) < 1e-9, "parse centroid")
assert(len(parsed["wkt"]) > 0, "parse wkt")
assert(len(parsed["wkb_hex"]) > 0, "parse wkb")

let geojson = geo::convert(square, to="geojson")
assert(geojson["format"] == "geojson", "convert format")
let parsed_geo = geo::parse(geojson["text"])
assert(parsed_geo["geometry_type"] == "Polygon", "parse geojson")
let wkb = geo::convert(square, to="wkb_hex")
assert(wkb["format"] == "wkb_hex", "convert wkb format")
let parsed_wkb = geo::parse(wkb["text"])
assert(parsed_wkb["geometry_type"] == "Polygon", "parse wkb")

let explicit_geo = geo::parse("{\"type\":\"Point\",\"coordinates\":[1,2]}", format="geojson")
assert(explicit_geo["geometry_type"] == "Point", "explicit geojson")
let point_wkt = geo::parse("{\"type\":\"Point\",\"coordinates\":[1,2]}")
assert(point_wkt["geometry_type"] == "Point", "auto geojson")

let area = geo::area(square)
assert(abs(area["area"] - 16.0) < 1e-9, "area square")
assert(area["unit"] == "square_units", "area unit")
let square_length = geo::length(square)
assert(abs(square_length["length"] - 16.0) < 1e-9, "perimeter")
let line_length = geo::length("LINESTRING(0 0, 3 4)")
assert(abs(line_length["length"] - 5.0) < 1e-9, "line length")
let geo_length = geo::length("LINESTRING(-52.3 -31.7, -51.3 -31.7)", method="haversine")
assert(geo_length["length"] > 90000.0, "haversine length")
assert(geo_length["unit"] == "m", "haversine unit")
let geo_area = geo::area("POLYGON((0 0, 1 0, 1 1, 0 1, 0 0))", method="geodesic")
assert(geo_area["area"] > 1.0e9, "geodesic area")
assert(geo_area["unit"] == "m2", "geodesic area unit")

let planar_distance = geo::distance("POINT(0 0)", "POINT(3 4)")
assert(abs(planar_distance["distance"] - 5.0) < 1e-9, "planar distance")
let haversine_distance = geo::distance("POINT(-52.3 -31.7)", "POINT(-51.3 -31.7)", method="haversine")
assert(haversine_distance["distance"] > 90000.0, "haversine distance")
let geodesic_distance = geo::distance("POINT(-52.3 -31.7)", "POINT(-51.3 -31.7)", method="geodesic")
assert(geodesic_distance["distance"] > 90000.0, "geodesic distance")

let centroid = geo::centroid("LINESTRING(0 0, 4 0)")
assert(abs(centroid["x"] - 2.0) < 1e-9, "centroid x")
assert(abs(centroid["y"]) < 1e-9, "centroid y")
let bbox = geo::bbox(square)
assert(bbox["min_x"] == 0 && bbox["min_y"] == 0, "bbox min")
assert(bbox["max_x"] == 4 && bbox["max_y"] == 4, "bbox max")
assert(abs(bbox["width"] - 4.0) < 1e-9, "bbox width")

assert(geo::predicate(square, "POINT(2 2)", relation="contains")["result"], "contains")
assert(geo::predicate("POINT(2 2)", square, relation="within")["result"], "within")
assert(geo::predicate(square, "POINT(9 9)", relation="disjoint")["result"], "disjoint")
let overlapping = "POLYGON((2 2, 6 2, 6 6, 2 6, 2 2))"
assert(geo::predicate(square, overlapping, relation="intersects")["result"], "intersects")
assert(geo::predicate(square, overlapping, relation="overlaps")["result"], "overlaps")

let closest = geo::closest_point("LINESTRING(0 0, 10 0)", 5.0, 3.0)
assert(abs(closest["x"] - 5.0) < 1e-9, "closest x")
assert(abs(closest["y"]) < 1e-9, "closest y")
assert(abs(closest["distance"] - 3.0) < 1e-9, "closest distance")

let interpolated = geo::interpolate("LINESTRING(0 0, 10 0)", 0.25)
assert(abs(interpolated["x"] - 2.5) < 1e-9, "interpolate x")
assert(abs(interpolated["y"]) < 1e-9, "interpolate y")

let bearing = geo::bearing("POINT(0 0)", "POINT(1 0)")
assert(abs(bearing["bearing"] - 90.0) < 1e-6, "bearing east")
let destination = geo::destination("POINT(0 0)", 90.0, 111.0, unit="km")
assert(destination["x"] > 0.9 && destination["x"] < 1.1, "destination lon")
assert(abs(destination["y"]) < 0.01, "destination lat")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn geo_transforms_and_spatial_index() {
    let mut session = session();
    let result = session.run(
        r#"
import("geo")

let buffered = geo::buffer("POINT(0 0)", distance=1.0)
assert(buffered["geometry_type"] == "MultiPolygon", "buffer type")
let buffer_area = geo::area(buffered["wkt"])
assert(buffer_area["area"] > 3.0 && buffer_area["area"] < 3.3, "buffer area")

let hull = geo::convex_hull("MULTIPOINT((0 0), (4 0), (4 4), (0 4), (2 2))")
assert(hull["geometry_type"] == "Polygon", "hull type")
assert(abs(geo::area(hull["wkt"])["area"] - 16.0) < 1e-6, "hull area")

let simplified = geo::simplify("LINESTRING(0 0, 5 0.1, 10 0)", tolerance=1.0)
assert(simplified["n_coords"] == 2, "simplify coords")
assert(simplified["n_coords_before"] == 3, "simplify before")

let left = "POLYGON((0 0, 2 0, 2 2, 0 2, 0 0))"
let right = "POLYGON((1 0, 3 0, 3 2, 1 2, 1 0))"
let intersection = geo::overlay(left, right, op="intersection")
assert(abs(geo::area(intersection["wkt"])["area"] - 2.0) < 1e-6, "overlay intersection")
let union = geo::overlay(left, right, op="union")
assert(abs(geo::area(union["wkt"])["area"] - 6.0) < 1e-6, "overlay union")

let points = dataframe({
  "id": ["A", "B", "C", "D"],
  "x": [0.0, 3.0, 1.0, 10.0],
  "y": [0.0, 4.0, 1.0, 0.0]
})
let nearest = geo::nearest(points, 0.0, 0.0, k=2)
assert(nearest["n_results"] == 2, "nearest count")
assert(nrow(nearest["table"]) == 2, "nearest table rows")
assert(nearest["ids"][0] == "A", "nearest first")
assert(nearest["ids"][1] == "C", "nearest second")
assert(abs(nearest["distances"][0]) < 1e-9, "nearest first distance")
assert(nearest["distances"][1] > 1.4 && nearest["distances"][1] < 1.5, "nearest second distance")

let radius = geo::radius_search(points, 0.0, 0.0, 2.0)
assert(radius["n_results"] == 2, "radius count")
assert(radius["ids"][0] == "A", "radius first")
assert(radius["ids"][1] == "C", "radius second")

let box = geo::bbox_query(points, 0.0, 0.0, 3.0, 4.0)
assert(box["n_results"] == 3, "bbox query count")
assert(box["ids"][0] == "A" && box["ids"][2] == "C", "bbox query ids")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn geo_h3_indexing() {
    let mut session = session();
    let result = session.run(
        r#"
import("geo")

let indexed = geo::h3_index(-31.765, -52.337, resolution=9)
assert(indexed["resolution"] == 9, "h3 index resolution")
assert(len(indexed["cell"]) > 0, "h3 index cell")
assert(indexed["area_km2"] > 0.0, "h3 index area")
assert(indexed["geometry_type"] == "MultiPolygon", "h3 boundary geometry")
assert(abs(indexed["lat"] - (-31.765)) < 0.05, "h3 center lat")

let cell = indexed["cell"]
let details = geo::h3_cell(cell)
assert(details["cell"] == cell, "h3 cell id")
assert(details["resolution"] == 9, "h3 cell resolution")
assert(details["is_pentagon"] == false, "h3 cell not pentagon")
assert(len(details["wkt"]) > 0, "h3 cell wkt")

let neighbors = geo::h3_neighbors(cell, k=1)
assert(neighbors["n_cells"] == 7, "h3 neighbors count")
assert(neighbors["distances"][0] == 0, "h3 neighbors center distance")
assert(neighbors["cells"][0] == cell, "h3 neighbors center first")

let ring = geo::h3_ring(cell, k=1)
assert(ring["n_cells"] == 6, "h3 ring count")
let neighbor_cell = ring["cells"][0]
let path = geo::h3_path(cell, neighbor_cell)
assert(path["distance"] == 1, "h3 path distance")
assert(path["n_cells"] == 2, "h3 path length")
assert(path["cells"][0] == cell, "h3 path start")

let parent = geo::h3_parent(cell, 8)
assert(parent["resolution"] == 8, "h3 parent resolution")
assert(parent["source_cell"] == cell, "h3 parent source")
let parent_cell = parent["cell"]
let children = geo::h3_children(parent_cell, 9)
assert(children["resolution"] == 9, "h3 children resolution")
assert(children["n_cells"] == 7, "h3 children count")

let tile = geo::h3_polygon(
  "POLYGON((-52.4 -31.8, -52.3 -31.8, -52.3 -31.7, -52.4 -31.7, -52.4 -31.8))",
  resolution=7
)
assert(tile["n_cells"] > 0, "h3 polygon cells")
assert(len(tile["cells"][0]) > 0, "h3 polygon first cell")
"#,
    );
    assert!(result.error.is_none(), "runtime error: {:?}", result.error);
}

#[test]
fn geo_rejects_invalid_inputs_cleanly() {
    let mut session = session();
    let bad_wkt = session.run(
        r#"
import("geo")
let bad = geo::parse("NOT A GEOMETRY")
"#,
    );
    let error = bad_wkt.error.expect("expected parse error");
    assert!(error.contains("invalid WKT"), "unexpected error: {error}");

    let bad_format = session.run("let bad = geo::parse(\"POINT(0 0)\", format=\"nope\")");
    let error = bad_format.error.expect("expected format error");
    assert!(
        error.contains("unknown geometry format"),
        "unexpected error: {error}"
    );

    let bad_cell = session.run("let bad = geo::h3_cell(\"not-a-cell\")");
    let error = bad_cell.error.expect("expected H3 cell error");
    assert!(
        error.contains("invalid H3 cell"),
        "unexpected error: {error}"
    );

    let bad_resolution = session.run("let bad = geo::h3_index(0.0, 0.0, resolution=16)");
    let error = bad_resolution.error.expect("expected resolution error");
    assert!(error.contains("resolution"), "unexpected error: {error}");

    let bad_metric = session.run(
        "let bad = geo::distance(\"LINESTRING(0 0, 1 1)\", \"POINT(0 0)\", method=\"haversine\")",
    );
    let error = bad_metric.error.expect("expected point-only metric error");
    assert!(error.contains("POINT"), "unexpected error: {error}");
}
