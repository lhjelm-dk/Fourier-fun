"""Read a GeoJSON file (maps: countries, regions, rivers, routes) as shapes for svg.shapes_outline.

Polygons and MultiPolygons are filled shapes; LineStrings and MultiLineStrings are lines; points
are ignored. Accepts a FeatureCollection, a single Feature or a bare geometry, including
GeometryCollections. Longitude/latitude are drawn in a sinusoidal (equal-area) projection centred
on the data, as the built-in country maps are, so far-north places keep their true proportions.
"""

from __future__ import annotations

import json

import numpy as np

from epicycles import outline

MAX_POINTS = 2_000_000


def _geometries(obj) -> list[dict]:
    """Every geometry in a GeoJSON object."""
    if not isinstance(obj, dict):
        return []
    kind = obj.get("type")
    if kind == "FeatureCollection":
        return [g for f in obj.get("features") or [] for g in _geometries(f)]
    if kind == "Feature":
        return _geometries(obj.get("geometry"))
    if kind == "GeometryCollection":
        return [g for sub in obj.get("geometries") or [] for g in _geometries(sub)]
    return [obj] if kind in ("Polygon", "MultiPolygon", "LineString", "MultiLineString") else []


def _ring(coords) -> np.ndarray:
    """Positions as lon/lat pairs; any height (third value) is dropped, even if only some have one."""
    if not isinstance(coords, list) or not all(isinstance(c, list) and len(c) >= 2 for c in coords):
        raise ValueError("Bad coordinates in the GeoJSON.")
    return np.asarray([c[:2] for c in coords], float)


def read_geojson(data: bytes) -> list[tuple[list[tuple[np.ndarray, bool]], bool, bool]]:
    """Shapes as (subpaths, filled, stroked), subpaths being (points, closed), projected with y down."""
    outline.check_file_size(data)
    try:
        obj = json.loads(data.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as err:
        raise ValueError(f"Could not read the GeoJSON ({err}).") from None
    raw: list[tuple[list[np.ndarray], bool]] = []  # (rings or lines, is area)
    for g in _geometries(obj):
        kind, coords = g["type"], g.get("coordinates") or []
        try:
            if kind == "Polygon":
                raw.append(([_ring(r) for r in coords], True))
            elif kind == "MultiPolygon":
                raw += [([_ring(r) for r in poly], True) for poly in coords]
            elif kind == "LineString":
                raw.append(([_ring(coords)], False))
            else:
                raw.append(([_ring(line) for line in coords], False))
        except (TypeError, ValueError):
            raise ValueError("Bad coordinates in the GeoJSON.") from None
    raw = [([p for p in parts if len(p) >= 2 and np.isfinite(p).all()], area) for parts, area in raw]
    raw = [(parts, area) for parts, area in raw if parts]
    if not raw:
        raise ValueError("No areas or lines found in the GeoJSON (points are not drawn).")
    if sum(len(p) for parts, _ in raw for p in parts) > MAX_POINTS:
        raise ValueError("The GeoJSON is too detailed (more than 2 million points).")

    lon = np.concatenate([p[:, 0] for parts, _ in raw for p in parts])
    lat = np.concatenate([p[:, 1] for parts, _ in raw for p in parts])
    # data across the 180° meridian (Fiji, eastern Russia) is kept together by counting west as east
    wrap = np.ptp(np.mod(lon, 360)) < np.ptp(lon)
    if wrap:
        lon = np.mod(lon, 360)
    lon_c = (lon.min() + lon.max()) / 2

    def project(p: np.ndarray) -> np.ndarray:
        x = np.mod(p[:, 0], 360) if wrap else p[:, 0]
        return np.column_stack([(x - lon_c) * np.cos(np.radians(p[:, 1])), -p[:, 1]])  # y down, as SVG

    return [([(project(p), area) for p in parts], area, not area) for parts, area in raw]
