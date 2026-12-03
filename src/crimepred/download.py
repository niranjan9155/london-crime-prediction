"""Downloads the public datasets used in the project.

Run with:  python -m crimepred.download
"""

import json
import time
from concurrent.futures import ThreadPoolExecutor

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from shapely.geometry import Point

from crimepred import config

TIMEOUT = 120


def download_crime(force=False):
    """Saves the MPS LSOA crime file into data/raw."""
    path = config.CRIME_FILE
    if path.exists() and not force:
        print(f"Crime file already present: {path.name}")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading MPS LSOA crime file ...")
    resp = requests.get(config.CRIME_URL, timeout=TIMEOUT)
    resp.raise_for_status()
    path.write_bytes(resp.content)
    print(f"Saved {path.name} ({len(resp.content) / 1e6:.1f} MB)")
    return path


def _query_boundaries(codes):
    """Asks the ONS service for one batch of LSOA polygons."""
    quoted = ",".join(f"'{c}'" for c in codes)
    params = {
        "where": f"LSOA21CD IN ({quoted})",
        "outFields": "LSOA21CD,LSOA21NM",
        "outSR": "27700",
        "returnGeometry": "true",
        "f": "geojson",
    }
    resp = requests.post(config.BOUNDARY_URL, data=params, timeout=TIMEOUT)
    resp.raise_for_status()
    data = resp.json()
    if "features" not in data:
        raise RuntimeError(f"Unexpected reply from ONS service: {str(data)[:200]}")
    return data["features"]


def download_boundaries(force=False, batch_size=150):
    """Saves 2021 LSOA boundaries for every LSOA that appears in the crime file."""
    path = config.BOUNDARY_FILE
    if path.exists() and not force:
        print(f"Boundary file already present: {path.name}")
        return path
    codes = sorted(pd.read_csv(config.CRIME_FILE, usecols=["LSOA Code"])["LSOA Code"].unique())
    print(f"Downloading boundaries for {len(codes)} LSOAs ...")
    features = []
    for start in range(0, len(codes), batch_size):
        features.extend(_query_boundaries(codes[start:start + batch_size]))
        print(f"  {min(start + batch_size, len(codes))}/{len(codes)}")
    collection = {
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::27700"}},
        "features": features,
    }
    path.write_text(json.dumps(collection))
    print(f"Saved {path.name} with {len(features)} polygons")
    return path


def _sample_points(gdf, per_lsoa, seed=config.RANDOM_STATE):
    """A few points inside every LSOA: one central point plus random ones, in latitude/longitude."""
    rng = np.random.default_rng(seed)
    rows = []
    for code, geom in zip(gdf["lsoa"], gdf.geometry):
        points = [geom.representative_point()]
        minx, miny, maxx, maxy = geom.bounds
        tries = 0
        while len(points) < per_lsoa and tries < 200:
            tries += 1
            p = Point(rng.uniform(minx, maxx), rng.uniform(miny, maxy))
            if geom.contains(p):
                points.append(p)
        rows += [(code, p.x, p.y) for p in points]
    pts = gpd.GeoDataFrame(rows, columns=["lsoa", "x", "y"],
                           geometry=gpd.points_from_xy([r[1] for r in rows], [r[2] for r in rows]),
                           crs=config.CRS).to_crs("EPSG:4326")
    return pd.DataFrame({"lsoa": pts["lsoa"], "lon": pts.geometry.x.round(6), "lat": pts.geometry.y.round(6)})


def _nearest_postcodes(points, tries=5):
    """Nearest postcode for up to 100 points in one request."""
    body = {"geolocations": [{"longitude": lon, "latitude": lat, "radius": 2000, "limit": 1}
                             for lon, lat in zip(points["lon"], points["lat"])]}
    for attempt in range(1, tries + 1):
        try:
            resp = requests.post(config.POSTCODE_API, json=body, timeout=TIMEOUT)
            resp.raise_for_status()
            results = resp.json()["result"]
            return [r["result"][0]["postcode"] if r["result"] else None for r in results]
        except (requests.RequestException, KeyError, ValueError):
            if attempt == tries:
                raise
            time.sleep(2 * attempt)


def download_postcodes(force=False, batch_size=100, workers=4):
    """Nearest postcode for a few points inside every LSOA (used to build the postcode search)."""
    path = config.POSTCODE_FILE
    if path.exists() and not force:
        print(f"Postcode file already present: {path.name}")
        return path
    from crimepred import spatial

    points = _sample_points(spatial.load_boundaries(), config.POINTS_PER_LSOA)
    batches = [points.iloc[i:i + batch_size] for i in range(0, len(points), batch_size)]
    print(f"Looking up the nearest postcode for {len(points):,} points ({len(batches)} requests) ...", flush=True)
    found = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, result in enumerate(pool.map(_nearest_postcodes, batches), 1):
            found += result
            if i % 25 == 0 or i == len(batches):
                print(f"  {i}/{len(batches)} requests", flush=True)
    points["postcode"] = found
    points = points.dropna(subset=["postcode"])
    path.parent.mkdir(parents=True, exist_ok=True)
    points.to_csv(path, index=False)
    print(f"Saved {path.name} with {len(points):,} points in {points['lsoa'].nunique():,} LSOAs")
    return path


if __name__ == "__main__":
    download_crime()
    download_boundaries()
    download_postcodes()
