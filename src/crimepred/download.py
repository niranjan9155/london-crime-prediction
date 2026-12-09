"""Downloads the public datasets used in the project.

Run with:  python -m crimepred.download            (files used for the tested results)
           python -m crimepred.download --latest   (newest monthly crime file, for the forecast)
"""

import argparse
import json
import re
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


# Each monthly upload gets a new short id in its link, and the page lists the newest upload first.
LINK_PATTERN = re.compile(
    r"/download/exy3m/(\w+)/MPS%20LSOA%20Level%20Crime%20\(most%20recent%2024%20months\)\.csv"
)


def latest_crime_url(page_html=None):
    """Link to the newest LSOA crime file listed on the London Datastore page."""
    if page_html is None:
        resp = requests.get(config.DATASET_PAGE, timeout=TIMEOUT)
        resp.raise_for_status()
        page_html = resp.text
    found = LINK_PATTERN.search(page_html)
    if found is None:
        raise RuntimeError("Could not find the LSOA crime file on the London Datastore page")
    return "https://data.london.gov.uk" + found.group(0)


def download_latest_crime():
    """Saves the newest monthly crime file and reports the months it covers."""
    url = latest_crime_url()
    print("Downloading the newest MPS LSOA crime file ...")
    resp = requests.get(url, timeout=TIMEOUT)
    resp.raise_for_status()
    path = config.LATEST_CRIME_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(resp.content)
    months = [c for c in pd.read_csv(path, nrows=0).columns if c.isdigit() and len(c) == 6]
    print(f"Saved {path.name}: {months[0]} to {months[-1]} ({len(resp.content) / 1e6:.1f} MB)")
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
    parser = argparse.ArgumentParser(description="Download the project data")
    parser.add_argument("--latest", action="store_true", help="also download the newest monthly crime file")
    args = parser.parse_args()
    download_crime()
    download_boundaries()
    download_postcodes()
    if args.latest:
        download_latest_crime()
