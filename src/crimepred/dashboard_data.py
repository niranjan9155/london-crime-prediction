"""Prepares the small files the dashboard reads.

The full boundary file is about 70 MB. Here we are cutting the files down to what the
dashboard needs, so it loads quickly and works without the raw data.

Run with:  python -m crimepred.dashboard_data
(the map and postcode place files only; the area files are written by the pipeline)
"""

import json

import pandas as pd

from crimepred import config, data, spatial
from crimepred.dashboard_utils import clean_postcode

FOLDER = config.OUTPUTS / "dashboard"
MAP_FILE = FOLDER / "lsoa_map.geojson"
PLACE_FILE = FOLDER / "postcode_places.csv"
SIMPLIFY_METRES = 8


def _round_coords(obj, digits=5):
    """Rounds every coordinate (5 decimals is about 1 m) to keep the file small."""
    if isinstance(obj, (list, tuple)):
        if obj and isinstance(obj[0], (int, float)):
            return [round(v, digits) for v in obj]
        return [_round_coords(v, digits) for v in obj]
    return obj


def build_map_file(path=MAP_FILE):
    gdf = spatial.load_boundaries()
    gdf["geometry"] = gdf.geometry.simplify(SIMPLIFY_METRES, preserve_topology=True)
    gdf = gdf.to_crs("EPSG:4326")
    geo = json.loads(gdf[["lsoa", "lsoa_name", "geometry"]].to_json())
    for feature in geo["features"]:
        feature["geometry"]["coordinates"] = _round_coords(feature["geometry"]["coordinates"])
        feature.pop("id", None)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(geo, separators=(",", ":")))
    print(f"Saved {path.name} ({path.stat().st_size / 1e6:.1f} MB, {len(geo['features'])} areas)")
    return path


# ------------------------------------------------------------------ postcode districts and sectors
def build_place_file(lsoas, path=PLACE_FILE):
    """Postcode district (SW1P) and sector (SW1P 1) lookup with a map point and the LSOAs they cover.

    Built from the nearest postcode to a few points inside each LSOA, so it covers the main
    sectors and districts of every LSOA without storing individual postcodes.
    """
    if not config.POSTCODE_FILE.exists():
        print("Postcode file not found; run python -m crimepred.download first")
        return None
    pts = pd.read_csv(config.POSTCODE_FILE, dtype={"postcode": str, "lsoa": str})
    pts["postcode"] = pts["postcode"].map(clean_postcode)
    pts = pts[(pts["postcode"] != "") & pts["lsoa"].isin(set(lsoas))]
    pts["district"] = pts["postcode"].str[:-3]
    pts["sector"] = pts["district"] + " " + pts["postcode"].str[-3]
    parts = []
    for level in ("district", "sector"):
        grouped = pts.groupby(level)
        # LSOAs in the place, the one with most sample points first
        ordered = (pts.groupby([level, "lsoa"]).size().rename("n").reset_index()
                   .sort_values([level, "n", "lsoa"], ascending=[True, False, True]))
        parts.append(pd.DataFrame({
            "place": grouped.size().index,
            "level": level,
            "lat": grouped["lat"].mean().round(5).to_numpy(),
            "lon": grouped["lon"].mean().round(5).to_numpy(),
            "lsoas": ordered.groupby(level)["lsoa"].agg(";".join).to_numpy(),
        }))
    out = pd.concat(parts, ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    counts = out["level"].value_counts()
    print(f"Saved {path.name} ({path.stat().st_size / 1e3:.0f} KB, "
          f"{counts.get('district', 0)} districts, {counts.get('sector', 0)} sectors)")
    return path


# ------------------------------------------------------------------ area files
def crime_mix(raw, months):
    """Crimes per LSOA, crime group and month (long table, zero rows left out)."""
    mix = raw.groupby(["LSOA Code", "Group"])[months].sum().reset_index()
    mix = mix.melt(id_vars=["LSOA Code", "Group"], var_name="month", value_name="crimes")
    mix = mix[mix["crimes"] > 0].rename(columns={"LSOA Code": "lsoa", "Group": "group"})
    mix["group"] = mix["group"].str.capitalize()
    return mix


def add_new_months(raw, totals):
    """Adds months from a newer crime file to the area history files, keeping the months already there."""
    hist_path, mix_path = FOLDER / "lsoa_monthly.csv.gz", FOLDER / "crime_mix.csv.gz"
    if not (hist_path.exists() and mix_path.exists()):
        return
    history = pd.read_csv(hist_path, index_col="lsoa")
    history.columns = [str(c) for c in history.columns]
    new = totals.pivot(index="lsoa", columns="month", values="crimes")
    added = [m for m in new.columns if m not in history.columns]
    if not added:
        return
    history = history.join(new[added], how="outer")
    history.index.name = "lsoa"
    history.to_csv(hist_path, compression="gzip")
    mix = pd.read_csv(mix_path, dtype={"month": str})
    mix = pd.concat([mix, crime_mix(raw, added)], ignore_index=True)
    mix.to_csv(mix_path, index=False, compression="gzip")
    print(f"Added {', '.join(added)} to the area history files")


def save_area_files(test, features, row_shap, totals, raw, pairs):
    """Files behind the area profile: history, crime mix, feature values, SHAP, neighbours."""
    FOLDER.mkdir(parents=True, exist_ok=True)

    history = totals.pivot(index="lsoa", columns="month", values="crimes")
    history.to_csv(FOLDER / "lsoa_monthly.csv.gz", compression="gzip")

    keep = [m for m in data.month_columns(raw) if m >= test["month"].min()]
    crime_mix(raw, keep).to_csv(FOLDER / "crime_mix.csv.gz", index=False, compression="gzip")

    values = test[["lsoa", "month"] + features].copy()
    values.round(4).to_csv(FOLDER / "test_features.csv.gz", index=False, compression="gzip")

    shap_rows = row_shap.copy()
    shap_rows.insert(0, "month", test["month"].to_numpy())
    shap_rows.insert(0, "lsoa", test["lsoa"].to_numpy())
    shap_rows.round(5).to_csv(FOLDER / "test_shap.csv.gz", index=False, compression="gzip")

    pairs.to_csv(FOLDER / "neighbours.csv.gz", index=False, compression="gzip")
    print("Saved area files for the dashboard")


if __name__ == "__main__":
    build_map_file()
    lsoas = pd.read_csv(config.CRIME_FILE, usecols=["LSOA Code"])["LSOA Code"].unique()
    build_place_file(lsoas)
