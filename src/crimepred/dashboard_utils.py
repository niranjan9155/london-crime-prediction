"""Small helpers used by the dashboard. Kept here so they can be tested."""

import re

import numpy as np
import pandas as pd


def clean_postcode(text):
    """'sw1p 1jp' -> 'SW1P1JP'. Returns '' when the text cannot be a UK postcode."""
    value = re.sub(r"[^A-Za-z0-9]", "", str(text)).upper()
    if not re.fullmatch(r"[A-Z]{1,2}[0-9][A-Z0-9]?[0-9][A-Z]{2}", value):
        return ""
    return value


def pretty_postcode(value):
    """'SW1P1JP' -> 'SW1P 1JP'."""
    return f"{value[:-3]} {value[-3:]}" if len(value) > 3 else value


RISK_BANDS = ["Top 10% (flagged)", "Next 10%", "Middle 30%", "Lowest 50%"]


def risk_band(probability):
    """Puts each LSOA in a band by its rank within the month (top 10%, next 10% and so on)."""
    rank = pd.Series(probability).rank(pct=True, method="first", ascending=False).to_numpy()
    return np.select([rank <= 0.10, rank <= 0.20, rank <= 0.50], RISK_BANDS[:3], default=RISK_BANDS[3])


def outcome_label(target, flag):
    """Correctly flagged / False alarm / Missed / Correctly not flagged."""
    target, flag = np.asarray(target) == 1, np.asarray(flag) == 1
    return np.select(
        [target & flag, ~target & flag, target & ~flag],
        ["Correctly flagged", "False alarm", "Missed"],
        default="Correctly not flagged",
    )


def place_keys(text):
    """Possible lookup keys for typed text, most precise first.

    'SW1P 1JP' -> ['SW1P 1', 'SW1P'], 'sw1p 1' -> ['SW1P 1', 'SW1P'], 'SW11' -> ['SW11', 'SW1 1', 'SW1'].
    """
    raw = str(text).strip().upper()
    full = clean_postcode(raw)
    if full:
        district = full[:-3]
        return [f"{district} {full[-3]}", district]
    squeezed = re.sub(r"[^A-Z0-9]", "", raw)
    district_re = r"[A-Z]{1,2}[0-9][A-Z0-9]?"
    sector_keys, district_keys = [], []
    sector = re.fullmatch(rf"({district_re}) *([0-9])", re.sub(r"\s+", " ", raw))
    if sector:
        sector_keys = [f"{sector.group(1)} {sector.group(2)}", sector.group(1)]
    if re.fullmatch(district_re, squeezed):
        district_keys = [squeezed]
    # With a space ('SW1P 1') the text is a sector; without one ('SW11') it is most likely a district.
    keys = sector_keys + district_keys if " " in raw else district_keys + sector_keys
    return list(dict.fromkeys(keys))


def find_place(text, places):
    """Lookup row for a typed postcode, sector or district, or None if it is not covered."""
    for key in place_keys(text):
        hit = places[places["place"] == key]
        if not hit.empty:
            return hit.iloc[0]
    return None


def borough_summary(month_df):
    """Per-borough counts of flagged, high and correctly flagged LSOAs for one month."""
    df = month_df.assign(
        high=month_df["target"] == 1,
        flagged=month_df["flag"] == 1,
        hit=(month_df["target"] == 1) & (month_df["flag"] == 1),
    )
    out = df.groupby("borough_name").agg(
        lsoas=("lsoa", "size"),
        flagged=("flagged", "sum"),
        actually_high=("high", "sum"),
        correctly_flagged=("hit", "sum"),
        mean_risk=("probability", "mean"),
    )
    out["precision"] = out["correctly_flagged"] / out["flagged"].where(out["flagged"] > 0)
    out["recall"] = out["correctly_flagged"] / out["actually_high"].where(out["actually_high"] > 0)
    out["share_flagged"] = out["flagged"] / out["lsoas"]
    return out.reset_index().sort_values("flagged", ascending=False).reset_index(drop=True)


def outline_coords(feature):
    """Longitudes and latitudes of a polygon's outer edge(s), with None between parts,
    ready to draw as a line on the map."""
    geom = feature["geometry"]
    polygons = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
    lons, lats = [], []
    for poly in polygons:
        ring = poly[0]
        lons += [p[0] for p in ring] + [None]
        lats += [p[1] for p in ring] + [None]
    return lons, lats


def centre_of(feature):
    """Rough centre of a polygon (mean of its outer edge points)."""
    lons, lats = outline_coords(feature)
    lons = [v for v in lons if v is not None]
    lats = [v for v in lats if v is not None]
    return sum(lats) / len(lats), sum(lons) / len(lons)


def monthly_cutoffs(history, quantile=0.90):
    """London top-10% cut-off for each month, from the LSOA x month table."""
    return history.quantile(quantile)
