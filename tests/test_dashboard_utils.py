import numpy as np
import pandas as pd
import pytest

from crimepred import dashboard_utils as du


@pytest.mark.parametrize("text, expected", [
    ("SW1P 1JP", "SW1P1JP"),
    ("sw1p1jp", "SW1P1JP"),
    ("  e1 6an ", "E16AN"),
    ("EC1A 1BB", "EC1A1BB"),
    ("W1A 0AX", "W1A0AX"),
    ("not a postcode", ""),
    ("12345", ""),
    ("", ""),
])
def test_clean_postcode(text, expected):
    assert du.clean_postcode(text) == expected


def test_pretty_postcode():
    assert du.pretty_postcode("SW1P1JP") == "SW1P 1JP"
    assert du.pretty_postcode("E16AN") == "E1 6AN"


@pytest.mark.parametrize("text, keys", [
    ("SW1P 1JP", ["SW1P 1", "SW1P"]),
    ("sw1p 1", ["SW1P 1", "SW1P"]),
    ("sw1p", ["SW1P"]),
    ("SW11", ["SW11", "SW1 1", "SW1"]),  # no space: district first
    ("SW11 1", ["SW11 1", "SW11"]),
    ("hello there", []),
])
def test_place_keys(text, keys):
    assert du.place_keys(text) == keys


def test_find_place_prefers_sector_then_district():
    places = pd.DataFrame({
        "place": ["SW1P", "SW1P 1", "E1"],
        "level": ["district", "sector", "district"],
        "lsoas": ["A;B;C", "A;B", "D"],
    })
    assert du.find_place("SW1P 1JP", places)["place"] == "SW1P 1"
    assert du.find_place("SW1P 9ZZ", places)["place"] == "SW1P"  # unknown sector falls back to district
    assert du.find_place("e1", places)["place"] == "E1"
    assert du.find_place("N1 9GU", places) is None
    assert du.find_place("hello", places) is None


def test_risk_bands_follow_rank():
    probs = np.linspace(1, 0, 100)  # already sorted from highest to lowest
    bands = du.risk_band(probs)
    assert (bands[:10] == "Top 10% (flagged)").all()
    assert (bands[10:20] == "Next 10%").all()
    assert (bands[20:50] == "Middle 30%").all()
    assert (bands[50:] == "Lowest 50%").all()


def test_outcome_label():
    out = du.outcome_label([1, 0, 1, 0], [1, 1, 0, 0])
    assert list(out) == ["Correctly flagged", "False alarm", "Missed", "Correctly not flagged"]


def test_borough_summary():
    df = pd.DataFrame({
        "borough_name": ["A", "A", "A", "B"],
        "lsoa": ["a1", "a2", "a3", "b1"],
        "target": [1, 0, 1, 0],
        "flag": [1, 1, 0, 0],
        "probability": [0.9, 0.8, 0.4, 0.1],
    })
    out = du.borough_summary(df).set_index("borough_name")
    assert out.loc["A", "flagged"] == 2 and out.loc["A", "correctly_flagged"] == 1
    assert out.loc["A", "precision"] == pytest.approx(0.5)
    assert out.loc["A", "recall"] == pytest.approx(0.5)
    assert np.isnan(out.loc["B", "precision"])  # nothing flagged, so no precision


def test_outline_and_centre_of_square():
    square = {"geometry": {"type": "Polygon",
                           "coordinates": [[[0, 0], [2, 0], [2, 2], [0, 2], [0, 0]]]}}
    lons, lats = du.outline_coords(square)
    assert lons[-1] is None and lats[-1] is None  # gap marker between parts
    lat, lon = du.centre_of(square)
    assert lat == pytest.approx(0.8) and lon == pytest.approx(0.8)


def test_outline_of_multipolygon_has_a_gap_per_part():
    two = {"geometry": {"type": "MultiPolygon", "coordinates": [
        [[[0, 0], [1, 0], [1, 1], [0, 0]]],
        [[[5, 5], [6, 5], [6, 6], [5, 5]]],
    ]}}
    lons, _ = du.outline_coords(two)
    assert lons.count(None) == 2


def test_monthly_cutoffs():
    history = pd.DataFrame({"202601": range(100), "202602": range(0, 200, 2)})
    cut = du.monthly_cutoffs(history)
    assert cut["202601"] == pytest.approx(89.1)
    assert cut["202602"] == pytest.approx(178.2)


def test_places_are_sorted_like_postcodes():
    mixed = ["SW1P 1", "E10", "E1 1", "SW1P", "E2", "E1", "SW1A", "E1 0"]
    assert sorted(mixed, key=du.place_sort_key) == ["E1", "E1 0", "E1 1", "E2", "E10", "SW1A", "SW1P", "SW1P 1"]


def test_place_options_labels():
    places = pd.DataFrame({"place": ["SW1P 1", "SW1P"], "level": ["sector", "district"],
                           "lsoas": ["A;B", "A"]})
    order, labels = du.place_options(places)
    assert order == ["SW1P", "SW1P 1"]
    assert labels["SW1P 1"] == "SW1P 1  (sector, 2 LSOAs)"
    assert labels["SW1P"] == "SW1P  (district, 1 LSOA)"
