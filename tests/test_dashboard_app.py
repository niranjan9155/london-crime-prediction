"""Runs the dashboard without a browser and checks the main controls work."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "dashboard.py"
NEEDED = [ROOT / "outputs" / "tables" / "test_predictions.csv",
          ROOT / "outputs" / "dashboard" / "test_shap.csv.gz",
          ROOT / "outputs" / "dashboard" / "lsoa_map.geojson"]

pytestmark = pytest.mark.skipif(not all(p.exists() for p in NEEDED),
                                reason="results not built yet (run the pipeline first)")


@pytest.fixture
def app():
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(str(APP), default_timeout=180).run()


def test_dashboard_starts_without_errors(app):
    assert not app.exception
    assert [m.label for m in app.metric][:4] == ["Precision", "Recall", "F1", "PR-AUC"]


def area_box(app):
    return next(s for s in app.selectbox if s.label == "Or choose an LSOA")


def test_every_map_layer_and_month(app):
    for layer in ["Predicted risk", "Risk band", "Flags vs actual outcome", "Crimes this month"]:
        app.radio(key="layer").set_value(layer).run()
        assert not app.exception, layer
    for i in range(len(app.selectbox(key="month").options)):
        app.selectbox(key="month").select_index(i).run()
        assert not app.exception


def test_postcode_search_opens_area_profile(app):
    if not (ROOT / "outputs" / "dashboard" / "postcode_places.csv").exists():
        pytest.skip("postcode place file not built")
    for text in ["SW1P 1JP", "SW1P 1", "E1"]:
        app.text_input(key="postcode_box").input(text).run()
        assert not app.exception, text
        area = app.session_state["area"]
        assert area in app.session_state["place_lsoas"]
        assert any(area in h.value for h in app.subheader), text


def test_bad_postcode_shows_a_warning(app):
    app.text_input(key="postcode_box").input("XYZ").run()
    assert not app.exception
    assert app.warning and "does not look like a UK postcode" in app.warning[0].value


def test_clicking_an_area_from_the_list(app):
    name = area_box(app).options[0]
    area_box(app).set_value(name).run()
    assert not app.exception
    assert app.session_state["area"] is not None
    assert any(name in h.value for h in app.subheader)


def test_postcode_then_list_keeps_in_step(app):
    if not (ROOT / "outputs" / "dashboard" / "postcode_places.csv").exists():
        pytest.skip("postcode place file not built")
    app.text_input(key="postcode_box").input("SW1P 1").run()
    area = app.session_state["area"]
    # the list should show the same LSOA the postcode search opened
    assert area_box(app).value and any(area in h.value and area_box(app).value in h.value
                                       for h in app.subheader)


def test_borough_filter_and_only_flagged(app):
    app.multiselect(key="boroughs").set_value(["Camden", "Hackney"]).run()
    app.toggle(key="only_flagged").set_value(True).run()
    assert not app.exception
