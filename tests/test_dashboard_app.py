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


def has_forecast():
    return any(p.stem[9:].isdigit() for p in (ROOT / "outputs" / "forecast").glob("forecast_*.csv"))


def test_dashboard_opens_on_the_newest_month(app):
    assert not app.exception
    labels = [m.label for m in app.metric]
    if has_forecast():
        assert labels[0] == "Areas flagged as likely high"
    else:
        assert labels[:4] == ["Precision", "Recall", "F1", "PR-AUC"]


def test_test_month_shows_scores(app):
    app.selectbox(key="month").set_value("202610").run()
    assert not app.exception
    assert [m.label for m in app.metric][:4] == ["Precision", "Recall", "F1", "PR-AUC"]


def test_forecast_month_hides_the_actual_outcome(app):
    if not has_forecast():
        pytest.skip("no forecast saved")
    app.radio(key="layer").set_value("Flags vs actual outcome").run()
    assert not app.exception
    assert any("not known yet" in i.value for i in app.info)


def area_box(app):
    return next(s for s in app.selectbox if s.label == "Or choose an LSOA")


def test_every_map_layer_and_month(app):
    for layer in ["Predicted risk", "Risk band", "Flags vs actual outcome", "Crimes this month"]:
        app.radio(key="layer").set_value(layer).run()
        assert not app.exception, layer
    for i in range(len(app.selectbox(key="month").options)):
        app.selectbox(key="month").select_index(i).run()
        assert not app.exception


def test_postcode_dropdown_opens_area_profile(app):
    if not (ROOT / "outputs" / "dashboard" / "postcode_places.csv").exists():
        pytest.skip("postcode place file not built")
    box = app.selectbox(key="postcode_pick")
    assert len(box.options) > 1000  # every covered district and sector is listed
    for place in ["SW1P 1", "SW1P", "E1"]:
        app.selectbox(key="postcode_pick").set_value(place).run()
        assert not app.exception, place
        area = app.session_state["area"]
        assert area in app.session_state["place_lsoas"]
        assert any(area in h.value for h in app.subheader), place


def test_clicking_an_area_from_the_list(app):
    name = area_box(app).options[0]
    area_box(app).set_value(name).run()
    assert not app.exception
    assert app.session_state["area"] is not None
    assert any(name in h.value for h in app.subheader)


def test_postcode_then_list_keeps_in_step(app):
    if not (ROOT / "outputs" / "dashboard" / "postcode_places.csv").exists():
        pytest.skip("postcode place file not built")
    app.selectbox(key="postcode_pick").set_value("SW1P 1").run()
    area = app.session_state["area"]
    # the list should show the same LSOA the postcode search opened
    assert area_box(app).value and any(area in h.value and area_box(app).value in h.value
                                       for h in app.subheader)


def test_borough_filter_and_only_flagged(app):
    app.multiselect(key="boroughs").set_value(["Camden", "Hackney"]).run()
    app.toggle(key="only_flagged").set_value(True).run()
    assert not app.exception
