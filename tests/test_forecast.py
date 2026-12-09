import pandas as pd
import pytest

from crimepred import download, forecast


def test_newest_file_link_is_the_first_on_the_page():
    page = (
        '<a href="/download/exy3m/jj8/MPS%20LSOA%20Level%20Crime%20(most%20recent%2024%20months).csv">'
        '<a href="/download/exy3m/n90/MPS%20LSOA%20Level%20Crime%20(most%20recent%2024%20months).csv">'
    )
    url = download.latest_crime_url(page)
    assert url == ("https://data.london.gov.uk/download/exy3m/jj8/"
                   "MPS%20LSOA%20Level%20Crime%20(most%20recent%2024%20months).csv")


def test_missing_link_gives_a_clear_error():
    with pytest.raises(RuntimeError):
        download.latest_crime_url("<html>no files here</html>")


def make_forecast_file(folder, target_month="202612"):
    """Ten LSOAs; L0 has the highest risk, so it is the one flagged (top 10%)."""
    fc = pd.DataFrame({
        "lsoa": [f"L{i}" for i in range(10)],
        "lsoa_name": [f"Area {i}" for i in range(10)],
        "month": "202611",
        "target_month": target_month,
        "crimes": range(10, 0, -1),
        "rank_pct": [1 - i / 10 for i in range(10)],
        "probability": [0.9, 0.8] + [0.1] * 8,
        "flag": [1] + [0] * 9,
    })
    fc.to_csv(folder / f"forecast_{target_month}.csv", index=False)
    return fc


def test_forecast_is_checked_once_its_month_is_published(tmp_path):
    make_forecast_file(tmp_path)
    pd.DataFrame({"x": [1]}).to_csv(tmp_path / "forecast_checks.csv", index=False)  # not a forecast
    assert forecast.saved_forecasts(tmp_path) == ["202612"]
    # December arrives: L0 and L2 turn out high, so L0 is a correct flag and L2 is missed.
    panel = pd.DataFrame({
        "lsoa": [f"L{i}" for i in range(10)],
        "month": "202612",
        "crimes": [50, 5, 40] + [1] * 7,
        "high_now": [1, 0, 1] + [0] * 7,
    })
    checks = forecast.check_forecasts(panel, tmp_path)
    best = checks[checks["model"] == forecast.BEST].iloc[0]
    assert best["target_month"] == "202612"
    assert (best["tp"], best["fp"], best["fn"]) == (1, 0, 1)
    saved = pd.read_csv(tmp_path / "forecast_202612.csv")
    assert {"crimes_next", "target"} <= set(saved.columns)


def test_forecast_waits_until_its_month_is_published(tmp_path):
    make_forecast_file(tmp_path)
    panel = pd.DataFrame({"lsoa": ["L0"], "month": ["202611"], "crimes": [3], "high_now": [0]})
    assert forecast.check_forecasts(panel, tmp_path) is None
