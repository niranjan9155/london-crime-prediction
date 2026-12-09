"""Forecasts next month from the newest crime data.

The pipeline (crimepred.pipeline) tests the model on past months, where the answer is already
known, so we can see how often it is right. This step uses the model to look forward:

1. it reads the newest crime file (downloaded with --update, otherwise the project file),
2. checks any earlier forecast whose month is now in the data against what really happened,
3. trains XGBoost with the settings chosen in the pipeline on every month whose next month is
   known, and
4. predicts the month after the newest month in the file, flagging the top 10% of LSOAs.

Each forecast is kept in outputs/forecast, so every new month of data also checks the last forecast.

Run with:  python -m crimepred.forecast            (use the newest file already downloaded)
           python -m crimepred.forecast --update   (download the newest monthly file first)
"""

import argparse
import json
from datetime import date

import pandas as pd

from crimepred import (config, dashboard_data, data, download, evaluate, explain, features, models,
                       plots, spatial)

FOLDER = config.FORECASTS
LOG_FILE = FOLDER / "forecast_log.csv"
CHECK_FILE = FOLDER / "forecast_checks.csv"
BEST = "XGBoost (with neighbours)"
RULE = "Previous-month rule"


def crime_file():
    """The newest crime file available: the monthly update if it was downloaded, else the project file."""
    return config.LATEST_CRIME_FILE if config.LATEST_CRIME_FILE.exists() else config.CRIME_FILE


def chosen_settings(summary_path=config.OUTPUTS / "summary.json"):
    """XGBoost settings picked on the validation months by the pipeline."""
    settings = dict(json.loads(summary_path.read_text())["chosen_settings"]["xgb_full"])
    rounds = int(settings.pop("rounds"))
    settings["max_depth"] = int(settings["max_depth"])
    return settings, rounds


def forecast_path(target_month, kind="predictions"):
    suffix = {"predictions": ".csv", "shap": "_shap.csv.gz", "features": "_features.csv.gz"}[kind]
    return FOLDER / f"forecast_{target_month}{suffix}"


def saved_forecasts(folder=FOLDER):
    """Target months of the forecasts saved so far."""
    return sorted(p.stem[9:] for p in folder.glob("forecast_*.csv") if p.stem[9:].isdigit())


def check_forecasts(panel, folder=FOLDER):
    """Compares each saved forecast with what happened, once its month is in the data.

    The actual result is added to the forecast file, and the scores are returned in the same
    layout as the test-month scores (with the previous-month rule for comparison).
    """
    known = set(panel["month"])
    results = []
    for target_month in saved_forecasts(folder):
        if target_month not in known:
            continue
        path = folder / f"forecast_{target_month}.csv"
        fc = pd.read_csv(path, dtype={"lsoa": str, "month": str, "target_month": str})
        actual = panel.loc[panel["month"] == target_month, ["lsoa", "crimes", "high_now"]]
        actual = actual.rename(columns={"crimes": "crimes_next", "high_now": "target"})
        fc = fc.drop(columns=["crimes_next", "target"], errors="ignore").merge(actual, on="lsoa", how="inner")
        fc.to_csv(path, index=False)
        scores = {BEST: fc["probability"].to_numpy(), RULE: fc["rank_pct"].to_numpy()}
        month_scores = evaluate.evaluate_by_month(fc, scores)
        month_scores.insert(2, "target_month", target_month)
        results.append(month_scores)
    return pd.concat(results, ignore_index=True) if results else None


def make_forecast(train, latest, feature_cols, params, rounds):
    """Trains on all labelled rows and scores the newest month."""
    model = models.fit_final_xgb(train, feature_cols, params, rounds)
    probability = model.predict_proba(latest[feature_cols])[:, 1]
    out = latest[["lsoa", "month", "target_month", "crimes", "rank_pct"]].copy()
    out["probability"] = probability
    out["flag"] = evaluate.flag_top_share(latest, probability)
    return model, out


def update_log(row, path=LOG_FILE):
    log = pd.read_csv(path, dtype=str) if path.exists() else pd.DataFrame()
    if not log.empty:
        log = log[log["target_month"] != row["target_month"]]
    log = pd.concat([log, pd.DataFrame([row]).astype(str)], ignore_index=True)
    log.sort_values("target_month").to_csv(path, index=False)


def main(update=False):
    FOLDER.mkdir(parents=True, exist_ok=True)
    if update:
        download.download_latest_crime()
    path = crime_file()
    raw = data.load_crime(path)
    months = data.month_columns(raw)
    print(f"Crime file: {path.name}, {months[0]} to {months[-1]}")

    totals, shares = data.monthly_totals(raw), data.group_shares(raw)
    gdf = spatial.load_boundaries()
    missing = set(totals["lsoa"]) - set(gdf["lsoa"])
    if missing:
        print(f"Leaving out {len(missing)} LSOA(s) with no 2021 boundary")
        totals, shares = totals[~totals["lsoa"].isin(missing)], shares[~shares["lsoa"].isin(missing)]
    pairs = spatial.neighbour_pairs(gdf)
    panel = features.build_panel(totals, shares, pairs)

    # 1. Check earlier forecasts against the months that have now been published
    checks = check_forecasts(panel)
    if checks is not None:
        evaluate.round_floats(checks, 6).to_csv(CHECK_FILE, index=False)
        for row in checks[checks["model"] == BEST].itertuples():
            print(f"Checked forecast for {row.target_month}: precision {row.precision:.3f}, "
                  f"recall {row.recall:.3f}, found {row.tp} of {row.tp + row.fn} high LSOAs")

    # 2. Train on every month with a known next month, then forecast the month after the newest one
    train = panel.dropna(subset=["target"]).copy()
    train["target"] = train["target"].astype(int)
    latest = panel[panel["month"] == months[-1]]
    target_month = features.next_month(months[-1])
    params, rounds = chosen_settings()
    cols = features.ALL_FEATURES
    model, out = make_forecast(train, latest, cols, params, rounds)

    names = data.lsoa_names(raw)[["lsoa", "lsoa_name"]]
    out = names.merge(out, on="lsoa").sort_values("probability", ascending=False)
    out.to_csv(forecast_path(target_month), index=False)

    row_shap = explain.per_row_shap(model, latest[cols])
    row_shap.insert(0, "month", latest["month"].to_numpy())
    row_shap.insert(0, "lsoa", latest["lsoa"].to_numpy())
    row_shap.round(5).to_csv(forecast_path(target_month, "shap"), index=False, compression="gzip")
    latest[["lsoa", "month"] + cols].round(4).to_csv(forecast_path(target_month, "features"), index=False,
                                                     compression="gzip")
    dashboard_data.add_new_months(raw, totals)

    label = pd.to_datetime(target_month, format="%Y%m").strftime("%B %Y")
    map_gdf = gdf.assign(geometry=gdf.geometry.simplify(5))
    plots.risk_map(map_gdf, out[["lsoa", "probability"]], spatial.london_outline(gdf),
                   config.FIGURES / f"forecast_map_{target_month}.png",
                   f"Forecast risk of being a high-crime LSOA in {label}")

    update_log({
        "target_month": target_month,
        "data_up_to": months[-1],
        "crime_file_months": f"{months[0]}-{months[-1]}",
        "trained_on_months": f"{train['month'].min()}-{train['month'].max()}",
        "training_rows": len(train),
        "lsoas": len(out),
        "flagged": int(out["flag"].sum()),
        "made_on": date.today().isoformat(),
    })
    print(f"Forecast for {label}: {int(out['flag'].sum())} of {len(out)} LSOAs flagged as likely high")
    print(out.head(10)[["lsoa_name", "probability"]].to_string(index=False))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Forecast next month's high-crime LSOAs")
    parser.add_argument("--update", action="store_true", help="download the newest monthly crime file first")
    main(update=parser.parse_args().update)
