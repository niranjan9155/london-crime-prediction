"""Dashboard for viewing the forecast and the test results.

It only reads the files in outputs/, so the pipeline does not need to be run first.

Run with:  streamlit run dashboard.py
"""

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from crimepred import dashboard_utils as du
from crimepred.labels import FEATURE_LABELS

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
DASH = OUT / "dashboard"
FORECAST = OUT / "forecast"
BEST = "XGBoost (with neighbours)"
RULE = "Previous-month rule"
MAROON, BLUE, ORANGE, GREY = "#9B003C", "#3B6EA8", "#E39B2D", "#E6E6E6"
OUTCOME_COLOURS = {
    "Correctly flagged": MAROON,
    "False alarm": BLUE,
    "Missed": ORANGE,
    "Correctly not flagged": GREY,
}
BAND_COLOURS = dict(zip(du.RISK_BANDS, [MAROON, "#D9577F", "#F2B8C6", "#F7F0F2"]))
BASE_MAPS = {"Light": "carto-positron", "Dark": "carto-darkmatter", "Streets": "open-street-map"}
LONDON_CENTRE = {"lat": 51.49, "lon": -0.11}

st.set_page_config(page_title="London crime prediction", layout="wide")


# ------------------------------------------------------------------ loading
@st.cache_data
def load_predictions():
    dtypes = {"month": str, "target_month": str, "lsoa": str}
    test = pd.read_csv(OUT / "tables" / "test_predictions.csv", dtype=dtypes).assign(kind="test")
    forecasts = [pd.read_csv(p, dtype=dtypes).assign(kind="forecast")
                 for p in sorted(FORECAST.glob("forecast_*.csv")) if p.stem[9:].isdigit()]
    preds = pd.concat([test, *forecasts], ignore_index=True)
    preds["borough_name"] = preds["lsoa_name"].str.rsplit(" ", n=1).str[0]
    preds["outcome"] = du.outcome_label(preds["target"], preds["flag"])
    preds.loc[preds["target"].isna(), "outcome"] = "Not known yet"
    parts = []
    for _, part in preds.groupby("target_month"):
        part = part.copy()
        part["risk_band"] = du.risk_band(part["probability"].to_numpy())
        part["risk_rank"] = part["probability"].rank(ascending=False, method="first").astype(int)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


@st.cache_data
def load_results():
    tables = OUT / "tables"
    return (
        pd.read_csv(tables / "test_metrics.csv"),
        pd.read_csv(tables / "test_metrics_by_month.csv", dtype={"month_t": str}),
        pd.read_csv(tables / "bootstrap_comparisons.csv"),
        pd.read_csv(tables / "shap_importance.csv"),
        pd.read_csv(tables / "data_quality.csv"),
        pd.read_csv(tables / "split_summary.csv"),
    )


@st.cache_data
def load_area_files():
    history = pd.read_csv(DASH / "lsoa_monthly.csv.gz", index_col="lsoa")
    history.columns = [str(c) for c in history.columns]
    mix = pd.read_csv(DASH / "crime_mix.csv.gz", dtype={"month": str})
    feats = pd.concat([pd.read_csv(p, dtype={"month": str}) for p in
                       [DASH / "test_features.csv.gz", *sorted(FORECAST.glob("forecast_*_features.csv.gz"))]])
    shap_rows = pd.concat([pd.read_csv(p, dtype={"month": str}) for p in
                           [DASH / "test_shap.csv.gz", *sorted(FORECAST.glob("forecast_*_shap.csv.gz"))]])
    pairs = pd.read_csv(DASH / "neighbours.csv.gz")
    return history, mix, feats, shap_rows, pairs


@st.cache_data
def load_forecast_files():
    """Log of forecasts made and the checks of forecasts whose month has since been published."""
    log_path, check_path = FORECAST / "forecast_log.csv", FORECAST / "forecast_checks.csv"
    log = pd.read_csv(log_path, dtype=str).set_index("target_month") if log_path.exists() else None
    checks = pd.read_csv(check_path, dtype={"month_t": str, "target_month": str}) if check_path.exists() else None
    return log, checks


@st.cache_data
def load_places():
    path = DASH / "postcode_places.csv"
    return pd.read_csv(path, dtype={"place": str, "lsoas": str}) if path.exists() else None


@st.cache_data
def load_map():
    geo = json.loads((DASH / "lsoa_map.geojson").read_text())
    return geo, {f["properties"]["lsoa"]: f for f in geo["features"]}


def month_label(yyyymm):
    return pd.to_datetime(str(yyyymm), format="%Y%m").strftime("%B %Y")


def pct(value):
    return f"{float(value):.0%}"


def nice_number(value):
    """40.0 -> '40', 0.275 -> '0.28'."""
    value = float(value)
    return f"{int(value):,}" if value.is_integer() else f"{value:,.2f}"


def short_month(yyyymm):
    return pd.to_datetime(str(yyyymm), format="%Y%m").strftime("%b %y")


needed = [OUT / "tables" / "test_predictions.csv", DASH / "lsoa_map.geojson", DASH / "test_shap.csv.gz"]
if not all(p.exists() for p in needed):
    st.error("Some result files are missing. Run `python -m crimepred.pipeline` first.")
    st.stop()

preds = load_predictions()
metrics, by_month, boot, shap_table, quality, split = load_results()
history, mix, feats, shap_rows, pairs = load_area_files()
forecast_log, forecast_checks = load_forecast_files()
if forecast_checks is not None:
    by_month = pd.concat([by_month, forecast_checks.drop(columns="target_month")], ignore_index=True)
kind_of = preds.drop_duplicates("target_month").set_index("target_month")["kind"]
known_of = preds.groupby("target_month")["target"].apply(lambda s: s.notna().all())
places = load_places()
geo, features_by_lsoa = load_map()
names = preds.drop_duplicates("lsoa").set_index("lsoa")[["lsoa_name", "borough_name"]]
name_to_code = {v: k for k, v in names["lsoa_name"].items()}

# ------------------------------------------------------------------ selected area (kept between reruns)
state = st.session_state
state.setdefault("area", None)
state.setdefault("pin", None)
state.setdefault("message", "")
state.setdefault("last_click", None)
state.setdefault("place_lsoas", [])
# the postcode box can only be emptied before it is drawn, so this is done on the next run
if state.pop("clear_box", False):
    state.postcode_pick = None


def on_postcode():
    text = (state.get("postcode_pick") or "").strip()
    state.message, state.place_lsoas = "", []
    if not text:
        state.pin = None
        return
    if places is None:
        state.message = "The postcode file is missing. Run `python -m crimepred.dashboard_data`."
        return
    if not du.place_keys(text):
        state.message = f"'{text}' does not look like a UK postcode, sector or district."
        return
    hit = du.find_place(text, places)
    if hit is None:
        state.message = f"{text.upper()} is not a London postcode area covered by the Met Police data."
        return
    lsoas = [c for c in hit["lsoas"].split(";") if c in names.index]
    state.area, state.place_lsoas = lsoas[0], lsoas
    state.pin = {"lat": float(hit["lat"]), "lon": float(hit["lon"]), "postcode": hit["place"],
                 "level": hit["level"]}


def clear_area():
    state.area, state.pin, state.message, state.place_lsoas = None, None, "", []
    state.postcode_pick = None


# ------------------------------------------------------------------ sidebar
def month_option(m):
    if kind_of[m] == "test":
        return f"{month_label(m)} (test)"
    return f"{month_label(m)} (forecast{', checked' if known_of[m] else ''})"


st.sidebar.header("Options")
target_months = sorted(preds["target_month"].unique(), reverse=True)  # newest forecast first
chosen_target = st.sidebar.selectbox(
    "Month being predicted", target_months, index=0, format_func=month_option, key="month",
    help="Forecast months look ahead from the newest data. Test months are past months the model "
         "predicted without seeing the answer, used to check how often it is right."
)
layer = st.sidebar.radio(
    "Map shows", ["Predicted risk", "Risk band", "Flags vs actual outcome", "Crimes this month"], key="layer"
)
base_map = st.sidebar.radio("Background map", list(BASE_MAPS), horizontal=True)
OUTLINE = "#FFFFFF" if base_map == "Dark" else "#111111"  # selected area and pin
LEGEND_BG = "rgba(30,30,30,0.85)" if base_map == "Dark" else "rgba(255,255,255,0.85)"
opacity = st.sidebar.slider("Colour strength", 0.3, 1.0, 0.75, step=0.05)
boroughs = sorted(preds["borough_name"].unique())
chosen_boroughs = st.sidebar.multiselect("Boroughs (empty = all London)", boroughs, key="boroughs")
only_flagged = st.sidebar.toggle("Show only flagged areas", value=False, key="only_flagged")
top_n = st.sidebar.slider("Rows in the ranked list", 10, 100, 25, step=5)
is_forecast, known = kind_of[chosen_target] == "forecast", bool(known_of[chosen_target])
if is_forecast and forecast_log is not None and chosen_target in forecast_log.index:
    trained = forecast_log.loc[chosen_target, "trained_on_months"].split("-")
    st.sidebar.caption(
        f"Model: XGBoost with neighbour features, trained on every month with a known next month "
        f"({short_month(trained[0])} to {short_month(trained[1])} predicting the month after). "
        "The top 10% of LSOAs by predicted risk are flagged."
    )
else:
    st.sidebar.caption(
        "Model: XGBoost with neighbour features, trained on Jan 2025 to Jun 2026. "
        "Each month the top 10% of LSOAs by predicted risk are flagged."
    )

month_df = preds[preds["target_month"] == chosen_target].copy()
month_t = month_df["month"].iloc[0]
view = month_df[month_df["borough_name"].isin(chosen_boroughs)] if chosen_boroughs else month_df
map_df = view[view["flag"] == 1] if only_flagged else view

# ------------------------------------------------------------------ header and headline numbers
st.title("Predicting next-month high-crime LSOAs in London")
st.caption(
    "An LSOA is **high** when its recorded crime is in the top 10% of London LSOAs that month. "
    "Predictions are decision support for analysts, not automatic policing decisions."
)
st.info(
    "**Forecast months** look ahead: the model takes the newest published month of crime data and "
    "predicts which areas will be high in the following month, before that month's figures exist. "
    "**Test months** look back: the model predicted them without seeing the answer, so they show how often "
    "it is right. When a new month of data is published, the last forecast is checked in the same way."
)

if known:
    row = by_month[(by_month["model"] == BEST) & (by_month["month_t"] == month_t)].iloc[0]
    rule = by_month[(by_month["model"] == RULE) & (by_month["month_t"] == month_t)].iloc[0]
    if is_forecast:
        st.subheader(f"Forecast for {month_label(chosen_target)}, checked against what happened")
    else:
        st.subheader(f"Test: how well did the model do for {month_label(chosen_target)}?")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Precision", f"{row.precision:.3f}", f"{row.precision - rule.precision:+.3f} vs rule")
    c2.metric("Recall", f"{row.recall:.3f}", f"{row.recall - rule.recall:+.3f} vs rule")
    c3.metric("F1", f"{row.f1:.3f}", f"{row.f1 - rule.f1:+.3f} vs rule")
    c4.metric("PR-AUC", f"{row.pr_auc:.3f}", f"{row.pr_auc - rule.pr_auc:+.3f} vs rule")
    c5.metric("High LSOAs found", f"{int(row.tp)} of {int(row.tp + row.fn)}", f"{int(row.tp - rule.tp):+d} vs rule")
    note = "Scores are for all of London. 'vs rule' compares with simply repeating this month's ranking."
    if is_forecast:
        note = (f"This forecast was made only from data up to {month_label(month_t)}, without the "
                f"{month_label(chosen_target)} figures. " + note)
    st.caption(note)
else:
    tested = metrics.set_index("model").loc[BEST]
    st.subheader(f"Forecast for {month_label(chosen_target)}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Areas flagged as likely high", f"{int(month_df['flag'].sum()):,} of {len(month_df):,}")
    c2.metric("Built from data up to", pd.to_datetime(month_t, format="%Y%m").strftime("%b %Y"))
    c3.metric("Expected precision", pct(tested.precision), help="Share of flagged areas that were really "
              "high on the test months (July to September 2026).")
    c4.metric("Expected recall", pct(tested.recall), help="Share of really high areas that the model found "
              "on the test months.")
    note = (f"{month_label(chosen_target)} has not been published yet, so these are predictions. The expected "
            "scores come from the test months. This forecast will be checked when the next monthly file comes out.")
    if forecast_checks is not None:
        last = forecast_checks[forecast_checks["model"] == BEST].sort_values("target_month").iloc[-1]
        note += (f" The last forecast, for {month_label(last.target_month)}, was right for {pct(last.precision)} "
                 f"of its flags and found {int(last.tp)} of {int(last.tp + last.fn)} high areas.")
    st.caption(note)

# ------------------------------------------------------------------ find an area
st.subheader("Find an area")
f1, f2, f3 = st.columns([3, 3, 1])
place_list, place_labels = du.place_options(places) if places is not None else ([], {})
f1.selectbox("Postcode district or sector", place_list, index=None, key="postcode_pick",
             format_func=lambda p: place_labels.get(p, p), accept_new_options=True,
             placeholder="Pick from the list or type a postcode", on_change=on_postcode,
             help=f"The list has the {len(place_list):,} London postcode districts and sectors covered by "
                  "the data. You can also type a full postcode such as SW1P 1JP. Everything is matched on "
                  "this computer; nothing is sent online.")
area_names = sorted(name_to_code)
current = names.loc[state.area, "lsoa_name"] if state.area in names.index else None
picked = f2.selectbox("Or choose an LSOA", area_names,
                      index=area_names.index(current) if current else None,
                      placeholder="Type an LSOA or borough name")
if picked and name_to_code[picked] != state.area:
    state.area, state.message = name_to_code[picked], ""
    if state.area not in state.place_lsoas:
        state.pin, state.place_lsoas, state.clear_box = None, [], True
    st.rerun()
f3.write("")
f3.button("Clear", on_click=clear_area, width="stretch")
if state.message:
    st.warning(state.message)
elif state.pin and state.place_lsoas:
    level = "sector" if state.pin["level"] == "sector" else "district"
    others = [names.loc[c, "lsoa_name"] for c in state.place_lsoas[1:]]
    note = (f"Postcode {level} **{state.pin['postcode']}** covers {len(state.place_lsoas)} LSOA(s), outlined in "
            f"grey on the map. Showing **{names.loc[state.place_lsoas[0], 'lsoa_name']}**, its main LSOA.")
    if others:
        note += " Pick another from the list above, or click it on the map."
    st.info(note)
elif state.area is None:
    st.caption("You can also click an area on the map.")

# ------------------------------------------------------------------ map
st.subheader(f"Map for {month_label(chosen_target)}")
selected = state.area if state.area in features_by_lsoa else None
if state.pin:
    centre = {"lat": state.pin["lat"], "lon": state.pin["lon"]}
    zoom = 14 if state.pin["level"] == "sector" else 12.6
elif selected:
    lat, lon = du.centre_of(features_by_lsoa[selected])
    centre, zoom = {"lat": lat, "lon": lon}, 13
elif chosen_boroughs:
    pts = pd.DataFrame([du.centre_of(features_by_lsoa[c]) for c in view["lsoa"]], columns=["lat", "lon"])
    centre = {"lat": float(pts["lat"].mean()), "lon": float(pts["lon"].mean())}
    zoom = 11.3 if len(chosen_boroughs) == 1 else 10.3
else:
    centre, zoom = LONDON_CENTRE, 9.4

if layer == "Flags vs actual outcome" and not known:
    st.info(f"The actual outcome for {month_label(chosen_target)} is not known yet, so the map shows the "
            "predicted risk instead.")
    layer = "Predicted risk"
hover = {"lsoa_name": True, "risk_rank": True, "probability": ":.3f", "crimes": True,
         "crimes_next": known, "outcome": known, "lsoa": False}
labels = {"crimes": f"Crimes in {month_label(month_t)}", "crimes_next": f"Crimes in {month_label(chosen_target)}",
          "probability": "Predicted risk", "lsoa_name": "LSOA", "outcome": "Outcome",
          "risk_rank": "Rank in London", "risk_band": "Risk band"}
common = dict(geojson=geo, locations="lsoa", featureidkey="properties.lsoa", custom_data=["lsoa"],
              map_style=BASE_MAPS[base_map], center=centre, zoom=zoom, opacity=opacity,
              hover_data=hover, labels=labels)
if layer == "Predicted risk":
    fig = px.choropleth_map(map_df, color="probability", color_continuous_scale="Reds",
                            range_color=(0, 1), **common)
elif layer == "Risk band":
    fig = px.choropleth_map(map_df, color="risk_band", color_discrete_map=BAND_COLOURS,
                            category_orders={"risk_band": du.RISK_BANDS}, **common)
elif layer == "Flags vs actual outcome":
    fig = px.choropleth_map(map_df, color="outcome", color_discrete_map=OUTCOME_COLOURS,
                            category_orders={"outcome": list(OUTCOME_COLOURS)}, **common)
else:
    top = float(month_df["crimes"].quantile(0.95))
    fig = px.choropleth_map(map_df, color="crimes", color_continuous_scale="Reds",
                            range_color=(0, top), **common)
fig.update_traces(marker_line_width=0.2)

if state.place_lsoas:
    lons, lats = [], []
    for code in state.place_lsoas:
        x, y = du.outline_coords(features_by_lsoa[code])
        lons += x
        lats += y
    fig.add_trace(go.Scattermap(lon=lons, lat=lats, mode="lines", line=dict(width=2, color="#BBBBBB" if base_map == "Dark" else "#555555"),
                                name=f"Postcode {state.pin['level']} {state.pin['postcode']}",
                                hoverinfo="skip"))
if selected:
    nb_codes = pairs.loc[pairs["lsoa"] == selected, "neighbour"].tolist()
    lons, lats = [], []
    for code in nb_codes:
        if code in features_by_lsoa:
            x, y = du.outline_coords(features_by_lsoa[code])
            lons += x
            lats += y
    fig.add_trace(go.Scattermap(lon=lons, lat=lats, mode="lines", line=dict(width=1.5, color=BLUE),
                                name="Neighbours", hoverinfo="skip"))
    x, y = du.outline_coords(features_by_lsoa[selected])
    fig.add_trace(go.Scattermap(lon=x, lat=y, mode="lines", line=dict(width=4, color=OUTLINE),
                                name="Selected area", hoverinfo="skip"))
if state.pin:
    fig.add_trace(go.Scattermap(lon=[state.pin["lon"]], lat=[state.pin["lat"]], mode="markers+text",
                                marker=dict(size=14, color=OUTLINE), text=[state.pin["postcode"]],
                                textposition="top right", textfont=dict(color=OUTLINE),
                                name=state.pin["postcode"], hoverinfo="text"))
fig.update_layout(height=620, margin=dict(l=0, r=0, t=0, b=0),
                  legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01, bgcolor=LEGEND_BG,
                              font=dict(color="#FFFFFF" if base_map == "Dark" else "#222222")))
event = st.plotly_chart(fig, width="stretch", config={"scrollZoom": False}, key="map",
                        on_select="rerun", selection_mode="points")

clicked = None
points = getattr(getattr(event, "selection", None), "points", None) or []
if points:
    data = points[0].get("customdata")
    clicked = data[0] if isinstance(data, (list, tuple)) and data else points[0].get("location")
if clicked and clicked != state.last_click:
    state.last_click = clicked
    if clicked in names.index and clicked != state.area:
        state.area, state.message = clicked, ""
        if clicked not in state.place_lsoas:
            state.pin, state.place_lsoas, state.clear_box = None, [], True
        st.rerun()

counts = view["outcome"].value_counts()
summary_line = (" · ".join(f"{k}: {counts.get(k, 0):,}" for k in list(OUTCOME_COLOURS)[:3]) if known
                else f"Flagged as likely high: {int(view['flag'].sum()):,}")
st.caption(
    summary_line
    + ". Drag to move the map. The blank area in the centre is the City of London (001A to 001C), "
    "which is not in Met Police data."
)

# ------------------------------------------------------------------ area profile
if selected:
    info = month_df.set_index("lsoa").loc[selected]
    title = f"{info['lsoa_name']} ({selected})"
    if state.pin and selected in state.place_lsoas:
        title += f", postcode {state.pin['level']} {state.pin['postcode']}"
    with st.container(border=True):
        st.subheader(title)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Predicted risk", f"{info['probability']:.3f}")
        m2.metric("Rank in London", f"{info['risk_rank']:,} of {len(month_df):,}")
        m3.metric("Model decision", "Flagged" if info["flag"] == 1 else "Not flagged")
        cut = du.monthly_cutoffs(history)
        if known:
            m4.metric(f"Actual crimes in {short_month(chosen_target)}", f"{int(info['crimes_next'])}")
            st.caption(
                f"Risk band: **{info['risk_band']}** · Outcome: **{info['outcome']}** · "
                f"Borough: {info['borough_name']} · London top-10% cut-off in {month_label(chosen_target)}: "
                f"{nice_number(cut[chosen_target])} crimes"
            )
        else:
            m4.metric(f"Crimes in {short_month(month_t)}", f"{int(info['crimes'])}")
            st.caption(
                f"Risk band: **{info['risk_band']}** · Borough: {info['borough_name']} · "
                f"London top-10% cut-off in {month_label(month_t)} (latest known): {nice_number(cut[month_t])} crimes"
            )

        left, right = st.columns(2)
        with left:
            series = history.loc[selected].dropna()
            trend = go.Figure()
            trend.add_trace(go.Scatter(x=[short_month(m) for m in series.index], y=series.values,
                                       mode="lines+markers", name="This LSOA", line=dict(color=MAROON, width=2)))
            trend.add_trace(go.Scatter(x=[short_month(m) for m in cut.index], y=cut.values, mode="lines",
                                       name="London top-10% cut-off", line=dict(color="#777777", dash="dash")))
            marker = chosen_target if chosen_target in series.index else month_t
            trend.add_vline(x=short_month(marker), line_color=BLUE, line_dash="dot")
            ticks = [short_month(m) for m in series.index[::3]]
            trend.update_layout(title="Recorded crime per month", height=340, margin=dict(l=0, r=0, t=40, b=0),
                                legend=dict(orientation="h", y=-0.15), yaxis_title="Crimes")
            trend.update_xaxes(tickmode="array", tickvals=ticks, tickangle=0)
            st.plotly_chart(trend, width="stretch")
            st.caption("The dotted line marks the month being predicted." if known else
                       "The dotted line marks the newest month of data; the forecast month comes after it.")
        with right:
            srow = shap_rows[(shap_rows["lsoa"] == selected) & (shap_rows["month"] == month_t)].iloc[0]
            frow = feats[(feats["lsoa"] == selected) & (feats["month"] == month_t)].iloc[0]
            contrib = pd.DataFrame({"feature": list(FEATURE_LABELS)})
            contrib["shap"] = [srow[f] for f in contrib["feature"]]
            contrib["value"] = [frow[f] for f in contrib["feature"]]
            contrib = contrib.reindex(contrib["shap"].abs().sort_values(ascending=False).index).head(8)
            contrib["label"] = [f"{FEATURE_LABELS[f]} = {nice_number(v)}"
                                for f, v in zip(contrib["feature"], contrib["value"])]
            contrib = contrib.iloc[::-1]
            why = go.Figure(go.Bar(x=contrib["shap"], y=contrib["label"], orientation="h",
                                   marker_color=[MAROON if v > 0 else BLUE for v in contrib["shap"]]))
            why.update_layout(title="Why this prediction (top 8 reasons)", height=340,
                              margin=dict(l=0, r=0, t=40, b=0), xaxis_title="Effect on predicted risk")
            st.plotly_chart(why, width="stretch")
            st.caption("Maroon bars push the risk up, blue bars push it down (SHAP values, log-odds scale).")

        left, right = st.columns(2)
        with left:
            area_mix = mix[(mix["lsoa"] == selected) & (mix["month"] == month_t)].sort_values("crimes")
            if area_mix.empty:
                st.info(f"No crimes were recorded here in {month_label(month_t)}.")
            else:
                mix_fig = px.bar(area_mix, x="crimes", y="group", orientation="h",
                                 color_discrete_sequence=[MAROON], labels={"crimes": "Crimes", "group": ""})
                mix_fig.update_layout(title=f"Crime types in {month_label(month_t)}", height=320,
                                      margin=dict(l=0, r=0, t=40, b=0))
                st.plotly_chart(mix_fig, width="stretch")
        with right:
            st.markdown("**Neighbouring LSOAs**")
            nb = month_df[month_df["lsoa"].isin(nb_codes)].sort_values("probability", ascending=False)
            nb_cols = ["lsoa_name", "probability", "crimes"] + (["crimes_next", "outcome"] if known else [])
            nb_table = nb[nb_cols].rename(columns={
                "lsoa_name": "LSOA", "probability": "Risk", "crimes": f"Crimes {short_month(month_t)}",
                "crimes_next": f"Crimes {short_month(chosen_target)}", "outcome": "Outcome"})
            st.dataframe(nb_table, hide_index=True, width="stretch",
                         column_config={"Risk": st.column_config.NumberColumn(format="%.3f")})

# ------------------------------------------------------------------ ranked list
st.subheader(f"Highest predicted risk for {month_label(chosen_target)}")
ranked = view.sort_values("probability", ascending=False)
list_cols = ["risk_rank", "lsoa_name", "borough_name", "probability", "crimes"]
table = ranked[list_cols + (["crimes_next", "outcome"] if known else [])]
table = table.rename(columns={
    "risk_rank": "Rank", "lsoa_name": "LSOA", "borough_name": "Borough", "probability": "Predicted risk",
    "crimes": f"Crimes in {month_label(month_t)}", "crimes_next": f"Actual crimes in {month_label(chosen_target)}",
    "outcome": "Outcome",
})
shown = table.head(top_n)
st.dataframe(shown, hide_index=True, width="stretch", height=min(38 + 35 * len(shown), 560),
             column_config={"Predicted risk": st.column_config.NumberColumn(format="%.3f")})
area_part = "_".join(b.replace(" ", "-") for b in chosen_boroughs) if chosen_boroughs else "london"
st.download_button("Download this list as CSV", table.to_csv(index=False).encode("utf-8"),
                   file_name=f"{'forecast' if is_forecast else 'predictions'}_{chosen_target}_{area_part}.csv",
                   mime="text/csv")

# ------------------------------------------------------------------ detail tabs
tab0, tab1, tab2, tab3, tab4 = st.tabs(
    ["Boroughs", "Model comparison", "What drives predictions", "Data", "Method"]
)

with tab0:
    summary = du.borough_summary(month_df)
    left, right = st.columns([3, 2])
    top15 = summary.head(15).iloc[::-1]
    with left:
        bars = go.Figure()
        if known:
            bars.add_trace(go.Bar(y=top15["borough_name"], x=top15["correctly_flagged"], orientation="h",
                                  name="Correctly flagged", marker_color=MAROON))
            bars.add_trace(go.Bar(y=top15["borough_name"], x=top15["flagged"] - top15["correctly_flagged"],
                                  orientation="h", name="False alarm", marker_color=BLUE))
            title = f"Flagged LSOAs by borough, {month_label(chosen_target)} (top 15)"
        else:
            bars.add_trace(go.Bar(y=top15["borough_name"], x=top15["flagged"], orientation="h",
                                  name="Flagged as likely high", marker_color=MAROON))
            title = f"LSOAs flagged as likely high, {month_label(chosen_target)} (top 15 boroughs)"
        bars.update_layout(barmode="stack", height=520, margin=dict(l=0, r=0, t=40, b=0), title=title,
                           legend=dict(orientation="h", y=-0.12), xaxis_title="LSOAs")
        st.plotly_chart(bars, width="stretch")
    with right:
        show = summary.rename(columns={
            "borough_name": "Borough", "lsoas": "LSOAs", "flagged": "Flagged",
            "actually_high": "Actually high", "correctly_flagged": "Correct",
            "precision": "Precision", "recall": "Recall", "mean_risk": "Average risk"})
        cols = (["Borough", "LSOAs", "Flagged", "Actually high", "Correct", "Precision", "Recall"] if known
                else ["Borough", "LSOAs", "Flagged", "Average risk"])
        st.dataframe(show[cols], hide_index=True, width="stretch", height=520,
                     column_config={"Precision": st.column_config.NumberColumn(format="%.2f"),
                                    "Recall": st.column_config.NumberColumn(format="%.2f"),
                                    "Average risk": st.column_config.NumberColumn(format="%.3f")})
    st.caption("Borough figures are small samples; read them with care where few LSOAs are flagged.")

with tab1:
    st.markdown("**All test months (July to September 2026), every model flags its top 10% each month**")
    show = metrics[["model", "precision", "recall", "f1", "pr_auc", "roc_auc", "tp", "fp", "fn"]].copy()
    show.columns = ["Model", "Precision", "Recall", "F1", "PR-AUC", "ROC-AUC", "Correct flags", "False alarms", "Missed"]
    st.dataframe(show.style.format({c: "{:.3f}" for c in ["Precision", "Recall", "F1", "PR-AUC", "ROC-AUC"]}),
                 hide_index=True, width="stretch")
    a, b = st.columns(2)
    with a:
        st.markdown("**Bootstrap differences (1,000 resamples of LSOAs, 95% interval)**")
        bt = boot.copy()
        bt["95% interval"] = bt.apply(lambda r: f"{r.ci_low:+.4f} to {r.ci_high:+.4f}", axis=1)
        bt = bt.rename(columns={"comparison": "Comparison", "metric": "Metric", "mean_diff": "Difference"})
        st.dataframe(bt[["Comparison", "Metric", "Difference", "95% interval"]], hide_index=True,
                     width="stretch", column_config={"Difference": st.column_config.NumberColumn(format="%+.4f")})
        st.markdown(
            "- The models clearly beat the previous-month rule.\n"
            "- Neighbour features add only a very small gain.\n"
            "- Logistic regression performs at the same level as XGBoost."
        )
    with b:
        st.image(str(OUT / "figures" / "pr_curves_test.png"), width="stretch")
    if forecast_checks is not None:
        st.markdown("**Forecasts checked after the month was published** (each made without that month's figures)")
        fc = forecast_checks.copy()
        fc["target_month"] = fc["target_month"].map(month_label)
        fc = fc[["target_month", "model", "precision", "recall", "f1", "pr_auc", "tp", "fp", "fn"]]
        fc.columns = ["Forecast month", "Model", "Precision", "Recall", "F1", "PR-AUC", "Correct flags",
                      "False alarms", "Missed"]
        st.dataframe(fc.style.format({c: "{:.3f}" for c in ["Precision", "Recall", "F1", "PR-AUC"]}),
                     hide_index=True, width="stretch")

with tab2:
    a, b = st.columns(2)
    with a:
        bar = px.bar(shap_table.sort_values("share"), x="share", y="label", orientation="h",
                     labels={"share": "Share of total |SHAP|", "label": ""},
                     color_discrete_sequence=[MAROON])
        bar.update_layout(height=520, margin=dict(l=0, r=0, t=30, b=0), title="Feature importance (SHAP)")
        bar.update_xaxes(tickformat=".0%")
        st.plotly_chart(bar, width="stretch")
    with b:
        st.image(str(OUT / "figures" / "shap_beeswarm.png"), width="stretch")

with tab3:
    a, b = st.columns([2, 1])
    with a:
        st.image(str(OUT / "figures" / "london_monthly_trend.png"), width="stretch")
    with b:
        st.markdown("**Crime file checks**")
        st.dataframe(quality.astype(str), hide_index=True, width="stretch")
    st.markdown("**Time split (rows are LSOA-months)**")
    sp = split.copy()
    sp["high_share"] = sp["high_share"].map("{:.1%}".format)
    st.dataframe(sp, hide_index=True, width="stretch")

with tab4:
    st.markdown(
        """
- **Unit:** one row per LSOA and month *t*; features use month *t* and earlier, the label comes from month *t+1*.
- **Label:** high when the LSOA's total recorded crime is in the top 10% of London LSOAs for that month.
- **Features:** recent crime (last three months, change, London rank), crime mix (theft and violence shares),
  calendar (target month), and neighbours (average crime of touching LSOAs, share of neighbours that are high).
- **Split by time:** train Jan 2025 to Mar 2026, validate Apr to Jun 2026, test Jul to Sep 2026.
- **Forecast:** `python -m crimepred.forecast --update` downloads the newest monthly file, trains the
  same model on every month whose next month is known, and predicts the month after the newest one.
  Each forecast is saved and checked against the real figures when the next file is published.
- **Models:** previous-month rule, logistic regression, XGBoost with and without neighbour features.
- **Evaluation:** precision, recall, F1, PR-AUC (main metric), ROC-AUC; bootstrap over LSOAs for differences.
- **Postcode search:** works at postcode sector (SW1P 1) and district (SW1P) level. Each LSOA was
  matched to the nearest postcodes of three points inside it (postcodes.io, built on the ONS
  Postcode Directory). A full postcode is matched through its sector. The area shown first is the
  LSOA with the most matches in that sector or district.
- **Limitations:** recorded crime is not all crime; only 24 months of data; one test period and one
  checked forecast so far.
"""
    )

st.divider()
st.caption(
    "Sources: Metropolitan Police Service recorded crime (London Datastore); ONS 2021 LSOA boundaries; "
    "postcode sectors from postcodes.io (ONS Postcode Directory). Contains public sector information licensed under the Open Government Licence v3.0. "
    "Contains OS data © Crown copyright and database right. Contains Royal Mail data © Royal Mail copyright "
    "and database right. Map tiles © OpenStreetMap contributors, © CARTO."
)
