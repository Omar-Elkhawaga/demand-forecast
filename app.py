import math
import os
import pickle
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

st.set_page_config(page_title="Demand Forecast", page_icon="⚡", layout="wide",
                   initial_sidebar_state="collapsed")

ORANGE = "#FF5A1F"
EIA_URL = "https://api.eia.gov/v2/electricity/rto/region-data/data/"
MODEL_FILE = Path(__file__).parent / "xgb_model.pkl"

# ----------------------------------------------------------------------
# Style (dark, orange accent)
# ----------------------------------------------------------------------
st.markdown(
    """
<style>
#MainMenu, footer, header { visibility: hidden; }
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"] { display: none; }
[data-testid="stAppViewContainer"] { background: #2A2D36; }
[data-testid="stMain"] .block-container { background: #0F1013; border-radius: 26px; padding: 1.4rem 1.6rem 2rem 1.6rem;
    margin: 0.6rem 0; max-width: none; }
[data-testid="stSidebar"] { background: #15171C; border-right: 1px solid #23262D; }
[data-testid="stSidebar"] * { color: #E8E8EA; }
[data-testid="stSidebar"] [data-baseweb="input"] input { color: #E8E8EA; }
[data-testid="stMain"] p, [data-testid="stMain"] label, [data-testid="stMain"] span { color: #D9D9DD; }
[data-testid="stVerticalBlockBorderWrapper"] { background: linear-gradient(160deg, #1A1C22, #121317); border: 1px solid #262930 !important;
    border-radius: 20px; padding: 0.4rem 0.6rem; }
.stButton > button, .stDownloadButton > button { background: #23262D; color: #FFFFFF; border: 1px solid #343842; border-radius: 12px; }
.stButton > button:hover, .stDownloadButton > button:hover { border-color: #FF5A1F; color: #FF5A1F; }
.logo { font-size: 1.15rem; font-weight: 800; letter-spacing: .14em; margin: 0.2rem 0 0.1rem 0; color: #FFFFFF; }
.logo b { color: #FF5A1F; }
.tag { font-size: 0.8rem; color: #8B8F99; margin-bottom: 1rem; }
.eng { font-weight: 700; margin: 0.4rem 0 1rem 0; color: #FFFFFF; }
.top { display: flex; align-items: center; justify-content: space-between; padding: 0.2rem 0.4rem 1rem 0.4rem; }
.top .brand { font-weight: 800; letter-spacing: .16em; color: #FFFFFF; font-size: 1rem; }
.top .brand b { color: #FF5A1F; }
.top .who { color: #8B8F99; font-size: 0.85rem; letter-spacing: .08em; }
.h { font-size: 2.3rem; font-weight: 300; letter-spacing: .08em; color: #F2F2F4; text-transform: uppercase; line-height: 1.1;
    margin: 0.5rem 0 0.2rem 0.4rem; }
.h small { display: block; font-size: 0.8rem; letter-spacing: .12em; color: #8B8F99; margin-top: 0.5rem; }
.sec { font-size: 0.85rem; letter-spacing: .18em; color: #C9CBD2; text-transform: uppercase; margin: 0.4rem 0 0.4rem 0.4rem;
    border-left: 3px solid #FF5A1F; padding-left: 0.6rem; }
.gcard { background: linear-gradient(170deg, #1E2026, #101114); border: 1px solid #262930; border-radius: 20px; padding: 1.2rem 1rem;
    text-align: center; min-height: 540px; display: flex; flex-direction: column; justify-content: center; align-items: center; }
.gcard .t { font-size: 1.9rem; font-weight: 300; letter-spacing: .12em; color: #F2F2F4; }
.gcard .pill { display: inline-block; background: #2A2D35; color: #D9D9DD; border-radius: 10px; padding: 0.15rem 0.7rem;
    font-size: 0.75rem; margin: 0.5rem 0 1.4rem 0; }
.gcard .cap { font-size: 0.8rem; letter-spacing: .18em; color: #C9CBD2; margin-top: 0.6rem; text-transform: uppercase; }
.gcard .row { display: flex; justify-content: space-between; width: 100%; color: #8B8F99; font-size: 0.8rem; margin-top: 1.4rem; padding: 0 0.6rem; }
.gcard .row b { color: #FFFFFF; }
.kpi { background: linear-gradient(160deg, #1B1D23, #121317); border: 1px solid #262930; border-left: 3px solid #FF5A1F; border-radius: 16px;
    padding: 1rem 1.2rem; height: 130px; display: flex; flex-direction: column; justify-content: center; }
.kpi .l { font-size: 0.72rem; letter-spacing: .14em; color: #8B8F99; text-transform: uppercase; }
.kpi .v { font-size: 1.9rem; font-weight: 700; color: #FFFFFF; line-height: 1.25; }
.kpi .s { font-size: 0.8rem; color: #FF8A5B; }
.pred { background: #17191E; border: 1px solid #262930; border-radius: 16px; padding: 1.1rem; text-align: center; margin-top: 0.4rem; }
.pred .v { font-size: 2.4rem; font-weight: 700; color: #FF5A1F; }
.pred .l { color: #8B8F99; font-size: 0.85rem; }
.note { color: #8B8F99; font-size: 0.85rem; }
</style>
""",
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------
# Features (same as the notebook)
# ----------------------------------------------------------------------
WEEKDAYS = sorted(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])  # LabelEncoder order
SEASONS = sorted(["Spring", "Summer", "Fall", "Winter"])
FEATURES = ["hour", "dayofweek", "weekday", "quarter", "month", "year", "dayofyear", "dayofmonth",
            "weekofyear", "date_offset", "season"]


def make_features(index):
    """Calendar features in the same order and encoding used to train the XGBoost model."""
    idx = pd.DatetimeIndex(index)
    d = pd.Series(idx, index=idx)
    out = pd.DataFrame(index=idx)
    out["hour"] = d.dt.hour
    out["dayofweek"] = d.dt.dayofweek
    out["weekday"] = d.dt.day_name().map({n: i for i, n in enumerate(WEEKDAYS)})
    out["quarter"] = d.dt.quarter
    out["month"] = d.dt.month
    out["year"] = d.dt.year
    out["dayofyear"] = d.dt.dayofyear
    out["dayofmonth"] = d.dt.day
    out["weekofyear"] = d.dt.isocalendar().week.astype(int)
    out["date_offset"] = (d.dt.month * 100 + d.dt.day - 320) % 1300
    season = pd.cut(out["date_offset"], bins=[0, 300, 602, 900, 1300],
                    labels=["Spring", "Summer", "Fall", "Winter"], right=False, include_lowest=True)
    out["season"] = season.astype(str).map({n: i for i, n in enumerate(SEASONS)})
    return out[FEATURES]


# ----------------------------------------------------------------------
# Live data from the EIA API
# ----------------------------------------------------------------------
class DataError(Exception):
    pass


def fetch_eia(api_key, start):
    """Hourly PJM demand from `start` (a datetime) up to the latest hour EIA has published."""
    params = {
        "frequency": "hourly", "data[0]": "value", "facets[respondent][0]": "PJM", "facets[type][0]": "D",
        "start": start.strftime("%Y-%m-%dT%H"), "sort[0][column]": "period", "sort[0][direction]": "asc",
        "api_key": api_key, "offset": 0, "length": 5000,
    }
    rows = []
    while True:
        try:
            r = requests.get(EIA_URL, params=params, timeout=30)
        except requests.RequestException:
            raise DataError("Could not reach the EIA API. Check the internet connection and try again.")
        if r.status_code in (400, 401, 403):
            raise DataError("The EIA API rejected the API key. Check that the key is correct.")
        if r.status_code != 200:
            raise DataError(f"The EIA API returned an error (status {r.status_code}).")
        batch = r.json().get("response", {}).get("data", [])
        if not batch:
            break
        rows.extend(batch)
        if len(batch) < 5000:
            break
        params["offset"] += 5000
        time.sleep(0.3)
    if not rows:
        raise DataError("The EIA API returned no data for this period.")
    df = pd.DataFrame(rows)[["period", "value"]]
    df["Datetime"] = pd.to_datetime(df["period"])
    df["MW"] = pd.to_numeric(df["value"], errors="coerce")
    return df[["Datetime", "MW"]].dropna().drop_duplicates("Datetime").set_index("Datetime").sort_index()


def remove_outliers(df):
    """Same IQR rule as the notebook."""
    q1, q3 = df["MW"].quantile(0.25), df["MW"].quantile(0.75)
    iqr = q3 - q1
    return df[(df["MW"] >= q1 - 1.5 * iqr) & (df["MW"] <= q3 + 1.5 * iqr)]


@st.cache_data(ttl=600, show_spinner=False)
def get_live_data(api_key, days):
    start = datetime.now(timezone.utc).replace(tzinfo=None, minute=0, second=0, microsecond=0) - timedelta(days=days)
    return remove_outliers(fetch_eia(api_key, start))


# ----------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_saved_model():
    if MODEL_FILE.exists():
        try:
            with open(MODEL_FILE, "rb") as f:
                return pickle.load(f)
        except Exception:
            return None
    return None


@st.cache_resource(show_spinner="Training the XGBoost model on EIA history (first run only)...")
def train_model(api_key):
    """Used only when xgb_model.pkl is missing: same model and settings as the notebook."""
    from xgboost import XGBRegressor
    hist = remove_outliers(fetch_eia(api_key, datetime(2023, 1, 1)))
    model = XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=5)
    model.fit(make_features(hist.index), hist["MW"])
    return model


def get_model(api_key):
    model = load_saved_model()
    if model is not None:
        return model, "xgb_model.pkl"
    if api_key:
        return train_model(api_key), "trained on startup"
    return None, ""


def predict(model, index):
    return model.predict(make_features(index))


# ----------------------------------------------------------------------
# Controls
# ----------------------------------------------------------------------
def secret_key():
    try:
        return st.secrets.get("EIA_API_KEY", "") or os.environ.get("EIA_API_KEY", "")
    except Exception:
        return os.environ.get("EIA_API_KEY", "")


# ----------------------------------------------------------------------
# Main page
# ----------------------------------------------------------------------
def gauge_svg(p, text):
    p = max(0.0, min(1.0, p))
    th = math.pi * (1 - p)
    x, y = 100 + 80 * math.cos(th), 100 - 80 * math.sin(th)
    prog = f"<path d='M20 100 A80 80 0 0 1 {x:.1f} {y:.1f}' fill='none' stroke='{ORANGE}' stroke-width='12' stroke-linecap='round'/>" if p > 0.01 else ""
    return ("<svg viewBox='0 0 200 125' width='270'>"
            "<path d='M20 100 A80 80 0 0 1 180 100' fill='none' stroke='#2E3139' stroke-width='12' stroke-linecap='round'/>"
            f"{prog}<text x='100' y='96' text-anchor='middle' fill='#FFFFFF' font-size='30' font-weight='300'>{text}</text>"
            "<text x='20' y='120' text-anchor='middle' fill='#8B8F99' font-size='9'>0%</text>"
            "<text x='180' y='120' text-anchor='middle' fill='#8B8F99' font-size='9'>100%</text></svg>")


st.markdown("<div class='top'><div class='brand'>DEMAND<b>.</b>FORECAST</div>"
            "<div class='who'>ENG: OMAR ELKHAWAGA</div></div>", unsafe_allow_html=True)

api_key = secret_key()
with st.container(border=True):
    cc = st.columns([1.3, 1.3, 0.6])
    days = cc[0].select_slider("History window (days)", options=[1, 3, 7, 14, 30], value=7)
    horizon = cc[1].slider("Forecast horizon (hours)", 24, 168, 48, step=24)
    cc[-1].markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
    if cc[-1].button("Refresh live data"):
        get_live_data.clear()
        st.rerun()


model, model_source = get_model(api_key)
if model is None:
    st.error("The model file xgb_model.pkl was not found, and no API key was given to train one. "
             "Add xgb_model.pkl next to app.py, or add EIA_API_KEY to the secrets.")
    st.stop()

live, live_error = None, None
if api_key:
    try:
        with st.spinner("Fetching the latest data from the EIA API..."):
            live = get_live_data(api_key, days)
    except DataError as e:
        live_error = str(e)
else:
    live_error = "No EIA API key found. Add EIA_API_KEY to .streamlit/secrets.toml (or to the Streamlit Cloud Secrets) to load live data. The forecast below still works."
if live_error:
    st.warning(live_error)

# forecast starts right after the last real hour (or the current hour when there is no live data)
if live is not None and len(live):
    last_ts = live.index[-1]
else:
    last_ts = pd.Timestamp(datetime.now(timezone.utc).replace(tzinfo=None, minute=0, second=0, microsecond=0))
future_idx = pd.date_range(last_ts + pd.Timedelta(hours=1), periods=horizon, freq="h")
future = pd.DataFrame({"Datetime": future_idx, "Forecast (MW)": predict(model, future_idx).round(0)})
peak = float(future["Forecast (MW)"].max())

# ---- hero row: chart + gauge -------------------------------------------
left, right = st.columns([2.3, 1])
with left:
    with st.container(border=True):
        st.markdown("<div class='h'>Demand<br>Flow<small>LIVE PJM DEMAND, MODEL FIT AND FORECAST</small></div>",
                    unsafe_allow_html=True)
        fig = go.Figure()
        if live is not None and len(live):
            fitted = predict(model, live.index)
            fig.add_trace(go.Scatter(x=live.index, y=live["MW"], name="Actual (live)", mode="lines",
                                     line=dict(color="#F2F2F4", width=2.5)))
            fig.add_trace(go.Scatter(x=live.index, y=fitted, name="Model on past hours", mode="lines",
                                     line=dict(color="#8B8F99", width=2, dash="dot")))
        fig.add_trace(go.Scatter(x=future["Datetime"], y=future["Forecast (MW)"], name="Forecast", mode="lines",
                                 line=dict(color=ORANGE, width=3)))
        fig.update_layout(template="plotly_dark", height=400, margin=dict(l=10, r=10, t=10, b=10),
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          xaxis_title="Time (UTC)", yaxis_title="Demand (MW)",
                          xaxis=dict(gridcolor="#23262D"), yaxis=dict(gridcolor="#23262D"),
                          legend=dict(orientation="h", y=1.1, x=0))
        st.plotly_chart(fig, theme=None, config={"displayModeBar": False})

with right:
    if live is not None and len(live):
        ref, ref_label = float(live["MW"].iloc[-1]), "Latest demand"
    else:
        ref, ref_label = float(future["Forecast (MW)"].iloc[0]), "Next hour"
    pct = ref / peak if peak else 0
    st.markdown(
        f"<div class='gcard'><div class='t'>XGBOOST</div><div class='pill'>{horizon}h forecast</div>"
        f"{gauge_svg(pct, f'{pct*100:.0f}%')}"
        f"<div class='cap'>{ref_label} vs forecast peak</div>"
        f"<div class='row'><span>{ref_label}<br><b>{ref:,.0f} MW</b></span><span>Peak<br><b>{peak:,.0f} MW</b></span></div></div>",
        unsafe_allow_html=True)

# ---- KPI cards ----------------------------------------------------------
st.markdown("<div style='height:0.9rem'></div>", unsafe_allow_html=True)
k = st.columns(4)
if live is not None and len(live):
    err = np.abs(live["MW"].values - fitted)
    mape = float(np.mean(err / live["MW"].values) * 100)
    mae = float(np.mean(err))
    cards = [
        ("Latest demand", f"{live['MW'].iloc[-1]:,.0f} MW", f"{last_ts:%b %d, %H:00} UTC"),
        ("Model for the same hour", f"{fitted[-1]:,.0f} MW", "XGBoost"),
        ("Error on this window", f"{mape:.1f}%", f"MAPE, MAE {mae:,.0f} MW"),
        ("Forecast peak", f"{peak:,.0f} MW", f"next {horizon} hours"),
    ]
else:
    cards = [
        ("Latest demand", "--", "no live data"),
        ("Next hour forecast", f"{future['Forecast (MW)'].iloc[0]:,.0f} MW", f"{future_idx[0]:%b %d, %H:00}"),
        ("Forecast average", f"{future['Forecast (MW)'].mean():,.0f} MW", f"next {horizon} hours"),
        ("Forecast peak", f"{peak:,.0f} MW", f"next {horizon} hours"),
    ]
for col, (label, value, sub) in zip(k, cards):
    col.markdown(f"<div class='kpi'><div class='l'>{label}</div><div class='v'>{value}</div>"
                 f"<div class='s'>{sub}</div></div>", unsafe_allow_html=True)

# ---- table + predict any date --------------------------------------------
st.markdown("<div style='height:0.9rem'></div>", unsafe_allow_html=True)
b1, b2 = st.columns([1.3, 1])
with b1:
    with st.container(border=True):
        st.markdown("<div class='sec'>Forecast table</div>", unsafe_allow_html=True)
        st.dataframe(future.assign(Datetime=future["Datetime"].dt.strftime("%Y-%m-%d %H:00")), hide_index=True, height=260)
        st.download_button("Download forecast as CSV", future.to_csv(index=False).encode("utf-8"),
                           file_name="demand_forecast.csv", mime="text/csv")
with b2:
    with st.container(border=True):
        st.markdown("<div class='sec'>Predict any date and hour</div>", unsafe_allow_html=True)
        pick_date = st.date_input("Date", value=date.today() + timedelta(days=1),
                                  min_value=date(2019, 1, 1), max_value=date(2030, 12, 31))
        pick_hour = st.slider("Hour (UTC)", 0, 23, 12)
        when = pd.Timestamp(pick_date) + pd.Timedelta(hours=pick_hour)
        value = float(predict(model, [when])[0])
        actual_txt = ""
        if live is not None and when in live.index:
            actual_txt = f"Actual demand at this hour: {live.loc[when, 'MW']:,.0f} MW"
        st.markdown(f"<div class='pred'><div class='l'>{when:%b %d, %Y %H:00}</div>"
                    f"<div class='v'>{value:,.0f} MW</div><div class='l'>{actual_txt}</div></div>", unsafe_allow_html=True)

with st.expander("How the real-time data is fetched"):
    st.markdown(
        "- The app calls the **EIA Open Data API** (`electricity/rto/region-data`) for the hourly demand of the PJM region.\n"
        "- It asks for the last **N days** you choose at the top of the page and reads the result page by page (5,000 rows per request).\n"
        "- Values are cleaned with the same outlier rule used in the notebook, then cached for **10 minutes**, "
        "so every visitor gets fresh data without hitting the API on every click. **Refresh live data** clears the cache.\n"
        "- The XGBoost model turns the timestamp into calendar features (hour, weekday, month, season, ...) and predicts the demand, "
        "both for the past hours (to check the error) and for the coming hours.\n"
        "- The API key is read from Streamlit secrets, never written in the code.")
st.caption(f"Model: {model_source}  |  Data source: EIA API (times as returned by EIA, UTC)")