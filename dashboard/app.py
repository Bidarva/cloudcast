"""CloudCast dashboard: next-hour CPU forecast and what it means for VM cost.

Run locally (with the API running on port 8000):
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import math
import os

import altair as alt
import pandas as pd
import requests
import streamlit as st

DATA_URL = (
    "https://raw.githubusercontent.com/numenta/NAB/master/data/"
    "realAWSCloudwatch/ec2_cpu_utilization_5f5533.csv"
)
WIN, HORIZON = 288, 12
BLUE, ORANGE = "#257de0", "#f47230"


def api_url() -> str:
    try:
        url = st.secrets.get("API_URL", "")
    except Exception:  # no secrets file locally
        url = ""
    return (url or os.getenv("API_URL", "http://127.0.0.1:8000")).rstrip("/")


@st.cache_data(show_spinner=False)
def load_history() -> pd.DataFrame:
    df = pd.read_csv(DATA_URL, parse_dates=["timestamp"]).rename(columns={"value": "cpu"})
    df = df.set_index("timestamp").resample("5min").mean()
    df["cpu"] = df["cpu"].interpolate()
    return df.reset_index()


@st.cache_data(show_spinner=False, ttl=600)
def get_forecast(url: str, cpu: tuple[float, ...]) -> dict:
    r = requests.post(f"{url}/predict", json={"cpu": list(cpu)}, timeout=90)
    r.raise_for_status()
    return r.json()


st.set_page_config(page_title="CloudCast", page_icon="☁️", layout="wide")
st.title("CloudCast: next-hour cloud CPU forecast")
st.caption(
    "An LSTM forecasts the next hour of CPU from the last 24 hours. A conformal 90% range "
    "shows how sure it is, and the cost panel turns the upper bound into a VM count."
)

df = load_history()
times = df["timestamp"].iloc[WIN : len(df) - HORIZON + 1].tolist()
now = st.select_slider(
    "Forecast from this moment (replay of a real AWS EC2 trace)",
    options=times,
    value=times[-1],
    format_func=lambda t: t.strftime("%d %b %H:%M"),
)
i = df.index[df["timestamp"] == now][0]
hist = df.iloc[i - WIN : i]
future = df.iloc[i : i + HORIZON]

url = api_url()
try:
    with st.spinner("Asking the model (the first call after a quiet spell can take a few seconds)..."):
        r = get_forecast(url, tuple(round(v, 4) for v in hist["cpu"]))
except requests.RequestException as e:
    st.error(f"Could not reach the API at {url}. Start it with `uvicorn api.main:app` or set API_URL. ({e})")
    st.stop()

fc = pd.DataFrame({"timestamp": future["timestamp"], **{k: r[k] for k in ("forecast", "lower", "upper")}})
shown = pd.concat([hist.tail(72), future]).assign(series="Actual CPU")

base = alt.Chart().encode(x=alt.X("timestamp:T", title=None))
band = alt.Chart(fc).mark_area(color=ORANGE, opacity=0.18).encode(
    x="timestamp:T", y=alt.Y("lower:Q", title="CPU %", scale=alt.Scale(zero=False)), y2="upper:Q",
    tooltip=[alt.Tooltip("timestamp:T", format="%H:%M"), alt.Tooltip("lower:Q", format=".1f"),
             alt.Tooltip("upper:Q", format=".1f")],
)
actual = alt.Chart(shown).mark_line(color=BLUE, strokeWidth=2).encode(
    x="timestamp:T", y="cpu:Q", tooltip=[alt.Tooltip("timestamp:T", format="%d %b %H:%M"),
                                         alt.Tooltip("cpu:Q", title="Actual", format=".1f")],
)
pred = alt.Chart(fc).mark_line(color=ORANGE, strokeWidth=2.5).encode(
    x="timestamp:T", y="forecast:Q", tooltip=[alt.Tooltip("timestamp:T", format="%H:%M"),
                                              alt.Tooltip("forecast:Q", title="Forecast", format=".1f")],
)
rule = alt.Chart(pd.DataFrame({"t": [now]})).mark_rule(color="#666666", strokeDash=[4, 4]).encode(x="t:T")

left, right = st.columns([3, 1])
with left:
    st.subheader("Last 6 hours and the next hour")
    st.altair_chart(band + actual + pred + rule, width="stretch")
    st.markdown(
        f"<span style='color:{BLUE}'>━</span> Actual CPU &nbsp; "
        f"<span style='color:{ORANGE}'>━</span> Forecast &nbsp; "
        f"<span style='color:{ORANGE};opacity:.4'>█</span> 90% range",
        unsafe_allow_html=True,
    )
inside = ((future["cpu"].values >= fc["lower"].values) & (future["cpu"].values <= fc["upper"].values)).mean()
with right:
    st.metric("Forecast peak, next hour", f"{max(r['forecast']):.1f} %")
    st.metric("Upper bound of 90% range", f"{max(r['upper']):.1f} %")
    st.metric("Actual values inside the range", f"{inside:.0%}")

st.subheader("Cost-aware scaling")
st.caption(
    "The trace is CPU % on one AWS server, used here as a demand signal. Say how much of that "
    "demand one VM can take at your target utilisation, and what a VM costs."
)
c1, c2 = st.columns(2)
cap = c1.number_input("Demand one VM can serve (CPU % units)", min_value=1.0, value=10.0, step=1.0)
price = c2.number_input("Price per VM-hour (USD, example value)", min_value=0.0, value=0.05, step=0.01,
                        format="%.3f")

week = df.iloc[max(0, i - 7 * WIN) : i]
peak_vms = math.ceil(week["cpu"].max() / cap)
smart_vms = max(1, math.ceil(max(r["upper"]) / cap))
saving = max(0, peak_vms - smart_vms) * price
m1, m2, m3 = st.columns(3)
m1.metric("VMs if you plan for the last 7 days' peak", peak_vms)
m2.metric("VMs needed for the forecast upper bound", smart_vms)
m3.metric("Saving", f"${saving:.2f} / hour", f"${saving * 730:.0f} / month if typical")

with st.expander("Show the numbers"):
    st.dataframe(fc.assign(actual=future["cpu"].values).round(2), hide_index=True, width="stretch")

st.caption(f"API: {url} · Data: Numenta Anomaly Benchmark, AWS CloudWatch EC2 CPU trace · "
           "Code: github.com/Bidarva/cloudcast")
