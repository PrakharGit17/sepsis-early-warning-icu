"""
ICU Sepsis Early-Warning Dashboard  (run:  streamlit run app.py)
Replays a patient's ICU stay hour by hour, shows vitals, model risk, alert banner and the features driving the risk.
"""
import json, pickle
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

ROOT = Path(__file__).parent
st.set_page_config(page_title="Sepsis Early Warning", page_icon="🩺", layout="wide")


@st.cache_data
def load():
    with open(ROOT / "artifacts" / "dashboard_data.pkl", "rb") as f:
        d = pickle.load(f)
    res = json.load(open(ROOT / "results" / "results.json"))
    return d, res


try:
    D, RES = load()
except FileNotFoundError:
    st.error("Run `python src/train.py` first - dashboard data not found."); st.stop()

st.title("🩺 ICU Sepsis Early-Warning System")
st.caption("Research prototype - NOT a medical device. Data source: **" + RES["data_source"] + "**")

models = list(D["models"].keys())
with st.sidebar:
    st.header("Settings")
    model = st.selectbox("Model", models)
    thr = st.slider("Alert threshold", 0.01, 0.95, float(D["models"][model]), 0.01,
                    help="Default = threshold that maximised the Challenge utility score on validation data.")
    cohort = st.radio("Patient cohort", ["test_internal", "test_external"],
                      format_func=lambda s: "Hospital A (held-out)" if s == "test_internal" else "Hospital B (external)")
    pats = {k: v for k, v in D["patients"].items() if v["split"] == cohort}
    order = sorted(pats, key=lambda k: -pats[k]["df"]["risk_" + model].max())
    pid = st.selectbox("Patient (sorted by peak risk)", order, format_func=lambda k: k.split(":")[1])

P = pats[pid]; df = P["df"]; n = len(df)
risk = df["risk_" + model].to_numpy(); label = df["SepsisLabel"].to_numpy()
st.subheader(f"Patient {pid.split(':')[1]}  -  ICU stay of {n} h")
hour = st.slider("⏱ Replay: current ICU hour (drag to simulate live monitoring)", 1, n, min(n, max(1, n // 2)))
t = hour - 1
alerts = np.where(risk[: t + 1] >= thr)[0]
onset = int(np.argmax(label)) + 6 if label.any() else None

c1, c2, c3, c4 = st.columns(4)
c1.metric("Current risk", f"{risk[t]*100:.1f}%")
c2.metric("Alert threshold", f"{thr*100:.0f}%")
c3.metric("First alert (hour)", int(alerts[0]) + 1 if len(alerts) else "-")
c4.metric("Documented onset (hour)", onset + 1 if onset is not None else "no sepsis")

if risk[t] >= thr:
    msg = "🚨 **SEPSIS ALERT** - risk above threshold at hour %d." % hour
    if onset is not None and t <= onset:
        msg += f" Documented clinical onset is **{onset - t} h later** (shown for validation only)."
    st.error(msg)
elif len(alerts):
    st.warning(f"Alert was raised earlier (hour {int(alerts[0])+1}); risk currently below threshold.")
else:
    st.success("No alert - risk below threshold.")

# ---- charts
rows = ["HR", "MAP", "Resp", "Temp", "Lactate"]
fig = make_subplots(rows=len(rows) + 1, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                    subplot_titles=["Sepsis risk"] + rows, row_heights=[0.3] + [0.14] * len(rows))
h = np.arange(1, n + 1)
fig.add_trace(go.Scatter(x=h[:hour], y=risk[:hour], name="risk", line=dict(color="crimson", width=3)), row=1, col=1)
fig.add_hline(y=thr, line_dash="dash", line_color="black", row=1, col=1)
for i, r in enumerate(rows, start=2):
    fig.add_trace(go.Scatter(x=h[:hour], y=df[r][:hour], name=r, mode="lines+markers", marker=dict(size=4)), row=i, col=1)
if onset is not None and onset < n:
    fig.add_vline(x=onset + 1, line_dash="dot", line_color="gray", annotation_text="clinical onset")
fig.update_xaxes(range=[1, n]); fig.update_yaxes(range=[0, 1], row=1, col=1)
fig.update_layout(height=760, showlegend=False, margin=dict(t=30, b=10))
left, right = st.columns([2, 1])
left.plotly_chart(fig, use_container_width=True)

# ---- explanation (XGBoost native contributions)
right.markdown("#### Why this risk? (XGBoost feature contributions)")
contrib = P["contrib"][t]; names = np.array(D["features"]); vals = P["feat_values"][t]
top = np.argsort(-np.abs(contrib))[:8][::-1]
fx = go.Figure(go.Bar(x=contrib[top], y=[f"{names[i]} = {vals[i]:.2f}" for i in top], orientation="h",
                      marker_color=["crimson" if c > 0 else "steelblue" for c in contrib[top]]))
fx.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0), xaxis_title="push toward sepsis (+) / away (-)")
right.plotly_chart(fx, use_container_width=True)
right.caption("Red = raises risk, blue = lowers risk (log-odds contributions from the XGBoost model at this hour).")

# ---- ward view
st.markdown("### Ward view at ICU hour %d (all patients in this cohort, sorted by risk)" % hour)
ward = []
for k, v in pats.items():
    if len(v["df"]) >= hour:
        ward.append({"patient": k.split(":")[1], "risk %": round(float(v["df"]["risk_" + model].iloc[hour - 1]) * 100, 1),
                     "HR": v["df"]["HR"].iloc[hour - 1], "MAP": v["df"]["MAP"].iloc[hour - 1],
                     "Lactate": v["df"]["Lactate"].iloc[hour - 1]})
w = pd.DataFrame(ward).sort_values("risk %", ascending=False)
w["status"] = np.where(w["risk %"] >= thr * 100, "🚨 ALERT", "ok")
st.dataframe(w.head(15), hide_index=True, use_container_width=True)

with st.expander("Model performance summary"):
    rows_ = []
    for m, v in RES["models"].items():
        for s in ("test_internal", "test_external"):
            r = v[s]; rows_.append({"model": m, "cohort": s, "AUROC": r["auroc"], "AUPRC": r["auprc"], "utility": r["utility"],
                                    "median lead (h)": r["median_lead_time_h"], "false alarms / pt-day": r["false_alarm_episodes_per_patient_day"]})
    st.dataframe(pd.DataFrame(rows_), hide_index=True)
