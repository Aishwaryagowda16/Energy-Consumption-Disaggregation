"""Dashboard:  streamlit run dashboard/app.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from common import (AGG, MACHINES, DATA_PATH, MODEL_PATH, RESULTS_DIR,
                    load_data, infer_interval_hours)
from prediction import load_bundle, predict_machines, summarise

st.set_page_config(page_title="Energy Disaggregation", page_icon="⚡", layout="wide")
st.markdown("""
<style>
[data-testid="stMetric"]{background:rgba(128,128,128,.09);border:1px solid rgba(128,128,128,.25);
  border-radius:12px;padding:14px 18px}
[data-testid="stMetricLabel"]{opacity:.75}
.block-container{padding-top:1.6rem}
h1{margin-bottom:0}
</style>""", unsafe_allow_html=True)

COLORS = {"Motor": "#4C78A8", "Pump": "#54A24B", "Compressor": "#E45756",
          "Conveyor": "#F2B134", "HVAC": "#72B7B2", "Base / other": "#9D9DA5"}
label = lambda m: m.replace("_kW", "")


@st.cache_resource
def get_bundle():
    return load_bundle()


@st.cache_data
def load_sample():
    return load_data(DATA_PATH)


@st.cache_data
def run_model(df):
    return predict_machines(df, get_bundle())


# ------------------------------------------------------------------ header
st.title("⚡ Energy Consumption Disaggregation")
st.caption("Machine-wise energy estimated from the aggregate industrial load — "
           "software-only, no sub-meters.")

if not MODEL_PATH.exists():
    st.error("No trained model found. Run `python src/train_model.py` first.")
    st.stop()
bundle = get_bundle()

# ----------------------------------------------------------------- sidebar
sb = st.sidebar
sb.header("⚙️ Settings")
source = sb.radio("Data source", ["Sample dataset", "Upload CSV / Excel"])
is_sample = source == "Sample dataset"
if is_sample:
    raw = load_sample()
else:
    up = sb.file_uploader("Upload file", type=["csv", "xlsx", "xls"])
    sb.caption(f"Needs `{AGG}`. Optional: timestamp and machine kW columns.")
    if up is None:
        st.info("👈 Upload a CSV or Excel file in the sidebar to begin.")
        st.stop()
    raw = load_data(up)

try:
    result = run_model(raw)
except Exception as e:
    st.error(f"Could not analyse this file: {e}")
    st.stop()

has_time = "timestamp" in result.columns
interval_h = sb.number_input("Minutes per reading", 1, 120,
                             int(round(infer_interval_hours(result) * 60))) / 60
tariff = sb.number_input("Tariff (₹ per kWh)", 0.0, 100.0, 8.0, 0.5)

view = result
if has_time:
    d0, d1 = result["timestamp"].min().date(), result["timestamp"].max().date()
    rng = sb.date_input("Date range", (d0, d1), min_value=d0, max_value=d1)
    if isinstance(rng, (tuple, list)) and len(rng) == 2:
        dates = result["timestamp"].dt.date
        view = result[(dates >= rng[0]) & (dates <= rng[1])]
if has_time:
    h0, h1 = sb.slider("Hours of day", 0, 24, (0, 24),
                       help="Keep only readings between these hours.")
    if (h0, h1) != (0, 24):
        hrs = view["timestamp"].dt.hour
        view = view[(hrs >= h0) & (hrs < h1)]
sb.caption(f"Showing {len(view):,} of {len(result):,} readings")
if view.empty:
    st.warning("No data in the selected range.")
    st.stop()

has_actual = all(m in result.columns for m in MACHINES)
summary = summarise(view, interval_h)
summary["Cost (₹)"] = summary["Energy (kWh)"] * tariff
machines_tbl = summary[summary["Machine"] != "Base / other"]
top = machines_tbl.sort_values("Energy (kWh)", ascending=False).iloc[0]
pk = view.loc[view[AGG].idxmax()]
total_kwh = view[AGG].sum() * interval_h

# --------------------------------------------------------------------- KPIs
k = st.columns(5)
k[0].metric("Total energy", f"{total_kwh:,.1f} kWh")
k[1].metric("Estimated cost", f"₹{total_kwh * tariff:,.0f}")
k[2].metric("Peak demand", f"{pk[AGG]:.1f} kW",
            str(pk["timestamp"].strftime("%d %b %H:%M")) if has_time else None,
            delta_color="off")
k[3].metric("Average load", f"{view[AGG].mean():.1f} kW")
k[4].metric("Top consumer", top["Machine"], f"{top['Percentage (%)']:.1f}% of total",
            delta_color="off")

tabs = st.tabs(["📊 Overview", "📈 Time series", "🔍 Machine details",
                "🎯 Accuracy", "🏆 Models"])

# ---------------------------------------------------------------- overview
with tabs[0]:
    a, b = st.columns([1, 1])
    fig = px.pie(summary, names="Machine", values="Energy (kWh)", hole=0.55,
                 color="Machine", color_discrete_map=COLORS)
    big = summary["Energy (kWh)"].idxmax()
    fig.update_traces(textinfo="percent+label",
                      pull=[0.08 if i == big else 0 for i in range(len(summary))])
    fig.update_layout(title="Share of total energy", showlegend=False,
                      margin=dict(t=50, b=10),
                      annotations=[dict(text=f"<b>{total_kwh:,.0f}</b><br>kWh",
                                        x=0.5, y=0.5, showarrow=False,
                                        font=dict(size=20))])
    a.plotly_chart(fig, use_container_width=True)
    s = summary.sort_values("Energy (kWh)")
    fig = px.bar(s, x="Energy (kWh)", y="Machine", orientation="h", color="Machine",
                 color_discrete_map=COLORS, text=s["Energy (kWh)"].round(1))
    fig.update_layout(title="Energy by machine (kWh)", showlegend=False,
                      margin=dict(t=50, b=10))
    b.plotly_chart(fig, use_container_width=True)

    st.subheader("Consumption trend (increase / decrease)")
    if has_time:
        span = (view["timestamp"].max() - view["timestamp"].min()).days
        opts = {"Hourly": "h", "Every 6 hours": "6h", "Daily": "D"}
        pick = st.radio("Group readings by", list(opts), horizontal=True,
                        index=0 if span <= 2 else 1 if span <= 14 else 2)
        tr = (view.set_index("timestamp")[[f"Pred_{m}" for m in MACHINES]]
              .resample(opts[pick]).sum() * interval_h)
        tr.columns = [label(c.replace("Pred_", "")) for c in tr.columns]
        fig = px.line(tr, markers=True, color_discrete_map=COLORS,
                      labels={"value": "kWh", "timestamp": "", "variable": "Machine"},
                      title=f"Energy per machine ({pick.lower()}, kWh)")
        fig.update_layout(hovermode="x unified", legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.caption("Add a timestamp column to see consumption trends over time.")

    st.subheader("Machine-wise consumption")
    st.dataframe(summary, use_container_width=True, hide_index=True, column_config={
        "Energy (kWh)": st.column_config.NumberColumn(format="%.2f"),
        "Cost (₹)": st.column_config.NumberColumn(format="₹%.0f"),
        "Percentage (%)": st.column_config.ProgressColumn(
            format="%.1f%%", min_value=0, max_value=100)})

    st.subheader("Insights")
    msg = [f"**{top['Machine']}** uses the most energy: {top['Energy (kWh)']:.1f} kWh "
           f"({top['Percentage (%)']:.1f}% of the total)."]
    if has_time:
        hourly = view.groupby(view["timestamp"].dt.hour)[AGG].mean()
        msg.append(f"Demand is highest around **{hourly.idxmax():02d}:00** "
                   f"(avg {hourly.max():.1f} kW) and lowest around "
                   f"**{hourly.idxmin():02d}:00** ({hourly.min():.1f} kW).")
    msg.append(f"Peak demand of **{pk[AGG]:.1f} kW** is "
               f"{pk[AGG] / view[AGG].mean():.1f}× the average load.")
    for m in msg:
        st.markdown(f"- {m}")

    d1_, d2_ = st.columns(2)
    d1_.download_button("⬇️ Download summary", summary.to_csv(index=False).encode(),
                        "machine_summary.csv", "text/csv")
    d2_.download_button("⬇️ Download predictions", view.to_csv(index=False).encode(),
                        "machine_predictions.csv", "text/csv")

# ------------------------------------------------------------- time series
with tabs[1]:
    res = "Raw"
    if has_time:
        res = st.radio("Resolution", ["Raw", "Hourly", "Daily"], horizontal=True)
    style = st.radio("Chart style", ["Lines", "Stacked area"], horizontal=True)
    cols = [AGG] + [f"Pred_{m}" for m in MACHINES]
    ts = view.set_index("timestamp")[cols] if has_time else view[cols]
    if res != "Raw":
        ts = ts.resample("h" if res == "Hourly" else "D").mean()
    fig = go.Figure()
    for m in MACHINES:
        if style == "Lines":
            fig.add_trace(go.Scatter(x=ts.index, y=ts[f"Pred_{m}"], name=label(m),
                                     line=dict(color=COLORS[label(m)], width=1.6),
                                     mode="lines"))
        else:
            fig.add_trace(go.Scatter(x=ts.index, y=ts[f"Pred_{m}"], name=label(m),
                                     stackgroup="one", line=dict(width=0.5),
                                     fillcolor=COLORS[label(m)], mode="lines"))
    fig.add_trace(go.Scatter(x=ts.index, y=ts[AGG], name="Aggregate",
                             line=dict(color="black", width=1.2)))
    fig.update_layout(title="Estimated machine power vs aggregate",
                      yaxis_title="kW", height=480, hovermode="x unified",
                      legend=dict(orientation="h", y=-0.2))
    fig.update_xaxes(rangeslider_visible=has_time)
    st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------- machine details
with tabs[2]:
    m = st.selectbox("Machine", MACHINES, format_func=label)
    p = view[f"Pred_{m}"]
    on = (p > 0.1 * max(p.max(), 1e-9)).mean()
    c = st.columns(4)
    c[0].metric("Energy", f"{p.sum() * interval_h:,.1f} kWh")
    c[1].metric("Average power", f"{p.mean():.2f} kW")
    c[2].metric("Peak power", f"{p.max():.2f} kW")
    c[3].metric("Estimated running time", f"{on * len(p) * interval_h:,.1f} h",
                f"{on * 100:.0f}% of period", delta_color="off")
    a, b = st.columns(2)
    if has_time:
        h = view.groupby(view["timestamp"].dt.hour)[f"Pred_{m}"].mean().reset_index()
        h.columns = ["Hour", "kW"]
        fig = px.bar(h, x="Hour", y="kW", title="Average power by hour of day",
                     color_discrete_sequence=[COLORS[label(m)]])
        a.plotly_chart(fig, use_container_width=True)
    ldc = np.sort(p.values)[::-1]
    fig = px.line(x=np.linspace(0, 100, len(ldc)), y=ldc,
                  labels={"x": "% of time", "y": "kW"}, title="Load duration curve",
                  color_discrete_sequence=[COLORS[label(m)]])
    b.plotly_chart(fig, use_container_width=True)
    if has_time:
        hm = (view.assign(Day=view["timestamp"].dt.date,
                          Hour=view["timestamp"].dt.hour)
              .pivot_table(index="Day", columns="Hour", values=f"Pred_{m}",
                           aggfunc="mean"))
        hm.index = hm.index.astype(str)
        fig = px.imshow(hm, aspect="auto", color_continuous_scale="YlOrRd",
                        labels=dict(color="kW"),
                        title="Power by day and hour (darker = higher)")
        st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------------------------ accuracy
with tabs[3]:
    if not has_actual:
        st.info("This file has no actual machine columns, so accuracy can't be shown.")
    else:
        ev = result.iloc[bundle["test_start_index"]:] if is_sample else result
        if is_sample:
            st.caption("Held-out test period only (last 20% of the data, unseen "
                       "during training).")
        rows = [{"Machine": label(mm),
                 "MAE": mean_absolute_error(ev[mm], ev[f"Pred_{mm}"]),
                 "RMSE": float(np.sqrt(mean_squared_error(ev[mm], ev[f"Pred_{mm}"]))),
                 "R²": r2_score(ev[mm], ev[f"Pred_{mm}"])} for mm in MACHINES]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True,
                     column_config={c_: st.column_config.NumberColumn(format="%.3f")
                                    for c_ in ["MAE", "RMSE", "R²"]})
        m = st.selectbox("Machine ", MACHINES, format_func=label)
        n = st.slider("Points to plot", 50, len(ev), min(288, len(ev)))
        seg = ev.iloc[:n]
        x = seg["timestamp"] if has_time else seg.index
        a, b = st.columns([3, 2])
        fig = go.Figure([go.Scatter(x=x, y=seg[m], name="Actual"),
                         go.Scatter(x=x, y=seg[f"Pred_{m}"], name="Predicted",
                                    line=dict(dash="dash"))])
        fig.update_layout(title="Actual vs predicted", yaxis_title="kW")
        a.plotly_chart(fig, use_container_width=True)
        fig = px.scatter(ev, x=m, y=f"Pred_{m}", opacity=0.5,
                         labels={m: "Actual kW", f"Pred_{m}": "Predicted kW"},
                         title="Actual vs predicted (scatter)")
        top_ = float(ev[m].max())
        fig.add_shape(type="line", x0=0, y0=0, x1=top_, y1=top_,
                      line=dict(color="red", dash="dash"))
        b.plotly_chart(fig, use_container_width=True)

# -------------------------------------------------------------------- models
with tabs[4]:
    f = RESULTS_DIR / "model_comparison.csv"
    if f.exists():
        comp = pd.read_csv(f)
        st.success(f"Model in use: **{bundle['name']}** (lowest RMSE on the test set)")
        st.dataframe(comp, use_container_width=True, hide_index=True,
                     column_config={c_: st.column_config.NumberColumn(format="%.4f")
                                    for c_ in ["MAE", "RMSE", "R2"]})
        fig = px.bar(comp.melt("Model", ["MAE", "RMSE"]), x="Model", y="value",
                     color="variable", barmode="group",
                     title="Error by model (lower is better)")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Run `python src/train_model.py` to generate the comparison.")
    if (RESULTS_DIR / "feature_importance.png").exists():
        st.image(str(RESULTS_DIR / "feature_importance.png"), width=560)