import numpy as np
import streamlit as st
from scipy.signal import welch, detrend
import plotly.express as px
import plotly.graph_objects as go

from plotly.subplots import make_subplots
from src.extract_txt import extract_metadata
from src.convert_voltage import convert_force_voltage
from src.select_points import extract_p3_p4

st.set_page_config(page_title="FC Data Viewer", layout="wide")
st.title("Force Calcium Data Viewer")

# --- File upload ---
st.header("Upload data")
uploaded_file = st.file_uploader("Choose a raw .txt file")

if uploaded_file is None:
    st.info("Upload a file to get started.")
    st.stop()

raw_text = uploaded_file.getvalue().decode("utf-8", errors="replace")

st.success(f"Loaded **{uploaded_file.name}** ({len(raw_text.splitlines())} lines)")
df, scale, offset = extract_metadata(uploaded_file)
df["Time_s"] = df["Time_ms"] / 1000

df["Force"] = convert_force_voltage(df["Force"], scale, offset)

fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.04,
    subplot_titles=("Force", "Length")
)

fig.add_trace(
    go.Scatter(
        x=df["Time_s"],
        y=df["Force"],
        mode="lines",
        name="Force"
    ),
    row=1, col=1
)

fig.add_trace(
    go.Scatter(
        x=df["Time_s"],
        y=df["Lout"],
        mode="lines",
        name="Length"
    ),
    row=2, col=1
)

# --- p1-p4 force levels for each averaging window ---
WINDOW_STYLES = {50: ("dash", "#d95f02"), 500: ("dot", "#7570b3")}
for window, (dash, color) in WINDOW_STYLES.items():
    points = extract_p3_p4(df["Time_ms"], df["Force"], df["Lout"], window=window)
    for name in ("p1", "p2", "p3", "p4"):
        pt = points[name]
        fig.add_trace(
            go.Scatter(
                x=[pt["start_time_ms"] / 1000, pt["end_time_ms"] / 1000],
                y=[pt["value"], pt["value"]],
                mode="lines+text",
                line=dict(color=color, dash=dash, width=3),
                text=[f"{name} (w={window}): {pt['value']:.5g}", ""],
                textposition="top right",
                name=f"{name} (w={window})",
                hovertemplate=f"{name} (w={window}): %{{y:.5g}}<extra></extra>",
            ),
            row=1, col=1,
        )


zoom_presets = {
    "1-2 Scope Zoom": (0, 1.1),
    "3-4 Scope Zoom": (9, 10.1),
    "1-2 Zoom": (0, 0.2),
    "3-4 Zoom": (9.98, 10.1)
}

buttons = []

for label, (start, end) in zoom_presets.items():
    force = df.loc[df["Time_s"].between(start, end), "Force"]

    buttons.append(
        dict(
            label=label,
            method="relayout",
            args=[{
                "xaxis.range": [start, end],
                "yaxis.range": [force.min(), force.max()]
            }]
        )
    )

fig.update_layout(
    height=700,
    hovermode="x unified",
    dragmode="zoom",
    margin=dict(t=100),
    updatemenus=[
        dict(
            type="buttons",
            direction="right",
            buttons=buttons,
            x=0,
            y=1.15,
            xanchor="left",
            yanchor="top"
        )
    ]
)

fig.update_xaxes(
    matches="x",
    showspikes=True,
    spikemode="across",
    spikesnap="cursor"
)

fig.update_yaxes(title_text="Force", row=1, col=1)
fig.update_yaxes(title_text="Length", row=2, col=1)
fig.update_xaxes(title_text="Time (s)", row=2, col=1)
fig.update_xaxes(range=[0,12])  # initial view: 0-10 s (axes are shared; zoom/pan still works)


st.plotly_chart(fig, use_container_width=True)

# --- Power spectral density of the force trace ---
st.header("Spectrum")
signal_choice = st.radio("Signal", ["Force", "Length"], horizontal=True)
signal = df[signal_choice].to_numpy(dtype=float)
time_s = df["Time_s"].to_numpy(dtype=float)

if len(signal) < 8:
    st.warning("Not enough samples to compute a spectrum.")
else:
    fs = 1 / np.mean(np.diff(time_s))  # assumes uniform sampling
    start_1, end_1 = 0.5, 2.0
    start_2, end_2 = 8.5, 10.0

    segments = {
        f"{start_1}-{end_1} s": (time_s >= start_1) & (time_s <= end_1),
        f"{start_2}-{end_2} s": (time_s >= start_2) & (time_s <= end_2),
    }
    colors = ["#1b9e77", "#d95f02"]

    spec_fig = go.Figure()
    for (label, mask), color in zip(segments.items(), colors):
        seg = signal[mask]
        if len(seg) < 8:
            continue
        freq, psd = welch(detrend(seg), fs=fs, nperseg=min(2048, len(seg)))
        spec_fig.add_trace(
            go.Scatter(x=freq, y=psd, mode="lines", name=f"{label} ({len(seg)} pts)",
                       line=dict(color=color))
        )

    spec_fig.update_layout(height=400, hovermode="x unified")
    spec_fig.update_xaxes(title_text="Frequency (Hz)")
    spec_fig.update_yaxes(title_text=f"Power spectral density ({signal_choice}²/Hz)", type="linear", tickformat = ".1e")
    spec_fig.update_xaxes(range=[0, 600])
    st.caption(f"Sampling rate ≈ {fs:.5g} Hz (Welch, Hann window, linear detrend)")
    st.plotly_chart(spec_fig, use_container_width=True)
