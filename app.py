import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from plotly.subplots import make_subplots
from src.extract_txt import extract_metadata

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

fig.update_layout(
    height=700,
    hovermode="x unified",
    dragmode="zoom"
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
fig.update_xaxes(range=[0, 10])  # initial view: 0-10 s (axes are shared; zoom/pan still works)


st.plotly_chart(fig, use_container_width=True)
