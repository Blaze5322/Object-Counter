"""
dashboard/streamlit_app.py - Real-Time Object Counter Dashboard.

Run with:
    streamlit run dashboard/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Make sure project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import LOG_FILE

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Object Counter Dashboard",
    page_icon="🎯",
    layout="wide",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Space+Grotesk:wght@400;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Space Grotesk', sans-serif;
    }
    .metric-card {
        background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
        border: 1px solid #00ff88;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        text-align: center;
        color: white;
    }
    .metric-card h1 {
        font-size: 2.8rem;
        color: #00ff88;
        margin: 0;
        font-family: 'JetBrains Mono', monospace;
    }
    .metric-card p {
        font-size: 0.9rem;
        color: #aaa;
        margin: 0.2rem 0 0 0;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .stDataFrame { border-radius: 8px; overflow: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Header ─────────────────────────────────────────────────────────────────
st.markdown("# 🎯 Real-Time Object Counter")
st.markdown("Live analytics from your detection session. Refresh to update.")
st.divider()


# ── Load data ──────────────────────────────────────────────────────────────
@st.cache_data(ttl=2)   # re-read every 2 seconds when user hits refresh
def load_data(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(
            columns=["timestamp", "class_name", "frame_count", "session_max"]
        )
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df = df[df["class_name"] != "none"]   # drop empty-frame sentinels
    return df


df = load_data(LOG_FILE)

if df.empty:
    st.info(
        "📭 No data yet. Start the detector first:\n\n"
        "```bash\npython app/main.py\n```",
        icon="ℹ️",
    )
    st.stop()

# ── Sidebar filters ────────────────────────────────────────────────────────
st.sidebar.header("Filters")

all_classes = sorted(df["class_name"].unique().tolist())
selected_classes = st.sidebar.multiselect(
    "Object classes",
    options=all_classes,
    default=all_classes,
)

if not selected_classes:
    st.warning("Select at least one class in the sidebar.")
    st.stop()

time_range = st.sidebar.slider(
    "Show last N minutes",
    min_value=1,
    max_value=60,
    value=10,
    step=1,
)

# ── Filter ─────────────────────────────────────────────────────────────────
cutoff = df["timestamp"].max() - pd.Timedelta(minutes=time_range)
fdf = df[(df["class_name"].isin(selected_classes)) & (df["timestamp"] >= cutoff)]

# ── KPI cards ──────────────────────────────────────────────────────────────
st.subheader("Session Summary")
cols = st.columns(min(len(selected_classes), 4))

for i, cls in enumerate(selected_classes[:4]):
    sub = fdf[fdf["class_name"] == cls]
    peak = int(sub["session_max"].max()) if not sub.empty else 0
    with cols[i]:
        st.markdown(
            f"""
            <div class="metric-card">
                <h1>{peak}</h1>
                <p>{cls} (peak)</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown("<br>", unsafe_allow_html=True)

# ── Line chart ─────────────────────────────────────────────────────────────
st.subheader("Count Over Time")

pivot = (
    fdf.groupby(["timestamp", "class_name"])["frame_count"]
    .max()
    .reset_index()
    .pivot(index="timestamp", columns="class_name", values="frame_count")
    .fillna(0)
)

st.line_chart(pivot, use_container_width=True)

# ── Bar chart - total detections per class ────────────────────────────────
st.subheader("Total Detections Per Class")
totals = fdf.groupby("class_name")["frame_count"].sum().sort_values(ascending=False)
st.bar_chart(totals, use_container_width=True)

# ── Raw data table ─────────────────────────────────────────────────────────
with st.expander("📄 Raw Log Data", expanded=False):
    st.dataframe(
        fdf.sort_values("timestamp", ascending=False).reset_index(drop=True),
        use_container_width=True,
        height=300,
    )
    csv_bytes = fdf.to_csv(index=False).encode()
    st.download_button(
        "⬇️ Download filtered CSV",
        data=csv_bytes,
        file_name="filtered_counts.csv",
        mime="text/csv",
    )

# ── Footer ─────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    f"Log file: `{LOG_FILE}` · "
    f"{len(df):,} total rows · "
    f"Last entry: {df['timestamp'].max()}"
)
