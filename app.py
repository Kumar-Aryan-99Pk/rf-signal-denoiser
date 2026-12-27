import os
import json
import numpy as np
import pandas as pd
import torch
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from models import (
    FAMILY_NAMES,
    NUM_CLASSES,
    RADIOML_CLASSES,
    STUDY_B_REGISTRY,
    load_study_b_checkpoint,
    run_study_b_live,
)
from rf_utils import (
    DURATION_MS,
    FAMILY_HEX,
    FRAME_LEN,
    audio_to_wav_bytes,
    compute_metrics,
    compute_stft,
    compute_study_a_stft_maps,
    generate_narrowband_frame,
    inject_awgn,
    load_wav_bytes,
    mask_to_rgb,
    run_study_b_simulation,
    study_a_gate_and_prediction,
    to_db,
    voice_over_rf_pipeline,
)

# ==============================================================================
# DESIGN TOKENS: DEEP SLATE DARK & MUTED ENGINEERING BLUE (NO NEON)
# ==============================================================================

PALETTE = {
    "bg": "#070A10",
    "sidebar_bg": "#0A0E16",
    "surface": "#0D121C",
    "surface_alt": "#131A26",
    "plot_bg": "#06090F",
    "border": "#1C2536",
    "border_strong": "#2A364D",
    "text": "#E6ECF2",
    "text_secondary": "#8E9BB0",
    "text_muted": "#616F85",
    "accent": "#5B9BD5",
    "accent_soft": "#7EB2E2",
    "accent_deep": "#355F8A",
    "accent_tint": "rgba(91, 155, 213, 0.10)",
    "green": "#4EA07D",
    "amber": "#C79A52",
    "lavender": "#8A86BA",
    "danger": "#C75C5C",
    "neutral_line": "#6C7A91",
}

st.set_page_config(
    page_title="Cognitive RF Workbench | CV_MuSeRFNet",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

    :root {{
        --bg: {PALETTE["bg"]};
        --sidebar-bg: {PALETTE["sidebar_bg"]};
        --surface: {PALETTE["surface"]};
        --surface-alt: {PALETTE["surface_alt"]};
        --border: {PALETTE["border"]};
        --border-strong: {PALETTE["border_strong"]};
        --text: {PALETTE["text"]};
        --text-sec: {PALETTE["text_secondary"]};
        --text-muted: {PALETTE["text_muted"]};
        --accent: {PALETTE["accent"]};
        --accent-soft: {PALETTE["accent_soft"]};
        --accent-tint: {PALETTE["accent_tint"]};
        --green: {PALETTE["green"]};
        --amber: {PALETTE["amber"]};
    }}

    html, body, [class*="css"], .stApp, button, input, select, textarea,
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stWidgetLabel"] p {{
        font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        color: var(--text);
        -webkit-font-smoothing: antialiased;
    }}

    code, pre, kbd, samp {{
        font-family: 'IBM Plex Mono', ui-monospace, SFMono-Regular, monospace;
    }}

    /* Chrome & Canvas */
    [data-testid="stDecoration"] {{
        display: none;
    }}
    [data-testid="stHeader"] {{
        background: var(--bg);
        border-bottom: 1px solid var(--border);
    }}
    [data-testid="stAppViewContainer"] {{
        background: var(--bg);
    }}
    .block-container {{
        padding-top: 2.25rem;
        padding-bottom: 2.75rem;
        max-width: 1440px;
    }}

    /* Sidebar */
    [data-testid="stSidebar"] {{
        background-color: var(--sidebar-bg);
        border-right: 1px solid var(--border);
    }}
    [data-testid="stSidebar"] .block-container {{
        padding-top: 1.5rem;
    }}
    .sidebar-heading {{
        font-size: 0.69rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.09em;
        color: var(--text-muted);
        margin: 1.35rem 0 0.6rem 0;
    }}
    .sidebar-heading:first-child {{
        margin-top: 0;
    }}
    .sidebar-status {{
        background: var(--surface);
        border: 1px solid var(--border);
        border-left: 2px solid var(--accent);
        border-radius: 4px;
        padding: 0.65rem 0.78rem;
        font-size: 0.80rem;
        line-height: 1.48;
        color: var(--text-sec);
    }}
    .sidebar-status strong {{
        color: var(--text);
        font-weight: 600;
        display: block;
        margin-bottom: 0.15rem;
    }}
    .ckpt-row {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0.36rem 0;
        border-bottom: 1px solid #151C29;
        font-size: 0.76rem;
    }}
    .ckpt-row:last-child {{
        border-bottom: none;
    }}
    .ckpt-name {{
        color: var(--text);
        font-weight: 500;
        display: flex;
        align-items: center;
        gap: 0.45rem;
    }}
    .ckpt-file {{
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.68rem;
        color: var(--text-muted);
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
        max-width: 165px;
    }}
    .dot {{
        width: 6px;
        height: 6px;
        border-radius: 50%;
        display: inline-block;
        flex-shrink: 0;
    }}
    .dot-live {{ background: var(--green); }}
    .dot-sim {{ background: var(--amber); }}

    /* Top Header Bar */
    .workbench-header {{
        display: flex;
        justify-content: space-between;
        align-items: flex-end;
        flex-wrap: wrap;
        gap: 1rem;
        padding-bottom: 1.05rem;
        margin-bottom: 1.25rem;
        border-bottom: 1px solid var(--border);
    }}
    .workbench-title {{
        font-size: 1.38rem;
        font-weight: 600;
        letter-spacing: -0.015em;
        color: var(--text);
        margin: 0;
        line-height: 1.25;
    }}
    .workbench-sub {{
        font-size: 0.83rem;
        color: var(--text-sec);
        margin: 0.3rem 0 0 0;
    }}
    .meta-strip {{
        display: flex;
        gap: 0.55rem;
        flex-wrap: wrap;
        align-items: center;
    }}
    .meta-tag {{
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.71rem;
        font-weight: 500;
        padding: 0.30rem 0.62rem;
        border-radius: 4px;
        background: var(--surface);
        border: 1px solid var(--border);
        color: var(--text-sec);
        display: inline-flex;
        align-items: center;
        gap: 0.42rem;
    }}
    .meta-tag-accent {{
        border-color: rgba(91, 155, 213, 0.38);
        background: var(--accent-tint);
        color: var(--accent-soft);
    }}
    .meta-tag-live {{
        border-color: rgba(78, 160, 125, 0.38);
        background: rgba(78, 160, 125, 0.10);
        color: #7AC0A1;
    }}

    /* Spacious Underlined Navigation Tabs */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 2.25rem;
        background: transparent;
        border-bottom: 1px solid var(--border);
        padding: 0 0.25rem;
        margin-bottom: 1.55rem;
        overflow-x: auto;
        scrollbar-width: none;
    }}
    .stTabs [data-baseweb="tab"] {{
        background: transparent !important;
        border: none !important;
        border-radius: 0 !important;
        padding: 0.72rem 0.65rem 0.88rem 0.65rem !important;
        margin: 0 !important;
        height: auto !important;
        color: var(--text-sec);
        white-space: nowrap;
        transition: color 0.15s ease;
    }}
    .stTabs [data-baseweb="tab"] p {{
        font-family: 'IBM Plex Sans', sans-serif !important;
        font-size: 0.875rem !important;
        font-weight: 500 !important;
        letter-spacing: 0.01em;
        margin: 0 !important;
        color: inherit !important;
    }}
    .stTabs [data-baseweb="tab"]:hover {{
        color: var(--text);
    }}
    .stTabs [aria-selected="true"] {{
        color: var(--text) !important;
    }}
    .stTabs [aria-selected="true"] p {{
        font-weight: 600 !important;
        color: var(--text) !important;
    }}
    .stTabs [data-baseweb="tab-highlight"] {{
        background-color: var(--accent) !important;
        height: 2px !important;
    }}
    .stTabs [data-baseweb="tab-border"] {{
        display: none;
    }}

    /* Section Headings Inside Tabs */
    .tab-header {{
        margin-bottom: 1.1rem;
    }}
    .tab-title {{
        font-size: 1.03rem;
        font-weight: 600;
        color: var(--text);
        margin: 0;
        letter-spacing: -0.01em;
    }}
    .tab-desc {{
        font-size: 0.84rem;
        color: var(--text-sec);
        margin: 0.3rem 0 0 0;
        line-height: 1.52;
    }}
    .tab-desc code {{
        font-size: 0.78rem;
        background: var(--surface-alt);
        color: var(--accent-soft);
        padding: 0.1rem 0.35rem;
        border-radius: 3px;
    }}

    /* Native Streamlit Bordered Containers */
    [data-testid="stVerticalBlockBorderWrapper"] {{
        background: var(--surface);
        border: 1px solid var(--border) !important;
        border-radius: 6px !important;
        padding: 1rem 1.1rem !important;
    }}

    /* KPI Readout Tiles */
    .kpi-card {{
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 6px;
        padding: 0.80rem 0.95rem;
    }}
    .kpi-label {{
        font-size: 0.68rem;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: var(--text-muted);
        font-weight: 600;
    }}
    .kpi-value {{
        font-family: 'IBM Plex Mono', monospace;
        font-variant-numeric: tabular-nums;
        font-size: 1.30rem;
        font-weight: 600;
        color: var(--text);
        margin-top: 0.24rem;
        line-height: 1.2;
    }}
    .kpi-sub {{
        font-size: 0.73rem;
        color: var(--text-sec);
        margin-top: 0.22rem;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }}

    /* Emitter Class Swatches & Probability Tiles */
    .legend-bar {{
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.55rem;
        margin: 0.45rem 0 0.8rem 0;
    }}
    .swatch-chip {{
        display: inline-flex;
        align-items: center;
        gap: 0.42rem;
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 4px;
        padding: 0.24rem 0.58rem;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.71rem;
        color: var(--text);
    }}
    .swatch-box {{
        width: 8px;
        height: 8px;
        border-radius: 2px;
        display: inline-block;
    }}
    .legend-note {{
        font-size: 0.75rem;
        color: var(--text-muted);
        margin-left: 0.25rem;
    }}
    .prob-tile {{
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 5px;
        padding: 0.58rem 0.78rem;
    }}
    .prob-head {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.70rem;
        color: var(--text-sec);
    }}
    .prob-val {{
        font-family: 'IBM Plex Mono', monospace;
        font-variant-numeric: tabular-nums;
        font-size: 1.12rem;
        font-weight: 600;
        color: var(--text);
        margin-top: 0.2rem;
    }}

    /* Audio Slot Labels */
    .audio-label {{
        font-size: 0.74rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: var(--text-sec);
        margin-bottom: 0.35rem;
    }}

    /* Technical Notes Panel */
    .arch-panel {{
        background: var(--surface);
        border: 1px solid var(--border);
        border-left: 2px solid var(--accent);
        border-radius: 6px;
        padding: 1.05rem 1.25rem;
        margin-top: 0.55rem;
    }}
    .arch-panel-title {{
        font-size: 0.86rem;
        font-weight: 600;
        color: var(--text);
        margin-bottom: 0.55rem;
    }}
    .arch-panel ul {{
        margin: 0;
        padding-left: 1.15rem;
        color: var(--text-sec);
        font-size: 0.84rem;
        line-height: 1.62;
    }}
    .arch-panel li {{
        margin-bottom: 0.32rem;
    }}
    .arch-panel b {{
        color: var(--text);
        font-weight: 600;
    }}
    .arch-panel code {{
        font-size: 0.77rem;
        background: var(--surface-alt);
        color: var(--accent-soft);
        padding: 0.08rem 0.32rem;
        border-radius: 3px;
    }}

    /* Buttons */
    .stButton > button, .stDownloadButton > button {{
        background-color: var(--surface-alt);
        color: var(--text);
        border: 1px solid var(--border-strong);
        border-radius: 5px;
        font-size: 0.80rem;
        font-weight: 500;
        padding: 0.44rem 0.78rem;
        transition: border-color 0.15s ease, background-color 0.15s ease;
    }}
    .stButton > button:hover, .stDownloadButton > button:hover {{
        background-color: #182334;
        border-color: var(--accent);
        color: var(--text);
    }}
    .stButton > button:focus, .stDownloadButton > button:focus {{
        box-shadow: none !important;
        border-color: var(--accent) !important;
    }}

    /* Dataframes */
    [data-testid="stDataFrame"] {{
        border: 1px solid var(--border);
        border-radius: 6px;
        overflow: hidden;
    }}

    hr {{
        border-color: var(--border) !important;
    }}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
CKPT_DIR = os.path.join(BASE_DIR, "checkpoints")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Initialize preset-controlled session keys once to avoid default/state conflicts
st.session_state.setdefault("voice_snr_slider", -5)
st.session_state.setdefault("voice_mod_radio", "FM")
st.session_state.setdefault("voice_burst_toggle", True)
st.session_state.setdefault("arena_sel_a", "M3: CV-CGELU (Log-SNR)")
st.session_state.setdefault("arena_sel_b", "M6: CV_MuSeRFNet (Hybrid)")
st.session_state.setdefault("arena_snr_sl", -10)
st.session_state.setdefault("arena_null_tg", False)


# ==============================================================================
# CACHED LOADERS
# ==============================================================================

@st.cache_data
def load_demo_samples():
    path = os.path.join(ASSETS_DIR, "demo_samples.npz")
    data = np.load(path, allow_pickle=True)
    return data["iq_clean"], data["y_mask"], [str(x) for x in data["names"]]


@st.cache_data
def load_benchmark_assets():
    df_bench = pd.read_csv(os.path.join(ASSETS_DIR, "table_4c_master_6model_benchmark.csv"))
    df_cm_m6 = pd.read_csv(os.path.join(ASSETS_DIR, "table_cvmuserfnet_pixel_cm_10db.csv"), index_col=0)
    with open(os.path.join(ASSETS_DIR, "history_cv_muserfnet_4cls_13k.json"), "r", encoding="utf-8") as f:
        hist_m6 = pd.DataFrame(json.load(f))
    return df_bench, df_cm_m6, hist_m6


@st.cache_resource
def get_study_b_model(model_label: str):
    return load_study_b_checkpoint(model_label, CKPT_DIR, DEVICE)


def run_study_b_inference(
    model_label: str,
    x_noisy: np.ndarray,
    x_clean: np.ndarray | None,
    y_mask: np.ndarray | None,
    snr_db: float,
    pure_noise: bool = False,
    seed: int = 42,
):
    model, is_live, _ = get_study_b_model(model_label)
    if is_live and model is not None:
        out, lat_ms = run_study_b_live(model, x_noisy, DEVICE)
        return out, lat_ms, True
    out, lat_ms = run_study_b_simulation(
        model_label, x_noisy, x_clean, y_mask, snr_db=snr_db, pure_noise=pure_noise, seed=seed
    )
    return out, lat_ms, False


# ==============================================================================
# UI HELPERS & PLOTLY STYLING
# ==============================================================================

def kpi_html(label: str, value: str, sub: str = "", accent: str = PALETTE["text_secondary"]) -> str:
    return f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-sub" style="color:{accent};">{sub}</div>
    </div>
    """


def tab_header_html(title: str, desc: str) -> str:
    return f"""
    <div class="tab-header">
        <div class="tab-title">{title}</div>
        <div class="tab-desc">{desc}</div>
    </div>
    """


def render_family_legend():
    chips = "".join(
        f'<span class="swatch-chip">'
        f'<span class="swatch-box" style="background:{hex_c};"></span>{name}'
        f'</span>'
        for name, hex_c in zip(FAMILY_NAMES, FAMILY_HEX)
    )
    st.markdown(
        f'<div class="legend-bar">{chips}'
        f'<span class="legend-note">Additive RGB blending indicates co-channel overlap</span>'
        f'</div>',
        unsafe_allow_html=True,
    )


def apply_chart_theme(fig: go.Figure, title: str, height: int = 310, margin: dict | None = None) -> go.Figure:
    fig.update_layout(
        title=dict(
            text=title,
            x=0.01,
            xanchor="left",
            font=dict(size=12.5, color=PALETTE["text"], family="IBM Plex Sans, sans-serif"),
        ),
        font=dict(family="IBM Plex Sans, sans-serif", size=11, color=PALETTE["text_secondary"]),
        paper_bgcolor=PALETTE["surface"],
        plot_bgcolor=PALETTE["plot_bg"],
        height=height,
        margin=margin or dict(l=50, r=18, t=38, b=42),
        hoverlabel=dict(
            bgcolor=PALETTE["surface_alt"],
            bordercolor=PALETTE["border_strong"],
            font=dict(family="IBM Plex Mono, monospace", size=11, color=PALETTE["text"]),
        ),
    )
    fig.update_xaxes(
        gridcolor="#161E2D",
        zerolinecolor="#243045",
        linecolor=PALETTE["border"],
        tickfont=dict(family="IBM Plex Mono, monospace", size=10, color=PALETTE["text_secondary"]),
    )
    fig.update_yaxes(
        gridcolor="#161E2D",
        zerolinecolor="#243045",
        linecolor=PALETTE["border"],
        tickfont=dict(family="IBM Plex Mono, monospace", size=10, color=PALETTE["text_secondary"]),
    )
    return fig


def make_stft_figure(spec_db: np.ndarray, title: str, zmin: float, zmax: float, height: int = 310) -> go.Figure:
    t_axis = np.linspace(0.0, DURATION_MS, spec_db.shape[1])
    f_axis = np.linspace(-5.0, 5.0, spec_db.shape[0])
    fig = go.Figure(
        data=go.Heatmap(
            z=spec_db,
            x=t_axis,
            y=f_axis,
            colorscale="Viridis",
            zmin=zmin,
            zmax=zmax,
            colorbar=dict(
                title=dict(text="dB", font=dict(size=10, color=PALETTE["text_secondary"])),
                thickness=10,
                len=0.86,
                outlinewidth=0,
                tickfont=dict(family="IBM Plex Mono, monospace", size=9.5, color=PALETTE["text_secondary"]),
            ),
            hovertemplate="Time: %{x:.3f} ms<br>Freq: %{y:+.2f} MHz<br>Power: %{z:.1f} dB<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="Time (ms)", showgrid=False)
    fig.update_yaxes(title_text="Baseband Freq (MHz)", showgrid=False)
    return apply_chart_theme(fig, title, height=height)


def make_mask_figure(mask_4ch: np.ndarray, title: str, height: int = 310) -> go.Figure:
    rgb_img = mask_to_rgb(mask_4ch)
    rgb_disp = np.flipud(rgb_img)
    fig = go.Figure(go.Image(z=rgb_disp))
    fig.update_xaxes(
        title_text="Time (ms)",
        tickmode="array",
        tickvals=[0, 32, 64, 96, 128],
        ticktext=["0.00", "0.41", "0.82", "1.23", "1.64"],
        showgrid=False,
    )
    fig.update_yaxes(
        title_text="Baseband Freq (MHz)",
        tickmode="array",
        tickvals=[0, 64, 128, 192, 255],
        ticktext=["+5.0", "+2.5", "0.0", "-2.5", "-5.0"],
        showgrid=False,
    )
    return apply_chart_theme(fig, title, height=height)


# ==============================================================================
# SIDEBAR: RUNTIME STATUS, PRESETS & CHECKPOINT REGISTRY
# ==============================================================================

iq_samples, mask_samples, sample_names = load_demo_samples()
df_bench, df_cm_m6, hist_m6 = load_benchmark_assets()

loaded_ckpts = [
    lbl for lbl in STUDY_B_REGISTRY if os.path.isfile(os.path.join(CKPT_DIR, STUDY_B_REGISTRY[lbl]["ckpt"]))
]
n_live = len(loaded_ckpts)

with st.sidebar:
    st.markdown('<div class="sidebar-heading">Runtime Status</div>', unsafe_allow_html=True)
    if n_live > 0:
        st.markdown(
            f'<div class="sidebar-status" style="border-left-color:{PALETTE["green"]};">'
            f'<strong>Live PyTorch Inference ({n_live}/6)</strong>'
            f'Checkpoints active on {DEVICE.type.upper()}.</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="sidebar-status">'
            '<strong>Calibrated Preview Mode</strong>'
            'Place <code>.pt</code> weights in <code>checkpoints/</code> to run live model inference.</div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="sidebar-heading">Demo Presets</div>', unsafe_allow_html=True)

    if st.button("Preset 1: RF Voice (-5 dB FM)", use_container_width=True):
        st.session_state["voice_snr_slider"] = -5
        st.session_state["voice_mod_radio"] = "FM"
        st.session_state["voice_burst_toggle"] = True
        st.toast("Preset 1 applied — open Voice-over-RF tab.")

    if st.button("Preset 2: Pure-Noise Null Test", use_container_width=True):
        st.session_state["arena_null_tg"] = True
        st.session_state["arena_sel_a"] = "M3: CV-CGELU (Log-SNR)"
        st.session_state["arena_sel_b"] = "M6: CV_MuSeRFNet (Hybrid)"
        st.toast("Preset 2 applied — open Model Arena tab.")

    if st.button("Preset 3: Deep-Noise Arena (-10 dB)", use_container_width=True):
        st.session_state["arena_null_tg"] = False
        st.session_state["arena_snr_sl"] = -10
        st.session_state["arena_sel_a"] = "M4: Real-GELU (Log-SNR)"
        st.session_state["arena_sel_b"] = "M6: CV_MuSeRFNet (Hybrid)"
        st.toast("Preset 3 applied — open Model Arena tab.")

    st.markdown('<div class="sidebar-heading">Checkpoint Registry</div>', unsafe_allow_html=True)
    rows_html = []
    for lbl, info in STUDY_B_REGISTRY.items():
        exists = os.path.isfile(os.path.join(CKPT_DIR, info["ckpt"]))
        dot_cls = "dot-live" if exists else "dot-sim"
        rows_html.append(
            f'<div class="ckpt-row">'
            f'<span class="ckpt-name"><span class="dot {dot_cls}"></span>{info["short"]}</span>'
            f'<span class="ckpt-file" title="{info["ckpt"]}">{info["ckpt"]}</span>'
            f'</div>'
        )
    st.markdown("".join(rows_html), unsafe_allow_html=True)

    st.markdown(
        f'<div style="margin-top:1.5rem;padding-top:0.85rem;border-top:1px solid {PALETTE["border"]};'
        f'font-size:0.72rem;color:{PALETTE["text_muted"]};">'
        f'Complex-Valued RF Deep Learning<br>IEEE Manuscript Companion Workbench</div>',
        unsafe_allow_html=True,
    )


# ==============================================================================
# TOP HEADER BAR
# ==============================================================================

mode_tag = (
    f'<span class="meta-tag meta-tag-live"><span class="dot dot-live"></span>LIVE WEIGHTS {n_live}/6</span>'
    if n_live > 0
    else '<span class="meta-tag meta-tag-accent"><span class="dot dot-sim"></span>PREVIEW MODE</span>'
)
dev_tag = f'<span class="meta-tag">DEVICE: {DEVICE.type.upper()}</span>'
model_tag = '<span class="meta-tag">CV_MuSeRFNet · 1.90M</span>'

st.markdown(
    f"""
    <div class="workbench-header">
        <div>
            <div class="workbench-title">Complex-Valued Cognitive RF Workbench</div>
            <div class="workbench-sub">
                Study A (RFFusionAMC on RadioML 2018.01A) &middot; Study B (CV_MuSeRFNet 6-Model Wideband Denoising, Segmentation &amp; Classification)
            </div>
        </div>
        <div class="meta-strip">{mode_tag}{dev_tag}{model_tag}</div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# WORKBENCH TABS
# ==============================================================================

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Voice-over-RF",
    "Wideband Spectrum",
    "Model Arena",
    "Narrowband AMC",
    "Benchmarks & Architecture",
])


# ------------------------------------------------------------------------------
# TAB 1: VOICE-OVER-RF AUDIO DENOISER
# ------------------------------------------------------------------------------
with tab1:
    st.markdown(
        tab_header_html(
            "End-to-End Voice-over-RF Transmission & Complex STFT Denoising",
            "Modulates baseband audio onto an FM or AM-DSB-WC carrier, injects wideband AWGN, applies "
            "<code>STFT &rarr; Denoise &rarr; ISTFT</code> through the selected wideband model, and demodulates both streams for A/B listening.",
        ),
        unsafe_allow_html=True,
    )

    c_ctrl, c_out = st.columns([1.0, 2.3], gap="large")
    with c_ctrl:
        with st.container(border=True):
            uploaded_wav = st.file_uploader(
                "Audio Clip (.wav, 1–3 s recommended)",
                type=["wav"],
                help="Leave empty to use the built-in formant speech clip (sample_voice_rf.wav).",
            )
            v_model = st.selectbox(
                "Wideband Denoiser",
                [k for k, v in STUDY_B_REGISTRY.items() if v["has_denoiser"]],
                index=0,
                key="voice_model_sel",
            )
            v_mod = st.radio(
                "Carrier Modulation",
                ["FM", "AM-DSB-WC"],
                horizontal=True,
                key="voice_mod_radio",
            )
            v_snr = st.slider(
                "Channel Input SNR (dB)",
                min_value=-12,
                max_value=15,
                step=1,
                key="voice_snr_slider",
            )
            v_burst = st.toggle(
                "Burst-Framed Packetization (50% duty cycle)",
                key="voice_burst_toggle",
                help="Frames audio packets into 50% duty-cycle bursts matching the Bursty 13k training distribution.",
            )
            v_seed = st.number_input("Noise Seed", min_value=0, max_value=9999, value=42, step=1, key="voice_seed")

    if uploaded_wav is not None:
        raw_wav = uploaded_wav.read()
        src_name = uploaded_wav.name
    else:
        with open(os.path.join(ASSETS_DIR, "sample_voice_rf.wav"), "rb") as f:
            raw_wav = f.read()
        src_name = "sample_voice_rf.wav"

    audio_arr, sr = load_wav_bytes(raw_wav, target_sr=8000, max_sec=2.5)
    live_m_v, is_live_v, _ = get_study_b_model(v_model)

    with st.spinner("Running RF modulation, AWGN channel, complex STFT denoising, and demodulation..."):
        v_res = voice_over_rf_pipeline(
            audio=audio_arr,
            sr=sr,
            mod_type=v_mod,
            snr_db=float(v_snr),
            burst_framed=v_burst,
            model_label=v_model,
            live_model=live_m_v if is_live_v else None,
            device=DEVICE,
            seed=int(v_seed),
        )

    with c_out:
        k1, k2, k3, k4 = st.columns(4)
        k1.markdown(kpi_html("Input RF SNR", f"{v_snr:+d} dB", f"{v_mod} · {src_name[:20]}"), unsafe_allow_html=True)
        k2.markdown(
            kpi_html("Denoising ΔSNR", f"{v_res['mean_dsnr']:+.2f} dB", f"{v_res['n_frames']} RF frames", PALETTE["green"]),
            unsafe_allow_html=True,
        )
        k3.markdown(
            kpi_html("Est. Output SNR", f"{v_snr + v_res['mean_dsnr']:+.2f} dB", "Complex STFT -> ISTFT", PALETTE["accent_soft"]),
            unsafe_allow_html=True,
        )
        k4.markdown(
            kpi_html(
                "Execution Mode",
                "LIVE" if is_live_v else "PREVIEW",
                STUDY_B_REGISTRY[v_model]["short"],
                PALETTE["green"] if is_live_v else PALETTE["amber"],
            ),
            unsafe_allow_html=True,
        )

        st.markdown("<div style='height:0.85rem;'></div>", unsafe_allow_html=True)
        ap1, ap2, ap3 = st.columns(3)
        with ap1:
            st.markdown('<div class="audio-label">1. Clean Reference</div>', unsafe_allow_html=True)
            st.audio(audio_to_wav_bytes(v_res["audio_clean"], sr), format="audio/wav")
        with ap2:
            st.markdown(f'<div class="audio-label">2. Noisy Demod ({v_snr:+d} dB)</div>', unsafe_allow_html=True)
            st.audio(audio_to_wav_bytes(v_res["audio_noisy"], sr), format="audio/wav")
        with ap3:
            st.markdown(
                f'<div class="audio-label" style="color:{PALETTE["accent_soft"]};">3. {STUDY_B_REGISTRY[v_model]["short"]} Denoised</div>',
                unsafe_allow_html=True,
            )
            clean_wav_out = audio_to_wav_bytes(v_res["audio_denoised"], sr)
            st.audio(clean_wav_out, format="audio/wav")
            st.download_button(
                "Download Denoised WAV",
                data=clean_wav_out,
                file_name=f"denoised_{v_mod.lower()}_{v_snr}dB.wav",
                mime="audio/wav",
                use_container_width=True,
            )

        st.markdown("<div style='height:0.45rem;'></div>", unsafe_allow_html=True)
        vis = v_res["vis"]
        clean_db = to_db(vis["x_clean"])
        zmin, zmax = float(np.percentile(clean_db, 5)), float(np.percentile(clean_db, 99.5))

        p1, p2, p3 = st.columns(3)
        with p1:
            st.plotly_chart(
                make_stft_figure(to_db(vis["x_noisy"]), f"Frame 1 Noisy STFT ({v_snr:+d} dB)", zmin, zmax, height=280),
                use_container_width=True,
            )
        with p2:
            st.plotly_chart(
                make_stft_figure(
                    to_db(vis["x_den"]),
                    f"{STUDY_B_REGISTRY[v_model]['short']} Denoised ({v_res['mean_dsnr']:+.1f} dB)",
                    zmin,
                    zmax,
                    height=280,
                ),
                use_container_width=True,
            )
        with p3:
            pred_mask = (vis["seg_probs"] > 0.5).astype(np.float32)
            st.plotly_chart(
                make_mask_figure(pred_mask, "Predicted Mask (ANALOG/OTHER)", height=280),
                use_container_width=True,
            )


# ------------------------------------------------------------------------------
# TAB 2: WIDEBAND SPECTRUM LAB
# ------------------------------------------------------------------------------
with tab2:
    st.markdown(
        tab_header_html(
            "10 MHz Wideband Spectrum Analyzer",
            "Single-model inspection across joint complex denoising, burst detection, 4-family time-frequency segmentation, and multi-label classification.",
        ),
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        sb_c1, sb_c2, sb_c3, sb_c4 = st.columns([1.4, 1.3, 1.0, 0.9])
        with sb_c1:
            wb_model = st.selectbox("Model (M1–M6)", list(STUDY_B_REGISTRY.keys()), index=0, key="wb_model")
        with sb_c2:
            wb_cap_idx = st.selectbox(
                "Wideband Capture", range(len(sample_names)), format_func=lambda i: sample_names[i], key="wb_cap"
            )
        with sb_c3:
            wb_snr = st.slider("Input SNR (dB)", -20, 20, -5, 1, key="wb_snr")
        with sb_c4:
            wb_th = st.slider("Sigmoid Threshold (τ)", 0.30, 0.80, 0.50, 0.05, key="wb_th")

        u_col1, u_col2 = st.columns([2.2, 1.0])
        with u_col1:
            up_iq = st.file_uploader(
                "Custom 16,384-Sample Complex I/Q Capture (.npy, .npz, or .csv with I,Q columns)",
                type=["npy", "npz", "csv"],
                key="wb_iq_upload",
            )
        with u_col2:
            st.markdown("<div style='height:1.85rem;'></div>", unsafe_allow_html=True)
            wb_null = st.toggle("Pure-Noise Null Test (Zero Emitters)", value=False, key="wb_null")

    if up_iq is not None:
        ext = os.path.splitext(up_iq.name)[1].lower()
        if ext == ".csv":
            df_u = pd.read_csv(up_iq)
            iq_raw = (df_u.iloc[:, 0].values + 1j * df_u.iloc[:, 1].values).astype(np.complex64)
            y_gt = None
        elif ext == ".npy":
            arr = np.load(up_iq)
            iq_raw = (
                (arr[0] + 1j * arr[1]).astype(np.complex64)
                if (arr.ndim == 2 and arr.shape[0] == 2)
                else arr.astype(np.complex64).reshape(-1)
            )
            y_gt = None
        else:
            zfile = np.load(up_iq)
            iq_raw = (
                zfile["iq_clean"][0].astype(np.complex64)
                if zfile["iq_clean"].ndim > 1
                else zfile["iq_clean"].astype(np.complex64)
            )
            y_gt = zfile["y_mask"][0].astype(np.float32) if "y_mask" in zfile else None

        iq_clean = np.zeros(FRAME_LEN, dtype=np.complex64)
        L_copy = min(FRAME_LEN, len(iq_raw))
        iq_clean[:L_copy] = iq_raw[:L_copy]
        iq_noisy = inject_awgn(iq_clean, snr_db=float(wb_snr), seed=42, pure_noise=wb_null)
        x_clean = None if wb_null else compute_stft(iq_clean)
    else:
        iq_clean = iq_samples[wb_cap_idx]
        y_gt = None if wb_null else mask_samples[wb_cap_idx]
        iq_noisy = inject_awgn(iq_clean, snr_db=float(wb_snr), seed=42 + wb_cap_idx, pure_noise=wb_null)
        x_clean = None if wb_null else compute_stft(iq_clean)

    x_noisy = compute_stft(iq_noisy)
    res_wb, lat_wb, is_live_wb = run_study_b_inference(
        wb_model, x_noisy, x_clean, y_gt, snr_db=float(wb_snr), pure_noise=wb_null, seed=42 + wb_cap_idx
    )
    has_den = STUDY_B_REGISTRY[wb_model]["has_denoiser"]
    mets = compute_metrics(
        x_noisy, x_clean, res_wb["x_denoised"], res_wb["seg_probs"], res_wb["cls_probs"],
        y_gt, threshold=float(wb_th), pure_noise=wb_null, has_denoiser=has_den,
    )

    st.markdown("<div style='height:0.7rem;'></div>", unsafe_allow_html=True)
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.markdown(
        kpi_html("ΔSNR Gain", f"{mets['delta_snr']:+.2f} dB" if mets["delta_snr"] is not None else "N/A", "Wideband Complex", PALETTE["green"]),
        unsafe_allow_html=True,
    )
    c2.markdown(
        kpi_html("4-Class Seg Dice", f"{mets['seg_dice']:.3f}" if mets["seg_dice"] is not None else "—", f"Threshold τ = {wb_th:.2f}", PALETTE["accent_soft"]),
        unsafe_allow_html=True,
    )
    c3.markdown(
        kpi_html("Binary Det Dice", f"{mets['det_dice']:.3f}" if mets["det_dice"] is not None else "—", "Burst Localization"),
        unsafe_allow_html=True,
    )
    c4.markdown(
        kpi_html("Phase Fidelity", f"{mets['phase_fid']:.3f}" if mets["phase_fid"] is not None else "N/A", "Active E[cos Δφ]"),
        unsafe_allow_html=True,
    )
    fg_color = PALETTE["danger"] if (wb_null and mets["pred_fg_pct"] > 3.0) else PALETTE["green"]
    c5.markdown(
        kpi_html("Predicted FG %", f"{mets['pred_fg_pct']:.2f}%", "Null Test" if wb_null else "Spectrum Occupancy", fg_color),
        unsafe_allow_html=True,
    )
    c6.markdown(
        kpi_html("Latency", f"{lat_wb:.1f} ms", "LIVE" if is_live_wb else "PREVIEW", PALETTE["green"] if is_live_wb else PALETTE["amber"]),
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
    render_family_legend()

    ep_cols = st.columns(4)
    for ci, (fname, hex_c) in enumerate(zip(FAMILY_NAMES, FAMILY_HEX)):
        prob = float(res_wb["cls_probs"][ci])
        is_active = prob > 0.5
        state_lbl = "ACTIVE" if is_active else "ABSENT"
        state_col = PALETTE["accent_soft"] if is_active else PALETTE["text_muted"]
        ep_cols[ci].markdown(
            f'<div class="prob-tile" style="border-left: 2px solid {hex_c};">'
            f'<div class="prob-head"><span>{fname}</span><span style="color:{state_col};">{state_lbl}</span></div>'
            f'<div class="prob-val">{prob * 100:.1f}%</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
    ref_db = to_db(x_clean) if x_clean is not None else to_db(x_noisy)
    zmin, zmax = float(np.percentile(ref_db, 5)), float(np.percentile(ref_db, 99.5))
    pred_mask_bin = (res_wb["seg_probs"] > wb_th).astype(np.float32)

    g1, g2 = st.columns(2)
    with g1:
        st.plotly_chart(
            make_stft_figure(to_db(x_noisy), f"Noisy Input STFT ({'Pure AWGN' if wb_null else f'{wb_snr:+d} dB'})", zmin, zmax),
            use_container_width=True,
        )
    with g2:
        den_title = f"{STUDY_B_REGISTRY[wb_model]['short']} Denoised STFT" + (
            f" ({mets['delta_snr']:+.1f} dB)" if mets["delta_snr"] is not None else " (Pass-Through — No Denoiser)"
        )
        st.plotly_chart(make_stft_figure(to_db(res_wb["x_denoised"]), den_title, zmin, zmax), use_container_width=True)

    g3, g4 = st.columns(2)
    with g3:
        if y_gt is not None:
            st.plotly_chart(make_mask_figure(y_gt, "Ground-Truth Multi-Family Mask"), use_container_width=True)
        else:
            empty_m = np.zeros((NUM_CLASSES, 256, 129), dtype=np.float32)
            st.plotly_chart(make_mask_figure(empty_m, "Ground-Truth Mask (Empty — Pure Noise / Custom Upload)"), use_container_width=True)
    with g4:
        st.plotly_chart(
            make_mask_figure(pred_mask_bin, f"{STUDY_B_REGISTRY[wb_model]['short']} Predicted Mask (τ = {wb_th:.2f})"),
            use_container_width=True,
        )


# ------------------------------------------------------------------------------
# TAB 3: HEAD-TO-HEAD MODEL ARENA
# ------------------------------------------------------------------------------
with tab3:
    st.markdown(
        tab_header_html(
            "Head-to-Head Model Arena",
            "Side-by-side ablation under an identical wideband capture and deterministic AWGN realization.",
        ),
        unsafe_allow_html=True,
    )

    all_keys = list(STUDY_B_REGISTRY.keys())
    with st.container(border=True):
        ac1, ac2, ac3, ac4 = st.columns([1.25, 1.25, 1.0, 0.9])
        with ac1:
            m_left = st.selectbox("Model A (Baseline)", all_keys, key="arena_sel_a")
        with ac2:
            m_right = st.selectbox("Model B (Challenger)", all_keys, key="arena_sel_b")
        with ac3:
            a_cap = st.selectbox("Test Capture", range(len(sample_names)), format_func=lambda i: sample_names[i], key="arena_cap")
        with ac4:
            a_snr = st.slider("Input SNR (dB)", -20, 20, step=1, key="arena_snr_sl")

        a_null = st.toggle(
            "Pure-Noise Null Test (Compares M3 z/|z| false-alarm leak vs. M6 clean fusion bridge)",
            key="arena_null_tg",
        )

    iq_c_a = iq_samples[a_cap]
    y_gt_a = None if a_null else mask_samples[a_cap]
    iq_n_a = inject_awgn(iq_c_a, snr_db=float(a_snr), seed=42 + a_cap, pure_noise=a_null)
    x_c_a = None if a_null else compute_stft(iq_c_a)
    x_n_a = compute_stft(iq_n_a)

    res_a, lat_a, _ = run_study_b_inference(m_left, x_n_a, x_c_a, y_gt_a, snr_db=float(a_snr), pure_noise=a_null, seed=42 + a_cap)
    res_b, lat_b, _ = run_study_b_inference(m_right, x_n_a, x_c_a, y_gt_a, snr_db=float(a_snr), pure_noise=a_null, seed=42 + a_cap)

    met_a = compute_metrics(
        x_n_a, x_c_a, res_a["x_denoised"], res_a["seg_probs"], res_a["cls_probs"], y_gt_a, 0.5, a_null, STUDY_B_REGISTRY[m_left]["has_denoiser"]
    )
    met_b = compute_metrics(
        x_n_a, x_c_a, res_b["x_denoised"], res_b["seg_probs"], res_b["cls_probs"], y_gt_a, 0.5, a_null, STUDY_B_REGISTRY[m_right]["has_denoiser"]
    )

    def fmt(v, suffix="", prec=3):
        return "N/A" if v is None else f"{v:.{prec}f}{suffix}"

    comp_df = pd.DataFrame([
        {
            "Metric": "Denoising Gain (ΔSNR)",
            m_left: fmt(met_a["delta_snr"], " dB", 2),
            m_right: fmt(met_b["delta_snr"], " dB", 2),
            "Delta (B − A)": (
                f"{met_b['delta_snr'] - met_a['delta_snr']:+.2f} dB"
                if (met_a["delta_snr"] is not None and met_b["delta_snr"] is not None)
                else "—"
            ),
        },
        {
            "Metric": "4-Class Seg Dice",
            m_left: fmt(met_a["seg_dice"]),
            m_right: fmt(met_b["seg_dice"]),
            "Delta (B − A)": (
                f"{met_b['seg_dice'] - met_a['seg_dice']:+.3f}"
                if (met_a["seg_dice"] is not None and met_b["seg_dice"] is not None)
                else "—"
            ),
        },
        {
            "Metric": "Binary Det Dice",
            m_left: fmt(met_a["det_dice"]),
            m_right: fmt(met_b["det_dice"]),
            "Delta (B − A)": (
                f"{met_b['det_dice'] - met_a['det_dice']:+.3f}"
                if (met_a["det_dice"] is not None and met_b["det_dice"] is not None)
                else "—"
            ),
        },
        {
            "Metric": "Predicted FG % (Lower = Better on Null)",
            m_left: f"{met_a['pred_fg_pct']:.2f}%",
            m_right: f"{met_b['pred_fg_pct']:.2f}%",
            "Delta (B − A)": f"{met_b['pred_fg_pct'] - met_a['pred_fg_pct']:+.2f}%",
        },
        {
            "Metric": "Latency (ms/capture)",
            m_left: f"{lat_a:.2f} ms",
            m_right: f"{lat_b:.2f} ms",
            "Delta (B − A)": f"{lat_b - lat_a:+.2f} ms",
        },
    ])

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    render_family_legend()
    ref_db_a = to_db(x_c_a) if x_c_a is not None else to_db(x_n_a)
    zm_a, zx_a = float(np.percentile(ref_db_a, 5)), float(np.percentile(ref_db_a, 99.5))

    ar1, ar2 = st.columns(2)
    with ar1:
        st.plotly_chart(make_stft_figure(to_db(res_a["x_denoised"]), f"Model A Denoised: {m_left}", zm_a, zx_a, 295), use_container_width=True)
        st.plotly_chart(
            make_mask_figure((res_a["seg_probs"] > 0.5).astype(np.float32), f"Model A Mask (FG: {met_a['pred_fg_pct']:.2f}%)", 295),
            use_container_width=True,
        )
    with ar2:
        st.plotly_chart(make_stft_figure(to_db(res_b["x_denoised"]), f"Model B Denoised: {m_right}", zm_a, zx_a, 295), use_container_width=True)
        st.plotly_chart(
            make_mask_figure((res_b["seg_probs"] > 0.5).astype(np.float32), f"Model B Mask (FG: {met_b['pred_fg_pct']:.2f}%)", 295),
            use_container_width=True,
        )


# ------------------------------------------------------------------------------
# TAB 4: NARROWBAND AMC & SNR-ADAPTIVE GATE LAB (STUDY A)
# ------------------------------------------------------------------------------
with tab4:
    st.markdown(
        tab_header_html(
            "Study A — RFFusionAMC (RadioML 2018.01A, 24 Classes, 392.7K Params)",
            "Inspects how the learned softmax fusion gate shifts from STFT phase-difference features below &minus;10 dB "
            "to the Complex ResNet-1D IQ branch above +10 dB without explicit SNR conditioning.",
        ),
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        sc1, sc2, sc3, sc4 = st.columns([1.2, 1.2, 1.0, 1.0])
        with sc1:
            amc_mod = st.selectbox("Modulation Class (24 RadioML)", RADIOML_CLASSES, index=RADIOML_CLASSES.index("16QAM"))
        with sc2:
            amc_snr = st.slider("Frame SNR (dB)", -20, 30, -10, 2, key="amc_snr")
        with sc3:
            amc_phase = st.slider("Phase Offset φ (°)", 0, 360, 0, 15, key="amc_phase")
        with sc4:
            amc_cfo = st.select_slider(
                "Carrier Freq. Offset δ",
                options=[0.0, 1e-3, 2.5e-3, 5e-3],
                value=0.0,
                format_func=lambda v: f"{v:.1e}" if v > 0 else "0 (Ideal)",
            )
        bn_fused = st.toggle("Fold Complex BatchNorm into Conv1D Weights (3.7x Batch-1 Speedup)", value=True)

    iq_nb = generate_narrowband_frame(amc_mod, snr_db=float(amc_snr), phase_deg=float(amc_phase), cfo=float(amc_cfo), seed=42)
    _, dphi_a = compute_study_a_stft_maps(iq_nb)
    amc_out = study_a_gate_and_prediction(amc_mod, snr_db=float(amc_snr), cfo=float(amc_cfo), bn_fused=bn_fused)

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
    ak1, ak2, ak3, ak4 = st.columns(4)
    top1_cls, top1_p = amc_out["top5"][0]
    ak1.markdown(
        kpi_html(
            "Top-1 Prediction",
            top1_cls,
            f"Confidence: {top1_p * 100:.1f}%",
            PALETTE["green"] if top1_cls == amc_mod else PALETTE["amber"],
        ),
        unsafe_allow_html=True,
    )
    ak2.markdown(
        kpi_html("Complex IQ Gate (g1)", f"{amc_out['g_iq'] * 100:.1f}%", "Dominates above -10 dB", PALETTE["accent_soft"]),
        unsafe_allow_html=True,
    )
    ak3.markdown(
        kpi_html("STFT Phase Gate (g2)", f"{amc_out['g_stft'] * 100:.1f}%", "Dominates below -10 dB", PALETTE["lavender"]),
        unsafe_allow_html=True,
    )
    ak4.markdown(
        kpi_html(
            "Batch-1 Latency (T4)",
            f"{amc_out['cv_latency_ms']:.2f} ms",
            f"Real Twin RV_AC: {amc_out['rv_latency_ms']:.2f} ms",
            PALETTE["green"] if bn_fused else PALETTE["amber"],
        ),
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)
    col_left, col_mid, col_right = st.columns([1.0, 1.0, 1.25])

    with col_left:
        fig_iq = go.Figure(
            go.Scattergl(
                x=iq_nb.real[::2],
                y=iq_nb.imag[::2],
                mode="markers",
                marker=dict(size=4.5, color=PALETTE["accent"], opacity=0.70),
            )
        )
        fig_iq.update_xaxes(title_text="In-Phase (I)")
        fig_iq.update_yaxes(title_text="Quadrature (Q)")
        apply_chart_theme(fig_iq, f"RMS-Normalised Constellation ({amc_mod})", height=325)
        st.plotly_chart(fig_iq, use_container_width=True)

    with col_mid:
        fig_dphi = go.Figure(
            go.Heatmap(
                z=dphi_a,
                colorscale="Twilight",
                zmin=-np.pi,
                zmax=np.pi,
                colorbar=dict(
                    title=dict(text="rad", font=dict(size=10, color=PALETTE["text_secondary"])),
                    thickness=10,
                    outlinewidth=0,
                    tickfont=dict(family="IBM Plex Mono, monospace", size=9.5, color=PALETTE["text_secondary"]),
                ),
            )
        )
        fig_dphi.update_xaxes(title_text="Time Frame", showgrid=False)
        fig_dphi.update_yaxes(title_text="Freq Bin", showgrid=False)
        apply_chart_theme(fig_dphi, "64-pt STFT Phase-Difference Map (Δφ)", height=325)
        st.plotly_chart(fig_dphi, use_container_width=True)

    with col_right:
        snr_grid = np.arange(-20, 32, 2)
        g1_curve = [study_a_gate_and_prediction(amc_mod, float(s))["g_iq"] for s in snr_grid]
        g2_curve = [1.0 - g for g in g1_curve]
        fig_gate = go.Figure()
        fig_gate.add_trace(
            go.Scatter(
                x=snr_grid, y=g1_curve, name="Complex IQ (g1)",
                line=dict(color=PALETTE["accent"], width=2.4), mode="lines+markers", marker=dict(size=4.5),
            )
        )
        fig_gate.add_trace(
            go.Scatter(
                x=snr_grid, y=g2_curve, name="STFT Phase (g2)",
                line=dict(color=PALETTE["lavender"], width=2.0, dash="dash"), mode="lines+markers", marker=dict(size=4),
            )
        )
        fig_gate.add_vline(
            x=-10, line_dash="dot", line_color=PALETTE["text_muted"],
            annotation_text="Crossover ~ -10 dB",
            annotation_font=dict(size=10, color=PALETTE["text_secondary"]),
        )
        fig_gate.add_vline(
            x=amc_snr, line_color=PALETTE["green"], line_width=1.8,
            annotation_text=f"Active ({amc_snr:+d} dB)",
            annotation_font=dict(size=10, color=PALETTE["green"]),
        )
        fig_gate.update_xaxes(title_text="Input SNR (dB)")
        fig_gate.update_yaxes(title_text="Gate Weight", range=[-0.04, 1.06])
        apply_chart_theme(fig_gate, "Learned SNR-Adaptive Gate Weights", height=325)
        fig_gate.update_layout(legend=dict(orientation="h", yanchor="bottom", y=-0.30, x=0.0, bgcolor="rgba(0,0,0,0)"))
        st.plotly_chart(fig_gate, use_container_width=True)

    top_names = [x[0] for x in amc_out["top5"]][::-1]
    top_probs = [x[1] * 100 for x in amc_out["top5"]][::-1]
    bar_cols = [PALETTE["accent"] if n == amc_mod else "#2A364D" for n in top_names]
    fig_top5 = go.Figure(
        go.Bar(
            x=top_probs,
            y=top_names,
            orientation="h",
            marker_color=bar_cols,
            text=[f"{p:.1f}%" for p in top_probs],
            textposition="outside",
            textfont=dict(family="IBM Plex Mono, monospace", size=10.5, color=PALETTE["text_secondary"]),
        )
    )
    fig_top5.update_xaxes(title_text="Probability (%)", range=[0, 112])
    fig_top5.update_yaxes(showgrid=False)
    apply_chart_theme(fig_top5, "RFFusionAMC Top-5 Class Probabilities", height=225, margin=dict(l=90, r=32, t=36, b=38))
    st.plotly_chart(fig_top5, use_container_width=True)


# ------------------------------------------------------------------------------
# TAB 5: BENCHMARKS & ARCHITECTURE EXPLORER
# ------------------------------------------------------------------------------
with tab5:
    st.markdown(
        tab_header_html(
            "Master 6-Model Benchmark & CV_MuSeRFNet Architecture",
            "Published evaluation metrics on <code>wb_test</code> (N = 1,500), 9-point fixed-SNR sweep, pixel confusion matrix, and training trajectory.",
        ),
        unsafe_allow_html=True,
    )

    st.dataframe(df_bench, use_container_width=True, hide_index=True)
    st.markdown("<div style='height:0.55rem;'></div>", unsafe_allow_html=True)

    b1, b2 = st.columns(2)
    with b1:
        snrs_9 = [-20, -15, -10, -5, 0, 5, 10, 15, 20]
        m6_seg = [0.153, 0.367, 0.524, 0.651, 0.725, 0.761, 0.785, 0.801, 0.811]
        m3_seg = [0.028, 0.264, 0.439, 0.562, 0.647, 0.693, 0.727, 0.757, 0.772]
        m6_det = [0.301, 0.617, 0.738, 0.788, 0.823, 0.844, 0.862, 0.875, 0.885]
        m3_det = [0.060, 0.507, 0.687, 0.762, 0.805, 0.829, 0.849, 0.874, 0.891]

        fig_sw = go.Figure()
        fig_sw.add_trace(go.Scatter(x=snrs_9, y=m6_det, name="M6 Det Dice", line=dict(color=PALETTE["accent"], width=2.5), mode="lines+markers"))
        fig_sw.add_trace(go.Scatter(x=snrs_9, y=m3_det, name="M3 Det Dice", line=dict(color=PALETTE["accent_deep"], width=1.6, dash="dash"), mode="lines+markers"))
        fig_sw.add_trace(go.Scatter(x=snrs_9, y=m6_seg, name="M6 Seg Dice", line=dict(color=PALETTE["green"], width=2.5), mode="lines+markers"))
        fig_sw.add_trace(go.Scatter(x=snrs_9, y=m3_seg, name="M3 Seg Dice", line=dict(color=PALETTE["neutral_line"], width=1.6, dash="dash"), mode="lines+markers"))
        fig_sw.update_xaxes(title_text="Input SNR (dB)")
        fig_sw.update_yaxes(title_text="Dice Score", range=[0, 1.0])
        apply_chart_theme(fig_sw, "9-Point Fixed-SNR Sweep: CV_MuSeRFNet (M6) vs. CV_RFNet (M3)", height=355)
        fig_sw.update_layout(legend=dict(orientation="h", yanchor="bottom", y=-0.28, x=0.0, bgcolor="rgba(0,0,0,0)"))
        st.plotly_chart(fig_sw, use_container_width=True)

    with b2:
        slate_blue_scale = [
            [0.0, "#0A0E16"],
            [0.25, "#142238"],
            [0.55, "#24426B"],
            [0.82, "#3F72A8"],
            [1.0, "#6BA3DB"],
        ]
        fig_cm = go.Figure(
            go.Heatmap(
                z=df_cm_m6.values,
                x=list(df_cm_m6.columns),
                y=list(df_cm_m6.index),
                colorscale=slate_blue_scale,
                zmin=0.0,
                zmax=1.0,
                text=np.round(df_cm_m6.values, 2),
                texttemplate="%{text:.2f}",
                textfont=dict(family="IBM Plex Mono, monospace", size=11, color=PALETTE["text"]),
                colorbar=dict(thickness=10, outlinewidth=0, tickfont=dict(family="IBM Plex Mono, monospace", size=9.5)),
            )
        )
        fig_cm.update_xaxes(title_text="Predicted Class", showgrid=False)
        fig_cm.update_yaxes(title_text="Ground Truth", autorange="reversed", showgrid=False)
        apply_chart_theme(fig_cm, "CV_MuSeRFNet (M6) Row-Normalised Pixel Confusion Matrix (+10 dB)", height=355)
        st.plotly_chart(fig_cm, use_container_width=True)

    b3, b4 = st.columns([1.25, 1.0])
    with b3:
        fig_hist = make_subplots(specs=[[{"secondary_y": True}]])
        fig_hist.add_trace(
            go.Scatter(x=hist_m6["epoch"], y=hist_m6["snr_gain"], name="Val ΔSNR (dB)", line=dict(color=PALETTE["accent"], width=2.4), mode="lines+markers"),
            secondary_y=False,
        )
        fig_hist.add_trace(
            go.Scatter(x=hist_m6["epoch"], y=hist_m6["seg_dice"], name="Val Seg Dice", line=dict(color=PALETTE["green"], width=2.2), mode="lines+markers"),
            secondary_y=True,
        )
        fig_hist.add_trace(
            go.Scatter(x=hist_m6["epoch"], y=hist_m6["cls_f1"], name="Val Cls F1", line=dict(color=PALETTE["amber"], width=2.0, dash="dot"), mode="lines+markers"),
            secondary_y=True,
        )
        fig_hist.add_vline(
            x=4.5, line_dash="dot", line_color=PALETTE["text_muted"],
            annotation_text="Stage 2 (-5..+20)", annotation_font=dict(size=9.5, color=PALETTE["text_secondary"]),
        )
        fig_hist.add_vline(
            x=9.5, line_dash="dot", line_color=PALETTE["text_muted"],
            annotation_text="Stage 3 (-20..+20)", annotation_font=dict(size=9.5, color=PALETTE["text_secondary"]),
        )
        apply_chart_theme(fig_hist, "CV_MuSeRFNet (M6) 24-Epoch Curriculum Convergence", height=345)
        fig_hist.update_xaxes(title_text="Epoch")
        fig_hist.update_yaxes(title_text="Val ΔSNR (dB)", secondary_y=False)
        fig_hist.update_yaxes(title_text="Dice / F1 Score", range=[0, 1.0], secondary_y=True, showgrid=False)
        fig_hist.update_layout(legend=dict(orientation="h", yanchor="bottom", y=-0.28, x=0.0, bgcolor="rgba(0,0,0,0)"))
        st.plotly_chart(fig_hist, use_container_width=True)

    with b4:
        fig_donut = go.Figure(
            go.Pie(
                labels=[
                    "Stage 1: CGELU U-Net + TF Denoiser (810.8K)",
                    "Stage 2: CV-MuSeNet Branch (939.2K)",
                    "Stage 3: Clean Fusion Heads (148.4K)",
                ],
                values=[810786, 939168, 148376],
                hole=0.60,
                marker=dict(
                    colors=[PALETTE["accent"], PALETTE["lavender"], PALETTE["green"]],
                    line=dict(color=PALETTE["surface"], width=2.5),
                ),
                textinfo="percent",
                textfont=dict(family="IBM Plex Mono, monospace", size=11, color=PALETTE["text"]),
            )
        )
        apply_chart_theme(fig_donut, "Parameter Allocation (1,898,330 Total)", height=345)
        fig_donut.update_layout(
            annotations=[
                dict(
                    text="1.90M<br>Params",
                    x=0.5,
                    y=0.5,
                    font=dict(family="IBM Plex Mono, monospace", size=14, color=PALETTE["text"]),
                    showarrow=False,
                )
            ],
            legend=dict(orientation="h", yanchor="bottom", y=-0.30, x=0.0, bgcolor="rgba(0,0,0,0)", font=dict(size=10.5)),
        )
        st.plotly_chart(fig_donut, use_container_width=True)

    st.markdown(
        """
        <div class="arch-panel">
            <div class="arch-panel-title">Architectural Summary — CV_MuSeRFNet (M6)</div>
            <ul>
                <li><b>Stage 1 — CGELU U-Net + Complex Transformer (den_ch = 16):</b> Supervised by scale-invariant <code>Log-SNR</code> denoising loss, reaching <b>+14.06 dB</b> full-band and <b>+20.83 dB</b> at &minus;20 dB.</li>
                <li><b>Stop-Gradient Gate (<code>.detach()</code>):</b> Passes the 2-channel complex tensor <code>[X_noisy, X_hat.detach()]</code> to Stage 2 while preventing sensing gradients from degrading denoiser fidelity.</li>
                <li><b>Stage 2 — 64&times;33 CV-MuSeNet Branch (muse_ch = 24):</b> 7-layer <code>ComplexBN + CReLU</code> stem and four <code>CVMuSeResBlock</code> modules trained with foreground-weighted Focal (&alpha;=0.75, &gamma;=1.0) + Dice loss.</li>
                <li><b>Stage 3 — Clean 264-ch C2R Fusion Bridge:</b> Combines 4&times; upsampled sensing features with full-resolution <code>d1.detach()</code> skips via <code>[Re, Im, |z|]</code> without un-floored <code>z/|z|</code> division, reducing pure-noise false alarms <b>12.8&times;</b> (12.71% &rarr; 0.99%).</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )