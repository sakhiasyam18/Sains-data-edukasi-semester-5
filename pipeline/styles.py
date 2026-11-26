"""UI styling, soothing light palette, hover micro-interactions, and reusable components."""

from __future__ import annotations

import html
import plotly.graph_objects as go
import streamlit as st

ACADEMIC_PALETTE = [
    "#2563EB",  # Soft Royal Blue
    "#0D9488",  # Calm Teal
    "#F59E0B",  # Warm Amber
    "#E11D48",  # Soft Rose
    "#7C3AED",  # Soft Violet
    "#0284C7",  # Sky Blue
    "#10B981",  # Mint Emerald
    "#EC4899",  # Pink Accent
]

HIGH_RES_PLOTLY_CONFIG = {
    "displaylogo": False,
    "toImageButtonOptions": {
        "format": "png",
        "filename": "edm_paper_figure",
        "scale": 3,
    },
}


def inject_custom_css() -> None:
    """Inject soothing bright light CSS with smooth hover micro-interactions."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }

        code, pre, .stCode {
            font-family: 'JetBrains Mono', monospace !important;
        }

        .stApp {
            background: linear-gradient(180deg, #F4F8FD 0%, #F8FBFF 50%, #F3FAF8 100%);
            color: #1E293B;
        }

        /* Sidebar polish */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #FFFFFF 0%, #F8FBFF 100%);
            border-right: 1px solid #DCE7F5;
        }
        section[data-testid="stSidebar"] .block-container {
            padding-top: 1.25rem;
        }

        /* Hero Banner (Soothing Bright Light Pastel Gradient) */
        .hero-card {
            background: linear-gradient(135deg, #FFFFFF 0%, #EFF6FF 52%, #ECFDF5 100%);
            border-radius: 18px;
            padding: 1.45rem 1.85rem;
            color: #0F172A;
            margin-bottom: 0.9rem;
            box-shadow: 0 6px 22px -6px rgba(37, 99, 235, 0.12);
            border: 1px solid #CFE0F7;
            border-left: 6px solid #2563EB;
            transition: transform 0.22s ease, box-shadow 0.22s ease, border-color 0.22s ease;
        }
        .hero-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 12px 28px -8px rgba(37, 99, 235, 0.18);
            border-color: #93C5FD;
        }
        .hero-eyebrow {
            display: inline-block;
            font-size: 0.73rem;
            font-weight: 700;
            letter-spacing: 0.07em;
            text-transform: uppercase;
            color: #0F766E;
            background: #CCFBF1;
            border: 1px solid #99F6E4;
            padding: 0.24rem 0.75rem;
            border-radius: 999px;
            margin-bottom: 0.55rem;
        }
        .hero-title {
            font-size: 1.78rem;
            font-weight: 800;
            line-height: 1.2;
            margin: 0 0 0.35rem 0;
            color: #0F172A;
        }
        .hero-subtitle {
            font-size: 0.94rem;
            line-height: 1.55;
            color: #334155;
            margin: 0 0 0.9rem 0;
            max-width: 78ch;
        }
        .hero-badges {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
        }
        .hero-badge {
            background: rgba(255, 255, 255, 0.95);
            border: 1px solid #CBD5E1;
            border-radius: 999px;
            padding: 0.28rem 0.78rem;
            font-size: 0.8rem;
            font-weight: 600;
            color: #1D4ED8;
            transition: all 0.18s ease;
        }
        .hero-badge:hover {
            background: #DBEAFE;
            border-color: #60A5FA;
            transform: translateY(-1px);
        }

        /* Visual 6-Step Workflow Stepper */
        .stepper-grid {
            display: grid;
            grid-template-columns: repeat(6, minmax(0, 1fr));
            gap: 0.55rem;
            margin: 0.35rem 0 0.9rem 0;
        }
        @media (max-width: 980px) {
            .stepper-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }
        .step-pill {
            background: #FFFFFF;
            border: 1px solid #DBE6F3;
            border-radius: 12px;
            padding: 0.58rem 0.72rem;
            transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease, background-color 0.2s ease;
            cursor: default;
        }
        .step-pill:hover {
            transform: translateY(-3px);
            box-shadow: 0 8px 18px -6px rgba(37, 99, 235, 0.16);
            border-color: #60A5FA;
            background: #F8FBFF;
        }
        .step-pill.done {
            background: linear-gradient(135deg, #FFFFFF 0%, #ECFDF5 100%);
            border-color: #6EE7B7;
        }
        .step-pill.active {
            background: linear-gradient(135deg, #FFFFFF 0%, #EFF6FF 100%);
            border-color: #60A5FA;
            box-shadow: 0 4px 12px -4px rgba(37, 99, 235, 0.14);
        }
        .step-num {
            font-size: 0.7rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #2563EB;
            margin-bottom: 0.15rem;
        }
        .step-pill.done .step-num {
            color: #059669;
        }
        .step-name {
            font-size: 0.83rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.25;
        }
        .step-hint {
            font-size: 0.73rem;
            color: #64748B;
            margin-top: 0.12rem;
        }

        /* Tab Guidance Strip */
        .guide-strip {
            background: linear-gradient(90deg, #EFF6FF 0%, #F0FDFA 100%);
            border: 1px solid #BFDBFE;
            border-left: 4px solid #0D9488;
            border-radius: 12px;
            padding: 0.72rem 1rem;
            margin-bottom: 0.75rem;
            color: #1E3A8A;
            font-size: 0.88rem;
            line-height: 1.45;
            transition: box-shadow 0.2s ease, border-color 0.2s ease;
        }
        .guide-strip:hover {
            box-shadow: 0 6px 14px -6px rgba(13, 148, 136, 0.18);
            border-color: #5EEAD4;
        }

        /* Metric cards with smooth hover lift */
        div[data-testid="stMetric"] {
            background: #FFFFFF;
            border: 1px solid #DCE7F5;
            border-top: 3px solid #2563EB;
            border-radius: 14px;
            padding: 0.9rem 1.05rem;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
            transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
        }
        div[data-testid="stMetric"]:hover {
            transform: translateY(-3px);
            box-shadow: 0 10px 22px -8px rgba(37, 99, 235, 0.2);
            border-color: #93C5FD;
        }
        div[data-testid="stMetric"] label {
            color: #475569 !important;
            font-weight: 600 !important;
            font-size: 0.82rem !important;
        }
        div[data-testid="stMetric"] [data-testid="stMetricValue"] {
            color: #0F172A !important;
            font-weight: 800 !important;
            font-variant-numeric: tabular-nums;
        }

        /* Buttons & Popover triggers hover polish */
        .stButton > button,
        .stDownloadButton > button,
        div[data-testid="stPopover"] > button,
        .stLinkButton > a {
            border-radius: 10px !important;
            font-weight: 600 !important;
            transition: transform 0.18s ease, box-shadow 0.18s ease, background-color 0.18s ease, border-color 0.18s ease !important;
        }
        .stButton > button:hover,
        .stDownloadButton > button:hover,
        div[data-testid="stPopover"] > button:hover,
        .stLinkButton > a:hover {
            transform: translateY(-1.5px);
            box-shadow: 0 6px 16px -4px rgba(37, 99, 235, 0.22) !important;
        }

        /* Permanent Dataset Narrative Watermark Card */
        .narrative-watermark-card {
            position: relative;
            overflow: hidden;
            background: linear-gradient(125deg, #FFFFFF 0%, #F7FBFF 58%, #ECFEFF 100%);
            border: 1px solid #CFE0F7;
            border-left: 6px solid #0D9488;
            border-radius: 16px;
            padding: 1.35rem 1.65rem;
            margin: 0.35rem 0 1.15rem 0;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.045);
            transition: transform 0.22s ease, box-shadow 0.22s ease, border-color 0.22s ease;
        }
        .narrative-watermark-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 12px 24px -8px rgba(13, 148, 136, 0.16);
            border-color: #5EEAD4;
        }
        .watermark-ghost {
            position: absolute;
            right: -10px;
            top: 50%;
            transform: translateY(-50%) rotate(-8deg);
            font-size: 3.1rem;
            font-weight: 800;
            letter-spacing: 0.08em;
            color: rgba(37, 99, 235, 0.05);
            pointer-events: none;
            user-select: none;
            white-space: nowrap;
        }
        .narrative-content {
            position: relative;
            z-index: 1;
        }
        .wm-pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin-bottom: 0.55rem;
        }
        .wm-pill {
            font-size: 0.74rem;
            font-weight: 700;
            padding: 0.22rem 0.68rem;
            border-radius: 999px;
            letter-spacing: 0.03em;
        }
        .wm-pill-primary {
            background: #DBEAFE;
            color: #1D4ED8;
            border: 1px solid #BFDBFE;
        }
        .wm-pill-neutral {
            background: #F1F5F9;
            color: #334155;
            border: 1px solid #E2E8F0;
        }
        .wm-pill-teal {
            background: #CCFBF1;
            color: #0F766E;
            border: 1px solid #99F6E4;
        }
        .wm-title {
            margin: 0.15rem 0 0.35rem 0 !important;
            color: #0F172A !important;
            font-weight: 800 !important;
            font-size: 1.35rem !important;
        }
        .wm-meta {
            margin: 0;
            font-size: 0.9rem;
            color: #334155;
        }

        /* Section headers & Callouts */
        .section-header {
            font-size: 1.16rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0.35rem 0 0.7rem 0;
            padding-bottom: 0.35rem;
            border-bottom: 2px solid #DBE6F3;
        }

        .callout-box {
            border-radius: 12px;
            padding: 0.95rem 1.15rem;
            margin: 0.65rem 0;
            border: 1px solid transparent;
            border-left-width: 4px;
            font-size: 0.92rem;
            line-height: 1.55;
            transition: transform 0.18s ease, box-shadow 0.18s ease;
        }
        .callout-box:hover {
            transform: translateY(-1px);
            box-shadow: 0 6px 16px -6px rgba(15, 23, 42, 0.08);
        }
        .callout-info {
            background-color: #EFF6FF;
            border-color: #BFDBFE;
            border-left-color: #2563EB;
            color: #1E3A8A;
        }
        .callout-success {
            background-color: #ECFDF5;
            border-color: #A7F3D0;
            border-left-color: #059669;
            color: #065F46;
        }
        .callout-warning {
            background-color: #FFFBEB;
            border-color: #FDE68A;
            border-left-color: #D97706;
            color: #78350F;
        }
        .callout-danger {
            background-color: #FEF2F2;
            border-color: #FECACA;
            border-left-color: #DC2626;
            color: #7F1D1D;
        }
        .callout-title {
            font-weight: 700;
            margin-bottom: 0.25rem;
        }

        /* Sleek Pill-Style Tabs with Hover Effect */
        div[data-testid="stTabs"] [role="tablist"] {
            background: #EAF1FB;
            padding: 0.32rem;
            border-radius: 12px;
            gap: 0.3rem;
            border: 1px solid #D5E2F4;
        }
        div[data-testid="stTabs"] button[role="tab"] {
            font-weight: 600;
            font-size: 0.9rem;
            padding: 0.5rem 0.95rem;
            border-radius: 9px;
            color: #475569;
            border: 1px solid transparent;
            transition: background-color 0.18s ease, color 0.18s ease, transform 0.18s ease, box-shadow 0.18s ease;
        }
        div[data-testid="stTabs"] button[role="tab"]:hover {
            background-color: #DCE9FA;
            color: #1D4ED8;
            transform: translateY(-1px);
        }
        div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
            color: #1D4ED8;
            background-color: #FFFFFF;
            border: 1px solid #BFDBFE;
            box-shadow: 0 3px 8px rgba(37, 99, 235, 0.12);
        }

        /* Expanders & DataFrames */
        div[data-testid="stExpander"] {
            background-color: #FFFFFF;
            border: 1px solid #DCE7F5 !important;
            border-radius: 12px !important;
            transition: border-color 0.18s ease, box-shadow 0.18s ease;
        }
        div[data-testid="stExpander"]:hover {
            border-color: #93C5FD !important;
            box-shadow: 0 4px 12px -4px rgba(37, 99, 235, 0.1);
        }
        div[data-testid="stDataFrame"] {
            border-radius: 12px;
            overflow: hidden;
            border: 1px solid #DCE7F5;
            background: #FFFFFF;
        }

        /* Tutor Modal Step Cards */
        .tutor-card {
            background: linear-gradient(135deg, #FFFFFF 0%, #F8FBFF 100%);
            border: 1px solid #CFE0F7;
            border-left: 5px solid #2563EB;
            border-radius: 14px;
            padding: 1.05rem 1.25rem;
            margin: 0.45rem 0 0.75rem 0;
        }
        .tutor-step-badge {
            display: inline-block;
            background: #DBEAFE;
            color: #1D4ED8;
            font-size: 0.74rem;
            font-weight: 700;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            margin-bottom: 0.45rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero(
    dataset_name: str,
    n_rows: int,
    n_cols: int,
    source_label: str,
    task_label: str = "Ready for Analysis",
) -> None:
    """Render the bright, eye-friendly top academic hero header."""
    safe_name = html.escape(dataset_name)
    safe_source = html.escape(source_label)
    safe_task = html.escape(task_label)
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-eyebrow">CRISP-DM Academic Research Workbench</div>
            <div class="hero-title">Dashboard Sains Data Edukasi &amp; Pipeline Data Mining</div>
            <div class="hero-subtitle">
                Platform analisis terpandu berstandar publikasi ilmiah:
                <strong>Narasi &amp; Dataset</strong> &rarr; <strong>EDA &amp; Uji Statistik</strong> &rarr;
                <strong>Preprocessing Bebas Leakage</strong> &rarr; <strong>Clustering</strong> &rarr;
                <strong>Modeling</strong> &rarr; <strong>Ekspor Paper</strong>.
            </div>
            <div class="hero-badges">
                <span class="hero-badge" title="Dataset yang sedang aktif dianalisis">Dataset: {safe_name}</span>
                <span class="hero-badge" title="Jumlah observasi dan kolom fitur">Dimensi: {n_rows:,} baris &times; {n_cols} kolom</span>
                <span class="hero-badge" title="Asal dan status keaslian data">Sumber: {safe_source}</span>
                <span class="hero-badge" title="Target dan jenis tugas data mining aktif">Status: {safe_task}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_callout(title: str, body_html: str, variant: str = "info") -> None:
    """Render a styled semantic callout card."""
    valid_variants = {"info", "success", "warning", "danger"}
    style = variant if variant in valid_variants else "info"
    safe_title = html.escape(title)
    st.markdown(
        f"""
        <div class="callout-box callout-{style}">
            <div class="callout-title">{safe_title}</div>
            <div>{body_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def apply_academic_theme(fig: go.Figure, height: int | None = None) -> go.Figure:
    """Apply clean, soothing light publication styling to any Plotly figure."""
    layout_kwargs: dict = {
        "template": "plotly_white",
        "font": {"family": "Plus Jakarta Sans, sans-serif", "color": "#1E293B", "size": 12},
        "title_font": {"size": 15, "color": "#0F172A"},
        "paper_bgcolor": "rgba(255,255,255,1)",
        "plot_bgcolor": "rgba(248,251,255,0.75)",
        "margin": {"l": 50, "r": 25, "t": 55, "b": 45},
        "legend": {
            "bgcolor": "rgba(255,255,255,0.92)",
            "bordercolor": "#DCE7F5",
            "borderwidth": 1,
        },
    }
    if height is not None:
        layout_kwargs["height"] = height
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(showgrid=True, gridcolor="#E2E8F0", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#E2E8F0", zeroline=False)
    return fig
