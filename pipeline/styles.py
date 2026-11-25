"""UI styling, academic theme configuration, and reusable visual components."""

from __future__ import annotations

import html
import plotly.graph_objects as go
import streamlit as st

ACADEMIC_PALETTE = [
    "#1D4ED8",  # Royal Blue
    "#0D9488",  # Teal
    "#D97706",  # Amber
    "#DC2626",  # Crimson
    "#7C3AED",  # Violet
    "#0284C7",  # Sky
    "#059669",  # Emerald
    "#DB2777",  # Rose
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
    """Inject refined academic editorial CSS into the Streamlit page."""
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
            background-color: #F8FAFC;
            color: #0F172A;
        }

        /* Sidebar polish */
        section[data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E2E8F0;
        }

        section[data-testid="stSidebar"] .block-container {
            padding-top: 1.5rem;
        }

        /* Hero Banner (Crisp Bright Light Theme) */
        .hero-card {
            background: linear-gradient(135deg, #FFFFFF 0%, #EFF6FF 55%, #F0FDFA 100%);
            border-radius: 16px;
            padding: 1.6rem 1.9rem;
            color: #0F172A;
            margin-bottom: 1.15rem;
            box-shadow: 0 4px 16px rgba(15, 23, 42, 0.05);
            border: 1px solid #CBD5E1;
            border-left: 6px solid #1D4ED8;
        }
        .hero-eyebrow {
            display: inline-block;
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.07em;
            text-transform: uppercase;
            color: #0F766E;
            background: #CCFBF1;
            border: 1px solid #99F6E4;
            padding: 0.24rem 0.7rem;
            border-radius: 999px;
            margin-bottom: 0.6rem;
        }
        .hero-title {
            font-size: 1.8rem;
            font-weight: 800;
            line-height: 1.2;
            margin: 0 0 0.4rem 0;
            color: #0F172A;
        }
        .hero-subtitle {
            font-size: 0.95rem;
            line-height: 1.55;
            color: #334155;
            margin: 0 0 0.95rem 0;
            max-width: 76ch;
        }
        .hero-badges {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
        }
        .hero-badge {
            background: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-radius: 8px;
            padding: 0.3rem 0.7rem;
            font-size: 0.81rem;
            font-weight: 600;
            color: #1E3A8A;
        }

        /* Permanent Dataset Narrative Watermark Card */
        .narrative-watermark-card {
            position: relative;
            overflow: hidden;
            background: linear-gradient(125deg, #FFFFFF 0%, #F8FAFC 60%, #EFF6FF 100%);
            border: 1px solid #CBD5E1;
            border-left: 6px solid #0D9488;
            border-radius: 14px;
            padding: 1.35rem 1.65rem;
            margin: 0.35rem 0 1.15rem 0;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
        }
        .watermark-ghost {
            position: absolute;
            right: -10px;
            top: 50%;
            transform: translateY(-50%) rotate(-8deg);
            font-size: 3.1rem;
            font-weight: 800;
            letter-spacing: 0.08em;
            color: rgba(29, 78, 216, 0.055);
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
            padding: 0.2rem 0.62rem;
            border-radius: 999px;
            letter-spacing: 0.03em;
        }
        .wm-pill-primary {
            background: #DBEAFE;
            color: #1E40AF;
            border: 1px solid #BFDBFE;
        }
        .wm-pill-neutral {
            background: #F1F5F9;
            color: #334155;
            border: 1px solid #E2E8F0;
        }
        .wm-pill-teal {
            background: #CCFBF1;
            color: #115E59;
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

        /* Metric cards */
        div[data-testid="stMetric"] {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 3px solid #1D4ED8;
            border-radius: 12px;
            padding: 0.9rem 1.05rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
        }
        div[data-testid="stMetric"] label {
            color: #475569 !important;
            font-weight: 600 !important;
            font-size: 0.82rem !important;
        }
        div[data-testid="stMetric"] [data-testid="stMetricValue"] {
            color: #0F172A !important;
            font-weight: 700 !important;
            font-variant-numeric: tabular-nums;
        }

        /* Section cards & Callouts */
        .section-header {
            font-size: 1.15rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0.5rem 0 0.75rem 0;
            padding-bottom: 0.35rem;
            border-bottom: 2px solid #E2E8F0;
        }

        .callout-box {
            border-radius: 10px;
            padding: 0.95rem 1.15rem;
            margin: 0.75rem 0;
            border: 1px solid transparent;
            border-left-width: 4px;
            font-size: 0.92rem;
            line-height: 1.55;
        }
        .callout-info {
            background-color: #EFF6FF;
            border-color: #BFDBFE;
            border-left-color: #1D4ED8;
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

        /* Tabs */
        div[data-testid="stTabs"] button[role="tab"] {
            font-weight: 600;
            font-size: 0.92rem;
            padding: 0.55rem 0.95rem;
            border-radius: 8px 8px 0 0;
            color: #475569;
        }
        div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
            color: #1D4ED8;
            background-color: #FFFFFF;
            border-bottom: 2px solid #1D4ED8;
        }

        /* Dataset card */
        .catalog-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.75rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }

        /* Clean dataframes */
        div[data-testid="stDataFrame"] {
            border-radius: 10px;
            overflow: hidden;
            border: 1px solid #E2E8F0;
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
    """Render the top academic hero header with live dataset status badges."""
    safe_name = html.escape(dataset_name)
    safe_source = html.escape(source_label)
    safe_task = html.escape(task_label)
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-eyebrow">CRISP-DM Academic Research Workbench</div>
            <div class="hero-title">Educational &amp; General Data Mining Pipeline</div>
            <div class="hero-subtitle">
                Sistem analisis data end-to-end berstandar publikasi ilmiah:
                <strong>Ingesti Dinamis</strong> &rarr; <strong>EDA &amp; Uji Hipotesis</strong> &rarr;
                <strong>Preprocessing Bebas Leakage</strong> &rarr; <strong>Clustering</strong> &rarr;
                <strong>Evaluasi Model</strong> &rarr; <strong>Ekspor Tabel &amp; Draf Paper</strong>.
            </div>
            <div class="hero-badges">
                <span class="hero-badge">Dataset: {safe_name}</span>
                <span class="hero-badge">Dimensi: {n_rows:,} baris &times; {n_cols} kolom</span>
                <span class="hero-badge">Sumber: {safe_source}</span>
                <span class="hero-badge">Status: {safe_task}</span>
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
    """Apply clean publication-ready styling to any Plotly figure."""
    layout_kwargs: dict = {
        "template": "plotly_white",
        "font": {"family": "Plus Jakarta Sans, sans-serif", "color": "#0F172A", "size": 12},
        "title_font": {"size": 15, "color": "#0F172A"},
        "paper_bgcolor": "rgba(255,255,255,1)",
        "plot_bgcolor": "rgba(248,250,252,0.6)",
        "margin": {"l": 50, "r": 25, "t": 55, "b": 45},
        "legend": {
            "bgcolor": "rgba(255,255,255,0.85)",
            "bordercolor": "#E2E8F0",
            "borderwidth": 1,
        },
    }
    if height is not None:
        layout_kwargs["height"] = height
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(showgrid=True, gridcolor="#E2E8F0", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#E2E8F0", zeroline=False)
    return fig
