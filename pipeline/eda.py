"""Exploratory Data Analysis (EDA), data quality audit, and statistical hypothesis testing."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

from pipeline.data_manager import DatasetProfile
from pipeline.styles import (
    ACADEMIC_PALETTE,
    HIGH_RES_PLOTLY_CONFIG,
    apply_academic_theme,
    render_callout,
)


def _format_sig_badge(p_val: float) -> str:
    if pd.isna(p_val):
        return "-"
    if p_val < 0.001:
        return "*** (p < 0.001)"
    if p_val < 0.01:
        return "** (p < 0.01)"
    if p_val < 0.05:
        return "* (p < 0.05)"
    return "ns"


def compute_numeric_summary(df: pd.DataFrame, num_cols: list[str]) -> pd.DataFrame:
    """Compute publication-ready univariate descriptive statistics for numeric columns."""
    rows: list[dict[str, Any]] = []
    for col in num_cols:
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        n = len(s)
        if n == 0:
            continue
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        lower_fence = q1 - 1.5 * iqr
        upper_fence = q3 + 1.5 * iqr
        n_outliers = int(((s < lower_fence) | (s > upper_fence)).sum()) if iqr > 0 else 0

        norm_p = np.nan
        if 3 <= n <= 5000 and float(s.std(ddof=1)) > 0:
            try:
                _, norm_p = stats.shapiro(s)
            except Exception:
                norm_p = np.nan
        elif n > 5000 and float(s.std(ddof=1)) > 0:
            try:
                _, norm_p = stats.normaltest(s)
            except Exception:
                norm_p = np.nan

        rows.append(
            {
                "Fitur": col,
                "N": n,
                "Missing": int(df[col].isna().sum()),
                "Mean": round(float(s.mean()), 4),
                "SD": round(float(s.std(ddof=1)) if n > 1 else 0.0, 4),
                "Median": round(float(s.median()), 4),
                "IQR": round(iqr, 4),
                "Min": round(float(s.min()), 4),
                "Max": round(float(s.max()), 4),
                "Skewness": round(float(s.skew()) if n > 2 else 0.0, 4),
                "Kurtosis": round(float(s.kurtosis()) if n > 3 else 0.0, 4),
                "Outliers (IQR)": n_outliers,
                "Outliers (%)": round(n_outliers / n * 100, 2),
                "Normality p": round(float(norm_p), 4) if not pd.isna(norm_p) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def compute_categorical_summary(df: pd.DataFrame, cat_cols: list[str]) -> pd.DataFrame:
    """Compute univariate summary statistics for categorical/boolean columns."""
    rows: list[dict[str, Any]] = []
    for col in cat_cols:
        s = df[col].dropna().astype(str)
        n = len(s)
        if n == 0:
            continue
        vc = s.value_counts()
        mode_val = str(vc.index[0])
        mode_count = int(vc.iloc[0])
        top3 = ", ".join(f"{idx} ({cnt})" for idx, cnt in vc.head(3).items())
        rows.append(
            {
                "Fitur": col,
                "N": n,
                "Missing": int(df[col].isna().sum()),
                "Unique": int(s.nunique()),
                "Modus": mode_val,
                "Frekuensi Modus": mode_count,
                "Proporsi Modus (%)": round(mode_count / n * 100, 2),
                "Top 3 Kategori": top3,
            }
        )
    return pd.DataFrame(rows)


def compute_hypothesis_tests(
    df: pd.DataFrame,
    group_series: pd.Series,
    group_name: str,
    num_cols: list[str],
    cat_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run non-parametric & parametric hypothesis tests against a discrete grouping variable.

    Returns (numeric_tests_df, categorical_tests_df).
    """
    valid_mask = group_series.notna()
    g_clean = group_series.loc[valid_mask].astype(str)
    groups = [g for g in g_clean.unique() if g != "nan"]

    if len(groups) < 2 or len(groups) > 12:
        return pd.DataFrame(), pd.DataFrame()

    num_rows: list[dict[str, Any]] = []
    for col in num_cols:
        if col == group_name:
            continue
        vals = pd.to_numeric(df.loc[valid_mask, col], errors="coerce")
        sub = pd.DataFrame({"val": vals, "grp": g_clean}).dropna()
        grouped_arrays = [sub.loc[sub["grp"] == g, "val"].values for g in groups]
        grouped_arrays = [arr for arr in grouped_arrays if len(arr) >= 2]
        if len(grouped_arrays) < 2:
            continue

        # Check non-constant variation across all samples
        if np.std(sub["val"].values) == 0:
            continue

        try:
            if len(grouped_arrays) == 2:
                stat_np, p_np = stats.mannwhitneyu(grouped_arrays[0], grouped_arrays[1], alternative="two-sided")
                stat_p, p_p = stats.ttest_ind(grouped_arrays[0], grouped_arrays[1], equal_var=False)
                n1, n2 = len(grouped_arrays[0]), len(grouped_arrays[1])
                # Rank-biserial correlation from Mann-Whitney U
                eff = 1.0 - (2.0 * stat_np) / max(n1 * n2, 1)
                test_np_name = "Mann-Whitney U"
                test_p_name = "Welch t-test"
                eff_label = f"r_rb = {abs(eff):.3f}"
            else:
                stat_np, p_np = stats.kruskal(*grouped_arrays)
                stat_p, p_p = stats.f_oneway(*grouped_arrays)
                n_total = sum(len(a) for a in grouped_arrays)
                k = len(grouped_arrays)
                # Epsilon-squared for Kruskal-Wallis
                eff = max(0.0, (stat_np - k + 1) / max(n_total - k, 1))
                test_np_name = "Kruskal-Wallis H"
                test_p_name = "One-Way ANOVA"
                eff_label = f"eps^2 = {eff:.3f}"

            num_rows.append(
                {
                    "Fitur Numerik": col,
                    "Uji Non-Parametrik": test_np_name,
                    "Statistik (NP)": round(float(stat_np), 4),
                    "p-value (NP)": float(p_np),
                    "Uji Parametrik": test_p_name,
                    "p-value (Param)": float(p_p),
                    "Effect Size": eff_label,
                    "Signifikansi": _format_sig_badge(float(p_np)),
                }
            )
        except Exception:
            continue

    num_tests_df = pd.DataFrame(num_rows)
    if not num_tests_df.empty:
        num_tests_df = num_tests_df.sort_values("p-value (NP)", ascending=True).reset_index(drop=True)

    cat_rows: list[dict[str, Any]] = []
    for col in cat_cols:
        if col == group_name:
            continue
        sub = pd.DataFrame({"feat": df.loc[valid_mask, col].astype(str), "grp": g_clean}).dropna()
        if sub["feat"].nunique() < 2 or sub["feat"].nunique() > 30:
            continue
        ct = pd.crosstab(sub["feat"], sub["grp"])
        if ct.shape[0] < 2 or ct.shape[1] < 2:
            continue
        try:
            chi2, p_chi, dof, _ = stats.chi2_contingency(ct)
            n_obs = ct.to_numpy().sum()
            min_dim = min(ct.shape[0] - 1, ct.shape[1] - 1)
            cramers_v = float(np.sqrt(chi2 / max(n_obs * min_dim, 1))) if min_dim > 0 else 0.0
            cat_rows.append(
                {
                    "Fitur Kategorikal": col,
                    "Chi-Square": round(float(chi2), 4),
                    "df": int(dof),
                    "p-value": float(p_chi),
                    "Cramer's V": round(cramers_v, 4),
                    "Signifikansi": _format_sig_badge(float(p_chi)),
                }
            )
        except Exception:
            continue

    cat_tests_df = pd.DataFrame(cat_rows)
    if not cat_tests_df.empty:
        cat_tests_df = cat_tests_df.sort_values("p-value", ascending=True).reset_index(drop=True)

    return num_tests_df, cat_tests_df


def render_eda_tab(
    df: pd.DataFrame,
    profile: DatasetProfile,
    dataset_key: str,
    suggested_target: str | None = None,
) -> None:
    """Render the complete Exploratory Data Analysis & Statistical Testing tab."""
    st.markdown('<div class="section-header">Exploratory Data Analysis (EDA) &amp; Uji Statistik</div>', unsafe_allow_html=True)

    # Interactive segment filter for live dashboard exploration
    df_eda = df
    filterable_cats = [c for c in profile.categorical_cols if 2 <= df[c].nunique(dropna=True) <= 15]
    if filterable_cats:
        with st.expander("Filter Segmen Data Interaktif (Opsional untuk Eksplorasi Dashboard)", expanded=False):
            f_col1, f_col2 = st.columns([1, 2])
            with f_col1:
                flt_col = st.selectbox(
                    "Filter berdasarkan kategori:",
                    ["(Tampilkan Semua Data)"] + filterable_cats,
                    key=f"eda_flt_col_{dataset_key}",
                )
            with f_col2:
                if flt_col != "(Tampilkan Semua Data)":
                    opts = sorted(df[flt_col].dropna().astype(str).unique().tolist())
                    picked_vals = st.multiselect(
                        f"Nilai `{flt_col}` yang ditampilkan:",
                        options=opts,
                        default=opts,
                        key=f"eda_flt_vals_{dataset_key}_{flt_col}",
                    )
                    if picked_vals:
                        df_eda = df[df[flt_col].astype(str).isin(picked_vals)].copy()
                    else:
                        st.warning("Tidak ada kategori dipilih; menampilkan semua data.")

    if len(df_eda) != len(df):
        st.caption(f"Menampilkan irisan segmen aktif: **{len(df_eda):,}** dari **{len(df):,}** baris total.")

    df = df_eda
    # Top KPI strip
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Baris", f"{len(df):,}")
    k2.metric("Total Kolom", f"{df.shape[1]}")
    k3.metric("Numerik / Kategorikal", f"{len(profile.numeric_cols)} / {len(profile.categorical_cols)}")
    k4.metric("Missing Cells", f"{int(df.isna().sum().sum()):,}", delta=f"{round(df.isna().sum().sum() / max(df.size, 1) * 100, 2)}%", delta_color="off")
    k5.metric("Baris Duplikat", f"{int(df.duplicated().sum()):,}")

    sub_preview, sub_stats, sub_viz, sub_tests = st.tabs(
        [
            "1. Kualitas Data & Skema",
            "2. Statistik Deskriptif",
            "3. Visualisasi Univariat & Bivariat",
            "4. Uji Hipotesis & Korelasi",
        ]
    )

    num_cols = profile.numeric_cols
    cat_cols = profile.categorical_cols

    # --- SUBTAB 1: DATA QUALITY & SCHEMA ---
    with sub_preview:
        col_ctl1, col_ctl2 = st.columns([2, 1])
        with col_ctl1:
            preview_mode = st.radio(
                "Mode Pratinjau Baris:",
                ["20 Baris Pertama", "20 Baris Terakhir", "Sampel Acak (20 Baris)"],
                horizontal=True,
                key=f"eda_prev_mode_{dataset_key}",
            )
        with col_ctl2:
            n_show = min(20, len(df))

        if preview_mode == "20 Baris Pertama":
            st.dataframe(df.head(n_show), width="stretch")
        elif preview_mode == "20 Baris Terakhir":
            st.dataframe(df.tail(n_show), width="stretch")
        else:
            st.dataframe(df.sample(n=n_show, random_state=42) if len(df) > 0 else df, width="stretch")

        st.markdown("##### Profil Skema & Deteksi Peran Kolom Otomatis")
        st.dataframe(profile.col_metadata, width="stretch", hide_index=True)

        # Quality alerts
        issues: list[str] = []
        if profile.missing_cells > 0:
            issues.append(f"Terdapat **{profile.missing_cells:,} sel kosong ({profile.missing_pct}%)** — atur strategi imputasi di tab **Preprocessing**.")
        if profile.duplicate_rows > 0:
            issues.append(f"Ditemukan **{profile.duplicate_rows:,} baris duplikat**.")
        if profile.id_cols:
            issues.append(f"Kolom terdeteksi sebagai ID/Unik: `{', '.join(profile.id_cols)}` (disarankan di-drop sebelum modeling).")
        if profile.constant_cols:
            issues.append(f"Kolom konstan (varians 0): `{', '.join(profile.constant_cols)}` (tidak informatif untuk ML).")
        if profile.high_cardinality_cols:
            issues.append(f"Kolom kategorikal kardinalitas tinggi (>30 kategori): `{', '.join(profile.high_cardinality_cols)}`.")

        if issues:
            render_callout(
                "Temuan Audit Kualitas Data",
                "<ul>" + "".join(f"<li>{item}</li>" for item in issues) + "</ul>",
                variant="warning",
            )
        else:
            render_callout(
                "Kualitas Data Prima",
                "Tidak ditemukan missing value, baris duplikat, kolom konstan, maupun kolom ID pengganggu.",
                variant="success",
            )

    # --- SUBTAB 2: DESCRIPTIVE STATISTICS ---
    with sub_stats:
        num_summary = compute_numeric_summary(df, num_cols)
        cat_summary = compute_categorical_summary(df, cat_cols)

        st.session_state["eda_summary"] = {
            "num_summary": num_summary,
            "cat_summary": cat_summary,
        }

        st.markdown("##### Statistik Deskriptif Univariat — Fitur Numerik (Mean, SD, Median, IQR, Kemencengan/Skewness, Kurtosis, Normalitas)")
        st.caption("Analisis univariat memeriksa distribusi tiap kolom secara individual termasuk tingkat kemencengan (*skewness*) dan sebaran.")
        if not num_summary.empty:
            styled_num = num_summary.style.background_gradient(
                cmap="Blues", subset=["Mean", "SD"]
            ).format(
                {
                    "Mean": "{:.3f}",
                    "SD": "{:.3f}",
                    "Median": "{:.3f}",
                    "IQR": "{:.3f}",
                    "Min": "{:.3f}",
                    "Max": "{:.3f}",
                    "Skewness": "{:.3f}",
                    "Kurtosis": "{:.3f}",
                    "Outliers (%)": "{:.2f}",
                    "Normality p": "{:.4f}",
                },
                na_rep="-",
            )
            st.dataframe(styled_num, width="stretch", hide_index=True)
            st.download_button(
                "Unduh Tabel Statistik Numerik (CSV)",
                data=num_summary.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"descriptive_numeric_{dataset_key}.csv",
                mime="text/csv",
                key=f"dl_desc_num_{dataset_key}",
            )
        else:
            st.info("Tidak ada kolom numerik pada dataset ini.")

        st.divider()
        st.markdown("##### Statistik Deskriptif Univariat — Fitur Kategorikal (Modus & Proporsi)")
        if not cat_summary.empty:
            st.dataframe(cat_summary, width="stretch", hide_index=True)
            st.download_button(
                "Unduh Tabel Statistik Kategorikal (CSV)",
                data=cat_summary.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"descriptive_categorical_{dataset_key}.csv",
                mime="text/csv",
                key=f"dl_desc_cat_{dataset_key}",
            )
        else:
            st.info("Tidak ada kolom kategorikal pada dataset ini.")

    # --- SUBTAB 3: UNIVARIATE & BIVARIATE VISUALIZATION ---
    with sub_viz:
        all_viz_cols = num_cols + cat_cols
        if not all_viz_cols:
            st.warning("Tidak ada kolom yang dapat divisualisasikan.")
        else:
            st.markdown("##### Analisis Univariat")
            c_uni1, c_uni2 = st.columns([2, 1])
            with c_uni1:
                default_uni_idx = all_viz_cols.index(suggested_target) if suggested_target in all_viz_cols else 0
                dist_col = st.selectbox(
                    "Pilih kolom untuk inspeksi distribusi:",
                    all_viz_cols,
                    index=default_uni_idx,
                    key=f"eda_uni_col_{dataset_key}",
                )
            with c_uni2:
                hue_options = ["Tanpa Grouping"] + [c for c in cat_cols if c != dist_col and df[c].nunique() <= 12]
                uni_hue = st.selectbox(
                    "Kelompokkan warna berdasarkan:",
                    hue_options,
                    key=f"eda_uni_hue_{dataset_key}",
                )
                hue_col = None if uni_hue == "Tanpa Grouping" else uni_hue

            if dist_col in num_cols:
                fig_uni = px.histogram(
                    df,
                    x=dist_col,
                    color=hue_col,
                    marginal="box",
                    barmode="overlay" if hue_col else "relative",
                    opacity=0.82 if hue_col else 0.9,
                    color_discrete_sequence=ACADEMIC_PALETTE,
                    title=f"Distribusi {dist_col}" + (f" menurut {hue_col}" if hue_col else ""),
                )
                apply_academic_theme(fig_uni, height=430)
                st.plotly_chart(fig_uni, width="stretch", config=HIGH_RES_PLOTLY_CONFIG)
            else:
                # Safe value_counts handling compatible with Pandas 2.x and 3.x
                vc = df[dist_col].fillna("Missing").astype(str).value_counts().head(25)
                vc_df = pd.DataFrame(
                    {
                        dist_col: vc.index.astype(str),
                        "Jumlah": vc.values,
                        "Persentase (%)": np.round(vc.values / max(len(df), 1) * 100, 2),
                    }
                )
                fig_bar = px.bar(
                    vc_df,
                    x=dist_col,
                    y="Jumlah",
                    color=dist_col,
                    text="Persentase (%)",
                    color_discrete_sequence=ACADEMIC_PALETTE,
                    title=f"Distribusi Kategori: {dist_col}",
                )
                fig_bar.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                fig_bar.update_layout(showlegend=False)
                apply_academic_theme(fig_bar, height=430)
                st.plotly_chart(fig_bar, width="stretch", config=HIGH_RES_PLOTLY_CONFIG)

            st.divider()
            st.markdown("##### Analisis Bivariat Dinamis")

            bv_col1, bv_col2, bv_col3 = st.columns(3)
            with bv_col1:
                x_var = st.selectbox("Variabel X:", all_viz_cols, index=0, key=f"eda_bv_x_{dataset_key}")
            with bv_col2:
                y_default = min(1, len(all_viz_cols) - 1)
                if suggested_target in all_viz_cols and suggested_target != x_var:
                    y_default = all_viz_cols.index(suggested_target)
                y_var = st.selectbox("Variabel Y:", all_viz_cols, index=y_default, key=f"eda_bv_y_{dataset_key}")
            with bv_col3:
                bv_hue_opts = ["Tanpa Warna"] + [c for c in cat_cols if c not in {x_var, y_var} and df[c].nunique() <= 12]
                bv_hue_sel = st.selectbox("Warna / Segmentasi:", bv_hue_opts, key=f"eda_bv_hue_{dataset_key}")
                bv_hue = None if bv_hue_sel == "Tanpa Warna" else bv_hue_sel

            if x_var in num_cols and y_var in num_cols:
                clean_xy = df[[x_var, y_var]].apply(pd.to_numeric, errors="coerce").dropna()
                if len(clean_xy) >= 3 and x_var != y_var:
                    r_pearson, p_pearson = stats.pearsonr(clean_xy[x_var], clean_xy[y_var])
                    r_spearman, p_spearman = stats.spearmanr(clean_xy[x_var], clean_xy[y_var])
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Korelasi Pearson (r)", f"{r_pearson:.4f}", delta=f"p = {p_pearson:.4g}", delta_color="off")
                    m2.metric("Korelasi Spearman (rho)", f"{r_spearman:.4f}", delta=f"p = {p_spearman:.4g}", delta_color="off")
                    m3.metric("Sampel Valid (N)", f"{len(clean_xy):,}")

                fig_bv = px.scatter(
                    df,
                    x=x_var,
                    y=y_var,
                    color=bv_hue,
                    opacity=0.72,
                    color_discrete_sequence=ACADEMIC_PALETTE,
                    title=f"Scatter Plot: {x_var} vs {y_var}",
                )
                if len(clean_xy) >= 3 and x_var != y_var and clean_xy[x_var].std() > 0:
                    slope, intercept = np.polyfit(clean_xy[x_var], clean_xy[y_var], 1)
                    x_line = np.linspace(clean_xy[x_var].min(), clean_xy[x_var].max(), 50)
                    fig_bv.add_trace(
                        go.Scatter(
                            x=x_line,
                            y=slope * x_line + intercept,
                            mode="lines",
                            name="Linear Trendline",
                            line={"color": "#DC2626", "width": 2, "dash": "dash"},
                        )
                    )
                apply_academic_theme(fig_bv, height=450)
                st.plotly_chart(fig_bv, width="stretch", config=HIGH_RES_PLOTLY_CONFIG)

            elif (x_var in cat_cols and y_var in num_cols) or (x_var in num_cols and y_var in cat_cols):
                cat_axis = x_var if x_var in cat_cols else y_var
                num_axis = y_var if y_var in num_cols else x_var
                plot_type = st.radio("Tipe Grafik:", ["Boxplot", "Violin Plot"], horizontal=True, key=f"eda_bv_type_{dataset_key}")
                if plot_type == "Boxplot":
                    fig_bv = px.box(
                        df,
                        x=cat_axis,
                        y=num_axis,
                        color=bv_hue or cat_axis,
                        points="outliers",
                        color_discrete_sequence=ACADEMIC_PALETTE,
                        title=f"Perbandingan {num_axis} berdasarkan {cat_axis}",
                    )
                else:
                    fig_bv = px.violin(
                        df,
                        x=cat_axis,
                        y=num_axis,
                        color=bv_hue or cat_axis,
                        box=True,
                        color_discrete_sequence=ACADEMIC_PALETTE,
                        title=f"Distribusi Violin {num_axis} berdasarkan {cat_axis}",
                    )
                apply_academic_theme(fig_bv, height=450)
                st.plotly_chart(fig_bv, width="stretch", config=HIGH_RES_PLOTLY_CONFIG)

            else:
                ct = pd.crosstab(df[x_var].astype(str), df[y_var].astype(str), normalize="index") * 100
                ct_long = ct.reset_index().melt(id_vars=x_var, var_name=y_var, value_name="Persentase (%)")
                fig_bv = px.bar(
                    ct_long,
                    x=x_var,
                    y="Persentase (%)",
                    color=y_var,
                    barmode="stack",
                    color_discrete_sequence=ACADEMIC_PALETTE,
                    title=f"Proporsi {y_var} menurut {x_var} (%)",
                )
                apply_academic_theme(fig_bv, height=450)
                st.plotly_chart(fig_bv, width="stretch", config=HIGH_RES_PLOTLY_CONFIG)

    # --- SUBTAB 4: HYPOTHESIS TESTS & CORRELATION ---
    with sub_tests:
        st.markdown("##### Uji Signifikansi Statistik (Siap Kutip di Bagian Hasil Paper)")
        candidate_group_cols = [c for c in df.columns if c not in set(profile.id_cols) | set(profile.constant_cols)]

        if not candidate_group_cols:
            st.info("Tidak ada kolom yang memenuhi syarat untuk uji hipotesis.")
        else:
            def_idx = candidate_group_cols.index(suggested_target) if suggested_target in candidate_group_cols else 0
            group_col = st.selectbox(
                "Pilih Kolom Target / Pembanding untuk Uji Hipotesis:",
                candidate_group_cols,
                index=def_idx,
                key=f"eda_hyp_col_{dataset_key}",
            )

            raw_group = df[group_col]
            if group_col in num_cols and raw_group.nunique(dropna=True) > 10:
                split_val = float(raw_group.median())
                split_thresh = st.number_input(
                    f"`{group_col}` bersifat kontinu ({raw_group.nunique()} nilai unik). Ambang batas split High vs Low untuk uji beda kelompok:",
                    value=round(split_val, 2),
                    key=f"eda_hyp_thresh_{dataset_key}",
                )
                group_series = pd.Series(
                    np.where(raw_group >= split_thresh, f">= {split_thresh}", f"< {split_thresh}"),
                    index=df.index,
                )
                st.caption(f"Perbandingan kelompok: **< {split_thresh}** vs **>= {split_thresh}**")
            else:
                group_series = raw_group

            num_tests_df, cat_tests_df = compute_hypothesis_tests(
                df, group_series, group_col, num_cols, cat_cols
            )
            st.session_state["eda_hypothesis"] = {
                "group_col": group_col,
                "num_tests": num_tests_df,
                "cat_tests": cat_tests_df,
            }

            if not num_tests_df.empty:
                st.markdown("**Uji Beda Fitur Numerik Antar Kelompok (Mann-Whitney / Kruskal-Wallis & Welch t-test / ANOVA)**")
                st.dataframe(
                    num_tests_df.style.format({"p-value (NP)": "{:.4g}", "p-value (Param)": "{:.4g}"}),
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.info("Tidak ada fitur numerik yang dapat diuji terhadap variabel pengelompokan ini.")

            if not cat_tests_df.empty:
                st.markdown("**Uji Asosiasi Fitur Kategorikal (Chi-Square & Cramer's V)**")
                st.dataframe(
                    cat_tests_df.style.format({"p-value": "{:.4g}", "Cramer's V": "{:.4f}"}),
                    width="stretch",
                    hide_index=True,
                )

        st.divider()
        st.markdown("##### Analisis Multivariat — Korelasi Antar Fitur Numerik (Heatmap)")
        st.caption("Analisis multivariat meninjau keterkaitan serentak banyak fitur; segmentasi multivariat lebih lanjut dianalisis di tab **Clustering**.")
        if len(num_cols) >= 2:
            corr_method = st.radio(
                "Metode Korelasi:",
                ["pearson", "spearman"],
                format_func=lambda m: "Pearson (Linear)" if m == "pearson" else "Spearman (Monoton / Non-Parametrik)",
                horizontal=True,
                key=f"eda_corr_method_{dataset_key}",
            )
            corr_cols = num_cols
            if len(num_cols) > 25:
                st.caption(f"Dataset memiliki {len(num_cols)} kolom numerik. Menampilkan 25 fitur dengan varians tertinggi agar heatmap tetap terbaca jelas.")
                variances = df[num_cols].var(numeric_only=True).sort_values(ascending=False)
                corr_cols = variances.head(25).index.tolist()

            corr_matrix = df[corr_cols].corr(method=corr_method)
            fig_hm = px.imshow(
                corr_matrix.round(2),
                text_auto=len(corr_cols) <= 16,
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                aspect="auto",
                title=f"Matriks Korelasi ({corr_method.title()})",
            )
            apply_academic_theme(fig_hm, height=max(460, min(780, len(corr_cols) * 28 + 140)))
            st.plotly_chart(fig_hm, width="stretch", config=HIGH_RES_PLOTLY_CONFIG)
        else:
            st.info("Heatmap korelasi membutuhkan minimal 2 fitur numerik.")
