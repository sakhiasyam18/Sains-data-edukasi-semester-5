"""Academic paper narrative generator, LaTeX booktabs exporter, and Markdown/HTML report builder."""

from __future__ import annotations

import html
from datetime import datetime
from typing import Any

import pandas as pd
import streamlit as st

from pipeline.data_manager import DatasetEntry, DatasetProfile
from pipeline.narratives import DatasetNarrative, build_paper_checklist_rows
from pipeline.preprocessing import PreparedPipelineData
from pipeline.styles import render_callout


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Render a DataFrame as a GitHub-flavored Markdown table without external dependencies."""
    if df is None or df.empty:
        return "_Tidak ada data._"
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows: list[str] = []
    for _, row in df.iterrows():
        cells = []
        for col in df.columns:
            val = row[col]
            if pd.isna(val):
                cells.append("-")
            elif isinstance(val, float):
                cells.append(f"{val:.4g}")
            else:
                cells.append(str(val).replace("|", "\\|"))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep, *rows])


def _escape_latex(text: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    out = str(text)
    for k, v in replacements.items():
        out = out.replace(k, v)
    return out


def df_to_latex_booktabs(df: pd.DataFrame, caption: str, label: str, max_rows: int = 30) -> str:
    """Convert a pandas DataFrame into a clean LaTeX booktabs table."""
    if df is None or df.empty:
        return "% Tabel kosong"

    sub = df.head(max_rows).copy()
    cols = list(sub.columns)
    col_spec = "l" + "r" * max(len(cols) - 1, 0)

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        f"\\caption{{{_escape_latex(caption)}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        " & ".join(_escape_latex(c) for c in cols) + r" \\",
        r"\midrule",
    ]
    for _, row in sub.iterrows():
        cells: list[str] = []
        for c in cols:
            val = row[c]
            if pd.isna(val):
                cells.append("-")
            elif isinstance(val, (float,)):
                cells.append(f"{val:.4g}")
            else:
                cells.append(_escape_latex(str(val)))
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines)


def build_paper_markdown(
    entry: DatasetEntry,
    profile: DatasetProfile,
    prepared: PreparedPipelineData | None,
    eda_summary: dict[str, Any] | None,
    eda_hyp: dict[str, Any] | None,
    clustering_res: dict[str, Any] | None,
    modeling_res: dict[str, Any] | None,
    lang: str = "id",
    narrative: DatasetNarrative | None = None,
    companion_reg: pd.DataFrame | None = None,
) -> str:
    """Generate a complete structured academic paper draft summary in Markdown."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    is_en = lang == "en"

    parts: list[str] = []
    if is_en:
        parts.append(f"# Research Analysis Report: {entry.name}")
        parts.append(f"*Generated automatically on {now_str} via Educational & General Data Mining Pipeline*\n")
        parts.append("## 1. Dataset Provenance, Narrative & Preprocessing Methodology")
        if narrative is not None:
            parts.append(f"**Data Provenance:** {narrative.is_original_real_data}\n")
            parts.append(f"**Domain Context:** {narrative.domain_story}\n")
            parts.append(f"**Research Problem:** {narrative.problem_statement}")
        parts.append(
            f"\nThe empirical dataset **{entry.name}** (source: *{entry.source}*) comprises "
            f"**{profile.n_rows:,} instances** and **{profile.n_cols} attributes** "
            f"({len(profile.numeric_cols)} numeric, {len(profile.categorical_cols)} categorical). "
            f"Initial data auditing recorded **{profile.missing_cells:,} missing cells ({profile.missing_pct}%)** "
            f"and **{profile.duplicate_rows:,} duplicate rows**."
        )
    else:
        parts.append(f"# Laporan Analisis Penelitian: {entry.name}")
        parts.append(f"*Dibuat otomatis pada {now_str} melalui Sistem Pipeline Data Mining*\n")
        parts.append("## 1. Cerita Dataset, Keaslian Data & Metodologi Preprocessing")
        if narrative is not None:
            parts.append(f"**Keaslian & Sumber Data:** {narrative.is_original_real_data}\n")
            parts.append(f"**Konteks Domain:** {narrative.domain_story}\n")
            parts.append(f"**Masalah Penelitian:** {narrative.problem_statement}")
        parts.append(
            f"\nDataset **{entry.name}** (sumber: *{entry.source}*) terdiri dari "
            f"**{profile.n_rows:,} sampel** dan **{profile.n_cols} atribut** "
            f"({len(profile.numeric_cols)} numerik, {len(profile.categorical_cols)} kategorikal). "
            f"Audit awal menemukan **{profile.missing_cells:,} sel kosong ({profile.missing_pct}%)** "
            f"serta **{profile.duplicate_rows:,} baris duplikat**."
        )

    if prepared is not None:
        rationale_txt = prepared.feature_rationale or "Seluruh fitur aman dipertahankan melalui preprocessing standar."
        if is_en:
            parts.append(
                f"\nAfter cleaning (`{prepared.missing_strategy}`, duplicate removal={prepared.remove_duplicates}), "
                f"**{prepared.n_rows_after:,} clean instances** were retained. "
                f"The modeling task was configured as **{prepared.task_type}** targeting `{prepared.target_description}`. "
                f"To prevent data leakage, {len(prepared.dropped_cols)} columns were excluded (`{', '.join(prepared.dropped_cols) or 'None'}`), "
                f"leaving **{prepared.X_raw.shape[1]} predictive features** encoded via `{prepared.encoding_method}` inside cross-validated scikit-learn pipelines.\n"
                f"**Feature Selection Rationale:** {rationale_txt}"
            )
        else:
            parts.append(
                f"\nSetelah tahap pembersihan (`{prepared.missing_strategy}`, hapus duplikat={prepared.remove_duplicates}), "
                f"diperoleh **{prepared.n_rows_after:,} sampel bersih**. "
                f"Tugas pemodelan ditetapkan sebagai **{prepared.task_type}** dengan target `{prepared.target_description}`. "
                f"Untuk mencegah *data leakage*, sebanyak {len(prepared.dropped_cols)} kolom dikeluarkan (`{', '.join(prepared.dropped_cols) or 'Tidak ada'}`), "
                f"sehingga tersisa **{prepared.X_raw.shape[1]} fitur prediktor** yang di-encode dengan `{prepared.encoding_method}` secara ketat di dalam *Pipeline* validasi silang.\n"
                f"**Alasan Ilmiah Seleksi Atribut:** {rationale_txt}"
            )

    # Section 2: Hypothesis tests
    parts.append("\n## 2. Exploratory Data Analysis & Statistical Significance" if is_en else "\n## 2. Temuan EDA & Uji Signifikansi Statistik")
    if eda_hyp and (not eda_hyp.get("num_tests", pd.DataFrame()).empty or not eda_hyp.get("cat_tests", pd.DataFrame()).empty):
        grp = eda_hyp.get("group_col", "-")
        num_t = eda_hyp.get("num_tests", pd.DataFrame())
        cat_t = eda_hyp.get("cat_tests", pd.DataFrame())
        sig_num = num_t[num_t["p-value (NP)"] < 0.05] if not num_t.empty else pd.DataFrame()
        sig_cat = cat_t[cat_t["p-value"] < 0.05] if not cat_t.empty else pd.DataFrame()

        if is_en:
            parts.append(f"Non-parametric hypothesis testing against `{grp}` revealed:")
            if not sig_num.empty:
                top_n = "; ".join(
                    f"`{r['Fitur Numerik']}` ({r['Uji Non-Parametrik']}, p={r['p-value (NP)']:.4g}, {r['Effect Size']})"
                    for _, r in sig_num.head(5).iterrows()
                )
                parts.append(f"- **Statistically significant numeric features (p < 0.05):** {top_n}.")
            if not sig_cat.empty:
                top_c = "; ".join(
                    f"`{r['Fitur Kategorikal']}` (Chi-Square={r['Chi-Square']}, p={r['p-value']:.4g}, V={r['Cramer\'s V']})"
                    for _, r in sig_cat.head(5).iterrows()
                )
                parts.append(f"- **Statistically significant categorical associations (p < 0.05):** {top_c}.")
            if sig_num.empty and sig_cat.empty:
                parts.append("- No individual features reached statistical significance at alpha = 0.05.")
        else:
            parts.append(f"Pengujian hipotesis non-parametrik terhadap `{grp}` menunjukkan:")
            if not sig_num.empty:
                top_n = "; ".join(
                    f"`{r['Fitur Numerik']}` ({r['Uji Non-Parametrik']}, p={r['p-value (NP)']:.4g}, {r['Effect Size']})"
                    for _, r in sig_num.head(5).iterrows()
                )
                parts.append(f"- **Fitur numerik berpengaruh signifikan (p < 0,05):** {top_n}.")
            if not sig_cat.empty:
                top_c = "; ".join(
                    f"`{r['Fitur Kategorikal']}` (Chi-Square={r['Chi-Square']}, p={r['p-value']:.4g}, V={r['Cramer\'s V']})"
                    for _, r in sig_cat.head(5).iterrows()
                )
                parts.append(f"- **Fitur kategorikal berasosiasi signifikan (p < 0,05):** {top_c}.")
            if sig_num.empty and sig_cat.empty:
                parts.append("- Belum ditemukan fitur tunggal yang signifikan pada taraf alpha = 0,05.")
    else:
        parts.append("- Jalankan sub-tab **Uji Hipotesis & Korelasi** di tab EDA untuk menyertakan p-value otomatis." if not is_en else "- Run Hypothesis Tests in the EDA tab to populate p-values automatically.")

    # Section 3: Clustering
    parts.append("\n## 3. Unsupervised Clustering Segmentation" if is_en else "\n## 3. Hasil Segmentasi Unsupervised (Clustering)")
    if clustering_res:
        if is_en:
            parts.append(
                f"Using **{clustering_res['algorithm']}** clustering with **K = {clustering_res['k']}** "
                f"(auto-recommended K = {clustering_res['recommended_k']}), the segmentation achieved a "
                f"**Silhouette Score of {clustering_res['silhouette']:.4f}** and **Davies-Bouldin Index of {clustering_res['davies_bouldin']:.4f}**. "
                f"A 2D PCA projection explained **{clustering_res['pca_var_total']:.2%}** of total variance."
            )
        else:
            parts.append(
                f"Segmentasi menggunakan algoritma **{clustering_res['algorithm']}** dengan **K = {clustering_res['k']}** "
                f"(rekomendasi otomatis K = {clustering_res['recommended_k']}) menghasilkan **Silhouette Score = {clustering_res['silhouette']:.4f}** "
                f"dan **Davies-Bouldin Index = {clustering_res['davies_bouldin']:.4f}**. "
                f"Proyeksi PCA 2D menjelaskan **{clustering_res['pca_var_total']:.2%}** varians total."
            )
        if clustering_res.get("chi2_p") is not None:
            parts.append(
                f"- External Chi-Square association with target: **p = {clustering_res['chi2_p']:.4g}**."
                if is_en
                else f"- Uji Chi-Square keterkaitan cluster terhadap target: **p = {clustering_res['chi2_p']:.4g}**."
            )
    else:
        parts.append("- Buka tab **Clustering** terlebih dahulu untuk menyertakan ringkasan segmentasi." if not is_en else "- Visit the Clustering tab to populate segmentation metrics.")

    # Section 4: Modeling
    parts.append("\n## 4. Predictive Model Evaluation & Feature Importance" if is_en else "\n## 4. Evaluasi Model Prediktif & Fitur Paling Berpengaruh")
    if modeling_res:
        lb = modeling_res["leaderboard"]
        best = modeling_res["best_model_name"]
        row0 = lb.iloc[0]
        if modeling_res["task_type"] != "Regression":
            auc_str = f", ROC-AUC = **{row0['ROC-AUC']:.4f}**" if not pd.isna(row0.get("ROC-AUC")) else ""
            if is_en:
                parts.append(
                    f"Across {len(lb)} algorithms evaluated with {modeling_res['effective_cv']}-fold stratified CV and `{modeling_res['scaler_choice']}` scaling, "
                    f"**{best}** achieved the strongest generalization: **Accuracy = {row0['Accuracy']:.4f}**, **Macro F1 = {row0['F1-Score (Macro)']:.4f}**{auc_str}, "
                    f"and **MCC = {row0['MCC']:.4f}**."
                )
            else:
                parts.append(
                    f"Dari {len(lb)} algoritma yang dievaluasi menggunakan {modeling_res['effective_cv']}-Fold CV dan `{modeling_res['scaler_choice']}`, "
                    f"model terbaik adalah **{best}** dengan **Accuracy = {row0['Accuracy']:.4f}**, **F1-Score (Macro) = {row0['F1-Score (Macro)']:.4f}**{auc_str}, "
                    f"dan **MCC = {row0['MCC']:.4f}**."
                )
        else:
            if is_en:
                parts.append(
                    f"Across {len(lb)} regression models, **{best}** achieved **R2 = {row0['R2 (Test)']:.4f}**, "
                    f"**RMSE = {row0['RMSE (Test)']:.4f}**, and **MAE = {row0['MAE (Test)']:.4f}**."
                )
            else:
                parts.append(
                    f"Dari {len(lb)} model regresi, **{best}** mencapai **R2 = {row0['R2 (Test)']:.4f}**, "
                    f"**RMSE = {row0['RMSE (Test)']:.4f}**, dan **MAE = {row0['MAE (Test)']:.4f}**."
                )

        perm_df = modeling_res.get("perm_importance", pd.DataFrame())
        if not perm_df.empty:
            top_feats = ", ".join(
                f"`{r['Fitur']}` ({r['Importance Mean']:.4f})" for _, r in perm_df.head(5).iterrows()
            )
            parts.append(
                f"\n**Top 5 Influential Features (Permutation Importance):** {top_feats}."
                if is_en
                else f"\n**Top 5 Fitur Paling Berpengaruh (Permutation Importance):** {top_feats}."
            )

        parts.append("\n### Model Comparison Table\n" if is_en else "\n### Tabel Perbandingan Model\n")
        parts.append(_df_to_markdown(lb))

        if companion_reg is not None and not companion_reg.empty:
            parts.append("\n### Companion Regression Evaluation\n" if is_en else "\n### Evaluasi Regresi Pendamping (Target Numerik)\n")
            parts.append(_df_to_markdown(companion_reg))
        elif modeling_res["task_type"] != "Regression":
            parts.append(
                "\n*Regression Note:* Continuous regression metrics (R2/RMSE) were omitted because the primary study frames the outcome as discrete classification for clearer risk stratification and leakage control."
                if is_en
                else "\n*Catatan Evaluasi Regresi:* Metrik regresi kontinu (R2/RMSE) tidak dijadikan fokus utama karena penelitian membingkai target sebagai klasifikasi kategori biner/diskrit agar lebih interpretatif dan meminimalkan risiko kebocoran data."
            )
    else:
        parts.append("- Buka tab **Modeling & Evaluasi** terlebih dahulu untuk menyertakan leaderboard." if not is_en else "- Visit the Modeling tab to populate leaderboard metrics.")

    if narrative is not None and narrative.references:
        parts.append("\n## 5. Academic References" if is_en else "\n## 5. Referensi Akademik")
        for ref in narrative.references:
            parts.append(f"- {ref}")

    return "\n\n".join(parts)


def build_printable_html_report(
    title: str,
    markdown_summary: str,
    tables: list[tuple[str, pd.DataFrame]],
) -> str:
    """Create a standalone, print-ready HTML research summary report."""
    table_blocks: list[str] = []
    for tbl_title, df in tables:
        if df is not None and not df.empty:
            table_blocks.append(
                f"<h3>{html.escape(tbl_title)}</h3>\n"
                + df.to_html(index=False, classes="academic-table", border=0)
            )

    md_html = "<pre style='white-space: pre-wrap; font-family: inherit; line-height: 1.65;'>" + html.escape(markdown_summary) + "</pre>"

    return f"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>
  body {{ font-family: 'Segoe UI', Arial, sans-serif; max-width: 980px; margin: 2rem auto; padding: 0 1.5rem; color: #0F172A; line-height: 1.6; }}
  h1, h2, h3 {{ color: #1E3A8A; }}
  .academic-table {{ width: 100%; border-collapse: collapse; margin: 1rem 0 2rem 0; font-size: 0.9rem; }}
  .academic-table th {{ background: #F1F5F9; text-align: left; padding: 8px 10px; border-top: 2px solid #0F172A; border-bottom: 1.5px solid #0F172A; }}
  .academic-table td {{ padding: 7px 10px; border-bottom: 1px solid #E2E8F0; }}
  @media print {{ body {{ margin: 0.5in; }} }}
</style>
</head>
<body>
<h1>{html.escape(title)}</h1>
{md_html}
<hr>
<h2>Lampiran Tabel Statistik &amp; Evaluasi</h2>
{''.join(table_blocks)}
</body>
</html>"""


def render_paper_export_tab(
    entry: DatasetEntry,
    profile: DatasetProfile,
    prepared: PreparedPipelineData | None,
    narrative: DatasetNarrative | None = None,
) -> None:
    """Render the Academic Paper Narrative & Export Center tab."""
    st.markdown('<div class="section-header">Asisten Penulisan Paper &amp; Ekspor Publikasi</div>', unsafe_allow_html=True)

    render_callout(
        "Siap Kutip untuk Artikel Ilmiah (IEEE / SINTA / APA / Overleaf)",
        "Semua angka, cerita keaslian dataset, uji hipotesis, tabel LaTeX (<code>booktabs</code>), dan ringkasan metodologi di bawah ini "
        "terisi <strong>secara dinamis</strong> dari dataset dan eksperimen yang sedang Anda jalankan.",
        variant="info",
    )

    lang_choice = st.radio(
        "Bahasa Draf Narasi Paper:",
        ["Bahasa Indonesia", "English (Academic Style)"],
        horizontal=True,
        key=f"paper_lang_{entry.dataset_id}",
    )
    lang_code = "en" if lang_choice.startswith("English") else "id"

    eda_summary = st.session_state.get("eda_summary")
    eda_hyp = st.session_state.get("eda_hypothesis")
    clustering_res = st.session_state.get("clustering_results")
    modeling_res = st.session_state.get("modeling_results")
    companion_reg = st.session_state.get("companion_regression")

    if narrative is not None:
        with st.expander("Checklist Kesiapan Paper & Review Akademik (11 Poin)", expanded=True):
            checklist_df = build_paper_checklist_rows(
                narrative=narrative,
                profile=profile,
                prepared=prepared,
                clustering_res=clustering_res,
                modeling_res=modeling_res,
            )
            st.dataframe(checklist_df, width="stretch", hide_index=True)

    md_report = build_paper_markdown(
        entry=entry,
        profile=profile,
        prepared=prepared,
        eda_summary=eda_summary,
        eda_hyp=eda_hyp,
        clustering_res=clustering_res,
        modeling_res=modeling_res,
        lang=lang_code,
        narrative=narrative,
        companion_reg=companion_reg,
    )

    st.markdown("#### 1. Draf Otomatis Metodologi &amp; Hasil Penelitian")
    st.markdown(md_report)

    st.divider()
    st.markdown("#### 2. Generator Tabel LaTeX (Siap Tempel ke Overleaf)")

    latex_options: dict[str, tuple[pd.DataFrame, str, str]] = {}
    if eda_summary and not eda_summary.get("num_summary", pd.DataFrame()).empty:
        latex_options["Statistik Deskriptif Numerik"] = (
            eda_summary["num_summary"],
            f"Statistik deskriptif fitur numerik pada dataset {entry.name}.",
            "tab:descriptive_stats",
        )
    if eda_hyp and not eda_hyp.get("num_tests", pd.DataFrame()).empty:
        latex_options["Uji Hipotesis Fitur Numerik"] = (
            eda_hyp["num_tests"],
            f"Hasil uji signifikansi statistik fitur numerik terhadap {eda_hyp.get('group_col', 'target')}.",
            "tab:hypothesis_num",
        )
    if clustering_res and not clustering_res.get("eval_table", pd.DataFrame()).empty:
        latex_options["Evaluasi Jumlah Cluster (K)"] = (
            clustering_res["eval_table"],
            f"Evaluasi indeks validitas clustering ({clustering_res['algorithm']}).",
            "tab:clustering_eval",
        )
    if modeling_res and not modeling_res.get("leaderboard", pd.DataFrame()).empty:
        latex_options["Model Leaderboard"] = (
            modeling_res["leaderboard"],
            f"Perbandingan kinerja algoritma pada dataset {entry.name}.",
            "tab:model_comparison",
        )
    if modeling_res and not modeling_res.get("perm_importance", pd.DataFrame()).empty:
        latex_options["Feature Importance (Top 10)"] = (
            modeling_res["perm_importance"].head(10),
            f"Peringkat fitur paling berpengaruh berdasarkan Permutation Importance ({modeling_res['best_model_name']}).",
            "tab:feature_importance",
        )

    if latex_options:
        picked_tbl = st.selectbox(
            "Pilih Tabel untuk Dikonversi ke LaTeX (`booktabs`):",
            list(latex_options.keys()),
            key=f"paper_latex_pick_{entry.dataset_id}",
        )
        t_df, t_cap, t_lbl = latex_options[picked_tbl]
        latex_code = df_to_latex_booktabs(t_df, caption=t_cap, label=t_lbl)
        st.code(latex_code, language="latex")
    else:
        st.info("Jalankan tab EDA, Clustering, dan Modeling untuk mengaktifkan generator tabel LaTeX.")

    st.divider()
    st.markdown("#### 3. Pusat Unduhan Dokumen &amp; Dataset")

    tables_for_html = [(k, v[0]) for k, v in latex_options.items()]
    html_report = build_printable_html_report(
        title=f"Data Mining Analysis Report — {entry.name}",
        markdown_summary=md_report,
        tables=tables_for_html,
    )

    d1, d2, d3 = st.columns(3)
    with d1:
        st.download_button(
            "Unduh Draf Paper (Markdown .md)",
            data=md_report.encode("utf-8"),
            file_name=f"paper_draft_{entry.name.lower().replace(' ', '_')}.md",
            mime="text/markdown",
            width="stretch",
            key=f"dl_md_{entry.dataset_id}",
        )
    with d2:
        st.download_button(
            "Unduh Laporan Cetak PDF/HTML (.html)",
            data=html_report.encode("utf-8"),
            file_name=f"paper_report_{entry.name.lower().replace(' ', '_')}.html",
            mime="text/html",
            width="stretch",
            key=f"dl_html_{entry.dataset_id}",
        )
    with d3:
        if prepared is not None:
            clean_export = prepared.raw_cleaned_df.copy()
            if prepared.y is not None:
                clean_export["Target_Processed"] = prepared.y
            st.download_button(
                "Unduh Dataset Bersih (.csv)",
                data=clean_export.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"cleaned_{entry.name.lower().replace(' ', '_')}.csv",
                mime="text/csv",
                width="stretch",
                key=f"dl_clean_{entry.dataset_id}",
            )
