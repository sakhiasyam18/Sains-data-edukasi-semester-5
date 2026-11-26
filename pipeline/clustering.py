"""Unsupervised clustering analysis (K-Means & Agglomerative) with multi-metric validation and profiling."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy import stats
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from pipeline.preprocessing import PreparedPipelineData
from pipeline.styles import ACADEMIC_PALETTE, HIGH_RES_PLOTLY_CONFIG, apply_academic_theme, render_callout


def evaluate_clustering_range(
    X_scaled: np.ndarray,
    k_min: int = 2,
    k_max: int = 10,
    algorithm: str = "K-Means",
) -> tuple[pd.DataFrame, int]:
    """Evaluate K across internal clustering validity indices and identify optimal K by Silhouette."""
    n_samples = X_scaled.shape[0]
    n_unique = len(np.unique(np.round(X_scaled, 6), axis=0))
    effective_max = min(k_max, n_samples - 1, n_unique)
    if effective_max < k_min:
        return pd.DataFrame(), 2

    # Subsample for Silhouette only on very large datasets to keep UI snappy
    eval_idx = None
    if n_samples > 2500:
        rng = np.random.default_rng(42)
        eval_idx = rng.choice(n_samples, size=2500, replace=False)

    rows: list[dict[str, Any]] = []
    for k in range(k_min, effective_max + 1):
        if algorithm == "K-Means":
            model = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = model.fit_predict(X_scaled)
            inertia = float(model.inertia_)
        else:
            model = AgglomerativeClustering(n_clusters=k, linkage="ward")
            labels = model.fit_predict(X_scaled)
            inertia = np.nan

        if len(np.unique(labels)) < 2:
            continue

        if eval_idx is not None:
            sil = float(silhouette_score(X_scaled[eval_idx], labels[eval_idx]))
            db = float(davies_bouldin_score(X_scaled[eval_idx], labels[eval_idx]))
            ch = float(calinski_harabasz_score(X_scaled[eval_idx], labels[eval_idx]))
        else:
            sil = float(silhouette_score(X_scaled, labels))
            db = float(davies_bouldin_score(X_scaled, labels))
            ch = float(calinski_harabasz_score(X_scaled, labels))

        rows.append(
            {
                "K": k,
                "WCSS (Inertia)": round(inertia, 2) if not pd.isna(inertia) else np.nan,
                "Silhouette Score": round(sil, 4),
                "Davies-Bouldin Index": round(db, 4),
                "Calinski-Harabasz": round(ch, 2),
            }
        )

    eval_df = pd.DataFrame(rows)
    if eval_df.empty:
        return eval_df, 2

    best_k = int(eval_df.loc[eval_df["Silhouette Score"].idxmax(), "K"])
    return eval_df, best_k


def fit_clustering(
    X_scaled: np.ndarray,
    k: int,
    algorithm: str = "K-Means",
) -> tuple[np.ndarray, np.ndarray | None]:
    """Fit final clustering model and return (labels, centroids_scaled_or_None)."""
    if algorithm == "K-Means":
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(X_scaled)
        return labels, model.cluster_centers_
    model = AgglomerativeClustering(n_clusters=k, linkage="ward")
    labels = model.fit_predict(X_scaled)
    # Compute empirical centroids for visualization
    centroids = np.vstack([X_scaled[labels == cid].mean(axis=0) for cid in sorted(np.unique(labels))])
    return labels, centroids


def render_clustering_tab(prepared: PreparedPipelineData) -> None:
    """Render the Unsupervised Clustering tab."""
    st.markdown('<div class="section-header">Clustering &amp; Segmentasi Pola Data</div>', unsafe_allow_html=True)

    cluster_df = prepared.cluster_ready_df.copy()
    if cluster_df.shape[1] < 2 or cluster_df.shape[0] < 6:
        render_callout(
            "Fitur atau Sampel Tidak Mencukupi",
            "Minimal dibutuhkan <strong>2 fitur numerik/ter-encode</strong> dan <strong>6 baris data</strong> untuk menjalankan analisis clustering.",
            variant="warning",
        )
        return

    c_cfg1, c_cfg2, c_cfg3 = st.columns([1.2, 1.8, 1])
    with c_cfg1:
        algorithm = st.selectbox(
            "Algoritma Clustering:",
            ["K-Means", "Agglomerative (Ward)"],
            key=f"clust_algo_{prepared.dataset_key}",
        )
    with c_cfg2:
        default_feats = cluster_df.columns.tolist()[: min(25, len(cluster_df.columns))]
        selected_feats = st.multiselect(
            "Fitur untuk Clustering:",
            options=cluster_df.columns.tolist(),
            default=default_feats,
            key=f"clust_feats_{prepared.dataset_key}",
        )
    with c_cfg3:
        max_k_limit = min(10, len(cluster_df) - 1)
        k_max_eval = st.slider(
            "Batas K Evaluasi:",
            min_value=3 if max_k_limit >= 3 else 2,
            max_value=max(3, max_k_limit),
            value=min(8, max(3, max_k_limit)),
            key=f"clust_kmax_{prepared.dataset_key}",
        )

    if len(selected_feats) < 2:
        st.warning("Pilih minimal 2 fitur untuk clustering.")
        return

    X_clust = cluster_df[selected_feats].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_clust)

    algo_short = "K-Means" if algorithm == "K-Means" else "Agglomerative"
    clust_sig = (
        prepared.dataset_key,
        prepared.n_rows_after,
        tuple(prepared.dropped_cols),
        prepared.encoding_method,
        tuple(selected_feats),
        algo_short,
        k_max_eval,
    )
    cached_eval = st.session_state.get("_clust_eval_cache")
    if cached_eval and cached_eval[0] == clust_sig:
        eval_df, recommended_k = cached_eval[1], cached_eval[2]
    else:
        eval_df, recommended_k = evaluate_clustering_range(
            X_scaled, k_min=2, k_max=k_max_eval, algorithm=algo_short
        )
        st.session_state["_clust_eval_cache"] = (clust_sig, eval_df, recommended_k)

    if eval_df.empty:
        st.warning("Data memiliki terlalu sedikit variasi unik untuk membentuk beberapa cluster.")
        return

    st.markdown("#### 1. Evaluasi Jumlah Cluster Optimal (Multi-Metrik)")
    st.caption(
        "Menggabungkan **Elbow Method (WCSS)**, **Silhouette Score** (semakin tinggi semakin baik), "
        "dan **Davies-Bouldin Index** (semakin rendah semakin baik) untuk validasi ilmiah yang kuat pada paper."
    )

    fig_eval = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Elbow Method (WCSS)" if algo_short == "K-Means" else "Davies-Bouldin Index (Lebih Rendah Lebih Baik)",
            "Silhouette Score (Lebih Tinggi Lebih Baik)",
        ),
    )

    if algo_short == "K-Means":
        fig_eval.add_trace(
            go.Scatter(
                x=eval_df["K"],
                y=eval_df["WCSS (Inertia)"],
                mode="lines+markers",
                name="WCSS",
                line={"color": "#1D4ED8", "width": 2.5},
                marker={"size": 8},
            ),
            row=1,
            col=1,
        )
    else:
        fig_eval.add_trace(
            go.Scatter(
                x=eval_df["K"],
                y=eval_df["Davies-Bouldin Index"],
                mode="lines+markers",
                name="Davies-Bouldin",
                line={"color": "#D97706", "width": 2.5},
                marker={"size": 8},
            ),
            row=1,
            col=1,
        )

    fig_eval.add_trace(
        go.Scatter(
            x=eval_df["K"],
            y=eval_df["Silhouette Score"],
            mode="lines+markers",
            name="Silhouette",
            line={"color": "#0D9488", "width": 2.5},
            marker={"size": 8},
        ),
        row=1,
        col=2,
    )
    fig_eval.add_vline(x=recommended_k, line_dash="dash", line_color="#DC2626", row=1, col=2)
    apply_academic_theme(fig_eval, height=380)
    st.plotly_chart(fig_eval, width="stretch", config=HIGH_RES_PLOTLY_CONFIG)

    c_tbl, c_pick = st.columns([2, 1])
    with c_tbl:
        st.dataframe(eval_df, width="stretch", hide_index=True)
    with c_pick:
        render_callout(
            f"Rekomendasi Otomatis: K = {recommended_k}",
            f"Nilai <strong>Silhouette Score</strong> tertinggi ({eval_df.loc[eval_df['K'] == recommended_k, 'Silhouette Score'].iloc[0]:.4f}) tercapai pada <strong>K = {recommended_k}</strong>.",
            variant="info",
        )
        max_k_slider = int(eval_df["K"].max())
        k_selected = st.slider(
            "Pilih Jumlah Cluster (K):",
            min_value=2,
            max_value=max(2, max_k_slider),
            value=recommended_k,
            key=f"clust_ksel_{prepared.dataset_key}",
        )

    # Fit final clustering
    labels, centroids_scaled = fit_clustering(X_scaled, k=k_selected, algorithm=algo_short)
    selected_row = eval_df.loc[eval_df["K"] == k_selected]
    final_sil = float(selected_row["Silhouette Score"].iloc[0]) if not selected_row.empty else float(silhouette_score(X_scaled, labels))
    final_db = float(selected_row["Davies-Bouldin Index"].iloc[0]) if not selected_row.empty else float(davies_bouldin_score(X_scaled, labels))

    st.divider()
    st.markdown(f"#### 2. Profil &amp; Interpretasi Cluster ({algorithm}, K = {k_selected})")

    # Cluster counts
    counts = pd.Series(labels).value_counts().sort_index()
    cols_metric = st.columns(min(k_selected + 2, 6))
    cols_metric[0].metric("Silhouette Score", f"{final_sil:.4f}")
    cols_metric[1].metric("Davies-Bouldin", f"{final_db:.4f}")
    for idx, (cid, cnt) in enumerate(counts.items()):
        if idx + 2 < len(cols_metric):
            cols_metric[idx + 2].metric(f"Cluster {cid}", f"{cnt:,}", delta=f"{cnt / len(labels) * 100:.1f}%", delta_color="off")

    # Profile table (mean in original scale)
    profile_df = X_clust.copy()
    profile_df["Cluster"] = labels
    cluster_means = profile_df.groupby("Cluster").mean(numeric_only=True).round(3)
    st.markdown("##### Rata-rata Fitur Asli per Cluster")
    st.dataframe(cluster_means.style.background_gradient(cmap="YlGnBu"), width="stretch")

    # Standardized Z-Score Snake Plot (makes multi-scale feature comparison crystal clear)
    z_df = pd.DataFrame(X_scaled, columns=selected_feats)
    z_df["Cluster"] = labels.astype(str)
    z_means = z_df.groupby("Cluster").mean()

    # Keep top-12 features by inter-cluster variance if many features exist
    if z_means.shape[1] > 12:
        top_var_cols = z_means.var(axis=0).sort_values(ascending=False).head(12).index.tolist()
        z_plot_df = z_means[top_var_cols]
    else:
        z_plot_df = z_means

    z_long = z_plot_df.reset_index().melt(id_vars="Cluster", var_name="Fitur", value_name="Mean Z-Score")
    fig_snake = px.line(
        z_long,
        x="Fitur",
        y="Mean Z-Score",
        color="Cluster",
        markers=True,
        color_discrete_sequence=ACADEMIC_PALETTE,
        title="Profil Karakteristik Cluster (Standardized Z-Score)",
    )
    fig_snake.add_hline(y=0, line_dash="dot", line_color="#64748B")
    fig_snake.update_xaxes(tickangle=-30)
    apply_academic_theme(fig_snake, height=430)
    st.plotly_chart(fig_snake, width="stretch", config=HIGH_RES_PLOTLY_CONFIG)

    # PCA Projection
    st.divider()
    st.markdown("#### 3. Visualisasi Proyeksi PCA")
    n_comp = 3 if X_scaled.shape[1] >= 3 else 2
    use_3d = False
    if n_comp == 3:
        use_3d = st.toggle("Tampilkan Proyeksi PCA 3D", value=False, key=f"clust_3d_{prepared.dataset_key}")

    pca_dims = 3 if use_3d else 2
    pca = PCA(n_components=pca_dims, random_state=42)
    coords = pca.fit_transform(X_scaled)
    var_exp = pca.explained_variance_ratio_

    pca_df = pd.DataFrame(
        {
            "PC1": coords[:, 0],
            "PC2": coords[:, 1],
            "Cluster": [f"Cluster {c}" for c in labels],
        }
    )
    if use_3d:
        pca_df["PC3"] = coords[:, 2]
        fig_pca = px.scatter_3d(
            pca_df,
            x="PC1",
            y="PC2",
            z="PC3",
            color="Cluster",
            opacity=0.75,
            color_discrete_sequence=ACADEMIC_PALETTE,
            title=f"Visualisasi Cluster PCA 3D (Total Variance = {var_exp.sum():.2%})",
        )
        apply_academic_theme(fig_pca, height=540)
    else:
        fig_pca = px.scatter(
            pca_df,
            x="PC1",
            y="PC2",
            color="Cluster",
            opacity=0.72,
            color_discrete_sequence=ACADEMIC_PALETTE,
            title=f"Visualisasi Cluster PCA 2D (PC1={var_exp[0]:.1%}, PC2={var_exp[1]:.1%}, Total={var_exp[:2].sum():.1%})",
        )
        if centroids_scaled is not None:
            c_coords = pca.transform(centroids_scaled)
            fig_pca.add_trace(
                go.Scatter(
                    x=c_coords[:, 0],
                    y=c_coords[:, 1],
                    mode="markers+text",
                    text=[f"C{i}" for i in range(len(c_coords))],
                    textposition="top center",
                    marker={"symbol": "x", "size": 13, "color": "#0F172A", "line": {"width": 2}},
                    name="Centroid",
                )
            )
        apply_academic_theme(fig_pca, height=480)
    st.plotly_chart(fig_pca, width="stretch", config=HIGH_RES_PLOTLY_CONFIG)

    if final_sil >= 0.50:
        render_callout(
            f"Keterpisahan Cluster Kuat (Silhouette = {final_sil:.4f})",
            f"Terbentuk {k_selected} cluster yang terpisah dengan baik pada ruang fitur. Perbedaan karakteristik antar kelompok cukup tegas untuk dijadikan persona dalam paper.",
            variant="success",
        )
    elif final_sil >= 0.25:
        render_callout(
            f"Keterpisahan Cluster Moderat (Silhouette = {final_sil:.4f})",
            f"{k_selected} cluster menunjukkan struktur pengelompokan moderat yang wajar pada data sosial/pendidikan. Periksa grafik Z-Score untuk ciri pembeda tiap cluster.",
            variant="info",
        )
    else:
        render_callout(
            f"Cluster Relatif Berimpitan (Silhouette = {final_sil:.4f})",
            "Nilai Silhouette &lt; 0.25 menandakan sebaran antar cluster agak tumpang tindih. Pertimbangkan memilih subset fitur yang lebih fokus atau mencoba nilai K lain.",
            variant="warning",
        )

    # Cross-tabulation with target if supervised target is present
    crosstab_df = pd.DataFrame()
    cluster_chi2_p = None
    if prepared.y is not None and prepared.task_type in {"Binary Classification", "Multi-Class Classification"}:
        st.divider()
        st.markdown("#### 4. Validasi Eksternal: Hubungan Cluster vs Target")
        target_labels = prepared.y.map(lambda v: prepared.label_map.get(v, str(v)))
        ct_counts = pd.crosstab(pd.Series(labels, name="Cluster"), target_labels)
        ct_pct = (pd.crosstab(pd.Series(labels, name="Cluster"), target_labels, normalize="index") * 100).round(2)
        crosstab_df = ct_pct
        try:
            _, cluster_chi2_p, _, _ = stats.chi2_contingency(ct_counts)
        except Exception:
            cluster_chi2_p = None

        col_ct1, col_ct2 = st.columns(2)
        with col_ct1:
            st.markdown("**Distribusi Target per Cluster (%)**")
            st.dataframe(ct_pct.style.background_gradient(cmap="Blues"), width="stretch")
        with col_ct2:
            ct_long = ct_pct.reset_index().melt(id_vars="Cluster", var_name="Target", value_name="Persentase (%)")
            ct_long["Cluster"] = ct_long["Cluster"].astype(str)
            fig_ct = px.bar(
                ct_long,
                x="Cluster",
                y="Persentase (%)",
                color="Target",
                barmode="stack",
                color_discrete_sequence=ACADEMIC_PALETTE,
                title="Komposisi Target di Setiap Cluster",
            )
            apply_academic_theme(fig_ct, height=340)
            st.plotly_chart(fig_ct, width="stretch", config=HIGH_RES_PLOTLY_CONFIG)

        if cluster_chi2_p is not None:
            st.caption(f"Uji Chi-Square asosiasi Cluster vs Target: **p = {cluster_chi2_p:.4g}**")

    # Export clustered data
    clustered_export = prepared.raw_cleaned_df.copy()
    clustered_export["Cluster"] = labels
    st.download_button(
        "Unduh Dataset + Label Cluster (CSV)",
        data=clustered_export.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"clustered_{prepared.dataset_key}_k{k_selected}.csv",
        mime="text/csv",
        key=f"dl_cluster_{prepared.dataset_key}",
    )

    st.session_state["clustering_results"] = {
        "algorithm": algorithm,
        "k": k_selected,
        "recommended_k": recommended_k,
        "silhouette": final_sil,
        "davies_bouldin": final_db,
        "pca_var_total": float(var_exp[:2].sum()),
        "eval_table": eval_df,
        "cluster_means": cluster_means,
        "cluster_counts": counts.to_dict(),
        "crosstab_pct": crosstab_df,
        "chi2_p": cluster_chi2_p,
        "clustered_df": clustered_export,
    }
