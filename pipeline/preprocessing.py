"""Data cleaning, optional dataset merging, leakage diagnostics, target encoding, and sklearn preprocessor builders."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, OneHotEncoder, OrdinalEncoder, StandardScaler

from pipeline.data_manager import (
    DatasetEntry,
    DatasetProfile,
    load_entry_dataframe,
    profile_dataset,
    read_tabular_bytes,
    save_dataset_to_collection,
    suggest_target_config,
)
from pipeline.styles import ACADEMIC_PALETTE, HIGH_RES_PLOTLY_CONFIG, apply_academic_theme, render_callout


@dataclass
class PreparedPipelineData:
    """Clean, validated data bundle produced by Preprocessing and consumed by Clustering/Modeling/Export."""

    dataset_key: str
    dataset_name: str
    raw_cleaned_df: pd.DataFrame
    X_raw: pd.DataFrame
    y: pd.Series | None
    task_type: str  # "Binary Classification" | "Multi-Class Classification" | "Regression" | "Unsupervised Only"
    target_col: str | None
    target_description: str
    label_map: dict[Any, str]
    numeric_features: list[str]
    categorical_features: list[str]
    dropped_cols: list[str]
    leakage_report: pd.DataFrame
    encoding_method: str
    missing_strategy: str
    remove_duplicates: bool
    cluster_ready_df: pd.DataFrame
    n_rows_before: int = 0
    n_rows_after: int = 0
    feature_rationale: str = ""
    extra_notes: list[str] = field(default_factory=list)


def _impute_dataframe(df: pd.DataFrame, strategy: str, target_col: str | None = None) -> pd.DataFrame:
    """Apply missing value strategy safely using Pandas 3.0-compatible assignments."""
    work = df.copy()
    if target_col and target_col in work.columns:
        work = work.dropna(subset=[target_col]).reset_index(drop=True)

    if strategy == "Hapus Baris dengan Missing Value":
        return work.dropna().reset_index(drop=True)

    if strategy == "Hapus Kolom Missing > 50% + Imputasi Median/Modus":
        miss_ratio = work.isna().mean()
        drop_high = [c for c in work.columns if c != target_col and miss_ratio[c] > 0.5]
        if drop_high:
            work = work.drop(columns=drop_high)

    use_mean = strategy == "Imputasi Mean (Numerik) & Modus (Kategorikal)"
    for col in work.columns:
        if col == target_col or not work[col].isna().any():
            continue
        if pd.api.types.is_numeric_dtype(work[col]) and not pd.api.types.is_bool_dtype(work[col]):
            fill_val = work[col].mean() if use_mean else work[col].median()
            if pd.isna(fill_val):
                fill_val = 0.0
            work[col] = work[col].fillna(fill_val)
        else:
            mode_vals = work[col].dropna().mode()
            fill_val = mode_vals.iloc[0] if not mode_vals.empty else "Unknown"
            work[col] = work[col].fillna(fill_val)
    return work


def compute_leakage_diagnostics(
    X: pd.DataFrame,
    y: pd.Series,
    task_type: str,
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> pd.DataFrame:
    """Inspect correlation and mutual information between candidate features and target."""
    if X.empty or y is None or len(X) < 5:
        return pd.DataFrame()

    # Build temporary numeric matrix only for diagnostic scoring
    diag_df = pd.DataFrame(index=X.index)
    for col in numeric_cols:
        if col in X.columns:
            s = pd.to_numeric(X[col], errors="coerce")
            diag_df[col] = s.fillna(s.median() if not s.dropna().empty else 0.0)
    for col in categorical_cols:
        if col in X.columns:
            codes, _ = pd.factorize(X[col].astype(str))
            diag_df[col] = codes

    if diag_df.empty:
        return pd.DataFrame()

    y_num = pd.to_numeric(y, errors="coerce")
    try:
        if task_type == "Regression":
            mi_scores = mutual_info_regression(diag_df, y_num.fillna(y_num.median()), random_state=42)
        else:
            mi_scores = mutual_info_classif(diag_df, y.astype(int), random_state=42)
    except Exception:
        mi_scores = np.zeros(diag_df.shape[1])

    rows: list[dict[str, Any]] = []
    for idx, col in enumerate(diag_df.columns):
        abs_corr = np.nan
        if col in numeric_cols and y_num.notna().all() and y_num.std() > 0 and diag_df[col].std() > 0:
            abs_corr = float(abs(diag_df[col].corr(y_num)))

        if not pd.isna(abs_corr) and abs_corr >= 0.85:
            status = "Tinggi (Potensi Leakage)"
        elif not pd.isna(abs_corr) and abs_corr >= 0.70:
            status = "Sedang-Tinggi (Kolinearitas)"
        else:
            status = "Aman"

        rows.append(
            {
                "Fitur": col,
                "Tipe": "Numerik" if col in numeric_cols else "Kategorikal",
                "|Korelasi| vs Target": round(abs_corr, 4) if not pd.isna(abs_corr) else np.nan,
                "Mutual Information": round(float(mi_scores[idx]), 4),
                "Status Risiko": status,
            }
        )

    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(
            by=["|Korelasi| vs Target", "Mutual Information"],
            ascending=[False, False],
            na_position="last",
        ).reset_index(drop=True)
    return out


def build_sklearn_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
    encoding_method: str,
    scaler_choice: str,
) -> ColumnTransformer:
    """Create a leakage-free scikit-learn ColumnTransformer for modeling pipelines."""
    transformers: list[tuple[str, Pipeline, list[str]]] = []

    if numeric_features:
        num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
        if scaler_choice == "StandardScaler":
            num_steps.append(("scaler", StandardScaler()))
        elif scaler_choice == "MinMaxScaler":
            num_steps.append(("scaler", MinMaxScaler()))
        transformers.append(("num", Pipeline(num_steps), numeric_features))

    if categorical_features:
        if encoding_method == "One-Hot Encoding":
            encoder: Any = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        else:
            encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        cat_steps: list[tuple[str, Any]] = [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", encoder),
        ]
        if encoding_method != "One-Hot Encoding":
            if scaler_choice == "StandardScaler":
                cat_steps.append(("scaler", StandardScaler()))
            elif scaler_choice == "MinMaxScaler":
                cat_steps.append(("scaler", MinMaxScaler()))
        transformers.append(("cat", Pipeline(cat_steps), categorical_features))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_cluster_matrix(
    X_raw: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
    encoding_method: str,
) -> pd.DataFrame:
    """Build a clean, fully numeric, NaN-free DataFrame for unsupervised clustering."""
    parts: list[pd.DataFrame] = []
    if numeric_features:
        num_df = X_raw[numeric_features].apply(pd.to_numeric, errors="coerce").copy()
        for col in num_df.columns:
            if num_df[col].isna().any():
                med = num_df[col].median()
                num_df[col] = num_df[col].fillna(0.0 if pd.isna(med) else med)
        parts.append(num_df)

    if categorical_features:
        cat_df = X_raw[categorical_features].astype(str).copy()
        if encoding_method == "One-Hot Encoding":
            # Limit single huge-cardinality column explosion while encoding safely
            keep_ohe = [c for c in categorical_features if cat_df[c].nunique() <= 20]
            ord_cols = [c for c in categorical_features if c not in keep_ohe]
            if keep_ohe:
                ohe = pd.get_dummies(cat_df[keep_ohe], drop_first=False, dtype=float)
                parts.append(ohe)
            for col in ord_cols:
                codes, _ = pd.factorize(cat_df[col])
                parts.append(pd.DataFrame({col: codes.astype(float)}, index=X_raw.index))
        else:
            ord_df = pd.DataFrame(index=X_raw.index)
            for col in categorical_features:
                codes, _ = pd.factorize(cat_df[col])
                ord_df[col] = codes.astype(float)
            parts.append(ord_df)

    if not parts:
        return pd.DataFrame(index=X_raw.index)
    merged = pd.concat(parts, axis=1)
    # Remove zero-variance columns that add nothing to clustering
    non_const = [c for c in merged.columns if merged[c].nunique(dropna=True) > 1]
    return merged[non_const]


def prepare_data_bundle(
    df_source: pd.DataFrame,
    dataset_key: str,
    dataset_name: str,
    target_col: str | None,
    task_type: str,
    threshold_val: float,
    positive_class: Any,
    missing_strategy: str,
    remove_duplicates: bool,
    drop_cols: list[str],
    encoding_method: str,
) -> PreparedPipelineData:
    """Execute deterministic preprocessing pipeline and return a PreparedPipelineData bundle."""
    n_before = len(df_source)
    work = df_source.copy()
    if remove_duplicates:
        work = work.drop_duplicates().reset_index(drop=True)

    active_target = None if task_type == "Unsupervised Only" else target_col
    work = _impute_dataframe(work, missing_strategy, target_col=active_target)
    n_after = len(work)

    prof = profile_dataset(work)
    y: pd.Series | None = None
    label_map: dict[Any, str] = {}
    target_desc = "Unsupervised (Tanpa Target)"

    if active_target and active_target in work.columns:
        raw_t = work[active_target]
        if task_type == "Binary Classification":
            if active_target in prof.numeric_cols:
                t_num = pd.to_numeric(raw_t, errors="coerce")
                valid_mask = t_num.notna()
                work = work.loc[valid_mask].reset_index(drop=True)
                t_num = t_num.loc[valid_mask].reset_index(drop=True)
                y = (t_num >= threshold_val).astype(int)
                y.name = "Target"
                label_map = {0: f"< {threshold_val:g} (Negatif)", 1: f">= {threshold_val:g} (Positif)"}
                target_desc = f"{active_target} >= {threshold_val:g} (Binary)"
            else:
                t_str = raw_t.astype(str)
                pos_str = str(positive_class)
                y = (t_str == pos_str).astype(int)
                y.name = "Target"
                others = [v for v in t_str.unique() if v != pos_str]
                neg_label = others[0] if len(others) == 1 else "Lainnya"
                label_map = {0: f"{neg_label} (0)", 1: f"{pos_str} (1)"}
                target_desc = f"{active_target} == '{pos_str}' (Binary)"
        elif task_type == "Multi-Class Classification":
            le = LabelEncoder()
            encoded = le.fit_transform(raw_t.astype(str))
            y = pd.Series(encoded, index=work.index, name="Target")
            label_map = {int(i): str(cls) for i, cls in enumerate(le.classes_)}
            target_desc = f"{active_target} ({len(le.classes_)} kelas)"
        elif task_type == "Regression":
            t_num = pd.to_numeric(raw_t, errors="coerce")
            valid_mask = t_num.notna()
            work = work.loc[valid_mask].reset_index(drop=True)
            y = t_num.loc[valid_mask].reset_index(drop=True)
            y.name = "Target"
            target_desc = f"{active_target} (Kontinu / Regresi)"

    excluded = set(drop_cols)
    if active_target:
        excluded.add(active_target)
    feature_cols = [c for c in work.columns if c not in excluded]
    X_raw = work[feature_cols].copy()

    num_feats = [c for c in prof.numeric_cols if c in feature_cols]
    cat_feats = [c for c in prof.categorical_cols if c in feature_cols]

    # Exclude datetime cols from model features unless explicitly converted
    leakage_df = pd.DataFrame()
    if y is not None and task_type != "Unsupervised Only":
        leakage_df = compute_leakage_diagnostics(X_raw, y, task_type, num_feats, cat_feats)

    cluster_ready = build_cluster_matrix(X_raw, num_feats, cat_feats, encoding_method)

    return PreparedPipelineData(
        dataset_key=dataset_key,
        dataset_name=dataset_name,
        raw_cleaned_df=work,
        X_raw=X_raw,
        y=y,
        task_type=task_type,
        target_col=active_target,
        target_description=target_desc,
        label_map=label_map,
        numeric_features=num_feats,
        categorical_features=cat_feats,
        dropped_cols=sorted(excluded),
        leakage_report=leakage_df,
        encoding_method=encoding_method,
        missing_strategy=missing_strategy,
        remove_duplicates=remove_duplicates,
        cluster_ready_df=cluster_ready,
        n_rows_before=n_before,
        n_rows_after=len(work),
    )


def render_preprocessing_tab(
    df: pd.DataFrame,
    profile: DatasetProfile,
    dataset_key: str,
    dataset_name: str,
    available_entries: list[DatasetEntry],
    saved_default_target: str | None = None,
) -> PreparedPipelineData:
    """Render the Preprocessing, Merging, Target Encoding & Leakage Prevention tab."""
    st.markdown('<div class="section-header">Preprocessing, Target Encoding &amp; Pencegahan Data Leakage</div>', unsafe_allow_html=True)

    # --- STEP 1: OPTIONAL MERGE / COMBINE BEFORE PREPROCESSING ---
    with st.expander("1. Penggabungan Dataset Tambahan (Opsional — Concat / Join)", expanded=False):
        st.caption(
            "Gabungkan dataset aktif dengan dataset lain dari koleksi atau file unggahan sebelum pembersihan dan encoding."
        )
        merge_source_mode = st.radio(
            "Sumber dataset tambahan:",
            ["Tidak ada (Gunakan dataset utama saja)", "Dari Koleksi Dataset", "Upload File Tambahan"],
            horizontal=True,
            key=f"prep_merge_mode_{dataset_key}",
        )

        df_working = df.copy()
        if merge_source_mode != "Tidak ada (Gunakan dataset utama saja)":
            df_extra: pd.DataFrame | None = None
            if merge_source_mode == "Dari Koleksi Dataset":
                other_entries = [e for e in available_entries if e.dataset_id != dataset_key]
                if other_entries:
                    picked_name = st.selectbox(
                        "Pilih dataset untuk digabungkan:",
                        [e.name for e in other_entries],
                        key=f"prep_merge_pick_{dataset_key}",
                    )
                    picked_entry = next(e for e in other_entries if e.name == picked_name)
                    try:
                        df_extra = load_entry_dataframe(picked_entry)
                    except Exception as exc:
                        st.error(f"Gagal memuat `{picked_name}`: {exc}")
                else:
                    st.info("Tidak ada dataset lain di koleksi.")
            else:
                extra_file = st.file_uploader(
                    "Upload file tambahan (.csv, .xlsx, .xls, .tsv):",
                    type=["csv", "tsv", "xlsx", "xls"],
                    key=f"prep_merge_upload_{dataset_key}",
                )
                if extra_file is not None:
                    try:
                        df_extra = read_tabular_bytes(extra_file.getvalue(), extra_file.name)
                    except Exception as exc:
                        st.error(f"Gagal membaca file tambahan: {exc}")

            if df_extra is not None:
                st.write(f"Dataset tambahan dimuat: **{df_extra.shape[0]:,} baris x {df_extra.shape[1]} kolom**")
                merge_op = st.radio(
                    "Operasi penggabungan:",
                    ["Concat (Tambah Baris)", "Left Join (Tambah Kolom)"],
                    horizontal=True,
                    key=f"prep_merge_op_{dataset_key}",
                )
                if merge_op == "Concat (Tambah Baris)":
                    df_working = pd.concat([df_working, df_extra], ignore_index=True)
                    st.success(f"Hasil concat: **{df_working.shape[0]:,} baris x {df_working.shape[1]} kolom**.")
                else:
                    shared_cols = [c for c in df_working.columns if c in df_extra.columns]
                    if shared_cols:
                        join_key = st.selectbox("Pilih kolom kunci (key) bersama:", shared_cols, key=f"prep_join_key_{dataset_key}")
                        df_working = df_working.merge(df_extra, on=join_key, how="left", suffixes=("", "_extra"))
                        st.success(f"Hasil join pada `{join_key}`: **{df_working.shape[0]:,} baris x {df_working.shape[1]} kolom**.")
                    else:
                        st.error("Tidak ditemukan nama kolom yang sama persis untuk Join. Gunakan Concat atau samakan nama kolom kunci.")

                if st.button("Simpan Hasil Gabungan sebagai Dataset Baru di Koleksi", key=f"save_merged_{dataset_key}"):
                    saved_entry = save_dataset_to_collection(
                        df_working,
                        display_name=f"{dataset_name} (Merged)",
                        source="Merged Dataset",
                        description=f"Hasil penggabungan dengan {df_extra.shape[0]} baris x {df_extra.shape[1]} kolom.",
                    )
                    st.session_state["active_dataset_id"] = saved_entry.dataset_id
                    st.success(f"Dataset gabungan disimpan sebagai `{saved_entry.name}`!")
                    st.rerun()
    # Re-profile if merge changed shape
    work_profile = profile_dataset(df_working) if df_working.shape != df.shape else profile
    suggestion = suggest_target_config(df_working, work_profile, saved_default_target=saved_default_target)

    # --- STEP 2: CLEANING CONTROLS ---
    st.markdown("#### 2. Pembersihan Data (Cleaning & Imputation)")
    c_clean1, c_clean2, c_clean3 = st.columns(3)
    with c_clean1:
        missing_strategy = st.selectbox(
            "Strategi Missing Value:",
            [
                "Imputasi Median (Numerik) & Modus (Kategorikal)",
                "Imputasi Mean (Numerik) & Modus (Kategorikal)",
                "Hapus Kolom Missing > 50% + Imputasi Median/Modus",
                "Hapus Baris dengan Missing Value",
            ],
            key=f"prep_miss_{dataset_key}",
        )
    with c_clean2:
        remove_dups = st.checkbox(
            f"Hapus Baris Duplikat ({work_profile.duplicate_rows} terdeteksi)",
            value=work_profile.duplicate_rows > 0,
            key=f"prep_dups_{dataset_key}",
        )
    with c_clean3:
        encoding_method = st.selectbox(
            "Metode Encoding Fitur Kategorikal:",
            ["One-Hot Encoding", "Ordinal Encoding"],
            help="One-Hot Encoding direkomendasikan untuk model linear, SVM, dan K-Means karena tidak memaksakan urutan angka buatan.",
            key=f"prep_enc_{dataset_key}",
        )

    # --- STEP 3: TARGET & TASK TYPE ---
    st.divider()
    st.markdown("#### 3. Penentuan Tugas Data Mining & Kolom Target")

    usable_targets = [
        c for c in df_working.columns
        if c not in set(work_profile.constant_cols) | set(work_profile.datetime_cols)
    ]
    if not usable_targets:
        usable_targets = list(df_working.columns)

    if not usable_targets:
        render_callout(
            "Dataset Tidak Memiliki Kolom Valid",
            "Dataset yang dimuat kosong atau tidak memiliki kolom untuk diproses.",
            variant="danger",
        )
        empty_bundle = PreparedPipelineData(
            dataset_key=dataset_key,
            dataset_name=dataset_name,
            raw_cleaned_df=df_working,
            X_raw=df_working,
            y=None,
            task_type="Unsupervised Only",
            target_col=None,
            target_description="Tidak Valid",
            label_map={},
            numeric_features=[],
            categorical_features=[],
            dropped_cols=[],
            leakage_report=pd.DataFrame(),
            encoding_method=encoding_method,
            missing_strategy=missing_strategy,
            remove_duplicates=remove_dups,
            cluster_ready_df=pd.DataFrame(),
            n_rows_before=len(df_working),
            n_rows_after=len(df_working),
        )
        st.session_state["prepared_data"] = empty_bundle
        return empty_bundle

    c_t1, c_t2, c_t3 = st.columns([1.4, 1.3, 1.3])
    with c_t1:
        def_t_idx = usable_targets.index(suggestion["target_col"]) if suggestion["target_col"] in usable_targets else 0
        target_col = st.selectbox(
            "Kolom Target:",
            usable_targets,
            index=def_t_idx,
            key=f"prep_target_{dataset_key}",
        )

    target_is_numeric = target_col in work_profile.numeric_cols
    target_unique = int(df_working[target_col].nunique(dropna=True))

    available_tasks = ["Binary Classification"]
    if target_unique >= 3 and (not target_is_numeric or target_unique <= 12):
        available_tasks.append("Multi-Class Classification")
    if target_is_numeric and target_unique > 2:
        available_tasks.append("Regression")
    available_tasks.append("Unsupervised Only")

    suggested_task = suggestion["task_type"] if suggestion["task_type"] in available_tasks else available_tasks[0]
    with c_t2:
        task_type = st.selectbox(
            "Jenis Pemodelan:",
            available_tasks,
            index=available_tasks.index(suggested_task),
            key=f"prep_task_{dataset_key}",
        )

    threshold_val = float(suggestion["threshold"])
    positive_class: Any = suggestion["positive_class"]

    with c_t3:
        if task_type == "Binary Classification":
            if target_is_numeric:
                t_series = pd.to_numeric(df_working[target_col], errors="coerce").dropna()
                t_min, t_max = float(t_series.min()), float(t_series.max())
                # Recompute smart default if user changed target column from the initial suggestion
                if target_col == suggestion["target_col"]:
                    default_th = float(suggestion["threshold"])
                elif 0.0 <= t_min and t_max <= 20.0 and t_max > 5.0:
                    default_th = 10.0
                elif 0.0 <= t_min and t_max <= 100.0 and t_max > 20.0:
                    default_th = 60.0
                else:
                    default_th = round(float(t_series.median()), 2)

                default_th = float(np.clip(default_th, t_min, t_max))
                threshold_val = st.number_input(
                    f"Ambang Batas (>= Positif):",
                    min_value=t_min,
                    max_value=t_max,
                    value=default_th,
                    key=f"prep_thresh_{dataset_key}_{target_col}",
                )
            else:
                uniq_vals = df_working[target_col].dropna().astype(str).unique().tolist()
                def_pos_idx = 0
                for pref in ["high", "yes", "1", "true", "pass", "lulus", "completed", "positive"]:
                    for i, uv in enumerate(uniq_vals):
                        if uv.strip().lower() == pref:
                            def_pos_idx = i
                            break
                positive_class = st.selectbox(
                    "Kelas Positif (Label = 1):",
                    uniq_vals,
                    index=def_pos_idx,
                    key=f"prep_poscls_{dataset_key}_{target_col}",
                )
        elif task_type == "Multi-Class Classification":
            st.info(f"Mempertahankan **{target_unique} kelas** asli pada `{target_col}`.")
        elif task_type == "Regression":
            st.info(f"Memprediksi nilai kontinu `{target_col}` secara langsung.")
        else:
            st.info("Fokus pada EDA & Clustering tanpa target.")

    # Quick preliminary target preview & leakage inspection BEFORE dropping columns
    prelim_clean = _impute_dataframe(df_working, missing_strategy, target_col=None if task_type == "Unsupervised Only" else target_col)
    if remove_dups:
        prelim_clean = prelim_clean.drop_duplicates().reset_index(drop=True)
    prelim_prof = profile_dataset(prelim_clean)

    # Compute preliminary y for leakage check & target chart
    prelim_bundle = prepare_data_bundle(
        df_source=df_working,
        dataset_key=dataset_key,
        dataset_name=dataset_name,
        target_col=target_col,
        task_type=task_type,
        threshold_val=threshold_val,
        positive_class=positive_class,
        missing_strategy=missing_strategy,
        remove_duplicates=remove_dups,
        drop_cols=list(set(prelim_prof.id_cols) | set(prelim_prof.constant_cols) | set(prelim_prof.datetime_cols)),
        encoding_method=encoding_method,
    )

    if prelim_bundle.y is not None and task_type in {"Binary Classification", "Multi-Class Classification"}:
        vc = prelim_bundle.y.value_counts().sort_index()
        dist_df = pd.DataFrame(
            {
                "Kelas": [prelim_bundle.label_map.get(k, str(k)) for k in vc.index],
                "Jumlah": vc.values,
                "Persentase (%)": np.round(vc.values / max(len(prelim_bundle.y), 1) * 100, 2),
            }
        )
        c_dist1, c_dist2 = st.columns([1.3, 1])
        with c_dist1:
            fig_tgt = px.pie(
                dist_df,
                names="Kelas",
                values="Jumlah",
                hole=0.45,
                color_discrete_sequence=ACADEMIC_PALETTE,
                title=f"Distribusi Target: {prelim_bundle.target_description}",
            )
            fig_tgt.update_traces(textposition="inside", textinfo="percent+label")
            apply_academic_theme(fig_tgt, height=320)
            st.plotly_chart(fig_tgt, width="stretch", config=HIGH_RES_PLOTLY_CONFIG)
        with c_dist2:
            st.dataframe(dist_df, width="stretch", hide_index=True)
            if len(vc) < 2:
                render_callout(
                    "Target Hanya Memiliki 1 Kelas!",
                    "Ubah ambang batas atau pilih kolom target lain agar model klasifikasi dapat dilatih.",
                    variant="danger",
                )
            else:
                min_ratio = float(vc.min() / max(vc.max(), 1))
                if min_ratio < 0.35:
                    render_callout(
                        "Dataset Mengalami Class Imbalance",
                        f"Rasio kelas minoritas terhadap mayoritas = <strong>{min_ratio:.2f}</strong>. "
                        "Gunakan metrik <strong>Macro F1 / ROC-AUC</strong> dan aktifkan opsi <code>class_weight='balanced'</code> di tab Modeling.",
                        variant="warning",
                    )

    # --- STEP 4: DATA LEAKAGE & FEATURE SELECTION ---
    st.divider()
    st.markdown("#### 4. Audit Data Leakage &amp; Seleksi Fitur")
    render_callout(
        "Pencegahan Data Leakage untuk Integritas Paper",
        "Fitur yang merupakan turunan langsung target atau berkorelasi sangat tinggi (<code>|r| &gt;= 0.85</code>) serta kolom ID/konstan "
        "otomatis ditandai untuk di-drop. Fitur dengan kolinearitas sedang-tinggi (<code>0.70 &lt;= |r| &lt; 0.85</code>, misalnya nilai ujian lain "
        "pada semester yang sama) ditampilkan agar peneliti dapat memilih skenario fitur <em>pre-exam</em> atau <em>full-feature</em>.",
        variant="info",
    )

    candidate_features = [c for c in prelim_clean.columns if c != (None if task_type == "Unsupervised Only" else target_col)]
    auto_drop_set = set(prelim_prof.id_cols) | set(prelim_prof.constant_cols) | set(prelim_prof.datetime_cols)

    if not prelim_bundle.leakage_report.empty:
        st.dataframe(
            prelim_bundle.leakage_report.style.format(
                {"|Korelasi| vs Target": "{:.4f}", "Mutual Information": "{:.4f}"},
                na_rep="-",
            ),
            width="stretch",
            hide_index=True,
        )
        high_leak_cols = prelim_bundle.leakage_report.loc[
            prelim_bundle.leakage_report["Status Risiko"] == "Tinggi (Potensi Leakage)", "Fitur"
        ].tolist()
        auto_drop_set.update(high_leak_cols)

    default_drop_list = [c for c in candidate_features if c in auto_drop_set]

    # Scientific attribute selection helper (simplifying many attributes with rationale)
    sel_mode = st.radio(
        "Strategi Penyederhanaan Atribut:",
        [
            "Gunakan Semua Fitur Aman (Disaring via Preprocessing)",
            "Pilih Subset Fitur Teratas (Berdasarkan Mutual Information)",
        ],
        horizontal=True,
        key=f"prep_sel_mode_{dataset_key}_{target_col}_{task_type}",
    )

    if sel_mode.startswith("Pilih Subset") and not prelim_bundle.leakage_report.empty:
        safe_ranked = prelim_bundle.leakage_report.loc[
            ~prelim_bundle.leakage_report["Fitur"].isin(auto_drop_set), "Fitur"
        ].tolist()
        if len(safe_ranked) > 2:
            top_k = st.slider(
                "Jumlah fitur teratas yang dipertahankan (berdasarkan Mutual Information):",
                min_value=2,
                max_value=len(safe_ranked),
                value=min(8, len(safe_ranked)),
                key=f"prep_topk_{dataset_key}_{target_col}_{task_type}",
            )
            keep_set = set(safe_ranked[:top_k])
            default_drop_list = [c for c in candidate_features if c not in keep_set]
            default_rationale = (
                f"Dari {len(candidate_features)} atribut kandidat, dipilih {top_k} atribut dengan skor Mutual Information "
                f"tertinggi serta bebas indikasi kebocoran data guna menyederhanakan kompleksitas model."
            )
        else:
            default_rationale = "Seluruh fitur aman dipertahankan melalui tahap preprocessing dan encoding standar."
    else:
        default_rationale = (
            f"Seluruh fitur aman ({len(candidate_features) - len(default_drop_list)} dari {len(candidate_features)} atribut) "
            "dipertahankan melalui preprocessing; kolom ID/konstan dan indikasi kebocoran data dikeluarkan."
        )

    cols_to_drop = st.multiselect(
        "Kolom yang di-DROP sebelum Clustering & Modeling:",
        options=candidate_features,
        default=default_drop_list,
        key=f"prep_drop_{dataset_key}_{target_col}_{task_type}_{sel_mode}",
    )
    feature_rationale = st.text_input(
        "Alasan Ilmiah Seleksi / Penyederhanaan Fitur (otomatis dikutip ke draf paper):",
        value=default_rationale,
        key=f"prep_rationale_{dataset_key}_{target_col}_{task_type}",
    )

    final_bundle = prepare_data_bundle(
        df_source=df_working,
        dataset_key=dataset_key,
        dataset_name=dataset_name,
        target_col=target_col,
        task_type=task_type,
        threshold_val=threshold_val,
        positive_class=positive_class,
        missing_strategy=missing_strategy,
        remove_duplicates=remove_dups,
        drop_cols=cols_to_drop,
        encoding_method=encoding_method,
    )
    final_bundle.feature_rationale = feature_rationale

    st.divider()
    st.markdown("#### 5. Ringkasan Data Siap Modeling &amp; Clustering")
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Baris Bersih", f"{final_bundle.n_rows_after:,}", delta=f"Awal: {final_bundle.n_rows_before:,}", delta_color="off")
    p2.metric("Fitur Aktif (Raw)", f"{final_bundle.X_raw.shape[1]}")
    p3.metric("Fitur Numerik / Kategorikal", f"{len(final_bundle.numeric_features)} / {len(final_bundle.categorical_features)}")
    p4.metric("Dimensi Fitur Ter-encode", f"{final_bundle.cluster_ready_df.shape[1]}")

    with st.expander("Pratinjau Fitur Bersih (20 Baris) & Matriks Numerik Siap Clustering", expanded=False):
        st.markdown("**Fitur Mentah Bersih (`X_raw` — di-encode otomatis di dalam Pipeline CV saat Modeling):**")
        st.dataframe(final_bundle.X_raw.head(20), width="stretch")
        st.markdown("**Matriks Numerik Ter-encode (`cluster_ready_df`):**")
        st.dataframe(final_bundle.cluster_ready_df.head(20), width="stretch")

    st.session_state["prepared_data"] = final_bundle
    return final_bundle
