"""Main Streamlit entrypoint for the Dynamic Data Mining & Paper Analysis Pipeline."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st

from pipeline.clustering import render_clustering_tab
from pipeline.data_manager import (
    DatasetEntry,
    delete_saved_dataset,
    discover_datasets,
    get_excel_sheet_names,
    load_entry_dataframe,
    profile_dataset,
    read_tabular_bytes,
    save_dataset_to_collection,
    suggest_target_config,
)
from pipeline.eda import render_eda_tab
from pipeline.modeling import CLASSIFICATION_ALGOS, REGRESSION_ALGOS, render_modeling_tab
from pipeline.narratives import (
    DatasetNarrative,
    build_paper_checklist_rows,
    delete_custom_narrative,
    get_dataset_narrative,
    render_narrative_watermark_card,
    save_custom_narrative,
)
from pipeline.paper_export import render_paper_export_tab
from pipeline.preprocessing import render_preprocessing_tab
from pipeline.styles import inject_custom_css, render_callout, render_hero
from pipeline.tutor import open_tutor_dialog, render_tab_guide_bar, render_workflow_stepper, show_live_tutor_dialog


def _clear_analysis_state() -> None:
    """Reset downstream cached analysis outputs when switching datasets."""
    for key in (
        "eda_summary",
        "eda_hypothesis",
        "clustering_results",
        "modeling_results",
        "prepared_data",
        "companion_regression",
        "_clust_eval_cache",
        "_modeling_cache_key",
    ):
        st.session_state.pop(key, None)


def _render_overview_tab(
    entries: list[DatasetEntry],
    active_entry: DatasetEntry,
    df: pd.DataFrame,
    profile,
    suggested_target: str | None,
    narrative: DatasetNarrative,
) -> None:
    """Render Tab 0: Permanent Dataset Story Watermark, Research Context & Dynamic Catalog."""
    st.markdown('<div class="section-header">Halaman Permanen Narasi Dataset &amp; Konteks Penelitian</div>', unsafe_allow_html=True)

    # Permanent bright-light watermark card telling the story of the active dataset
    render_narrative_watermark_card(narrative, active_entry, profile)

    # Editable persistent narrative studio for ANY dataset (uploaded, saved, or local)
    storage_key = active_entry.file_hash or active_entry.dataset_id
    with st.expander("Edit & Simpan Narasi Permanen Dataset Ini (agar tidak template untuk data baru)", expanded=False):
        with st.form(key=f"narr_form_{active_entry.dataset_id}"):
            n_title = st.text_input("Judul Narasi Dataset:", value=narrative.title)
            n_badge = st.text_input("Label Watermark / Provenance:", value=narrative.provenance_badge)
            n_url = st.text_input("Tautan Sumber Dataset (URL):", value=narrative.source_url)
            n_orig = st.text_input("Status Keaslian Data (Original vs Simulasi):", value=narrative.is_original_real_data)
            n_story = st.text_area("Cerita & Konteks Domain (Ini dataset tentang apa):", value=narrative.domain_story, height=110)
            n_prob = st.text_area("Masalah & Korelasi Awal (Problem-First):", value=narrative.problem_statement, height=90)
            n_tgt = st.text_area("Kandidat Target & Jenis Tugas:", value=narrative.target_rationale, height=85)
            n_simp = st.text_area("Alasan Pemilihan / Penyederhanaan Atribut:", value=narrative.attribute_simplification_note, height=80)
            n_leak = st.text_area("Catatan Pencegahan Data Leakage:", value=narrative.leakage_note, height=80)
            n_refs = st.text_area("Referensi (1 baris per sitasi):", value="\n".join(narrative.references), height=90)
            c_btn1, c_btn2 = st.columns([1, 1])
            with c_btn1:
                save_narr = st.form_submit_button("Simpan Narasi Permanen", type="primary")
            with c_btn2:
                reset_narr = st.form_submit_button("Reset ke Narasi Otomatis")

        if save_narr:
            save_custom_narrative(
                storage_key,
                {
                    "title": n_title,
                    "provenance_badge": n_badge,
                    "source_url": n_url,
                    "is_original_real_data": n_orig,
                    "domain_story": n_story,
                    "problem_statement": n_prob,
                    "target_rationale": n_tgt,
                    "attribute_simplification_note": n_simp,
                    "leakage_note": n_leak,
                    "references": [r.strip() for r in n_refs.splitlines() if r.strip()],
                },
            )
            st.success("Narasi permanen dataset disimpan dan akan otomatis tampil setiap dataset ini dibuka!")
            st.rerun()
        if reset_narr:
            delete_custom_narrative(storage_key)
            st.info("Narasi dikembalikan ke versi otomatis.")
            st.rerun()

    st.divider()
    st.markdown("#### Identitas Peneliti & Sumber Resmi Dashboard")
    id_c1, id_c2 = st.columns([1.4, 1])
    with id_c1:
        render_callout(
            "Asyam Sakhi Maulana (NIM: 240535600363)",
            "<strong>Program Studi:</strong> S1 Teknik Informatika — Universitas Negeri Malang<br>"
            "<strong>Email:</strong> <code>asyam.sakhi.2405356@students.um.ac.id</code><br>"
            "<strong>Fokus Riset:</strong> Dashboard Sains Data Edukasi &amp; Pipeline CRISP-DM Bebas Data Leakage",
            variant="info",
        )
    with id_c2:
        if narrative.source_url:
            st.markdown("**Tautan Resmi Sumber Dataset Aktif:**")
            st.link_button("Buka Sumber Dataset (Kaggle / Repositori)", narrative.source_url, width="stretch")
            st.caption(f"URL: `{narrative.source_url}`")

    st.divider()
    st.markdown("#### Checklist Kesiapan Paper (Mengikuti Alur CRISP-DM)")
    checklist_df = build_paper_checklist_rows(
        narrative=narrative,
        profile=profile,
        prepared=st.session_state.get("prepared_data"),
        clustering_res=st.session_state.get("clustering_results"),
        modeling_res=st.session_state.get("modeling_results"),
    )
    st.dataframe(checklist_df, width="stretch", hide_index=True)

    st.divider()
    st.markdown("#### Katalog Dataset & Aturan Folder CSV (`data/raw/` vs `data/custom/`)")
    render_callout(
        "Aturan Penyimpanan File CSV",
        "<ul>"
        "<li><code>data/raw/</code> (mis. <code>StudentsPerformance.csv</code>): <strong>Dataset Utama / Read-Only</strong> — jangan ditimpa agar hasil eksperimen paper tetap konsisten.</li>"
        "<li><code>data/custom/</code>: <strong>Dataset Tambahan / Upload / Hasil Merge</strong> — boleh ditambah, diedit narasinya, atau dihapus kapan saja dan otomatis muncul di sidebar.</li>"
        "</ul>",
        variant="success",
    )

    kind_labels = {
        "raw": "Dataset Utama (data/raw)",
        "saved": "Tersimpan (data/custom)",
        "file": "File Lokal (Root)",
        "builtin": "Benchmark Simulasi",
    }
    catalog_rows = [
        {
            "Nama Dataset": e.name,
            "Lokasi / Kategori": kind_labels.get(e.kind, e.kind),
            "Aturan Edit": e.editable_hint or "-",
            "Sumber": e.source,
            "Target Default": e.default_target or "Auto-Detect",
            "Status": "AKTIF" if e.dataset_id == active_entry.dataset_id else "-",
        }
        for e in entries
    ]
    st.dataframe(pd.DataFrame(catalog_rows), width="stretch", hide_index=True)

    st.divider()
    st.markdown("#### Kamus Kolom Otomatis (Dataset Aktif)")
    st.dataframe(profile.col_metadata, width="stretch", hide_index=True)


def main() -> None:
    st.set_page_config(
        page_title="Data Mining Paper Pipeline",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()

    entries = discover_datasets()
    entry_map = {e.dataset_id: e for e in entries}

    # --- SIDEBAR: DYNAMIC DATASET SELECTION & PERSISTENCE ---
    with st.sidebar:
        st.title("Konfigurasi Pipeline")
        st.button(
            "🎓 Buka Live Tutor Pop-Up",
            type="secondary",
            width="stretch",
            help="Tampilkan jendela pop-up panduan langkah demi langkah",
            key="btn_open_live_tutor_side",
            on_click=open_tutor_dialog,
        )
        st.subheader("1. Manajemen Dataset")

        source_mode = st.radio(
            "Mode Sumber Data:",
            ["Pilih dari Koleksi / Folder", "Upload Dataset Baru"],
            key="sidebar_source_mode",
        )

        df: pd.DataFrame | None = None
        active_entry: DatasetEntry | None = None
        active_dataset_key = ""

        if source_mode == "Pilih dari Koleksi / Folder":
            ids = [e.dataset_id for e in entries]
            saved_active_id = st.session_state.get("active_dataset_id")
            default_idx = ids.index(saved_active_id) if saved_active_id in ids else 0

            selected_id = st.selectbox(
                "Dataset Tersedia:",
                options=ids,
                index=default_idx,
                format_func=lambda did: (
                    f"{entry_map[did].name}"
                    + (" [Tersimpan]" if entry_map[did].kind == "saved" else "")
                ),
                key="sidebar_dataset_select",
            )
            st.session_state["active_dataset_id"] = selected_id
            active_entry = entry_map[selected_id]
            active_dataset_key = selected_id

            try:
                sheet_name: str | int | None = 0
                if active_entry.path is not None and active_entry.path.suffix.lower() in {".xlsx", ".xls"}:
                    sheets = get_excel_sheet_names(active_entry.path.read_bytes(), active_entry.path.name)
                    if len(sheets) > 1:
                        sheet_name = st.selectbox("Pilih Sheet Excel:", sheets, key=f"sheet_{selected_id}")
                df = load_entry_dataframe(active_entry, sheet_name=sheet_name)
            except Exception as exc:
                st.error(f"Gagal membaca `{active_entry.name}`: {exc}")
                st.stop()

            if active_entry.kind == "saved":
                with st.expander("Kelola Dataset Tersimpan", expanded=False):
                    st.caption(f"Lokasi: `{active_entry.path}`")
                    if st.button("Hapus dari Koleksi", type="secondary", key=f"del_{selected_id}"):
                        delete_saved_dataset(selected_id)
                        st.session_state.pop("active_dataset_id", None)
                        _clear_analysis_state()
                        st.rerun()

        else:
            uploaded_file = st.file_uploader(
                "Upload Dataset (.csv, .tsv, .xlsx, .xls, .parquet, .json)",
                type=["csv", "tsv", "xlsx", "xls", "parquet", "json"],
                key="sidebar_uploader",
            )
            if uploaded_file is not None:
                raw_bytes = uploaded_file.getvalue()
                file_sig = hashlib.sha256(raw_bytes).hexdigest()[:12]
                active_dataset_key = f"upload::{uploaded_file.name}::{file_sig}"
                try:
                    sheet_pick: str | int | None = 0
                    sheets = get_excel_sheet_names(raw_bytes, uploaded_file.name)
                    if len(sheets) > 1:
                        sheet_pick = st.selectbox("Pilih Sheet Excel:", sheets, key=f"up_sheet_{file_sig}")
                    df = read_tabular_bytes(raw_bytes, uploaded_file.name, sheet_name=sheet_pick)
                except Exception as exc:
                    st.error(f"Gagal membaca file unggahan: {exc}")
                    st.stop()

                active_entry = DatasetEntry(
                    dataset_id=active_dataset_key,
                    name=Path(uploaded_file.name).stem,
                    kind="upload",
                    source=f"Uploaded File ({uploaded_file.name})",
                    description=f"Dataset unggahan sementara ({df.shape[0]:,} baris x {df.shape[1]} kolom).",
                )

                # Save for persistent future reuse
                with st.expander("Simpan Dataset agar Muncul Seterusnya", expanded=True):
                    save_name = st.text_input("Nama Dataset:", value=Path(uploaded_file.name).stem, key=f"save_name_{file_sig}")
                    save_src = st.text_input("Sumber / Sitasi:", value="Custom Dataset", key=f"save_src_{file_sig}")
                    save_url = st.text_input("URL Sumber (Opsional):", value="", key=f"save_url_{file_sig}")
                    save_desc = st.text_area("Deskripsi Singkat:", value="", height=68, key=f"save_desc_{file_sig}")
                    temp_prof = profile_dataset(df)
                    temp_sugg = suggest_target_config(df, temp_prof)
                    target_opts = ["(Auto-Detect)"] + df.columns.tolist()
                    def_t = temp_sugg["target_col"]
                    save_target = st.selectbox(
                        "Target Default:",
                        target_opts,
                        index=target_opts.index(def_t) if def_t in target_opts else 0,
                        key=f"save_tgt_{file_sig}",
                    )
                    if st.button("Simpan ke data/custom/", type="primary", width="stretch", key=f"btn_save_{file_sig}"):
                        saved = save_dataset_to_collection(
                            df=df,
                            display_name=save_name,
                            source=save_src,
                            description=save_desc,
                            default_target=None if save_target == "(Auto-Detect)" else save_target,
                            source_url=save_url,
                        )
                        st.session_state["active_dataset_id"] = saved.dataset_id
                        st.session_state["sidebar_source_mode"] = "Pilih dari Koleksi / Folder"
                        _clear_analysis_state()
                        st.success(f"`{saved.name}` disimpan di data/custom/ dan siap dipakai selanjutnya!")
                        st.rerun()

        st.divider()
        st.subheader("2. Pengaturan Pemodelan")
        test_size = st.slider("Test Size Ratio", 0.10, 0.40, 0.20, 0.05)
        cv_folds = st.slider("Cross-Validation (K-Folds)", 2, 10, 5)
        scaler_choice = st.selectbox("Feature Scaler", ["StandardScaler", "MinMaxScaler", "None"])
        balanced_weights = st.checkbox(
            "Gunakan class_weight='balanced'",
            value=False,
            help="Membantu saat distribusi target mengalami class imbalance.",
        )

        # Dynamically adapt algorithm options if user selected Regression in Preprocessing
        prev_prep = st.session_state.get("prepared_data")
        is_reg_task = (
            prev_prep is not None
            and prev_prep.dataset_key == active_dataset_key
            and prev_prep.task_type == "Regression"
        )
        if is_reg_task:
            algo_choices = st.multiselect(
                "Algoritma Regresi:",
                REGRESSION_ALGOS,
                default=["Ridge Regression", "Random Forest Regressor", "Gradient Boosting Regressor"],
                key=f"algos_reg_{active_dataset_key}",
            )
        else:
            algo_choices = st.multiselect(
                "Algoritma Klasifikasi:",
                CLASSIFICATION_ALGOS,
                default=["Logistic Regression", "Random Forest", "Gradient Boosting", "SVM"],
                key=f"algos_cls_{active_dataset_key}",
            )

        do_hyperparameter = st.checkbox("Aktifkan GridSearchCV Tuning", value=False)

        st.divider()
        st.caption("**Asyam Sakhi Maulana** (240535600363)")
        st.caption("S1 Teknik Informatika — Universitas Negeri Malang")
        st.caption("`asyam.sakhi.2405356@students.um.ac.id`")
        if active_entry is not None and active_entry.source_url:
            st.link_button("Sumber Dataset Aktif", active_entry.source_url, width="stretch")

    # --- HANDLE EMPTY UPLOAD STATE ---
    if df is None or active_entry is None:
        render_hero(
            dataset_name="Belum Ada File Diunggah",
            n_rows=0,
            n_cols=0,
            source_label="Upload Panel",
            task_label="Menunggu Dataset",
        )
        render_callout(
            "Unggah Dataset untuk Memulai",
            "Pilih file <code>.csv</code>, <code>.xlsx</code>, <code>.xls</code>, <code>.tsv</code>, <code>.parquet</code>, atau <code>.json</code> "
            "di sidebar kiri, atau beralih ke mode <strong>Pilih dari Koleksi / Folder</strong> untuk menganalisis dataset yang sudah tersedia.",
            variant="info",
        )
        st.stop()

    if df.empty or df.shape[1] < 1:
        render_hero(
            dataset_name=active_entry.name,
            n_rows=df.shape[0],
            n_cols=df.shape[1],
            source_label=active_entry.source,
            task_label="Dataset Kosong",
        )
        render_callout(
            "Dataset Kosong",
            f"File <code>{active_entry.name}</code> tidak memiliki baris atau kolom data yang dapat dianalisis.",
            variant="danger",
        )
        st.stop()

    # Clear downstream stale state when dataset changes
    if st.session_state.get("last_loaded_dataset_key") != active_dataset_key:
        _clear_analysis_state()
        st.session_state["last_loaded_dataset_key"] = active_dataset_key

    profile = profile_dataset(df)
    suggestion = suggest_target_config(df, profile, saved_default_target=active_entry.default_target)
    narrative = get_dataset_narrative(active_entry, df, profile, suggestion["target_col"])
    current_prep = st.session_state.get("prepared_data")
    hero_status = (
        f"{current_prep.task_type} ({current_prep.target_description})"
        if current_prep is not None and current_prep.dataset_key == active_dataset_key
        else f"Auto-Detect Target: {suggestion['target_col'] or 'Unsupervised'}"
    )

    render_hero(
        dataset_name=active_entry.name,
        n_rows=profile.n_rows,
        n_cols=profile.n_cols,
        source_label=f"{active_entry.source} | {narrative.provenance_badge}",
        task_label=hero_status,
    )

    render_workflow_stepper(
        has_data=True,
        has_eda=st.session_state.get("eda_summary") is not None,
        has_prep=current_prep is not None and current_prep.dataset_key == active_dataset_key,
        has_cluster=st.session_state.get("clustering_results") is not None,
        has_model=st.session_state.get("modeling_results") is not None,
    )

    # Auto-open Live Tutor pop-up on first visit; stays open across Next/Prev clicks until dismissed
    if "tutor_open" not in st.session_state:
        st.session_state["tutor_open"] = True

    if st.session_state.get("tutor_open", False):
        show_live_tutor_dialog()

    tab0, tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "1️⃣ Narasi & Katalog",
            "2️⃣ EDA & Uji Statistik",
            "3️⃣ Preprocessing & Leakage",
            "4️⃣ Clustering",
            "5️⃣ Modeling & Evaluasi",
            "6️⃣ Paper & Export",
        ]
    )

    with tab0:
        render_tab_guide_bar(
            tab_title="Tahap 1 — Narasi & Katalog Dataset",
            summary_text="Pahami cerita dataset, status keaslian data, tautan Kaggle resmi, dan cek kesiapan 11 poin paper.",
            checklist_items=[
                "Baca kartu Watermark Narasi untuk mengetahui konteks domain & target kandidat.",
                "Klik tombol <strong>Buka Sumber Dataset</strong> bila ingin mengecek repositori Kaggle asli.",
                "Opsional: edit dan simpan narasi permanen bila Anda menambahkan dataset baru.",
            ],
            next_step_text="Lanjut ke Tab 2 (EDA & Uji Statistik)",
            popover_key=f"pop_tab0_{active_dataset_key}",
        )
        _render_overview_tab(
            entries=entries,
            active_entry=active_entry,
            df=df,
            profile=profile,
            suggested_target=suggestion["target_col"],
            narrative=narrative,
        )

    with tab1:
        render_tab_guide_bar(
            tab_title="Tahap 2 — EDA & Uji Statistik",
            summary_text="Periksa kualitas data, statistik deskriptif (Mean, SD, Skewness, Modus), grafik bivariat, serta p-value uji hipotesis.",
            checklist_items=[
                "Cek Missing Value & Duplikat pada sub-tab 1.",
                "Catat Skewness & Modus pada sub-tab 2 untuk tabel deskriptif paper.",
                "Buka sub-tab 4 untuk melihat uji Chi-Square / Mann-Whitney dan Heatmap Korelasi.",
            ],
            next_step_text="Lanjut ke Tab 3 (Preprocessing & Leakage)",
            popover_key=f"pop_tab1_{active_dataset_key}",
        )
        render_eda_tab(
            df=df,
            profile=profile,
            dataset_key=active_dataset_key,
            suggested_target=suggestion["target_col"],
        )

    with tab2:
        render_tab_guide_bar(
            tab_title="Tahap 3 — Preprocessing & Pencegahan Leakage",
            summary_text="Pilih target klasifikasi/regresi, cek rasio kelas seimbang, dan drop fitur yang membocorkan target.",
            checklist_items=[
                "Untuk Students Performance skenario Pre-Exam, pastikan <code>reading score</code> &amp; <code>writing score</code> masuk daftar DROP.",
                "Gunakan <strong>One-Hot Encoding</strong> sebagai setelan aman untuk model linear dan clustering.",
                "Opsional: gunakan menu Penggabungan Dataset bila ingin menambah data eksternal.",
            ],
            next_step_text="Lanjut ke Tab 4 (Clustering) & Tab 5 (Modeling)",
            popover_key=f"pop_tab2_{active_dataset_key}",
        )
        prepared = render_preprocessing_tab(
            df=df,
            profile=profile,
            dataset_key=active_dataset_key,
            dataset_name=active_entry.name,
            available_entries=entries,
            saved_default_target=active_entry.default_target,
        )

    with tab3:
        render_tab_guide_bar(
            tab_title="Tahap 4 — Unsupervised Clustering",
            summary_text="Temukan jumlah klaster optimal (Elbow & Silhouette), lihat profil Z-Score tiap kelompok, dan proyeksi PCA.",
            checklist_items=[
                "Bandingkan kurva WCSS dan Silhouette Score untuk memilih nilai K terbaik.",
                "Amati grafik Z-Score untuk menamai karakteristik masing-masing cluster.",
                "Cek tabel Cluster vs Target &amp; p-value Chi-Square di bagian bawah.",
            ],
            next_step_text="Lanjut ke Tab 5 (Modeling & Evaluasi)",
            popover_key=f"pop_tab3_{active_dataset_key}",
        )
        render_clustering_tab(prepared=prepared)

    with tab4:
        render_tab_guide_bar(
            tab_title="Tahap 5 — Modeling & Evaluasi",
            summary_text="Bandingkan leaderboard 9 model dalam CV bebas leakage, kurva ROC, fitur paling berpengaruh, dan simulator What-If.",
            checklist_items=[
                "Cek kotak <strong>Audit Leakage</strong>: akurasi wajar pra-ujian berkisar 65–75% (&lt;= 80%).",
                "Gunakan <strong>Permutation Importance</strong> dan <strong>Odds Ratio</strong> untuk menjawab faktor paling berpengaruh.",
                "Coba isi form <strong>Simulator Prediksi</strong> untuk menguji profil siswa baru.",
            ],
            next_step_text="Lanjut ke Tab 6 (Paper & Export)",
            popover_key=f"pop_tab4_{active_dataset_key}",
        )
        render_modeling_tab(
            prepared=prepared,
            test_size=test_size,
            cv_folds=cv_folds,
            scaler_choice=scaler_choice,
            algo_choices=algo_choices,
            do_hyperparameter=do_hyperparameter,
            balanced_weights=balanced_weights,
        )

    with tab5:
        render_tab_guide_bar(
            tab_title="Tahap 6 — Asisten Paper & Ekspor",
            summary_text="Salin draf narasi otomatis (ID/EN), kode tabel LaTeX booktabs, atau unduh laporan HTML siap cetak PDF.",
            checklist_items=[
                "Periksa Checklist 11 Poin di atas untuk memastikan seluruh eksperimen sudah terekam.",
                "Pilih bahasa draf narasi (Indonesia atau English) sesuai kebutuhan.",
                "Unduh laporan <code>.md</code>, <code>.html</code>, atau dataset bersih <code>.csv</code>.",
            ],
            next_step_text="Selesai — Siap Disusun ke Paper",
            popover_key=f"pop_tab5_{active_dataset_key}",
        )
        render_paper_export_tab(
            entry=active_entry,
            profile=profile,
            prepared=prepared,
            narrative=narrative,
        )


def _is_running_in_streamlit() -> bool:
    """Detect whether app.py is executing inside a Streamlit runtime or AppTest context."""
    try:
        from streamlit.runtime.scriptrunner_utils.script_run_context import get_script_run_ctx

        if get_script_run_ctx() is not None:
            return True
    except Exception:
        pass
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        if get_script_run_ctx() is not None:
            return True
    except Exception:
        pass
    return False


if __name__ == "__main__":
    if _is_running_in_streamlit():
        main()
    else:
        import subprocess
        import sys

        raise SystemExit(
            subprocess.call([sys.executable, "-m", "streamlit", "run", str(Path(__file__).resolve()), *sys.argv[1:]])
        )
