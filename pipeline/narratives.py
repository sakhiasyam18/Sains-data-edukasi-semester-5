"""Permanent dataset narrative engine, provenance tracking, auto-story generator, and paper checklist."""

from __future__ import annotations

import html
import json
import urllib.parse
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from pipeline.data_manager import DATASETS_DIR, DatasetEntry, DatasetProfile, ensure_datasets_dir

NARRATIVES_PATH = DATASETS_DIR / "narratives.json"


@dataclass
class DatasetNarrative:
    """Structured research story & academic metadata for any dataset."""

    title: str
    provenance_badge: str
    is_original_real_data: str
    domain_story: str
    problem_statement: str
    target_rationale: str
    attribute_simplification_note: str
    leakage_note: str
    source_url: str = ""
    references: list[str] = field(default_factory=list)
    search_links: dict[str, str] = field(default_factory=dict)
    is_custom_saved: bool = False


def _load_narratives_store() -> dict[str, dict[str, Any]]:
    if not NARRATIVES_PATH.exists():
        return {}
    try:
        data = json.loads(NARRATIVES_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_custom_narrative(storage_key: str, payload: dict[str, Any]) -> None:
    """Persist custom dataset narrative to datasets/narratives.json."""
    ensure_datasets_dir()
    store = _load_narratives_store()
    payload["updated_at"] = datetime.now().isoformat(timespec="seconds")
    store[storage_key] = payload
    NARRATIVES_PATH.write_text(json.dumps(store, indent=2, ensure_ascii=False), encoding="utf-8")


def delete_custom_narrative(storage_key: str) -> None:
    store = _load_narratives_store()
    if storage_key in store:
        store.pop(storage_key, None)
        NARRATIVES_PATH.write_text(json.dumps(store, indent=2, ensure_ascii=False), encoding="utf-8")


def _build_scholar_links(query: str) -> dict[str, str]:
    q = urllib.parse.quote_plus(query)
    return {
        "Google Scholar": f"https://scholar.google.com/scholar?q={q}",
        "Mendeley Data": f"https://data.mendeley.com/research-data/?search={q}",
        "Nature Search": f"https://www.nature.com/search?q={q}",
        "Kaggle Datasets": f"https://www.kaggle.com/search?q={q}",
    }


def _detect_early_correlations(df: pd.DataFrame, profile: DatasetProfile, target_col: str | None) -> str:
    """Answer the problem-first check: does the dataset show real correlations with the target?"""
    if not target_col or target_col not in df.columns:
        return "Dataset ini belum memiliki kolom target numerik/kategorikal yang ditetapkan, sehingga eksplorasi dimulai dari pola struktur fitur (unsupervised)."

    if target_col in profile.numeric_cols:
        y_num = pd.to_numeric(df[target_col], errors="coerce")
        corrs: list[tuple[str, float]] = []
        for col in profile.numeric_cols:
            if col == target_col:
                continue
            x_num = pd.to_numeric(df[col], errors="coerce")
            valid = y_num.notna() & x_num.notna()
            if valid.sum() >= 5 and x_num[valid].std() > 0 and y_num[valid].std() > 0:
                r = float(x_num[valid].corr(y_num[valid]))
                corrs.append((col, r))
        corrs.sort(key=lambda item: abs(item[1]), reverse=True)
        if corrs:
            top_txt = ", ".join(f"`{c}` (r = {r:+.3f})" for c, r in corrs[:3])
            return (
                f"Pengecekan korelasi awal menunjukkan adanya hubungan terukur terhadap `{target_col}`, "
                f"dengan korelasi numerik terkuat pada: {top_txt}."
            )
    return (
        f"Target `{target_col}` memiliki {df[target_col].nunique(dropna=True)} nilai unik dan siap diuji "
        f"hubungannya terhadap {len(profile.numeric_cols)} fitur numerik serta {len(profile.categorical_cols)} fitur kategorikal pada tab EDA."
    )


def get_dataset_narrative(
    entry: DatasetEntry,
    df: pd.DataFrame,
    profile: DatasetProfile,
    suggested_target: str | None,
) -> DatasetNarrative:
    """Return curated or dynamically generated + custom-saved narrative for any dataset."""
    storage_key = entry.file_hash or entry.dataset_id
    store = _load_narratives_store()
    saved = store.get(storage_key) or store.get(entry.dataset_id)

    name_lower = entry.name.lower()
    cols_lower = {c.lower() for c in df.columns}

    # Base curated narratives for known educational benchmarks
    if "studentsperformance" in name_lower or "students performance" in name_lower or {"math score", "reading score", "writing score"}.issubset(cols_lower):
        base = DatasetNarrative(
            title=entry.name,
            provenance_badge="KAGGLE PUBLIC BENCHMARK (GENERATED DATA)",
            is_original_real_data=(
                "File CSV Asli Kaggle (72.04 kB, 1.000 baris x 8 kolom, 100% valid & 0% missing) — diunggah oleh "
                "Jakki Seshapanpu (spscientist) dan bersumber dari generator data akademik Royce Kimmons "
                "(roycekimmons.com/tools/generated_data/exams) sebagai dataset benchmark terstruktur Educational Data Mining."
            ),
            domain_story=(
                "Dataset **Students Performance in Exams** memotret performa akademik 1.000 siswa sekolah menengah pada tiga mata uji "
                "utama (**Math**, **Reading**, dan **Writing**) beserta 5 faktor latar belakang demografis dan kesiapan belajar: "
                "`gender` (female 51,8%, male 48,2%), `race/ethnicity` (group A–E), `parental level of education` (6 jenjang), "
                "jenis makan siang (`lunch`: standard 64,5% vs free/reduced 35,5% sebagai proksi kondisi sosial-ekonomi), "
                "serta keikutsertaan `test preparation course` (completed 35,8% vs none 64,2%)."
            ),
            problem_statement=(
                "Institusi pendidikan perlu memahami apakah faktor non-akademik (latar belakang keluarga, dukungan ekonomi melalui program makan siang, "
                "dan kursus persiapan) berkorelasi nyata dengan pencapaian nilai ujian siswa, serta apakah siswa berisiko gagal dapat dideteksi sebelum ujian berlangsung."
            ),
            target_rationale=(
                "Kandidat target utama adalah `math score` yang dikonversi menjadi **klasifikasi biner** "
                "(`>= 60` = Lulus / Positif [67,7%], `< 60` = Perlu Pendampingan / Negatif [32,3%]). Pendekatan biner memudahkan interpretasi risiko "
                "dan mencegah skor artifisial pada skenario multi-class."
            ),
            attribute_simplification_note=(
                "Dataset hanya memiliki 8 atribut inti yang ringkas dan seluruh 5 fitur non-ujian dipertahankan melalui *One-Hot Encoding*, "
                "sementara skor ujian pendamping (`reading score` dan `writing score`) diseleksi keluar pada skenario prediksi dini (*pre-exam*)."
            ),
            leakage_note=(
                "`reading score` dan `writing score` memiliki korelasi tinggi terhadap kelulusan `math score` (`|r| = 0.64 & 0.63`, Mann-Whitney `r_rb = 0.80 & 0.78`) karena sama-sama merupakan hasil ujian pada periode yang sama. "
                "Jika ikut dilatih, akurasi melonjak >90% akibat **data leakage**, sehingga keduanya wajib di-drop pada skenario *pre-exam*."
            ),
            source_url="https://www.kaggle.com/datasets/spscientist/students-performance-in-exams",
            references=[
                "C. Romero and S. Ventura, 'Educational data mining and learning analytics: An updated survey,' WIREs Data Mining and Knowledge Discovery, vol. 10, no. 3, p. e1355, 2020, doi: 10.1002/widm.1355.",
                "P. Cortez and A. M. G. Silva, 'Using data mining to predict secondary school student performance,' in Proc. 5th FUBUTEC, Porto, Portugal, 2008, pp. 5-12.",
                "E. A. Amrieh, T. Hamtini, and I. Aljarah, 'Mining educational data to predict student's academic performance using ensemble methods,' Int. J. Database Theory and Application, vol. 9, no. 8, pp. 119-136, 2016, doi: 10.14257/ijdta.2016.9.8.13.",
                "M. Yagci, 'Educational data mining: prediction of students' academic performance using machine learning algorithms,' Smart Learning Environments, vol. 9, no. 11, 2022, doi: 10.1186/s40561-022-00192-z.",
                "E. Fernandes et al., 'Educational data mining: Predictive analysis of academic performance of public school students in the capital of Brazil,' J. Business Research, vol. 94, pp. 335-343, 2019, doi: 10.1016/j.jbusres.2018.02.012.",
                "R. Asif, A. Merceron, S. A. Ali, and N. G. Haider, 'Analyzing undergraduate students' performance using educational data mining,' Computers & Education, vol. 113, pp. 177-194, 2017, doi: 10.1016/j.compedu.2017.05.007.",
                "A. M. Shahiri, W. Husain, and N. A. Rashid, 'A review on predicting student's performance using data mining techniques,' Procedia Computer Science, vol. 72, pp. 414-422, 2015, doi: 10.1016/j.procs.2015.12.157.",
                "S. Kaufman, S. Rosset, C. Perlich, and O. Stitelman, 'Leakage in data mining: Formulation, detection, and avoidance,' ACM TKDD, vol. 6, no. 4, art. 15, 2012, doi: 10.1145/2382577.2382579.",
                "L. Breiman, 'Random forests,' Machine Learning, vol. 45, no. 1, pp. 5-32, 2001.",
                "F. Pedregosa et al., 'Scikit-learn: Machine learning in Python,' J. Machine Learning Research, vol. 12, pp. 2825-2830, 2011.",
                "J. Seshapanpu (spscientist), 'Students Performance in Exams,' Kaggle Dataset (berbasis data generator R. Kimmons), https://www.kaggle.com/datasets/spscientist/students-performance-in-exams.",
            ],
            search_links=_build_scholar_links("Students Performance in Exams data mining classification Kaggle"),
        )
    elif entry.dataset_id == "builtin::alcohol" or {"dalc", "walc", "g1", "g2", "g3"}.issubset(cols_lower):
        is_sim = entry.kind == "builtin"
        base = DatasetNarrative(
            title=entry.name,
            provenance_badge="SIMULATED UCI BENCHMARK" if is_sim else "REAL / UPLOADED UCI ALCOHOL DATA",
            is_original_real_data=(
                "Simulasi Terkalibrasi (395 baris mereplikasi distribusi UCI Student Alcohol Consumption — Cortez & Silva, 2008). "
                "Unggah CSV asli UCI jika membutuhkan data empiris murni untuk publikasi final."
                if is_sim
                else "Data Diunggah / File Lokal berbasis skema UCI Student Alcohol Consumption."
            ),
            domain_story=(
                "Dataset **Student Alcohol Consumption** mempelajari perilaku siswa pendidikan menengah di Portugal (Matematika & Bahasa Portugis), "
                "mencakup konsumsi alkohol harian (**DUA / `Dalc`**) dan akhir pekan (**`Walc`**), waktu belajar (`studytime`), absensi (`absences`), "
                "riwayat kegagalan (`failures`), dukungan keluarga/sekolah, serta rangkaian **3 kali evaluasi/assignment berurutan (`G1`, `G2`, dan nilai akhir `G3`)**."
            ),
            problem_statement=(
                "Apakah kebiasaan belajar, konsumsi alkohol harian (`Dalc`) maupun akhir pekan (`Walc`), serta absensi berkorelasi terhadap penurunan nilai akhir (`G3`), "
                "dan seberapa jauh performa akhir dapat diprediksi sebelum nilai ujian tengah semester keluar?"
            ),
            target_rationale=(
                "Target utama adalah nilai akhir **`G3`** (skala 0–20) yang di-encode menjadi **klasifikasi biner kelulusan** (`G3 >= 10` = Lulus, `< 10` = Gagal), "
                "sesuai standar evaluasi sistem pendidikan Portugal pada studi Cortez & Silva (2008)."
            ),
            attribute_simplification_note=(
                "Dataset memiliki ~28–33 atribut; penyederhanaan dilakukan melalui *preprocessing* (seleksi fitur bebas leakage dan encoding terstruktur) "
                "atau memilih subset atribut perilaku belajar & sosial berdasarkan skor *Mutual Information*."
            ),
            leakage_note=(
                "Nilai assignment **`G1`** dan **`G2`** sangat berkorelasi dengan **`G3`**. Jika `G1` dan `G2` ikut dilatih, akurasi melonjak >85–90% karena kebocoran temporal (*temporal leakage*). "
                "Untuk memodelkan deteksi dini faktor risiko (seperti dampak `Dalc`/`Walc` dan `studytime`), **`G1` dan `G2` otomatis ditandai untuk di-drop**."
            ),
            references=[
                "Cortez, P., & Silva, A. (2008). Using Data Mining to Predict Secondary School Student Performance. Proceedings of 5th FUture BUsiness TEChnology Conference (FUBUTEC), EUROSIS.",
                "UCI Machine Learning Repository: Student Performance / Student Alcohol Consumption Data Set.",
                "Fernandes, E. et al. (2019). Educational data mining: Predictive analysis of academic performance of public school students. JISEM.",
            ],
            search_links=_build_scholar_links("Cortez Silva 2008 Student Performance Alcohol Consumption G1 G2 G3 data mining"),
        )
    elif entry.dataset_id == "builtin::stress" or "stress_level" in cols_lower:
        is_sim = entry.kind == "builtin"
        base = DatasetNarrative(
            title=entry.name,
            provenance_badge="SIMULATED KAGGLE STRESS BENCHMARK" if is_sim else "REAL / UPLOADED STRESS DATASET",
            is_original_real_data=(
                "Simulasi Terkalibrasi (500 baris mereplikasi skema Kaggle Student Stress Factors, 20 faktor + target stress_level). "
                "Unggah CSV asli Kaggle/Mendeley jika diperlukan data observasi langsung."
                if is_sim
                else "Data Diunggah / File Lokal berbasis skema Student Stress Factors."
            ),
            domain_story=(
                "Dataset **Student Stress Factors** berfokus pada kesejahteraan psikologis mahasiswa melalui 20 indikator dalam 5 dimensi: "
                "psikologis (`anxiety_level`, `self_esteem`, `depression`), fisiologis (`headache`, `sleep_quality`), lingkungan (`noise_level`, `safety`), "
                "akademik (`study_load`, `academic_performance`, `future_career_concerns`), serta sosial (`peer_pressure`, `social_support`, `bullying`)."
            ),
            problem_statement=(
                "Bagaimana mengidentifikasi faktor stres paling dominan pada mahasiswa dan mengelompokkan profil risiko mahasiswa "
                "untuk intervensi konseling kampus yang tepat sasaran?"
            ),
            target_rationale=(
                "Target **`stress_level`** bersifat **kategorikal ordinal (`Low`, `Medium`, `High`)**, bukan numerik murni. "
                "Pengguna dapat membandingkan mode **Binary Classification** (`High` vs non-High untuk deteksi stres berat) maupun **Multi-Class Classification** (3 kelas). "
                "Karena target berupa kategori, evaluasi regresi tidak relevan dan fokus diarahkan pada metrik klasifikasi (*Macro F1*, *Recall*, *ROC-AUC*)."
            ),
            attribute_simplification_note=(
                "Karena terdapat 20 atribut, penyederhanaan dapat dilakukan dengan memilih subset fitur teratas berdasarkan uji signifikansi Kruskal-Wallis / *Mutual Information*, "
                "atau mempertahankan seluruh fitur setelah standardisasi dan reduksi dimensi PCA saat clustering."
            ),
            leakage_note=(
                "Pada dataset simulasi/survei psikologis, indeks kecemasan dan depresi yang menjadi pembentuk skor stres berpotensi menghasilkan akurasi >80%. "
                "Periksa tabel kolinearitas di tab Preprocessing untuk memisahkan faktor lingkungan/akademik dari gejala psikologis apabila diperlukan."
            ),
            references=[
                "Kaggle Dataset: Student Stress Factors — A Comprehensive Analysis.",
                "Romero, C., & Ventura, S. (2020). Educational Data Mining and Learning Analytics: An Updated Survey. WIREs DMKD.",
                "Pascoe, M.C., Hetrick, S.E., & Parker, A.G. (2020). The impact of stress on students in secondary school and higher education. International Journal of Adolescence and Youth.",
            ],
            search_links=_build_scholar_links("Student Stress Factors machine learning classification mental health"),
        )
    else:
        # Dynamic auto-generated story for ANY newly uploaded or workspace-discovered dataset
        corr_finding = _detect_early_correlations(df, profile, suggested_target)
        sample_num = ", ".join(f"`{c}`" for c in profile.numeric_cols[:5]) or "-"
        sample_cat = ", ".join(f"`{c}`" for c in profile.categorical_cols[:5]) or "-"
        is_target_cat = suggested_target in profile.categorical_cols if suggested_target else False
        target_type_txt = "kategorikal (cocok untuk Klasifikasi)" if is_target_cat else "numerik (dapat di-binarisasi untuk Klasifikasi atau diprediksi via Regresi)"

        base = DatasetNarrative(
            title=entry.name,
            provenance_badge="CUSTOM / DISCOVERED DATASET",
            is_original_real_data=f"Dataset Eksternal ({entry.source}) — {profile.n_rows:,} baris x {profile.n_cols} kolom.",
            domain_story=(
                f"Dataset **{entry.name}** terdiri atas **{profile.n_rows:,} observasi** dan **{profile.n_cols} atribut** "
                f"({len(profile.numeric_cols)} numerik: {sample_num}; serta {len(profile.categorical_cols)} kategorikal: {sample_cat}). "
                f"{entry.description}"
            ),
            problem_statement=(
                f"Analisis dimulai dari pertanyaan apakah fitur-fitur yang tersedia pada **{entry.name}** memiliki keterkaitan statistik "
                f"yang cukup kuat untuk memprediksi atau mengelompokkan fenomena utama pada `{suggested_target or 'kolom target'}`. "
                f"{corr_finding}"
            ),
            target_rationale=(
                f"Sistem mendeteksi **`{suggested_target or 'Belum ada'}`** sebagai kandidat target paling potensial dengan tipe {target_type_txt}. "
                "Pada tab Preprocessing, target dapat dikonversi menjadi biner (direkomendasikan untuk interpretasi yang jelas dan pencegahan overfitting multi-class), "
                "dipertahankan multi-class, atau dimodelkan sebagai regresi."
            ),
            attribute_simplification_note=(
                f"Tersedia {profile.n_cols} atribut. Jika jumlah atribut besar, pilih subset fitur paling relevan di tab Preprocessing "
                "berdasarkan skor *Mutual Information* / uji signifikansi, atau gunakan reduksi dimensi & encoding otomatis."
            ),
            leakage_note=(
                f"Sistem otomatis mendeteksi {len(profile.id_cols)} kolom ID/unik dan {len(profile.constant_cols)} kolom konstan. "
                "Setiap fitur dengan korelasi ekstrem (|r| >= 0.85) atau akurasi model >80% akan diberi peringatan *data leakage* untuk ditinjau ulang."
            ),
            source_url=entry.source_url,
            references=[
                f"Sumber dataset: {entry.source}" + (f" ({entry.source_url})" if entry.source_url else "."),
                "Gunakan tautan pencarian literatur di bawah untuk menautkan studi terdahulu dari Google Scholar, Nature, atau Mendeley Data.",
            ],
            search_links=_build_scholar_links(f"{entry.name} data mining machine learning dataset"),
        )

    # Apply any user-edited persistent narrative overrides
    if saved:
        refs = saved.get("references", base.references)
        if isinstance(refs, str):
            refs = [line.strip() for line in refs.splitlines() if line.strip()]
        return DatasetNarrative(
            title=saved.get("title", base.title),
            provenance_badge=saved.get("provenance_badge", base.provenance_badge),
            is_original_real_data=saved.get("is_original_real_data", base.is_original_real_data),
            domain_story=saved.get("domain_story", base.domain_story),
            problem_statement=saved.get("problem_statement", base.problem_statement),
            target_rationale=saved.get("target_rationale", base.target_rationale),
            attribute_simplification_note=saved.get("attribute_simplification_note", base.attribute_simplification_note),
            leakage_note=saved.get("leakage_note", base.leakage_note),
            source_url=saved.get("source_url", base.source_url or entry.source_url),
            references=refs,
            search_links=base.search_links,
            is_custom_saved=True,
        )

    if not base.source_url and entry.source_url:
        base.source_url = entry.source_url
    return base


def render_narrative_watermark_card(narrative: DatasetNarrative, entry: DatasetEntry, profile: DatasetProfile) -> None:
    """Render the permanent bright-light watermark narrative card telling the dataset's story."""
    safe_title = html.escape(narrative.title)
    safe_badge = html.escape(narrative.provenance_badge)
    safe_orig = html.escape(narrative.is_original_real_data)
    safe_wm = html.escape(entry.name.upper())
    src_url = narrative.source_url or entry.source_url
    url_html = (
        f'<p class="wm-meta" style="margin-top:0.35rem;"><strong>Tautan Sumber Dataset:</strong> '
        f'<a href="{html.escape(src_url)}" target="_blank">{html.escape(src_url)}</a></p>'
        if src_url
        else ""
    )

    st.markdown(
        f"""
        <div class="narrative-watermark-card">
            <div class="watermark-ghost">{safe_wm}</div>
            <div class="narrative-content">
                <div class="wm-pill-row">
                    <span class="wm-pill wm-pill-primary">{safe_badge}</span>
                    <span class="wm-pill wm-pill-neutral">{profile.n_rows:,} Sampel &times; {profile.n_cols} Atribut</span>
                    <span class="wm-pill wm-pill-teal">Narasi Permanen Dataset</span>
                </div>
                <h2 class="wm-title">{safe_title}</h2>
                <p class="wm-meta"><strong>Status Keaslian &amp; Sumber:</strong> {safe_orig}</p>
                {url_html}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### Cerita & Konteks Domain Dataset")
        st.markdown(narrative.domain_story)
        st.markdown("##### Masalah & Korelasi Awal (Problem-First)")
        st.markdown(narrative.problem_statement)
    with c2:
        st.markdown("##### Kandidat Target & Jenis Tugas")
        st.markdown(narrative.target_rationale)
        st.markdown("##### Penyederhanaan Atribut & Alasan Ilmiah")
        st.markdown(narrative.attribute_simplification_note)
        st.markdown("##### Catatan Anti-Data Leakage")
        st.markdown(narrative.leakage_note)

    # Academic references & dynamic search links
    st.markdown("##### Referensi Akademik & Pencarian Literatur (Google Scholar / Mendeley / Nature / Kaggle)")
    for ref in narrative.references:
        st.markdown(f"- {ref}")

    link_md = " | ".join(f"[{label}]({url})" for label, url in narrative.search_links.items())
    st.caption(f"Telusuri literatur terkait secara langsung: {link_md}")


def build_paper_checklist_rows(
    narrative: DatasetNarrative,
    profile: DatasetProfile,
    prepared: Any,
    clustering_res: dict[str, Any] | None,
    modeling_res: dict[str, Any] | None,
) -> pd.DataFrame:
    """Build a live verification checklist mapping the 11 paper requirements to current pipeline state."""
    has_prep = prepared is not None
    has_model = modeling_res is not None
    has_clust = clustering_res is not None

    target_txt = prepared.target_description if has_prep else "Menunggu konfirmasi tab Preprocessing"
    prep_txt = (
        f"{prepared.missing_strategy}; {prepared.encoding_method}; {len(prepared.dropped_cols)} kolom di-drop"
        if has_prep
        else "Belum dikonfigurasi"
    )
    algo_txt = (
        f"{len(modeling_res['leaderboard'])} model; Terbaik: {modeling_res['best_model_name']}"
        if has_model
        else "Buka tab Modeling & Evaluasi"
    )

    if has_model and modeling_res["task_type"] == "Regression":
        r0 = modeling_res["leaderboard"].iloc[0]
        reg_txt = f"Aktif (Regresi): R2={r0['R2 (Test)']:.4f}, RMSE={r0['RMSE (Test)']:.4f}"
    elif has_prep and prepared.target_col in profile.numeric_cols:
        reg_txt = "Opsional di tab Modeling (Target numerik; default difokuskan ke Klasifikasi Biner)"
    else:
        reg_txt = "Tidak diterapkan (Target kategorikal/diskrit — fokus metrik Klasifikasi)"

    top_feat_txt = "Menunggu tab Modeling"
    if has_model and not modeling_res.get("perm_importance", pd.DataFrame()).empty:
        top3 = modeling_res["perm_importance"].head(3)
        top_feat_txt = ", ".join(f"{r['Fitur']} ({r['Importance Mean']:.4f})" for _, r in top3.iterrows())

    cls_mat_txt = "Confusion Matrix & Classification Report tersedia" if has_model and modeling_res["task_type"] != "Regression" else (
        "Evaluasi residual & Aktual vs Prediksi" if has_model else "Menunggu tab Modeling"
    )

    clust_txt = (
        f"{clustering_res['algorithm']} K={clustering_res['k']} (Silhouette={clustering_res['silhouette']:.4f})"
        if has_clust
        else "Buka tab Clustering untuk melihat K optimal & rata-rata cluster"
    )

    rows = [
        ("1. Target Dataset", target_txt, "Siap" if has_prep else "Auto-Detect"),
        ("2. Keaslian Data (Original vs Simulasi)", narrative.is_original_real_data[:95], "Terdokumentasi"),
        ("3. Kandidat Kuat Kelas & Distribusi", "Distribusi kelas & imbalance dicek di Preprocessing", "Siap" if has_prep else "Pending"),
        ("4. Audit Data Leakage (>80% Alert)", "Korelasi, Mutual Info, drop fitur bocor, pipeline CV", "Aktif"),
        ("5. Latar Belakang & Literatur Ilmiah", f"{len(narrative.references)} sitasi + tautan Scholar/Nature/Mendeley", "Siap"),
        ("6. Pipeline CRISP-DM", "Ingesti -> EDA -> Preprocessing -> Clustering -> Modeling -> Paper", "Lengkap"),
        ("7. Preprocessing & Seleksi Atribut", prep_txt, "Siap" if has_prep else "Pending"),
        ("8. Pemilihan Algoritma & Tuning", algo_txt, "Siap" if has_model else "Pending"),
        ("9. Catatan Evaluasi Regresi", reg_txt, "Terdokumentasi"),
        ("10. Fitur Paling Berpengaruh", top_feat_txt, "Siap" if has_model else "Pending"),
        ("11. Matriks Evaluasi & Clustering", f"{cls_mat_txt} | Cluster: {clust_txt}", "Siap" if (has_model or has_clust) else "Pending"),
    ]
    return pd.DataFrame(rows, columns=["Poin Review / Paper", "Status Aktual Pipeline", "Kesiapan"])
