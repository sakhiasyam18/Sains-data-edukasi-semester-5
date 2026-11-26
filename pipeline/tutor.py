"""Interactive Live Tutor pop-up modal, visual CRISP-DM stepper, and per-tab contextual guides."""

from __future__ import annotations

import html
import streamlit as st

TUTOR_STEPS = [
    {
        "badge": "Langkah 1 dari 6 — Mulai & Pilih Data",
        "title": "Pilih Dataset Utama atau Upload Data Baru (Sidebar Kiri)",
        "what": (
            "Pada panel sebelah kiri, Anda bisa langsung memilih <strong>Students Performance in Exams (Kaggle)</strong> "
            "yang sudah siap pakai dari <code>data/raw/</code>, mencoba 2 benchmark simulasi (UCI Alcohol &amp; Student Stress), "
            "atau mengunggah file <code>.csv</code> / <code>.xlsx</code> sendiri."
        ),
        "tips": [
            "Klik <strong>Simpan ke data/custom/</strong> jika ingin dataset unggahan Anda muncul permanen untuk sesi berikutnya.",
            "Gunakan <strong>Test Size</strong> (20%) &amp; <strong>CV K-Folds</strong> (5-Fold) sebagai setelan standar paper ilmiah.",
        ],
        "next_hint": "Setelah data termuat, baca cerita datasetnya di tab <strong>1. Narasi &amp; Katalog</strong>.",
    },
    {
        "badge": "Langkah 2 dari 6 — Pahami Konteks & Keaslian",
        "title": "Tab 1: Narasi Permanen, Sumber Kaggle & Checklist Paper",
        "what": (
            "Tab pertama merangkum <strong>cerita domain dataset</strong>, status keaslian data (<em>provenance</em>), "
            "tautan langsung ke sumber Kaggle, serta <strong>Checklist 11 Poin Review Dosen</strong>."
        ),
        "tips": [
            "Jika Anda memasukkan dataset baru, sistem membuatkan narasinya otomatis dan bisa diedit permanen.",
            "Pastikan Anda memahami masalah apa yang ingin dijawab sebelum melangkah ke statistik.",
        ],
        "next_hint": "Lanjut ke tab <strong>2. EDA &amp; Uji Statistik</strong> untuk mengecek distribusi dan korelasi awal.",
    },
    {
        "badge": "Langkah 3 dari 6 — Eksplorasi & Uji Statistik",
        "title": "Tab 2: EDA Univariat, Bivariat & Uji Signifikansi",
        "what": (
            "Periksa apakah data bebas <em>missing value</em>, lihat kemencengan (<em>Skewness</em>) &amp; <em>Modus</em> (Univariat), "
            "bandingkan hubungan 2 kolom (Bivariat), dan jalankan <strong>Uji Hipotesis Chi-Square / Mann-Whitney</strong>."
        ),
        "tips": [
            "Gunakan <strong>Filter Segmen Data Interaktif</strong> di bagian atas jika ingin menyorot kelompok siswa tertentu saat presentasi.",
            "Catat nilai <code>p-value</code> dan <code>Cramer's V</code> di sub-tab 4 untuk dikutip ke Bab Hasil paper.",
        ],
        "next_hint": "Setelah korelasi masalah terbukti signifikan, masuk ke tab <strong>3. Preprocessing &amp; Leakage</strong>.",
    },
    {
        "badge": "Langkah 4 dari 6 — Cegah Data Leakage",
        "title": "Tab 3: Target Biner, Seleksi Fitur & Audit Kebocoran",
        "what": (
            "Tentukan kolom target (misal <code>math score &gt;= 60</code> menjadi Lulus vs Perlu Pendampingan), "
            "gabungkan dataset bila perlu (<em>Merge</em>), dan <strong>drop kolom yang membocorkan target</strong>."
        ),
        "tips": [
            "Pada <em>Students Performance</em>, drop <code>reading score</code> &amp; <code>writing score</code> untuk skenario prediksi dini (<em>pre-exam</em>).",
            "Pada <em>Student Alcohol</em>, drop <code>G1</code> &amp; <code>G2</code> sebelum memprediksi <code>G3</code>.",
        ],
        "next_hint": "Data bersih siap dianalisis di tab <strong>4. Clustering</strong> dan <strong>5. Modeling &amp; Evaluasi</strong>.",
    },
    {
        "badge": "Langkah 5 dari 6 — Segmentasi & Pemodelan ML",
        "title": "Tab 4 & Tab 5: Clustering K-Means + 9 Algoritma Prediktif",
        "what": (
            "Di tab <strong>Clustering</strong>, cari jumlah klaster optimal memakai <em>Elbow</em> &amp; <em>Silhouette Score</em>. "
            "Di tab <strong>Modeling</strong>, bandingkan 9 model termasuk <em>Gradient Boosting</em>, <em>Logistic Regression</em>, dan <em>MLP Neural Net</em>."
        ),
        "tips": [
            "Perhatikan <strong>Audit Data Leakage (&gt;80%)</strong>: skor ~70–75% pada data demografis itu wajar dan jujur!",
            "Coba <strong>Simulator What-If</strong> di bagian bawah tab Modeling untuk memprediksi profil siswa secara langsung.",
        ],
        "next_hint": "Terakhir, buka tab <strong>6. Paper &amp; Export</strong> untuk mengunduh tabel LaTeX dan draf laporan.",
    },
    {
        "badge": "Langkah 6 dari 6 — Siapkan Naskah Paper",
        "title": "Tab 6: Draf Otomatis Paper, Tabel LaTeX & Ekspor",
        "what": (
            "Tab terakhir merangkum seluruh angka hasil uji Anda menjadi draf narasi (Bahasa Indonesia / Inggris), "
            "kode tabel LaTeX <code>booktabs</code>, serta laporan HTML siap cetak PDF."
        ),
        "tips": [
            "Anda juga bisa membuka file Word (<code>paper/paper_ieee_ti_asyam.docx</code>) dan PDF final (<code>paper/paper_ieee_ti_asyam.pdf</code>) yang sudah tersimpan di folder proyek.",
            "Setiap grafik Plotly bisa diunduh dalam resolusi tinggi (ikon kamera di pojok kanan grafik).",
        ],
        "next_hint": "Selesai! Anda siap presentasi atau mengumpulkan tugas.",
    },
]


def _set_tutor_step(new_idx: int) -> None:
    st.session_state["tutor_step_idx"] = new_idx
    st.session_state["tutor_open"] = True


def close_tutor_dialog() -> None:
    st.session_state["tutor_open"] = False


def open_tutor_dialog() -> None:
    st.session_state["tutor_open"] = True


@st.dialog("🎓 Live Tutor Interaktif — Panduan Cepat Dashboard", width="large", on_dismiss=close_tutor_dialog)
def show_live_tutor_dialog() -> None:
    """Interactive floating pop-up modal guiding the user step-by-step through the app."""
    if "tutor_step_idx" not in st.session_state:
        st.session_state["tutor_step_idx"] = 0

    idx = int(st.session_state["tutor_step_idx"]) % len(TUTOR_STEPS)
    step = TUTOR_STEPS[idx]

    st.progress((idx + 1) / len(TUTOR_STEPS), text=f"Panduan Interaktif: Tahap {idx + 1} dari {len(TUTOR_STEPS)}")

    tips_html = "".join(f"<li>{t}</li>" for t in step["tips"])
    st.markdown(
        f"""
        <div class="tutor-card">
            <span class="tutor-step-badge">{html.escape(step['badge'])}</span>
            <h3 style="margin:0 0 0.45rem 0; color:#0F172A;">{html.escape(step['title'])}</h3>
            <p style="margin:0 0 0.65rem 0; color:#334155; line-height:1.6;">{step['what']}</p>
            <div style="font-weight:700; color:#0F766E; margin-bottom:0.25rem;">Poin Penting:</div>
            <ul style="margin:0 0 0.6rem 1.15rem; color:#1E293B; line-height:1.55;">{tips_html}</ul>
            <div style="background:#ECFDF5; border:1px solid #A7F3D0; border-radius:8px; padding:0.5rem 0.75rem; color:#065F46; font-size:0.88rem;">
                <strong>Arah Berikutnya:</strong> {step['next_hint']}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Quick jump buttons for all 6 steps (using on_click so dialog stays open smoothly)
    jump_cols = st.columns(6)
    short_names = ["1. Data", "2. Narasi", "3. EDA", "4. Preproc", "5. Model", "6. Paper"]
    for i, label in enumerate(short_names):
        jump_cols[i].button(
            label,
            type="primary" if i == idx else "secondary",
            width="stretch",
            key=f"tutor_jump_{i}",
            on_click=_set_tutor_step,
            args=(i,),
        )

    c_prev, c_close, c_next = st.columns([1, 1.4, 1])
    with c_prev:
        st.button(
            "⬅️ Sebelumnya",
            disabled=(idx == 0),
            width="stretch",
            key="tutor_prev",
            on_click=_set_tutor_step,
            args=(max(0, idx - 1),),
        )
    with c_close:
        if st.button("Mulai Eksplorasi Dashboard", type="primary", width="stretch", key="tutor_done"):
            st.session_state["tutor_open"] = False
            st.rerun()
    with c_next:
        st.button(
            "Lanjut ➡️",
            disabled=(idx == len(TUTOR_STEPS) - 1),
            width="stretch",
            key="tutor_next",
            on_click=_set_tutor_step,
            args=(min(len(TUTOR_STEPS) - 1, idx + 1),),
        )


def render_workflow_stepper(
    has_data: bool,
    has_eda: bool,
    has_prep: bool,
    has_cluster: bool,
    has_model: bool,
) -> None:
    """Render a soothing 6-step visual progress bar + Live Tutor launch button."""
    steps = [
        ("1. Narasi & Data", "Pahami konteks", "done" if has_data else "active"),
        ("2. EDA & Statistik", "Cek distribusi & p-val", "done" if has_eda else ("active" if has_data else "")),
        ("3. Preprocessing", "Target & anti-leakage", "done" if has_prep else ""),
        ("4. Clustering", "Segmentasi klaster", "done" if has_cluster else ""),
        ("5. Modeling", "9 Model + What-If", "done" if has_model else ""),
        ("6. Paper & Export", "Draf, LaTeX, HTML", "active" if has_model else ""),
    ]

    col_steps, col_btn = st.columns([5.2, 1.3], vertical_alignment="center")
    with col_steps:
        cards_html: list[str] = []
        for idx, (title, hint, state) in enumerate(steps, 1):
            icon = "✓ " if state == "done" else ""
            cls = f"step-pill {state}".strip()
            cards_html.append(
                f'<div class="{cls}" title="Alur ke-{idx}: {html.escape(title)} — {html.escape(hint)}">'
                f'<div class="step-num">{icon}Tahap {idx}</div>'
                f'<div class="step-name">{html.escape(title)}</div>'
                f'<div class="step-hint">{html.escape(hint)}</div>'
                f"</div>"
            )
        st.markdown(f'<div class="stepper-grid">{"".join(cards_html)}</div>', unsafe_allow_html=True)

    with col_btn:
        st.button(
            "🎓 Live Tutor",
            type="primary",
            width="stretch",
            help="Klik untuk membuka pop-up panduan interaktif langkah demi langkah",
            key="btn_open_live_tutor_top",
            on_click=open_tutor_dialog,
        )


def render_tab_guide_bar(
    tab_title: str,
    summary_text: str,
    checklist_items: list[str],
    next_step_text: str,
    popover_key: str,
) -> None:
    """Render a clean contextual guide strip with a floating 'Tutor Tab Ini' popover."""
    c_strip, c_pop = st.columns([5.3, 1.2], vertical_alignment="center")
    with c_strip:
        st.markdown(
            f'<div class="guide-strip"><strong>Panduan Cepat ({html.escape(tab_title)}):</strong> {summary_text} '
            f'<span style="color:#0F766E;font-weight:600;">&rarr; {html.escape(next_step_text)}</span></div>',
            unsafe_allow_html=True,
        )
    with c_pop:
        with st.popover("💡 Tutor Tab Ini", width="stretch", help="Klik untuk melihat tips & arahan tab ini"):
            st.markdown(f"#### {tab_title}")
            for item in checklist_items:
                st.markdown(f"- {item}")
            st.info(f"**Langkah berikutnya:** {next_step_text}")
