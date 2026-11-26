# Dashboard Sains Data Edukasi & Pipeline Data Mining CRISP-DM

**Penulis / Mahasiswa:** Asyam Sakhi Maulana (`240535600363`)  
**Email:** `asyam.sakhi.2405356@students.um.ac.id`  
**Program Studi / Institusi:** S1 Teknik Informatika — Universitas Negeri Malang  
**Sumber Dataset Utama:** [Students Performance in Exams (Kaggle)](https://www.kaggle.com/datasets/spscientist/students-performance-in-exams) *(basis data generator R. Kimmons, 1.000 baris × 8 kolom, 0% missing value)*

---

## Cara Menjalankan Aplikasi (Setelah Ekstrak ZIP)

Pastikan Python (disarankan Python 3.10+) sudah terpasang, lalu buka terminal pada folder hasil ekstrak dan jalankan perintah berikut:

1. **Instalasi dependensi (cukup sekali di awal):**
   ```bash
   pip install -r requirements.txt
   ```
2. **Jalankan aplikasi dengan satu baris perintah singkat** *(pilih salah satu)*:
   ```bash
   python app.py
   ```
   atau:
   ```bash
   streamlit run app.py
   ```
   *(Di Windows, dapat juga langsung klik ganda file `run_app.bat`.)*

---

## Daftar File & Struktur Folder Penting

```text
.
├── app.py                              # Entrypoint utama aplikasi (bisa dijalankan via `python app.py` maupun `streamlit run app.py`)
├── run_app.bat                         # Shortcut klik-ganda Windows untuk menjalankan aplikasi
├── requirements.txt                    # Daftar library Python yang dibutuhkan
├── README.md                           # Panduan penggunaan, struktur file, dan cara menjalankan aplikasi
├── .streamlit/
│   └── config.toml                     # Konfigurasi tema Light resmi
├── data/
│   ├── raw/
│   │   └── StudentsPerformance.csv     # Dataset UTAMA Kaggle (READ-ONLY / jangan diubah agar angka paper konsisten)
│   └── custom/                         # Folder untuk dataset CSV/Excel TAMBAHAN, hasil upload UI, & hasil merge (boleh ditambah/hapus)
├── pipeline/                           # Modul Python terstruktur
│   ├── data_manager.py                 # Pemuat dinamis multi-format (.csv, .xlsx, .xls, .tsv, .parquet, .json) & persistensi data/custom/
│   ├── narratives.py                   # Halaman narasi permanen dataset, asal-usul data, tautan Kaggle/Scholar, & checklist 11 poin
│   ├── eda.py                          # Audit kualitas data, statistik univariat/bivariat/multivariat, & uji hipotesis statistik
│   ├── preprocessing.py                # Target biner/multi-class/regresi, merge dataset, seleksi fitur, & audit data leakage
│   ├── clustering.py                   # K-Means & Agglomerative clustering (Elbow, Silhouette, DBI, Z-Score, PCA 2D/3D)
│   ├── modeling.py                     # 9 model klasifikasi & regresi pendamping dalam Pipeline CV bebas leakage + What-If simulator
│   ├── paper_export.py                 # Generator draf paper otomatis (ID/EN), tabel LaTeX booktabs, & ekspor HTML/CSV
│   ├── styles.py                       # Tema terang lembut (pastel light), efek hover interaktif, & styling komponen UI
│   └── tutor.py                        # Live Tutor pop-up 6 langkah, workflow stepper atas, & popover panduan tiap tab
├── paper/                              # Seluruh berkas & aset paper ilmiah
│   ├── paper_ieee_ti_asyam.pdf         # Paper final siap kumpul (PDF A4 2-kolom format Jurnal TI)
│   ├── paper_ieee_ti_asyam.docx        # Paper versi Microsoft Word (.docx) siap edit
│   ├── paper_ieee_ti_asyam.md          # Naskah paper Markdown
│   ├── paper_ieee_ti_asyam.html        # Naskah paper HTML 2-kolom
│   ├── tables_booktabs.tex             # Tabel LaTeX siap tempel ke Overleaf
│   ├── figures/                        # 5 grafik PNG resolusi 300 DPI siap cetak
│   ├── templates/                      # File template acuan (.pdf Jurnal TI & .docx FICOSIS)
│   ├── generate_figures.py             # Skrip reproduksi grafik 300 DPI
│   └── build_docx.ps1                  # Skrip reproduksi otomatis file Word (.docx) & PDF via Microsoft Word COM
└── tests/
    └── test_pipeline.py                # Pengujian otomatis end-to-end & Streamlit AppTest
```

---

## Panduan Pengelolaan Data CSV (`data/raw/` vs `data/custom/`)

1. **`data/raw/StudentsPerformance.csv` — Dataset Utama (Tetap / Read-Only)**  
   Digunakan sebagai sumber utama eksperimen pada paper. File ini dilindungi agar tidak terhapus melalui antarmuka web.
2. **`data/custom/` — Dataset Tambahan (Dinamis — Boleh Ditambah / Edit / Hapus)**  
   Setiap dataset baru yang diunggah melalui tombol **Simpan ke data/custom/** di sidebar (atau disalin langsung ke folder ini) akan otomatis terdeteksi di aplikasi lengkap dengan narasi otomatisnya yang tersimpan di `data/custom/narratives.json`.

---

## Pengujian Otomatis

Untuk memverifikasi seluruh pipeline dan antarmuka Streamlit berjalan tanpa error:

```bash
python -m unittest discover -s tests -v
```
