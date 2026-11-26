# Dashboard Sains Data Edukasi & Pipeline Data Mining CRISP-DM

**Peneliti / Pengembang:** Asyam Sakhi Maulana (`240535600363`)  
**Program Studi / Institusi:** S1 Teknik Informatika — Universitas Negeri Malang  
**Sumber Dataset Utama:** [Students Performance in Exams (Kaggle)](https://www.kaggle.com/datasets/spscientist/students-performance-in-exams)

Dashboard interaktif berbasis **Streamlit** dan **Scikit-Learn** untuk analisis *Educational Data Mining* (EDA, uji hipotesis statistik, *preprocessing* bebas *data leakage*, *K-Means clustering*, evaluasi 9 model klasifikasi & regresi pendamping) serta penyusunan paper ilmiah sesuai template Jurnal Teknik Informatika (format IEEE 2-kolom).

---

## Struktur Proyek

```text
.
├── app.py                              # Entrypoint utama Streamlit (jalankan dari root ini)
├── run_app.bat                         # Shortcut Windows untuk menjalankan aplikasi (double-click)
├── requirements.txt                    # Daftar dependensi Python
├── README.md                           # Dokumentasi utama (di root agar standar GitHub)
├── .streamlit/
│   └── config.toml                     # Konfigurasi tema Light resmi
├── data/
│   ├── raw/
│   │   └── StudentsPerformance.csv     # Dataset UTAMA (READ-ONLY / JANGAN DIUBAH untuk reproduksibilitas paper)
│   └── custom/                         # Tempat CSV/Excel TAMBAHAN, hasil upload UI, & hasil merge (BOLEH ditambah/hapus)
├── pipeline/                           # Modul Python terstruktur (data, narasi, EDA, preprocessing, clustering, modeling, export)
├── paper/
│   ├── templates/                      # File template acuan (.pdf Jurnal TI & .docx FICOSIS)
│   ├── figures/                        # Grafik PNG 300 DPI siap tempel ke Word / LaTeX
│   ├── paper_ieee_ti_asyam.md          # Naskah paper lengkap sesuai template Jurnal TI (Markdown)
│   ├── paper_ieee_ti_asyam.html        # Naskah paper 2-kolom A4 siap cetak/PDF (Times New Roman + gambar 300 DPI)
│   └── tables_booktabs.tex             # Tabel LaTeX siap tempel ke Overleaf
└── tests/
    └── test_pipeline.py                # Unit test & Streamlit AppTest
```

---

## Aturan Pengelolaan Data CSV (`data/raw/` vs `data/custom/`)

1. **`data/raw/StudentsPerformance.csv` — Dataset Utama (Tetap / Jangan Diubah)**  
   Merupakan file asli dari Kaggle (`72.04 kB`, 1.000 baris × 8 kolom, 0% *missing value*). File ini tidak boleh ditimpa atau dimodifikasi langsung agar seluruh angka pada paper tetap konsisten dan *reproducible*.
2. **`data/custom/` — Dataset Tambahan (Dinamis — Boleh Ditambah/Edit/Hapus)**  
   Setiap dataset baru (`.csv`, `.tsv`, `.xlsx`, `.xls`, `.parquet`, `.json`) yang ditaruh di folder ini atau diunggah lewat tombol **Simpan ke data/custom/** di sidebar akan otomatis muncul di daftar pilihan aplikasi, lengkap dengan generator narasinya di `data/custom/narratives.json`.

---

## Cara Menjalankan Aplikasi

1. Pastikan dependensi terpasang:
   ```bash
   pip install -r requirements.txt
   ```
2. Jalankan Streamlit dari folder root proyek:
   ```bash
   streamlit run app.py
   ```
   *(Atau klik ganda file `run_app.bat` pada Windows.)*

3. Untuk menjalankan pengujian otomatis:
   ```bash
   python -m unittest discover -s tests -v
   ```
