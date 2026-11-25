# Educational & General Data Mining Pipeline

Aplikasi pipeline *Data Mining* end-to-end berbasis **Streamlit** dan **Scikit-Learn** untuk eksplorasi data, uji signifikansi statistik, *preprocessing* bebas *data leakage*, *unsupervised clustering*, evaluasi model prediktif, serta ekspor draf dan tabel siap publikasi paper ilmiah.

## Fitur Utama

- **Halaman Permanen Narasi Dataset & Checklist Paper (`pipeline/narratives.py`)**:
  - Kartu *watermark* bertema terang (*light theme*) yang menampilkan identitas, status keaslian data (*Original Real-World Data* vs *Simulated Benchmark* vs *Custom Uploaded*), cerita domain, perumusan masalah (*problem-first*), alasan seleksi atribut, catatan anti-*data leakage*, serta tautan literatur ke Google Scholar, Mendeley Data, Nature, dan Kaggle.
  - Untuk dataset baru apa pun, narasi terbentuk otomatis dari korelasi & profil data serta dapat diedit dan disimpan permanen ke `datasets/narratives.json`.
- **Manajemen Dataset Dinamis (`pipeline/data_manager.py`)**:
  - Otomatis memindai file `.csv`, `.tsv`, `.xlsx`, `.xls`, `.parquet`, dan `.json` dari folder proyek maupun `datasets/`.
  - Mendukung unggah dataset baru dan menyimpannya ke koleksi permanen (`datasets/` + `datasets/catalog.json`) agar langsung muncul dan bisa digunakan kembali pada sesi berikutnya.
  - Deteksi skema otomatis (numerik, kategorikal, boolean, datetime, kolom ID, kolom konstan) dan rekomendasi target/ambang batas adaptif.
- **EDA & Uji Statistik (`pipeline/eda.py`)**:
  - Audit kualitas data, statistik deskriptif (Mean, SD, Median, IQR, Skewness, Kurtosis, Normalitas Shapiro-Wilk).
  - Visualisasi interaktif univariat, bivariat (Pearson/Spearman + linear trendline, Box/Violin, Stacked Bar), dan matriks korelasi.
  - Uji hipotesis otomatis (*Mann-Whitney U*, *Welch t-test*, *Kruskal-Wallis H*, *One-Way ANOVA*, dan *Chi-Square + Cramer's V*).
- **Preprocessing & Leakage Guard (`pipeline/preprocessing.py`)**:
  - Penggabungan dataset tambahan (*Concat* / *Left Join*) sebelum encoding.
  - Mendukung mode **Binary Classification**, **Multi-Class Classification**, **Regression**, dan **Unsupervised Only**.
  - Inspeksi korelasi dan *Mutual Information* untuk mencegah *data leakage*.
- **Clustering (`pipeline/clustering.py`)**:
  - *K-Means* dan *Agglomerative (Ward)* dengan evaluasi *Elbow (WCSS)*, *Silhouette Score*, *Davies-Bouldin Index*, dan *Calinski-Harabasz*.
  - Profil Z-Score antar cluster, proyeksi PCA 2D/3D, serta uji *Chi-Square* keterkaitan cluster terhadap target.
- **Modeling & Interpretabilitas (`pipeline/modeling.py`)**:
  - `sklearn.pipeline.Pipeline` bebas *data leakage* untuk *Logistic Regression*, *Random Forest*, *Gradient Boosting*, *HistGradientBoosting*, *SVM*, *Decision Tree*, *KNN*, *Naive Bayes*, serta model regresi.
  - Kurva ROC & Precision-Recall gabungan, Confusion Matrix, *Permutation Importance*, Odds Ratio, dan simulator prediksi *What-If*.
- **Asisten Penulisan Paper & Ekspor (`pipeline/paper_export.py`)**:
  - Draf narasi otomatis (Bahasa Indonesia / English), generator tabel LaTeX (`booktabs`), unduhan Markdown (`.md`), laporan HTML siap cetak PDF (`.html`), serta ekspor dataset bersih (`.csv`).

## Menjalankan Aplikasi

```bash
pip install -r requirements.txt
streamlit run app.py
```

*(File `app - Copy.py` tetap dipertahankan sebagai entrypoint kompatibel yang memanggil `app.py`.)*
