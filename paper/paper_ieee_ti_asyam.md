# Prediksi Dini Kelulusan Matematika Siswa Menggunakan Pipeline Educational Data Mining Bebas Kebocoran

**Asyam Sakhi Maulana**  
*Program Studi S1 Teknik Informatika, Universitas Negeri Malang*  
NIM: `240535600363` | Email: `asyam.sakhi.2405356@students.um.ac.id` (penulis korespondensi)

---

**Intisari—** Deteksi dini risiko ketidaklulusan akademik merupakan persoalan penting dalam *Educational Data Mining* (EDM), khususnya saat institusi perlu mengidentifikasi siswa yang membutuhkan pendampingan sebelum nilai ujian lain tersedia. Sejumlah penelitian terdahulu melaporkan akurasi sangat tinggi (>85–90%) karena ikut melatih skor mata ujian pada periode evaluasi yang sama (*data leakage*). Penelitian ini mengimplementasikan pipeline CRISP-DM bebas kebocoran data pada dataset publik *Students Performance in Exams* ($N = 1.000$, 8 atribut) dengan target klasifikasi biner kelulusan matematika (`math score >= 60`; 67,7% lulus dan 32,3% perlu pendampingan). Uji asosiasi *Chi-Square* membuktikan keterkaitan signifikan antara status makan siang (`lunch`, $\chi^2 = 71{,}50$, $p < 0{,}001$, Cramér's $V = 0{,}267$), kelompok etnis (`race/ethnicity`, $p < 0{,}001$), kursus persiapan ujian (`test preparation course`, $p < 0{,}001$), jenis kelamin ($p < 0{,}001$), serta pendidikan orang tua ($p = 0{,}019$) terhadap kelulusan matematika. Pada skenario *pre-exam* (mengeluarkan `reading score` dan `writing score` yang berkorelasi $r_{\text{rb}} = 0{,}800$ dan $0{,}776$), evaluasi 9 algoritma menggunakan *5-fold stratified cross-validation* menunjukkan kinerja realistis pada *Gradient Boosting* (**Accuracy = 71,50%**, **Macro F1 = 0,6364**, **PR-AUC = 0,8003**) dan *MLP Neural Net* (**Accuracy = 71,00%**, **Macro F1 = 0,6364**, **ROC-AUC = 0,7031**), sedangkan *Logistic Regression* dan *SVM* meraih akurasi validasi silang tertinggi (**70,13%**). Sebaliknya, penyertaan skor `reading` dan `writing` memicu lonjakan akurasi menjadi **90,50%** (*ROC-AUC* = 0,9609) sebagai bukti empiris kebocoran data. Analisis *Permutation Importance* dan *Odds Ratio* menegaskan status makan siang standar ($OR = 1{,}848$), pendidikan sarjana orang tua ($OR = 1{,}842$), dan penyelesaian kursus persiapan ($OR = 1{,}479$) sebagai prediktor utama, sementara *K-Means clustering* ($K = 6$) mengonfirmasi variasi tingkat kelulusan antarprofil pendidikan keluarga ($\chi^2$ $p = 0{,}019$).

**Kata kunci—** *educational data mining*, CRISP-DM, *data leakage*, klasifikasi biner, *K-Means clustering*, *permutation importance*.

---

**Abstract—** Early prediction of academic failure risk is a central problem in Educational Data Mining (EDM), especially when institutions must identify at-risk students before concurrent exam scores become available. Prior studies frequently report inflated accuracies (>85–90%) by inadvertently including same-period exam grades as predictors (data leakage). This study develops a leakage-free CRISP-DM pipeline on the public *Students Performance in Exams* dataset ($N = 1,000$, 8 attributes) framed as binary mathematics pass/fail classification (`math score >= 60`; 67.7% pass vs. 32.3% at-risk). Chi-Square tests confirm statistically significant associations between lunch type ($\chi^2 = 71.50$, $p < 0.001$, Cramér's $V = 0.267$), race/ethnicity ($p < 0.001$), test preparation course ($p < 0.001$), gender ($p < 0.001$), and parental education ($p = 0.019$) with mathematics passing status. Under a leakage-free pre-exam scenario (excluding `reading score` and `writing score`, whose rank-biserial correlations reach $0.800$ and $0.776$), benchmarking nine algorithms with 5-fold stratified cross-validation yields realistic generalization for Gradient Boosting (Accuracy = 71.50%, Macro F1 = 0.6364, PR-AUC = 0.8003) and MLP Neural Net (Accuracy = 71.00%, Macro F1 = 0.6364, ROC-AUC = 0.7031), while Logistic Regression and SVM achieve the highest cross-validation accuracy (70.13%). Conversely, retaining reading and writing scores inflates test accuracy to 90.50% (ROC-AUC = 0.9609), empirically demonstrating temporal/concurrent data leakage. Permutation Importance and Odds Ratios identify standard lunch ($OR = 1.848$), bachelor's parental education ($OR = 1.842$), and completed test preparation ($OR = 1.479$) as dominant positive drivers, complemented by K-Means clustering ($K = 6$, $\chi^2$ $p = 0.019$) and companion regression ($R^2 = 0.1760$).

**Keywords—** educational data mining, CRISP-DM, data leakage, binary classification, K-Means clustering, permutation importance.

---

## I. PENDAHULUAN

Pertumbuhan data pendidikan digital membuka peluang pemanfaatan *Educational Data Mining* (EDM) untuk mengekstrak pola belajar, memahami determinan keberhasilan akademik, serta membangun sistem peringatan dini bagi siswa berisiko gagal [1]. Meskipun banyak model klasifikasi menunjukkan performa tinggi pada data akademik, tinjauan literatur menunjukkan bahwa sebagian besar keberhasilan prediksi sangat bergantung pada nilai evaluasi sebelumnya atau nilai mata pelajaran lain yang diperoleh pada waktu berdekatan [2], [4], [5]. Ketika fitur tersebut diikutsertakan untuk memodelkan deteksi dini sebelum ujian berlangsung, model berisiko mengalami *data leakage* sehingga akurasi pengujian tampak optimistis (>85–90%) namun gagal mencerminkan daya prediksi kondisi pra-ujian sesungguhnya [8].

Berbagai studi EDM terdahulu memanfaatkan algoritma pembelajaran mesin seperti *Random Forest*, *Gradient Boosting*, *Support Vector Machine* (SVM), *Logistic Regression*, *Naive Bayes*, hingga jaringan saraf tiruan (*Multi-Layer Perceptron* / ANN) untuk memprediksi kelulusan maupun mengelompokkan profil mahasiswa [3], [6], [7]. Selain itu, penelitian terkait ketahanan akademik menekankan pentingnya menguji terlebih dahulu apakah variabel latar belakang sosial-ekonomi dan kesiapan belajar benar-benar memiliki korelasi statistik dengan capaian hasil belajar sebelum dilakukan pemodelan [1], [5].

Berdasarkan permasalahan tersebut, penelitian ini merancang dan menguji pipeline data mining end-to-end berbasis *Cross-Industry Standard Process for Data Mining* (CRISP-DM) pada dataset publik *Students Performance in Exams* [11]. Tujuan penelitian ini meliputi tiga hal: (1) menguji signifikansi statistik hubungan antara faktor sosio-demografis serta persiapan ujian terhadap kelulusan matematika secara *problem-first*, (2) membandingkan performa 9 algoritma klasifikasi, regresi pendamping, dan segmentasi *K-Means* secara bebas kebocoran data pada skenario *pre-exam*, serta (3) mengaudit secara empiris dampak penyertaan skor ujian pendamping (`reading score` dan `writing score`) sebagai pembuktian kuantitatif *data leakage*.

---

## II. METODOLOGI PENELITIAN

### A. Profil dan Keaslian Dataset

Data penelitian diambil dari repositori publik Kaggle berjudul *Students Performance in Exams* (`https://www.kaggle.com/datasets/spscientist/students-performance-in-exams`) berukuran 72,04 kB yang terdiri atas 1.000 rekaman siswa dan 8 atribut tanpa nilai kosong (*missing value* = 0%) maupun baris duplikat [11]. Secara asal-usul (*provenance*), file CSV tersebut diunggah oleh J. Seshapanpu (`spscientist`) dan berasal dari generator data pendidikan Royce Kimmons (`roycekimmons.com/tools/generated_data/exams`) sebagai data benchmark terstruktur untuk riset dan pembelajaran EDM [11]. Delapan atribut mencakup 5 variabel kategorikal (`gender`, `race/ethnicity`, `parental level of education`, `lunch`, `test preparation course`) dan 3 variabel skor ujian numerik skala 0–100 (`math score`, `reading score`, `writing score`).

### B. Alur CRISP-DM dan Pencegahan Data Leakage

Alur penelitian disusun mengikuti enam tahapan CRISP-DM: perumusan masalah domain, eksplorasi statistik univariat–bivariat, persiapan data dan pencegahan kebocoran, pemodelan *supervised* serta *unsupervised*, evaluasi multi-metrik, dan penyusunan keluaran ilmiah. Target `math score` ditransformasikan menjadi variabel biner $y \in \{0, 1\}$ sebagaimana ditunjukkan pada Persamaan (1), menghasilkan 677 siswa kelas Lulus ($y = 1$, 67,7%) dan 323 siswa kelas Perlu Pendampingan ($y = 0$, 32,3%).

$$
y_i = \begin{cases} 1, & \text{jika } \text{math score}_i \ge 60 \\ 0, & \text{jika } \text{math score}_i < 60 \end{cases}
\tag{1}
$$

Untuk menjaga validitas prediksi dini dan menghindari kebocoran antar-periode [8], eksperimen dibagi menjadi **Skenario A (*Pre-Exam*, Bebas Leakage)** yang mengeluarkan `reading score` dan `writing score` sehingga hanya menggunakan 5 atribut non-ujian, serta **Skenario B (*Concurrent-Exam*, Kontrol Audit)** yang mempertahankan kedua skor tersebut. Pemisahan data latih dan uji dilakukan menggunakan *stratified split* 80%:20% (800 latih, 200 uji). Seluruh tahapan imputasi median/modus, *One-Hot Encoding*, dan standardisasi fitur (`StandardScaler`) dibungkus ketat di dalam `sklearn.pipeline.Pipeline` [10] sehingga hanya di-*fit* pada data latih di tiap lipatan *5-fold stratified cross-validation*.

### C. Pemodelan, Segmentasi, dan Metrik Evaluasi

Sembilan pengklasifikasi dibandingkan secara serentak: *Logistic Regression*, *Random Forest* [9], *Gradient Boosting*, *HistGradientBoosting*, *SVM* (dikalibrasi dengan `CalibratedClassifierCV`), *Decision Tree*, *K-Nearest Neighbors*, *Gaussian Naive Bayes*, dan *MLP Neural Net*. Evaluasi mengutamakan *Macro F1-Score* sebagaimana Persamaan (2) di samping *Accuracy*, *Balanced Accuracy*, *ROC-AUC*, *PR-AUC*, dan *Matthews Correlation Coefficient* (MCC) karena distribusi kelas biner bersifat sedikit tidak seimbang (67,7% vs 32,3%).

$$
F_{1,\text{macro}} = \frac{1}{2} \left( F_{1,\text{kelas } 0} + F_{1,\text{kelas } 1} \right)
\tag{2}
$$

Selain klasifikasi, dijalankan *unsupervised K-Means clustering* pada matriks fitur terstandarisasi untuk $K = 2..6$ dengan validasi *Within-Cluster Sum of Squares* (WCSS), *Silhouette Score*, *Davies-Bouldin Index*, dan *Calinski-Harabasz*, serta uji *regresi pendamping* menggunakan *Ridge Regression*, *Gradient Boosting Regressor*, dan *Random Forest Regressor*. Kontribusi tiap fitur mentah diukur menggunakan *Permutation Importance* pada data uji dan arah pengaruhnya ditinjau melalui *Odds Ratio* dari *Logistic Regression*.

---

## III. HASIL DAN PEMBAHASAN

### A. Statistik Deskriptif dan Uji Asosiasi Bivariat

Hasil analisis univariat pada ketiga skor numerik dirangkum pada **Tabel I** serta divisualisasikan pada **Gambar 1**. Ketiga skor memiliki kemencengan (*skewness*) negatif ringan berkisar antara $-0{,}289$ hingga $-0{,}259$ dengan *Shapiro-Wilk* $p \le 0{,}0001$, menandakan penyimpangan ringan dari distribusi normal akibat adanya ekor nilai rendah. Modus lima fitur kategorikal berturut-turut ialah `gender` = `female` (518; 51,8%), `race/ethnicity` = `group C` (319; 31,9%), `parental level of education` = `some college` (226; 22,6%), `lunch` = `standard` (645; 64,5%), dan `test preparation course` = `none` (642; 64,2%).

**TABEL I**  
STATISTIK DESKRIPTIF UNIVARIAT SKOR UJIAN ($N = 1.000$)

| Fitur | N | Mean | SD | Median | IQR | Min | Max | Skewness | Kurtosis |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `math score` | 1.000 | 66,09 | 15,16 | 66,0 | 20,00 | 0,0 | 100,0 | -0,279 | 0,275 |
| `reading score` | 1.000 | 69,17 | 14,60 | 70,0 | 20,00 | 17,0 | 100,0 | -0,259 | -0,068 |
| `writing score` | 1.000 | 68,05 | 15,20 | 69,0 | 21,25 | 10,0 | 100,0 | -0,289 | -0,033 |

![Distribusi Kepadatan Skor Ujian Siswa](figures/fig1_distribusi_skor.png)  
*Gambar 1. Distribusi kepadatan skor matematika, membaca, dan menulis beserta ambang batas kelulusan 60 poin.*

Untuk memverifikasi kelayakan masalah secara *problem-first*, hasil uji asosiasi *Chi-Square* seluruh atribut kategorikal terhadap kelulusan matematika ditampilkan pada **Tabel II** dan **Gambar 2**. Kelima atribut menunjukkan hubungan signifikan ($p < 0{,}05$), dipimpin oleh status `lunch` ($\chi^2 = 71{,}50$, $p = 2{,}77 \times 10^{-17}$, Cramér's $V = 0{,}2674$); siswa penerima `standard lunch` lulus sebesar 76,7% dibanding 51,3% pada kelompok `free/reduced`. Sementara itu, uji *Mann-Whitney U* terhadap `reading score` ($U = 196.790{,}5$, $p = 3{,}14 \times 10^{-93}$, $r_{\text{rb}} = 0{,}800$) dan `writing score` ($U = 194.210{,}0$, $p = 6{,}45 \times 10^{-88}$, $r_{\text{rb}} = 0{,}776$) mengonfirmasi tingginya keterkaitan nilai ujian sejawat yang berpotensi menimbulkan kebocoran data jika dipertahankan pada pemodelan pra-ujian.

**TABEL II**  
HASIL UJI ASOSIASI CHI-SQUARE FAKTOR NON-UJIAN TERHADAP KELULUSAN MATEMATIKA

| Fitur Kategorikal | $\chi^2$ | $df$ | $p$-value | Cramér's $V$ | Signifikansi |
| --- | :---: | :---: | :---: | :---: | :---: |
| `lunch` | 71,50 | 1 | $2{,}77 \times 10^{-17}$ | 0,2674 | $p < 0{,}001$ |
| `race/ethnicity` | 28,82 | 4 | $8{,}51 \times 10^{-6}$ | 0,1698 | $p < 0{,}001$ |
| `test preparation course` | 15,75 | 1 | $7{,}23 \times 10^{-5}$ | 0,1255 | $p < 0{,}001$ |
| `gender` | 15,60 | 1 | $7{,}82 \times 10^{-5}$ | 0,1249 | $p < 0{,}001$ |
| `parental level of education` | 13,48 | 5 | 0,0193 | 0,1161 | $p < 0{,}05$ |

![Pengaruh Status Makan Siang dan Kursus Persiapan](figures/fig2_chi_square_korelasi.png)  
*Gambar 2. Perbandingan tingkat kelulusan matematika berdasarkan status makan siang (`lunch`) dan kursus persiapan ujian (`test preparation course`).*

### B. Segmentasi Multivariat K-Means Clustering

Evaluasi jumlah cluster *K-Means* untuk $K = 2..6$ pada **Tabel III** dan **Gambar 3** menunjukkan puncak *Silhouette Score* pada $K = 6$ sebesar $0{,}2240$ (*Davies-Bouldin* = $1{,}7601$). Secara semantik, $K = 6$ memetakan segmen berdasarkan jenjang pendidikan orang tua dengan tingkat kelulusan yang berbeda signifikan ($\chi^2$ $p = 0{,}0193$): tertinggi pada klaster lulusan sarjana (`bachelor's degree`, $n = 118$, lulus 77,12%, rerata matematika 69,39) dan pascasarjana (`master's degree`, $n = 59$, lulus 71,19%, rerata 69,75), serta terendah pada klaster lulusan sekolah menengah (`high school`, $n = 196$, lulus 59,69%, rerata 62,14). Nilai *Silhouette* yang tergolong moderat-berimpitan (<0,25) wajar terjadi pada atribut demografis kategori karena kombinasi latar belakang siswa saling bersilangan di ruang fitur.

**TABEL III**  
EVALUASI VALIDITAS CLUSTERING K-MEANS ($K = 2..6$)

| $K$ | WCSS (Inertia) | Silhouette Score | Davies-Bouldin | Calinski-Harabasz |
| :---: | :---: | :---: | :---: | :---: |
| 2 | 14.980,78 | 0,1314 | 2,5923 | 134,52 |
| 3 | 13.684,65 | 0,1188 | 2,4213 | 120,77 |
| 4 | 12.937,97 | 0,1278 | 2,2506 | 104,24 |
| 5 | 12.373,80 | 0,1339 | 2,1477 | 93,00 |
| 6 | 10.935,53 | 0,2240 | 1,7601 | 110,25 |

![Evaluasi Elbow dan Silhouette Score K-Means](figures/fig3_clustering_kmeans.png)  
*Gambar 3. Evaluasi jumlah cluster optimal menggunakan kurva Elbow (WCSS) dan Silhouette Score.*

### C. Evaluasi Model Pre-Exam vs Audit Data Leakage

Perbandingan kinerja 9 model pada Skenario A (*Pre-Exam*, bebas kebocoran) disajikan pada **Tabel IV**. *Gradient Boosting* dan *MLP Neural Net* meraih *Macro F1* tertinggi (**0,6364**), dengan *Gradient Boosting* mencatat *Accuracy* = **71,50%** dan *MCC* = **0,2975**, sedangkan *MLP Neural Net* unggul pada *ROC-AUC* (**0,7031**) dan *PR-AUC* (**0,8380**). Pada validasi silang 5-fold, *Logistic Regression* dan *SVM* meraih *CV Accuracy* tertinggi (**70,13%**), sedangkan *Gaussian Naive Bayes* mencapai *CV F1-Macro* terbaik (**0,6272**).

**TABEL IV**  
PERBANDINGAN KINERJA MODEL KLASIFIKASI SKENARIO A (*PRE-EXAM*, BEBAS LEAKAGE)

| Model | Accuracy | Balanced Acc | Macro F1 | ROC-AUC | PR-AUC | MCC | CV Acc | CV F1 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Gradient Boosting | 0,7150 | 0,6293 | 0,6364 | 0,6624 | 0,8003 | 0,2975 | 0,6775 | 0,5829 |
| MLP Neural Net | 0,7100 | 0,6296 | 0,6364 | 0,7031 | 0,8380 | 0,2908 | 0,6838 | 0,5813 |
| Logistic Regression | 0,7150 | 0,6174 | 0,6225 | 0,6976 | 0,8351 | 0,2862 | 0,7013 | 0,6001 |
| K-Nearest Neighbors | 0,6950 | 0,6145 | 0,6197 | 0,6921 | 0,7938 | 0,2549 | 0,6550 | 0,5734 |
| Gaussian Naive Bayes | 0,6550 | 0,6048 | 0,6053 | 0,6651 | 0,8082 | 0,2105 | 0,6750 | 0,6272 |
| HistGradientBoosting | 0,6700 | 0,5840 | 0,5862 | 0,6379 | 0,7717 | 0,1885 | 0,6650 | 0,5762 |
| SVM | 0,7150 | 0,5855 | 0,5742 | 0,6398 | 0,7513 | 0,2669 | 0,7013 | 0,5690 |
| Random Forest | 0,6600 | 0,5647 | 0,5636 | 0,6039 | 0,7734 | 0,1501 | 0,6362 | 0,5506 |
| Decision Tree | 0,6200 | 0,5590 | 0,5597 | 0,5949 | 0,7250 | 0,1200 | 0,6050 | 0,5377 |

Temuan penting dari **Tabel IV** adalah baik model *ensemble* maupun *deep/neural network* (*MLP Neural Net*) bertahan pada akurasi ~71% (di bawah ambang kewaspadaan 80%). Hal ini menegaskan batas prediktabilitas alami apabila faktor internal belajar (jam belajar, absensi, dan motivasi) belum tersedia. Matriks konfusi *Gradient Boosting* pada 200 sampel uji (65 gagal, 135 lulus) mencatat `TN = 25`, `FP = 40`, `FN = 17`, dan `TP = 118` (*recall* kelas Lulus = 87,41%, *recall* kelas Perlu Pendampingan = 38,46%).

Sebaliknya, pada Skenario B (**Tabel V** dan **Gambar 4**), penyertaan `reading score` dan `writing score` langsung melambungkan akurasi di atas 88–90% serta `ROC-AUC` hingga 0,9700, sekaligus memicu *overfitting* total pada data latih *Random Forest* (*Train Acc* = 1,0000). Perbandingan ini membuktikan secara empiris pentingnya audit *data leakage* pada dataset pendidikan.

**TABEL V**  
AUDIT KEBOCORAN DATA: SKENARIO B (MENYERTAKAN `reading score` DAN `writing score`)

| Model | Accuracy | Macro F1 | ROC-AUC | Train Accuracy | Status Audit |
| --- | :---: | :---: | :---: | :---: | :---: |
| Gradient Boosting | 0,9050 | 0,8874 | 0,9609 | 0,9375 | Peringatan Leakage (>90%) |
| Logistic Regression | 0,9000 | 0,8810 | 0,9700 | 0,9025 | Peringatan Leakage (>80%) |
| Random Forest | 0,8800 | 0,8597 | 0,9429 | 1,0000 | Peringatan Leakage (>80%) |

![Perbandingan Kurva ROC Skenario A dan Skenario B](figures/fig4_roc_perbandingan_model.png)  
*Gambar 4. Perbandingan kurva ROC antara Skenario A (bebas data leakage) dan Skenario B (mengandung skor ujian pendamping).*

### D. Faktor Paling Berpengaruh dan Evaluasi Regresi Pendamping

Peringkat *Permutation Importance* pada data uji (*Gradient Boosting*) dan koefisien *Log-Odds* (*Logistic Regression*) ditunjukkan pada **Gambar 5**. Atribut `lunch` menduduki peringkat tertinggi ($0{,}0689 \pm 0{,}0221$), diikuti `parental level of education` ($0{,}0317 \pm 0{,}0125$), `gender` ($0{,}0290 \pm 0{,}0110$), `race/ethnicity` ($0{,}0276 \pm 0{,}0285$), dan `test preparation course` ($0{,}0188 \pm 0{,}0153$). Siswa dengan `lunch = standard` ($OR = 1{,}848$), orang tua berpendidikan `bachelor's degree` ($OR = 1{,}842$), dan peserta `test preparation course = completed` ($OR = 1{,}479$) memiliki peluang kelulusan jauh lebih tinggi dibandingkan kelompok `free/reduced` ($OR = 0{,}541$) dan `high school` ($OR = 0{,}667$).

![Permutation Importance dan Arah Pengaruh Log-Odds](figures/fig5_feature_importance_leakage.png)  
*Gambar 5. Peringkat Permutation Importance (kiri) dan arah koefisien Log-Odds Logistic Regression (kanan) pada Skenario A.*

Sebagai uji kelayakan metode (**Tabel VI**), evaluasi *regresi pendamping* untuk memprediksi skor numerik eksak `math score` hanya dari 5 fitur *pre-exam* menghasilkan $R^2$ uji maksimal sebesar **0,1760** (*Ridge Regression*; RMSE = 14,16 poin, MAE = 11,27 poin, MAPE = 20,47%). Hasil ini mengonfirmasi bahwa pembingkaian masalah sebagai klasifikasi biner jauh lebih tepat guna dibandingkan regresi skor kontinu pada skenario pra-ujian berbasis latar belakang demografis.

**TABEL VI**  
EVALUASI REGRESI PENDAMPING (*PRE-EXAM* TARGET `math score`)

| Model Regresi | $R^2$ (Test) | RMSE (Test) | MAE (Test) | MAPE (%) | CV $R^2$ |
| --- | :---: | :---: | :---: | :---: | :---: |
| Ridge Regression | 0,1760 | 14,1605 | 11,2712 | 20,47 | 0,2431 |
| Gradient Boosting Regressor | 0,1123 | 14,6972 | 11,5420 | 20,98 | 0,1655 |
| Random Forest Regressor | -0,0101 | 15,6775 | 12,3218 | 22,50 | 0,0331 |

---

## IV. KESIMPULAN

Penelitian ini berhasil membangun dan memvalidasi pipeline *Educational Data Mining* berbasis CRISP-DM yang memadukan uji signifikansi statistik, segmentasi klaster, serta klasifikasi biner bebas kebocoran data pada dataset *Students Performance in Exams*. Seluruh lima atribut latar belakang non-ujian terbukti berhubungan signifikan secara statistik terhadap ketuntasan matematika melalui uji *Chi-Square*, dengan indikator kondisi sosial-ekonomi (`lunch`), tingkat pendidikan orang tua, dan keikutsertaan kursus persiapan menjadi pendorong utama baik pada pemeringkatan *Permutation Importance* maupun rasio peluang *Logistic Regression*. Pada skenario prediksi dini tanpa skor ujian sejawat, *Gradient Boosting* dan *MLP Neural Net* memperoleh keseimbangan performa terbaik dengan akurasi realistis berkisar pada 71,00% hingga 71,50% serta *Macro F1* sebesar 0,6364, sedangkan *Logistic Regression* dan *SVM* mencatat akurasi validasi silang tertinggi sebesar 70,13%. Perbandingan terhadap skenario kontrol yang menyertakan `reading score` dan `writing score` menunjukkan lonjakan akurasi semu ke angka 90,50%, sehingga membuktikan bahwa audit *data leakage* dan pemilihan formulasi klasifikasi biner dibanding regresi ($R^2 = 0{,}1760$) sangat krusial untuk menjaga integritas temuan ilmiah. Untuk pengembangan lanjutan, sistem pipeline telah dirancang secara dinamis agar mampu menggabungkan variabel perilaku belajar seperti kehadiran, jam belajar, dan aktivitas pembelajaran daring dari dataset eksternal guna meningkatkan daya prediksi intervensi dini.

---

## UCAPAN TERIMA KASIH

Penulis mengucapkan terima kasih kepada dosen pengampu mata kuliah Sains Data Edukasi di Program Studi S1 Teknik Informatika, Universitas Negeri Malang, atas arahan metodologis mengenai pencegahan *data leakage*, penajaman analisis CRISP-DM, serta penyusunan evaluasi ilmiah pada penelitian ini.

---

## REFERENSI

[1] C. Romero and S. Ventura, "Educational data mining and learning analytics: An updated survey," *WIREs Data Mining and Knowledge Discovery*, vol. 10, no. 3, p. e1355, 2020, doi: 10.1002/widm.1355.  
[2] P. Cortez and A. M. G. Silva, "Using data mining to predict secondary school student performance," in *Proc. 5th Annual Future Business Technology Conf. (FUBUTEC)*, Porto, Portugal, 2008, pp. 5–12.  
[3] E. A. Amrieh, T. Hamtini, and I. Aljarah, "Mining educational data to predict student's academic performance using ensemble methods," *Int. J. Database Theory and Application*, vol. 9, no. 8, pp. 119–136, 2016, doi: 10.14257/ijdta.2016.9.8.13.  
[4] M. Yağcı, "Educational data mining: prediction of students' academic performance using machine learning algorithms," *Smart Learning Environments*, vol. 9, art. no. 11, 2022, doi: 10.1186/s40561-022-00192-z.  
[5] E. Fernandes, M. Holanda, M. Victorino, V. Borges, R. Carvalho, and G. Van Erven, "Educational data mining: Predictive analysis of academic performance of public school students in the capital of Brazil," *Journal of Business Research*, vol. 94, pp. 335–343, 2019, doi: 10.1016/j.jbusres.2018.02.012.  
[6] R. Asif, A. Merceron, S. A. Ali, and N. G. Haider, "Analyzing undergraduate students' performance using educational data mining," *Computers & Education*, vol. 113, pp. 177–194, 2017, doi: 10.1016/j.compedu.2017.05.007.  
[7] A. M. Shahiri, W. Husain, and N. A. Rashid, "A review on predicting student's performance using data mining techniques," *Procedia Computer Science*, vol. 72, pp. 414–422, 2015, doi: 10.1016/j.procs.2015.12.157.  
[8] S. Kaufman, S. Rosset, C. Perlich, and O. Stitelman, "Leakage in data mining: Formulation, detection, and avoidance," *ACM Trans. Knowledge Discovery from Data (TKDD)*, vol. 6, no. 4, art. 15, 2012, doi: 10.1145/2382577.2382579.  
[9] L. Breiman, "Random forests," *Machine Learning*, vol. 45, no. 1, pp. 5–32, 2001.  
[10] F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.  
[11] J. Seshapanpu (spscientist), *Students Performance in Exams*, Kaggle Dataset (berbasis generator data pendidikan oleh R. Kimmons), [Online]. Available: https://www.kaggle.com/datasets/spscientist/students-performance-in-exams.
