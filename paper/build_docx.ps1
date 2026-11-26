param(
    [string]$OutDocx = (Join-Path $PSScriptRoot "paper_ieee_ti_asyam.docx"),
    [string]$OutPdf = (Join-Path $PSScriptRoot "paper_ieee_ti_asyam.pdf")
)

$ErrorActionPreference = "Stop"

# Word COM constants
$wdPaperA4 = 7
$wdSectionContinuous = 0
$wdBreakSectionContinuous = 3
$wdAlignLeft = 0
$wdAlignCenter = 1
$wdAlignRight = 2
$wdAlignJustify = 3
$wdLineStyleNone = 0
$wdLineStyleSingle = 1
$wdBorderTop = -1
$wdBorderLeft = -2
$wdBorderBottom = -3
$wdBorderRight = -4
$wdBorderHorizontal = -5
$wdBorderVertical = -6
$wdLineWidth075pt = 6
$wdLineWidth100pt = 8
$wdLineWidth150pt = 12
$wdFormatXMLDocument = 12
$wdExportFormatPDF = 17
$wdCollapseEnd = 0

$figuresDir = Join-Path $PSScriptRoot "figures"

$word = $null
$doc = $null

try {
    $word = New-Object -ComObject Word.Application
    $word.Visible = $false
    $word.DisplayAlerts = 0

    $doc = $word.Documents.Add()

    # Exact A4 & Margin setup per Template Jurnal TI
    $ps = $doc.PageSetup
    $ps.PaperSize = $wdPaperA4
    $ps.TopMargin = $word.CentimetersToPoints(1.9)
    $ps.BottomMargin = $word.CentimetersToPoints(4.3)
    $ps.LeftMargin = $word.CentimetersToPoints(1.432)
    $ps.RightMargin = $word.CentimetersToPoints(1.432)
    $ps.DifferentFirstPageHeaderFooter = 0

    # Clean Normal style defaults
    $normal = $doc.Styles.Item("Normal")
    $normal.Font.Name = "Times New Roman"
    $normal.Font.Size = 10
    $normal.ParagraphFormat.SpaceBefore = 0
    $normal.ParagraphFormat.SpaceAfter = 4
    $normal.ParagraphFormat.LineSpacingRule = 0

    $sel = $word.Selection

    function Add-StyledPara {
        param(
            [string]$Text,
            [double]$Size = 10,
            [bool]$Bold = $false,
            [bool]$Italic = $false,
            [bool]$SmallCaps = $false,
            [int]$Align = 3,
            [double]$FirstLineCm = 0.0,
            [double]$SpaceBefore = 0,
            [double]$SpaceAfter = 4,
            [double]$LeftIndentCm = 0.0,
            [bool]$KeepWithNext = $false
        )
        $sel.Font.Name = "Times New Roman"
        $sel.Font.Size = $Size
        $sel.Font.Bold = [int]$Bold
        $sel.Font.Italic = [int]$Italic
        $sel.Font.SmallCaps = [int]$SmallCaps
        $pf = $sel.ParagraphFormat
        $pf.Alignment = $Align
        $pf.SpaceBefore = $SpaceBefore
        $pf.SpaceAfter = $SpaceAfter
        $pf.FirstLineIndent = $word.CentimetersToPoints($FirstLineCm)
        $pf.LeftIndent = $word.CentimetersToPoints($LeftIndentCm)
        $pf.KeepWithNext = if ($KeepWithNext) { -1 } else { 0 }
        $sel.TypeText($Text)
        $sel.Font.Bold = 0
        $sel.Font.Italic = 0
        $sel.Font.SmallCaps = 0
        $sel.TypeParagraph()
        $sel.ParagraphFormat.KeepWithNext = 0
    }

    function Add-MixedPara {
        param(
            [array]$Runs,
            [double]$Size = 10,
            [int]$Align = 3,
            [double]$FirstLineCm = 0.35,
            [double]$SpaceBefore = 0,
            [double]$SpaceAfter = 4,
            [double]$LeftIndentCm = 0.0
        )
        $pf = $sel.ParagraphFormat
        $pf.Alignment = $Align
        $pf.SpaceBefore = $SpaceBefore
        $pf.SpaceAfter = $SpaceAfter
        $pf.FirstLineIndent = $word.CentimetersToPoints($FirstLineCm)
        $pf.LeftIndent = $word.CentimetersToPoints($LeftIndentCm)
        foreach ($r in $Runs) {
            $sel.Font.Name = "Times New Roman"
            $sel.Font.Size = $Size
            $sel.Font.Bold = [int]($r.ContainsKey("B") -and $r["B"])
            $sel.Font.Italic = [int]($r.ContainsKey("I") -and $r["I"])
            $sel.Font.SmallCaps = [int]($r.ContainsKey("SC") -and $r["SC"])
            $sel.Font.Superscript = [int]($r.ContainsKey("Sup") -and $r["Sup"])
            $sel.Font.Subscript = [int]($r.ContainsKey("Sub") -and $r["Sub"])
            $sel.TypeText($r["T"])
        }
        $sel.Font.Superscript = 0
        $sel.Font.Subscript = 0
        $sel.Font.Bold = 0
        $sel.Font.Italic = 0
        $sel.Font.SmallCaps = 0
        $sel.TypeParagraph()
    }

    function Add-Equation {
        param([string]$FormulaText, [string]$EqNum)
        $pf = $sel.ParagraphFormat
        $pf.TabStops.ClearAll()
        $pf.TabStops.Add($word.CentimetersToPoints(4.4), 1) | Out-Null  # center
        $pf.TabStops.Add($word.CentimetersToPoints(8.8), 2) | Out-Null  # right
        $pf.Alignment = $wdAlignLeft
        $pf.FirstLineIndent = 0
        $pf.SpaceBefore = 4
        $pf.SpaceAfter = 5
        $sel.Font.Name = "Times New Roman"
        $sel.Font.Size = 9.5
        $sel.Font.Italic = 1
        $sel.TypeText("`t$FormulaText`t")
        $sel.Font.Italic = 0
        $sel.TypeText($EqNum)
        $sel.TypeParagraph()
        $pf.TabStops.ClearAll()
    }

    function Add-IeeeTable {
        param(
            [string]$NumLabel,
            [string]$TitleText,
            [string[]]$Headers,
            [array]$Rows,
            [double]$FontSize = 8.0,
            [double[]]$ColWidthsCm = @()
        )
        Add-StyledPara -Text $NumLabel -Size 8 -Bold $false -SmallCaps $true -Align $wdAlignCenter -SpaceBefore 6 -SpaceAfter 1 -KeepWithNext $true
        Add-StyledPara -Text $TitleText -Size 8 -Bold $false -SmallCaps $true -Align $wdAlignCenter -SpaceBefore 0 -SpaceAfter 3 -KeepWithNext $true

        $nRows = $Rows.Count + 1
        $nCols = $Headers.Count
        $tbl = $doc.Tables.Add($sel.Range, $nRows, $nCols)
        $tbl.PreferredWidthType = 3 # wdPreferredWidthPercent
        $tbl.PreferredWidth = 100
        $tbl.Rows.Alignment = 1 # center
        $tbl.TopPadding = $word.CentimetersToPoints(0.04)
        $tbl.BottomPadding = $word.CentimetersToPoints(0.04)
        $tbl.LeftPadding = $word.CentimetersToPoints(0.04)
        $tbl.RightPadding = $word.CentimetersToPoints(0.04)

        if ($ColWidthsCm.Count -eq $nCols) {
            for ($c = 0; $c -lt $nCols; $c++) {
                $tbl.Columns.Item($c + 1).Width = $word.CentimetersToPoints($ColWidthsCm[$c])
            }
        }

        # Clear all borders first (no vertical borders per Template Jurnal TI)
        foreach ($bId in @($wdBorderTop, $wdBorderBottom, $wdBorderLeft, $wdBorderRight, $wdBorderHorizontal, $wdBorderVertical)) {
            $tbl.Borders.Item($bId).LineStyle = $wdLineStyleNone
        }
        $tbl.Borders.Item($wdBorderTop).LineStyle = $wdLineStyleSingle
        $tbl.Borders.Item($wdBorderTop).LineWidth = $wdLineWidth100pt
        $tbl.Borders.Item($wdBorderBottom).LineStyle = $wdLineStyleSingle
        $tbl.Borders.Item($wdBorderBottom).LineWidth = $wdLineWidth100pt

        # Header row
        for ($c = 0; $c -lt $nCols; $c++) {
            $cell = $tbl.Cell(1, $c + 1)
            $cell.Range.Text = $Headers[$c]
            $cell.Range.Font.Name = "Times New Roman"
            $cell.Range.Font.Size = $FontSize
            $cell.Range.Font.Bold = 1
            $cell.Range.Font.SmallCaps = 0
            $cell.Range.ParagraphFormat.Alignment = if ($c -eq 0) { $wdAlignLeft } else { $wdAlignCenter }
            $cell.Range.ParagraphFormat.SpaceBefore = 0
            $cell.Range.ParagraphFormat.SpaceAfter = 0
            $cell.Range.ParagraphFormat.FirstLineIndent = 0
            $cell.Borders.Item($wdBorderBottom).LineStyle = $wdLineStyleSingle
            $cell.Borders.Item($wdBorderBottom).LineWidth = $wdLineWidth075pt
        }

        # Body rows
        for ($r = 0; $r -lt $Rows.Count; $r++) {
            $rowVals = $Rows[$r]
            for ($c = 0; $c -lt $nCols; $c++) {
                $cell = $tbl.Cell($r + 2, $c + 1)
                $cell.Range.Text = [string]$rowVals[$c]
                $cell.Range.Font.Name = "Times New Roman"
                $cell.Range.Font.Size = $FontSize
                $cell.Range.Font.Bold = 0
                $cell.Range.Font.SmallCaps = 0
                $cell.Range.ParagraphFormat.Alignment = if ($c -eq 0) { $wdAlignLeft } else { $wdAlignCenter }
                $cell.Range.ParagraphFormat.SpaceBefore = 0
                $cell.Range.ParagraphFormat.SpaceAfter = 0
                $cell.Range.ParagraphFormat.FirstLineIndent = 0
            }
        }

        # Move selection after table
        $endRng = $tbl.Range.Duplicate
        $endRng.Collapse($wdCollapseEnd)
        $endRng.Select()
        $sel.TypeParagraph()
    }

    function Add-IeeeFigure {
        param(
            [string]$FileName,
            [string]$CaptionText
        )
        $imgPath = Join-Path $figuresDir $FileName
        if (-not (Test-Path $imgPath)) {
            throw "Figure not found: $imgPath"
        }
        $sel.ParagraphFormat.Alignment = $wdAlignCenter
        $sel.ParagraphFormat.FirstLineIndent = 0
        $sel.ParagraphFormat.SpaceBefore = 4
        $sel.ParagraphFormat.SpaceAfter = 2
        $sel.ParagraphFormat.KeepWithNext = -1
        $shape = $sel.InlineShapes.AddPicture($imgPath, $false, $true)
        $shape.LockAspectRatio = -1
        $shape.Width = $word.CentimetersToPoints(8.3)
        $sel.TypeParagraph()
        $sel.ParagraphFormat.KeepWithNext = 0
        Add-StyledPara -Text $CaptionText -Size 8 -Align $wdAlignLeft -SpaceBefore 0 -SpaceAfter 6
    }

    # ==========================================================
    # SECTION 1: SINGLE-COLUMN TITLE & AUTHOR HEADER
    # ==========================================================
    Add-StyledPara -Text "Prediksi Dini Kelulusan Matematika Siswa Menggunakan Pipeline Educational Data Mining Bebas Kebocoran" -Size 24 -Bold $false -Align $wdAlignCenter -SpaceBefore 0 -SpaceAfter 8
    Add-MixedPara -Runs @(
        @{ T = "Asyam Sakhi Maulana" },
        @{ T = "1*"; Sup = $true }
    ) -Size 11 -Align $wdAlignCenter -FirstLineCm 0 -SpaceAfter 2
    Add-MixedPara -Runs @(
        @{ T = "1"; Sup = $true; I = $true },
        @{ T = "Program Studi S1 Teknik Informatika, Universitas Negeri Malang (NIM: 240535600363)"; I = $true }
    ) -Size 10 -Align $wdAlignCenter -FirstLineCm 0 -SpaceAfter 2
    Add-MixedPara -Runs @(
        @{ T = "*"; Sup = $true },
        @{ T = "asyam.sakhi.2405356@students.um.ac.id (penulis korespondensi)" }
    ) -Size 9 -Align $wdAlignCenter -FirstLineCm 0 -SpaceAfter 10

    # ==========================================================
    # SECTION 2: TWO-COLUMN BODY (spacing 4.22 mm)
    # ==========================================================
    $sel.InsertBreak($wdBreakSectionContinuous)
    $sec2 = $doc.Sections.Item($doc.Sections.Count)
    $sec2.PageSetup.TextColumns.SetCount(2)
    $sec2.PageSetup.TextColumns.EvenlySpaced = -1
    $sec2.PageSetup.TextColumns.Spacing = $word.CentimetersToPoints(0.422)

    # Intisari & Kata kunci
    Add-MixedPara -Runs @(
        @{ T = "Intisari— "; B = $true; I = $true },
        @{ T = "Deteksi dini risiko ketidaklulusan akademik merupakan persoalan penting dalam Educational Data Mining (EDM), khususnya saat institusi perlu mengidentifikasi siswa yang membutuhkan pendampingan sebelum nilai ujian lain tersedia. Sejumlah penelitian terdahulu melaporkan akurasi sangat tinggi (>85–90%) karena ikut melatih skor mata ujian pada periode evaluasi yang sama (data leakage). Penelitian ini mengimplementasikan pipeline CRISP-DM bebas kebocoran data pada dataset publik Students Performance in Exams (N = 1.000, 8 atribut) dengan target klasifikasi biner kelulusan matematika (math score >= 60; 67,7% lulus dan 32,3% perlu pendampingan). Uji asosiasi Chi-Square membuktikan keterkaitan signifikan antara status makan siang (Chi-Square = 71,50, p < 0,001, Cramer's V = 0,267), kelompok etnis (p < 0,001), kursus persiapan ujian (p < 0,001), jenis kelamin (p < 0,001), serta pendidikan orang tua (p = 0,019) terhadap kelulusan matematika. Pada skenario pre-exam (mengeluarkan reading score dan writing score yang berkorelasi r_rb = 0,800 dan 0,776), evaluasi 9 algoritma menggunakan 5-fold stratified cross-validation menunjukkan kinerja realistis pada Gradient Boosting (Accuracy = 71,50%, Macro F1 = 0,6364, PR-AUC = 0,8003) dan MLP Neural Net (Accuracy = 71,00%, Macro F1 = 0,6364, ROC-AUC = 0,7031), sedangkan Logistic Regression dan SVM meraih akurasi validasi silang tertinggi (70,13%). Sebaliknya, penyertaan skor reading dan writing memicu lonjakan akurasi menjadi 90,50% (ROC-AUC = 0,9609) sebagai bukti empiris kebocoran data. Analisis Permutation Importance dan Odds Ratio menegaskan status makan siang standar (OR = 1,848), pendidikan sarjana orang tua (OR = 1,842), dan penyelesaian kursus persiapan (OR = 1,479) sebagai prediktor utama, sementara K-Means clustering (K = 6) mengonfirmasi variasi tingkat kelulusan antarprofil pendidikan keluarga (p = 0,019)."; B = $true }
    ) -Size 9 -Align $wdAlignJustify -FirstLineCm 0 -SpaceAfter 4

    Add-MixedPara -Runs @(
        @{ T = "Kata kunci— "; I = $true; B = $true },
        @{ T = "educational data mining, CRISP-DM, data leakage, klasifikasi biner, K-Means clustering, permutation importance."; B = $true }
    ) -Size 9 -Align $wdAlignJustify -FirstLineCm 0 -SpaceAfter 6

    # Abstract & Keywords
    Add-MixedPara -Runs @(
        @{ T = "Abstract— "; B = $true; I = $true },
        @{ T = "Early prediction of academic failure risk is a central problem in Educational Data Mining (EDM), especially when institutions must identify at-risk students before concurrent exam scores become available. Prior studies frequently report inflated accuracies (>85–90%) by inadvertently including same-period exam grades as predictors (data leakage). This study develops a leakage-free CRISP-DM pipeline on the public Students Performance in Exams dataset (N = 1,000, 8 attributes) framed as binary mathematics pass/fail classification (math score >= 60; 67.7% pass vs. 32.3% at-risk). Chi-Square tests confirm statistically significant associations between lunch type (Chi-Square = 71.50, p < 0.001, Cramer's V = 0.267), race/ethnicity (p < 0.001), test preparation course (p < 0.001), gender (p < 0.001), and parental education (p = 0.019) with mathematics passing status. Under a leakage-free pre-exam scenario (excluding reading and writing scores, whose rank-biserial correlations reach 0.800 and 0.776), benchmarking nine algorithms with 5-fold stratified cross-validation yields realistic generalization for Gradient Boosting (Accuracy = 71.50%, Macro F1 = 0.6364, PR-AUC = 0.8003) and MLP Neural Net (Accuracy = 71.00%, Macro F1 = 0.6364, ROC-AUC = 0.7031), while Logistic Regression and SVM achieve the highest cross-validation accuracy (70.13%). Conversely, retaining reading and writing scores inflates test accuracy to 90.50% (ROC-AUC = 0.9609), empirically demonstrating temporal/concurrent data leakage. Permutation Importance and Odds Ratios identify standard lunch (OR = 1.848), bachelor's parental education (OR = 1.842), and completed test preparation (OR = 1.479) as dominant positive drivers, complemented by K-Means clustering (K = 6, p = 0.019) and companion regression (R2 = 0.1760)."; I = $true }
    ) -Size 9 -Align $wdAlignJustify -FirstLineCm 0 -SpaceAfter 4

    Add-MixedPara -Runs @(
        @{ T = "Keywords— "; I = $true; B = $true },
        @{ T = "educational data mining, CRISP-DM, data leakage, binary classification, K-Means clustering, permutation importance."; I = $true }
    ) -Size 9 -Align $wdAlignJustify -FirstLineCm 0 -SpaceAfter 8

    # I. PENDAHULUAN
    Add-StyledPara -Text "I. Pendahuluan" -Size 10 -Bold $true -SmallCaps $true -Align $wdAlignCenter -SpaceBefore 8 -SpaceAfter 4
    Add-StyledPara -Text "Pertumbuhan data pendidikan digital membuka peluang pemanfaatan Educational Data Mining (EDM) untuk mengekstrak pola belajar, memahami determinan keberhasilan akademik, serta membangun sistem peringatan dini bagi siswa berisiko gagal [1]. Meskipun banyak model klasifikasi menunjukkan performa tinggi pada data akademik, tinjauan literatur menunjukkan bahwa sebagian besar keberhasilan prediksi sangat bergantung pada nilai evaluasi sebelumnya atau nilai mata pelajaran lain yang diperoleh pada waktu berdekatan [2], [4], [5]. Ketika fitur tersebut diikutsertakan untuk memodelkan deteksi dini sebelum ujian berlangsung, model berisiko mengalami data leakage sehingga akurasi pengujian tampak optimistis (>85–90%) namun gagal mencerminkan daya prediksi kondisi pra-ujian sesungguhnya [8]." -FirstLineCm 0.35
    Add-StyledPara -Text "Berbagai studi EDM terdahulu memanfaatkan algoritma pembelajaran mesin seperti Random Forest, Gradient Boosting, Support Vector Machine (SVM), Logistic Regression, Naive Bayes, hingga jaringan saraf tiruan (Multi-Layer Perceptron) untuk memprediksi kelulusan maupun mengelompokkan profil mahasiswa [3], [6], [7]. Selain itu, penelitian terkait ketahanan akademik menekankan pentingnya menguji terlebih dahulu apakah variabel latar belakang sosial-ekonomi dan kesiapan belajar benar-benar memiliki korelasi statistik dengan capaian hasil belajar sebelum dilakukan pemodelan [1], [5]." -FirstLineCm 0.35
    Add-StyledPara -Text "Berdasarkan permasalahan tersebut, penelitian ini merancang dan menguji pipeline data mining end-to-end berbasis Cross-Industry Standard Process for Data Mining (CRISP-DM) pada dataset publik Students Performance in Exams [11]. Tujuan penelitian ini meliputi tiga hal: (1) menguji signifikansi statistik hubungan faktor sosio-demografis serta persiapan ujian terhadap kelulusan matematika secara problem-first, (2) membandingkan performa 9 algoritma klasifikasi, regresi pendamping, dan segmentasi K-Means secara bebas kebocoran data pada skenario pre-exam, serta (3) mengaudit secara empiris dampak penyertaan skor ujian pendamping sebagai pembuktian kuantitatif data leakage." -FirstLineCm 0.35

    # II. METODOLOGI PENELITIAN
    Add-StyledPara -Text "II. Metodologi Penelitian" -Size 10 -Bold $true -SmallCaps $true -Align $wdAlignCenter -SpaceBefore 8 -SpaceAfter 4
    Add-StyledPara -Text "A. Profil dan Keaslian Dataset" -Size 10 -Italic $true -Align $wdAlignLeft -SpaceBefore 4 -SpaceAfter 3
    Add-StyledPara -Text "Data penelitian diambil dari repositori publik Kaggle berjudul Students Performance in Exams (https://www.kaggle.com/datasets/spscientist/students-performance-in-exams) berukuran 72,04 kB yang terdiri atas 1.000 rekaman siswa dan 8 atribut tanpa nilai kosong (missing value = 0%) maupun baris duplikat [11]. Secara asal-usul (provenance), file CSV tersebut diunggah oleh J. Seshapanpu (spscientist) dan berasal dari generator data pendidikan Royce Kimmons (roycekimmons.com/tools/generated_data/exams) sebagai data benchmark terstruktur untuk riset dan pembelajaran EDM [11]. Delapan atribut mencakup 5 variabel kategorikal (gender, race/ethnicity, parental level of education, lunch, test preparation course) dan 3 variabel skor ujian numerik skala 0–100 (math score, reading score, writing score)." -FirstLineCm 0.35

    Add-StyledPara -Text "B. Alur CRISP-DM dan Pencegahan Data Leakage" -Size 10 -Italic $true -Align $wdAlignLeft -SpaceBefore 4 -SpaceAfter 3
    Add-StyledPara -Text "Alur penelitian disusun mengikuti enam tahapan CRISP-DM: perumusan masalah domain, eksplorasi statistik univariat–bivariat, persiapan data dan pencegahan kebocoran, pemodelan terawasi serta tak terawasi, evaluasi multi-metrik, dan penyusunan keluaran ilmiah. Target math score ditransformasikan menjadi variabel biner y in {0, 1} sebagaimana Persamaan (1), menghasilkan 677 siswa kelas Lulus (y = 1, 67,7%) dan 323 siswa kelas Perlu Pendampingan (y = 0, 32,3%)." -FirstLineCm 0.35
    Add-Equation -FormulaText "y_i = 1 jika math score_i >= 60 ;  0 jika < 60" -EqNum "(1)"
    Add-StyledPara -Text "Untuk menjaga validitas prediksi dini dan menghindari kebocoran antar-periode [8], eksperimen dibagi menjadi Skenario A (Pre-Exam, bebas leakage) yang mengeluarkan reading score dan writing score sehingga hanya memakai 5 atribut non-ujian, serta Skenario B (Concurrent-Exam, kontrol audit) yang mempertahankan kedua skor tersebut. Pemisahan data latih dan uji menggunakan stratified split 80%:20% (800 latih, 200 uji). Seluruh tahapan imputasi, One-Hot Encoding, dan standardisasi fitur (StandardScaler) dibungkus ketat di dalam Pipeline Scikit-Learn [10] sehingga hanya di-fit pada data latih di tiap lipatan 5-fold stratified cross-validation." -FirstLineCm 0.35

    Add-StyledPara -Text "C. Pemodelan, Segmentasi, dan Metrik Evaluasi" -Size 10 -Italic $true -Align $wdAlignLeft -SpaceBefore 4 -SpaceAfter 3
    Add-StyledPara -Text "Sembilan pengklasifikasi dibandingkan secara serentak: Logistic Regression, Random Forest [9], Gradient Boosting, HistGradientBoosting, SVM (dikalibrasi dengan CalibratedClassifierCV), Decision Tree, K-Nearest Neighbors, Gaussian Naive Bayes, dan MLP Neural Net. Evaluasi mengutamakan Macro F1-Score sebagaimana Persamaan (2) di samping Accuracy, Balanced Accuracy, ROC-AUC, PR-AUC, dan Matthews Correlation Coefficient (MCC) karena distribusi kelas biner sedikit tidak seimbang." -FirstLineCm 0.35
    Add-Equation -FormulaText "F1_macro = 0,5 * (F1_kelas0 + F1_kelas1)" -EqNum "(2)"
    Add-StyledPara -Text "Selain klasifikasi, dijalankan segmentasi K-Means untuk K = 2..6 dengan validasi Within-Cluster Sum of Squares (WCSS), Silhouette Score, Davies-Bouldin Index, dan Calinski-Harabasz, serta uji regresi pendamping (Ridge Regression, Gradient Boosting Regressor, Random Forest Regressor). Kontribusi tiap fitur mentah diukur menggunakan Permutation Importance pada data uji dan arah pengaruhnya ditinjau lewat Odds Ratio dari Logistic Regression." -FirstLineCm 0.35

    # III. HASIL DAN PEMBAHASAN
    Add-StyledPara -Text "III. Hasil dan Pembahasan" -Size 10 -Bold $true -SmallCaps $true -Align $wdAlignCenter -SpaceBefore 8 -SpaceAfter 4
    Add-StyledPara -Text "A. Statistik Deskriptif dan Uji Asosiasi Bivariat" -Size 10 -Italic $true -Align $wdAlignLeft -SpaceBefore 4 -SpaceAfter 3
    Add-StyledPara -Text "Hasil analisis univariat pada ketiga skor numerik dirangkum pada Tabel I dan divisualisasikan pada Gambar 1. Ketiga skor memiliki kemencengan (skewness) negatif ringan berkisar antara -0,289 hingga -0,259 dengan uji Shapiro-Wilk p <= 0,0001. Modus lima fitur kategorikal berturut-turut ialah gender = female (51,8%), race/ethnicity = group C (31,9%), parental level of education = some college (22,6%), lunch = standard (64,5%), dan test preparation course = none (64,2%)." -FirstLineCm 0.35

    Add-IeeeTable -NumLabel "TABEL I" -TitleText "Statistik Deskriptif Univariat Skor Ujian (N = 1.000)" -Headers @("Fitur","Mean","SD","Med","IQR","Skew","Kurt") -Rows @(
        @("math score","66,09","15,16","66,0","20,00","-0,279","0,275"),
        @("reading score","69,17","14,60","70,0","20,00","-0,259","-0,068"),
        @("writing score","68,05","15,20","69,0","21,25","-0,289","-0,033")
    ) -FontSize 8.0

    Add-IeeeFigure -FileName "fig1_distribusi_skor.png" -CaptionText "Gambar 1. Distribusi kepadatan skor matematika, membaca, dan menulis beserta ambang batas kelulusan 60 poin."

    Add-StyledPara -Text "Untuk memverifikasi kelayakan masalah secara problem-first, uji asosiasi Chi-Square pada Tabel II dan Gambar 2 menunjukkan seluruh fitur non-ujian berhubungan signifikan (p < 0,05), dipimpin oleh lunch (Chi-Square = 71,50, p = 2,77e-17, Cramer's V = 0,2674); siswa penerima standard lunch lulus sebesar 76,7% dibanding 51,3% pada kelompok free/reduced. Uji Mann-Whitney U terhadap reading score (r_rb = 0,800, p = 3,14e-93) dan writing score (r_rb = 0,776, p = 6,45e-88) mengonfirmasi tingginya risiko kebocoran bila keduanya dipakai pada prediksi pra-ujian." -FirstLineCm 0.35

    Add-IeeeTable -NumLabel "TABEL II" -TitleText "Hasil Uji Chi-Square Faktor Non-Ujian terhadap Kelulusan" -Headers @("Fitur","Chi-Sq","df","p-value","Cramer V") -Rows @(
        @("lunch","71,50","1","2,77e-17","0,2674"),
        @("race/ethnicity","28,82","4","8,51e-06","0,1698"),
        @("test preparation","15,75","1","7,23e-05","0,1255"),
        @("gender","15,60","1","7,82e-05","0,1249"),
        @("parental education","13,48","5","0,0193","0,1161")
    ) -FontSize 8.0 -ColWidthsCm @(2.85, 1.4, 0.8, 2.0, 1.75)

    Add-IeeeFigure -FileName "fig2_chi_square_korelasi.png" -CaptionText "Gambar 2. Tingkat kelulusan matematika berdasarkan status makan siang dan penyelesaian kursus persiapan ujian."

    Add-StyledPara -Text "B. Segmentasi Multivariat K-Means Clustering" -Size 10 -Italic $true -Align $wdAlignLeft -SpaceBefore 4 -SpaceAfter 3
    Add-StyledPara -Text "Evaluasi jumlah cluster K-Means untuk K = 2..6 pada Tabel III dan Gambar 3 mencapai puncak Silhouette Score pada K = 6 sebesar 0,2240 (Davies-Bouldin = 1,7601). Klaster K = 6 terpetakan menurut 6 jenjang pendidikan orang tua dengan perbedaan tingkat kelulusan yang signifikan (Chi-Square p = 0,0193), berkisar dari 59,69% pada segmen high school (n = 196, rerata matematika 62,14) hingga 77,12% pada segmen bachelor's degree (n = 118, rerata 69,39). Nilai Silhouette < 0,25 wajar pada atribut demografis kategori karena kombinasi latar belakang siswa saling bersilangan di ruang fitur." -FirstLineCm 0.35

    Add-IeeeTable -NumLabel "TABEL III" -TitleText "Evaluasi Validitas K-Means Clustering" -Headers @("K","WCSS","Silhouette","DBI","CH Index") -Rows @(
        @("2","14.980,78","0,1314","2,5923","134,52"),
        @("3","13.684,65","0,1188","2,4213","120,77"),
        @("4","12.937,97","0,1278","2,2506","104,24"),
        @("5","12.373,80","0,1339","2,1477","93,00"),
        @("6","10.935,53","0,2240","1,7601","110,25")
    ) -FontSize 8.0

    Add-IeeeFigure -FileName "fig3_clustering_kmeans.png" -CaptionText "Gambar 3. Evaluasi jumlah cluster optimal menggunakan Elbow Method (WCSS) dan Silhouette Score."

    Add-StyledPara -Text "C. Evaluasi Model Pre-Exam vs Audit Data Leakage" -Size 10 -Italic $true -Align $wdAlignLeft -SpaceBefore 4 -SpaceAfter 3
    Add-StyledPara -Text "Kinerja sembilan model pada Skenario A disajikan pada Tabel IV. Gradient Boosting dan MLP Neural Net meraih Macro F1 tertinggi (0,6364), dengan akurasi masing-masing 71,50% dan 71,00% (ROC-AUC 0,7031 pada MLP), sedangkan Logistic Regression dan SVM meraih akurasi CV tertinggi (70,13%). Seluruh algoritma bertahan di bawah ambang 80%, membuktikan batas prediktabilitas alami jika faktor internal belajar belum tersedia. Matriks konfusi Gradient Boosting pada 200 sampel uji mencatat TN = 25, FP = 40, FN = 17, dan TP = 118. Sebaliknya, pada Skenario B (Tabel V dan Gambar 4), penyertaan reading score dan writing score melambungkan akurasi ke 88,00–90,50% serta Train Accuracy = 1,0000 pada Random Forest." -FirstLineCm 0.35

    Add-IeeeTable -NumLabel "TABEL IV" -TitleText "Kinerja Model Skenario A (Pre-Exam, Bebas Leakage)" -Headers @("Model","Acc","Mac F1","AUC","PR-AUC","MCC","CV Acc") -Rows @(
        @("Gradient Boosting","0,7150","0,6364","0,6624","0,8003","0,2975","0,6775"),
        @("MLP Neural Net","0,7100","0,6364","0,7031","0,8380","0,2908","0,6838"),
        @("Logistic Regression","0,7150","0,6225","0,6976","0,8351","0,2862","0,7013"),
        @("K-Nearest Neighbors","0,6950","0,6197","0,6921","0,7938","0,2549","0,6550"),
        @("Gaussian NB","0,6550","0,6053","0,6651","0,8082","0,2105","0,6750"),
        @("HistGradientBoost.","0,6700","0,5862","0,6379","0,7717","0,1885","0,6650"),
        @("SVM","0,7150","0,5742","0,6398","0,7513","0,2669","0,7013"),
        @("Random Forest","0,6600","0,5636","0,6039","0,7734","0,1501","0,6362"),
        @("Decision Tree","0,6200","0,5597","0,5949","0,7250","0,1200","0,6050")
    ) -FontSize 7.5 -ColWidthsCm @(2.75, 0.98, 1.02, 0.98, 1.08, 0.98, 1.01)

    Add-IeeeTable -NumLabel "TABEL V" -TitleText "Audit Leakage pada Skenario B (Dengan Reading & Writing Score)" -Headers @("Model","Acc","Mac F1","AUC","Train Acc") -Rows @(
        @("Gradient Boosting","0,9050","0,8874","0,9609","0,9375"),
        @("Logistic Regression","0,9000","0,8810","0,9700","0,9025"),
        @("Random Forest","0,8800","0,8597","0,9429","1,0000")
    ) -FontSize 8.0

    Add-IeeeFigure -FileName "fig4_roc_perbandingan_model.png" -CaptionText "Gambar 4. Perbandingan kurva ROC Skenario A (bebas data leakage) terhadap Skenario B (dengan skor ujian pendamping)."

    Add-StyledPara -Text "D. Faktor Penentu dan Evaluasi Regresi Pendamping" -Size 10 -Italic $true -Align $wdAlignLeft -SpaceBefore 4 -SpaceAfter 3
    Add-StyledPara -Text "Peringkat Permutation Importance dan koefisien Log-Odds pada Gambar 5 menegaskan lunch (0,0689 +/- 0,0221; standard OR = 1,848 vs free/reduced OR = 0,541) sebagai faktor paling dominan, diikuti parental level of education (0,0317; bachelor's OR = 1,842), gender (0,0290), race/ethnicity (0,0276), dan test preparation course (0,0188; completed OR = 1,479). Pengujian regresi pendamping pada Tabel VI hanya menghasilkan R2 maksimal 0,1760 (RMSE = 14,16 poin), membuktikan bahwa formulasi klasifikasi biner lebih tepat untuk prediksi berbasis profil demografis pra-ujian." -FirstLineCm 0.35

    Add-IeeeFigure -FileName "fig5_feature_importance_leakage.png" -CaptionText "Gambar 5. Permutation Importance model terbaik (kiri) dan koefisien Log-Odds Logistic Regression (kanan) pada Skenario A."

    Add-IeeeTable -NumLabel "TABEL VI" -TitleText "Evaluasi Regresi Pendamping (Target Kontinu Math Score)" -Headers @("Model Regresi","R2","RMSE","MAE","MAPE (%)") -Rows @(
        @("Ridge Regression","0,1760","14,16","11,27","20,47"),
        @("Gradient Boosting Reg.","0,1123","14,70","11,54","20,98"),
        @("Random Forest Reg.","-0,0101","15,68","12,32","22,50")
    ) -FontSize 8.0

    # IV. KESIMPULAN (pure paragraph prose per PDF guideline!)
    Add-StyledPara -Text "IV. Kesimpulan" -Size 10 -Bold $true -SmallCaps $true -Align $wdAlignCenter -SpaceBefore 8 -SpaceAfter 4
    Add-StyledPara -Text "Penelitian ini membuktikan bahwa penerapan pipeline Educational Data Mining berbasis CRISP-DM dengan pemisahan fitur pra-ujian mampu menghasilkan evaluasi model yang objektif dan bebas data leakage pada dataset Students Performance in Exams. Kelima atribut latar belakang non-ujian memiliki asosiasi statistik yang signifikan terhadap ketuntasan matematika melalui uji Chi-Square, dengan indikator status makan siang sebagai representasi sosial-ekonomi, pendidikan orang tua, dan keikutsertaan kursus persiapan menjadi prediktor paling berpengaruh dalam analisis Permutation Importance maupun Odds Ratio. Pada skenario pre-exam, Gradient Boosting dan MLP Neural Net mencapai kinerja seimbang dengan akurasi 71,00% hingga 71,50% serta Macro F1 sebesar 0,6364, sementara Logistic Regression dan SVM meraih akurasi validasi silang tertinggi sebesar 70,13%. Perbandingan terhadap skenario kontrol yang menyertakan nilai membaca dan menulis memperlihatkan lonjakan akurasi artifisial hingga 90,50%, sehingga meneguhkan pentingnya pencegahan kebocoran data serta pemilihan skema klasifikasi biner dibanding regresi (R2 = 0,1760) dalam sistem peringatan dini akademik yang dapat dikembangkan lebih lanjut dengan penggabungan variabel perilaku belajar siswa." -FirstLineCm 0.35

    # UCAPAN TERIMA KASIH
    Add-StyledPara -Text "Ucapan Terima Kasih" -Size 10 -Bold $true -SmallCaps $true -Align $wdAlignCenter -SpaceBefore 8 -SpaceAfter 4
    Add-StyledPara -Text "Penulis mengucapkan terima kasih kepada dosen pengampu mata kuliah Sains Data Edukasi pada Program Studi S1 Teknik Informatika, Universitas Negeri Malang, atas bimbingan metodologis terkait validasi statistik, pencegahan kebocoran data, serta penyusunan standar penulisan ilmiah." -FirstLineCm 0.35

    # REFERENSI (8 pt hanging indent, IEEE numbered)
    Add-StyledPara -Text "Referensi" -Size 10 -Bold $true -SmallCaps $true -Align $wdAlignCenter -SpaceBefore 8 -SpaceAfter 4 -KeepWithNext $true
    $refs = @(
        @(@{T="[1]  C. Romero and S. Ventura, `"Educational data mining and learning analytics: An updated survey,`" "}, @{T="WIREs Data Mining and Knowledge Discovery"; I=$true}, @{T=", vol. 10, no. 3, p. e1355, 2020, doi: 10.1002/widm.1355."}),
        @(@{T="[2]  P. Cortez and A. M. G. Silva, `"Using data mining to predict secondary school student performance,`" in "}, @{T="Proc. 5th Annual Future Business Technology Conf. (FUBUTEC)"; I=$true}, @{T=", Porto, Portugal, 2008, pp. 5–12."}),
        @(@{T="[3]  E. A. Amrieh, T. Hamtini, and I. Aljarah, `"Mining educational data to predict student's academic performance using ensemble methods,`" "}, @{T="Int. J. Database Theory and Application"; I=$true}, @{T=", vol. 9, no. 8, pp. 119–136, 2016, doi: 10.14257/ijdta.2016.9.8.13."}),
        @(@{T="[4]  M. Yagci, `"Educational data mining: prediction of students' academic performance using machine learning algorithms,`" "}, @{T="Smart Learning Environments"; I=$true}, @{T=", vol. 9, art. no. 11, 2022, doi: 10.1186/s40561-022-00192-z."}),
        @(@{T="[5]  E. Fernandes, M. Holanda, M. Victorino, V. Borges, R. Carvalho, and G. Van Erven, `"Educational data mining: Predictive analysis of academic performance of public school students in the capital of Brazil,`" "}, @{T="Journal of Business Research"; I=$true}, @{T=", vol. 94, pp. 335–343, 2019, doi: 10.1016/j.jbusres.2018.02.012."}),
        @(@{T="[6]  R. Asif, A. Merceron, S. A. Ali, and N. G. Haider, `"Analyzing undergraduate students' performance using educational data mining,`" "}, @{T="Computers & Education"; I=$true}, @{T=", vol. 113, pp. 177–194, 2017, doi: 10.1016/j.compedu.2017.05.007."}),
        @(@{T="[7]  A. M. Shahiri, W. Husain, and N. A. Rashid, `"A review on predicting student's performance using data mining techniques,`" "}, @{T="Procedia Computer Science"; I=$true}, @{T=", vol. 72, pp. 414–422, 2015, doi: 10.1016/j.procs.2015.12.157."}),
        @(@{T="[8]  S. Kaufman, S. Rosset, C. Perlich, and O. Stitelman, `"Leakage in data mining: Formulation, detection, and avoidance,`" "}, @{T="ACM Trans. Knowledge Discovery from Data (TKDD)"; I=$true}, @{T=", vol. 6, no. 4, art. 15, 2012, doi: 10.1145/2382577.2382579."}),
        @(@{T="[9]  L. Breiman, `"Random forests,`" "}, @{T="Machine Learning"; I=$true}, @{T=", vol. 45, no. 1, pp. 5–32, 2001."}),
        @(@{T="[10] F. Pedregosa et al., `"Scikit-learn: Machine learning in Python,`" "}, @{T="Journal of Machine Learning Research"; I=$true}, @{T=", vol. 12, pp. 2825–2830, 2011."}),
        @(@{T="[11] J. Seshapanpu (spscientist), "}, @{T="Students Performance in Exams"; I=$true}, @{T=", Kaggle Dataset (berbasis generator data pendidikan R. Kimmons), https://www.kaggle.com/datasets/spscientist/students-performance-in-exams."})
    )
    foreach ($refRuns in $refs) {
        Add-MixedPara -Runs $refRuns -Size 8 -Align $wdAlignLeft -FirstLineCm -0.5 -LeftIndentCm 0.5 -SpaceAfter 3
    }

    $doc.SaveAs2($OutDocx, $wdFormatXMLDocument)
    Write-Host "DOCX saved successfully:" $OutDocx

    if ($OutPdf -ne "") {
        $doc.ExportAsFixedFormat($OutPdf, $wdExportFormatPDF)
        Write-Host "PDF exported successfully:" $OutPdf
    }
}
finally {
    if ($doc -ne $null) { $doc.Close(0) | Out-Null }
    if ($word -ne $null) { $word.Quit() | Out-Null }
}
