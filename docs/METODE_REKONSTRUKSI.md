# Metode rekonstruksi dan batas reproduksi

## 1. Ruang lingkup dan sumber

Paket ini membangun kembali alur penelitian sedekat mungkin dengan metode dalam naskah, menggunakan data yang diunggah. Program baru merupakan **rekonstruksi dengan keputusan implementasi yang dinyatakan**, karena kode penelitian asli, daftar kandidat hiperparameter historis, dan log pemilihannya belum tersedia. Rekonstruksi tidak mencari parameter yang paling mendekati angka naskah.

Sumber paper adalah `JTIIK_R5_Revisi_Minimal_SD_Terverifikasi.docx`, SHA256 `f5581184dcd7782f5d5bb3a65202d7de86dcd352fdf268ae608e3b84b3d592d5`. Salinan terstruktur paragraf/tabel berada di paper_extracted.json [tersedia pada arsip terbatas penulis]. Indeks P032, P033, dan seterusnya dalam dokumen ini merujuk nomor paragraf pada ekstraksi tersebut. Semua target numerik dengan asal tabel/paragraf/gambar tersedia pada paper_targets.json [tersedia pada arsip terbatas penulis]. Pemetaan kebutuhan reproduksi secara lengkap berada di audit protokol [tersedia pada arsip terbatas penulis].

Identitas eksekusi adalah `JTIIK_REANALYSIS_20261213_V1`, tanggal 13 Desember 2026. Konfigurasi utama dibekukan di reconstruction_config.json [tersedia pada arsip terbatas penulis], dengan hash `93dcd2f13dd7de5b1a296a6a874718c08976ee1337b603c5b3cab7dc26ee8666`. Log tiap tahap mencatat hash konfigurasi, data, kode, waktu, dan status. Bukti runtime tersedia pada run_provenance.json [tersedia pada arsip terbatas penulis].

### Hal yang dipertahankan dan hal yang baru ditentukan

| Komponen | Dasar naskah | Keputusan rekonstruksi |
| --- | --- | --- |
| Data, domain, target | 1.597 × 54 item; domain 25/25/4; tiga profil dari rerata (P032–P033) | Pemeriksaan hash/schema ketat; kode unit A–G; batas label kontinu tanpa pembulatan |
| Split panel | Development 798, validation 799, mempertahankan unit (P035) | `train_test_split`, stratifikasi unit saja, seed 20261001, urutan splitter dipertahankan |
| Psikometri | Alpha, item-total, KMO, Bartlett, PCA, polikorik, CFA 1/3 faktor (P035–P036/P046) | Formula, threshold, integrasi, batas rho, perbaikan PD, optimizer, start dan toleransi eksplisit |
| Seleksi item | Tujuh strategi, 15 item, kuota balanced MI 5/6/4, RF evaluator sama, CV 5×5 (P038) | Parameter masing-masing selector, multiclass aggregation, stable tie-break, RF evaluator tetap |
| Nested model | LR/RF/XGB, outer 5×5, inner 3, macro-F1 (P039) | Grid, parameter tetap, scaler, class weights, pemilihan kandidat, dan audit setiap fit |
| Keluarga selector utama | Balanced MI merupakan strategi utama yang dilaporkan | Balanced MI ditetapkan sebelum hasil run baru; tidak diganti berdasarkan hasil perbandingan baru |
| Panel terkunci | Seleksi development, validasi terpisah (P039/P063) | Selector dipelajari ulang di setiap inner fold; panel final dipilih dari seluruh development setelah tuning |
| LOUO | Tujuh unit, training hanya pada enam unit (P041) | Inner stratified 3-fold pada training; pooled prediction sebagai metrik utama |
| OOF dan SHAP | Mayoritas lima OOF; XGB refit seluruh data untuk SHAP (P041/P057/P067) | Tie-break suara; TreeSHAP raw margin; agregasi lintas kelas/responden; bias dikeluarkan |
| Insiden | Fisher dan logistik per SD, retrospektif (P041/P070) | Orientasi tabel, Fisher two-sided, CI Wald, GLM tanpa penalti dan sample-SD |
| Runtime | Seed 20261001 dan versi inti pada P042 | Dependensi lengkap, CPU wheel, thread, format model, SciPy gradien analitik untuk CFA |

Keputusan baru tersebut adalah spesifikasi run yang sekarang dapat diulang. Keberhasilan menghasilkan nilai yang sama pada sebagian tabel tidak membuktikan bahwa keputusan itu sama dengan implementasi historis.

## 2. Data, skor, dan label

Input berasal dari `02_data_bersih.xlsx` dan `01_kamus_variabel.xlsx`; hash keduanya berada pada manifest [tersedia pada arsip terbatas penulis]. Ekspor analitis mempunyai 57 kolom: tiga kolom teknis (`row_id`, `unit`, `incident`) dan Q01–Q54. Urutan asli responden dipertahankan. Label unit asli yang sudah dihapus spasi tepinya diurutkan dan dipetakan ke A–G. Timestamp, free text, nama unit asli, serta demografi tidak diekspor. Data responden tetap diberikan secara privat untuk reproduksi.

Semua 54 item lengkap, berupa integer 1–5. Tidak dilakukan imputasi atau reverse scoring tambahan pada data bersih yang diberikan. Domain adalah Q01–Q25 Keselamatan Individu, Q26–Q50 Kepemimpinan Keselamatan, dan Q51–Q54 Sistem Keselamatan. Kamus pertanyaan terdapat pada item_dictionary.csv [tersedia pada arsip terbatas penulis]. Aturan ini diimplementasikan dalam `data.py` [tersedia pada arsip terbatas penulis].

Untuk responden i, skor penuh adalah rata-rata aritmetika berbobot sama:

\[
s_i=\frac{1}{54}\sum_{j=1}^{54}x_{ij}.
\]

Label 0/Rendah diberikan bila sᵢ ≤ 3,50; label 1/Sedang bila 3,50 < sᵢ ≤ 4,25; dan label 2/Tinggi bila sᵢ > 4,25. Rerata tidak dibulatkan sebelum klasifikasi. Notasi 3,51 sebagai awal Sedang di naskah diterjemahkan menjadi pertidaksamaan >3,50 agar tidak menciptakan celah label. Pada dataset ini tidak terdapat skor di antara 3,50 dan 3,51; dua responden tepat 3,50 tetap masuk Rendah. Jumlah kelas adalah 33/409/1.155.

Ukuran tujuh unit, disajikan tanpa pemetaan nama, adalah 98, 154, 175, 192, 252, 301, dan 425. Seluruh unit memiliki tiga kelas, tetapi jumlah anggota kelas Rendah pada salah satu unit hanya satu. Kelas kecil ini membatasi ketelitian metrik per unit/fold. Bukti pemeriksaan berada pada audit protokol [tersedia pada arsip terbatas penulis], split assignments [tersedia pada arsip terbatas penulis], dan audit hasil V01 [tersedia pada arsip terbatas penulis].

Insiden dikodekan terpisah sebagai `Pernah=1`, `Tidak pernah=0`; terdapat 32 respons satu. Variabel insiden tidak menjadi fitur, target klasifikasi, dasar seleksi, atau sasaran tuning ML.

## 3. Split, pemisahan informasi, dan estimand

### Development dan validation

Split menggunakan `train_test_split(test_size=0.5, stratify=unit, random_state=20261001)`, menghasilkan 798 development dan 799 validation. Stratifikasi hanya menurut unit, sesuai deskripsi naskah. Komposisi Rendah adalah 20 dan 13. Indeks asli splitter dipertahankan agar pembentukan inner CV stabil. splits.json [tersedia pada arsip terbatas penulis] memakai indeks array mulai nol; `row_id = index + 1`.

Panel final dan hiperparameter model dipilih hanya dari development. Sebelum prediksi validation, pilihan itu disimpan dalam frozen_choices_before_validation.json [tersedia pada arsip terbatas penulis]. Dataset yang sama telah dianalisis dalam paper dan audit sebelumnya; pemisahan komputasional yang benar tidak mengembalikannya menjadi sampel baru yang belum pernah dilihat.

### Outer dan inner CV

Outer CV menggunakan `RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=20261001)`. Setiap responden diuji tepat sekali dalam setiap repeat, sehingga memiliki lima prediksi OOF per model. Inner CV adalah `StratifiedKFold(n_splits=3, shuffle=True, random_state=20261001)` pada training outer, development, atau training LOUO yang sedang digunakan.

Selector dan scaler hanya dipelajari pada baris training yang sesuai. Seleksi ulang juga terjadi dalam inner CV: inner-validation tidak dipakai untuk menilai importance atau memilih item. Setelah kandidat terbaik terpilih, selector dipasang ulang pada seluruh training dari evaluasi itu, lalu estimator akhir dipasang pada item terpilih. Pelaksanaan terdapat pada `ml.py` [tersedia pada arsip terbatas penulis]; jejak indeks terdapat dalam `inner_selection_audit.json` dan `outer_selection_audit.json` pada masing-masing tahap.

Prinsip pemisahan tuning dan evaluasi mengikuti contoh nested CV scikit-learn [tersedia pada arsip terbatas penulis]. Larangan mempelajari preprocessing dari data uji dijelaskan dalam panduan data leakage scikit-learn [tersedia pada arsip terbatas penulis].

### Pemilihan keluarga selector

Perbandingan tujuh keluarga dilakukan pada dataset penelitian yang sama. Jika hasil perbandingan dipakai untuk memilih keluarga, lalu keluarga itu diuji lagi pada dataset yang sama, nested tuning di dalam keluarga tidak mencakup ketidakpastian pemilihan keluarga sebelumnya. Rekonstruksi karena itu menetapkan **balanced MI sebagai alur utama berdasarkan paper sebelum melihat hasil baru**. Tujuh keluarga tetap dilaporkan seluruhnya. Pada run ini balanced MI juga memiliki rerata macro-F1 tertinggi; hal tersebut tidak menjadikan proses penemuan keluarga sebuah validasi independen. Tidak dilakukan penggantian keluarga, seed, atau grid agar angka mendekati paper.

## 4. Diagnostik pengukuran dan perbedaan SD

Skor domain dan skor penuh dihitung per responden terlebih dahulu. Rerata dan SD sampel (`ddof=1`) dihitung atas skor komposit tersebut. Empat hasil SD adalah 0,502728; 0,546176; 0,544626; dan 0,505511. Sebagai jejak audit, SD seluruh respons item yang diratakan ke satu vektor juga disimpan dengan nama `pooled_response_SD_for_audit_only`: 0,632128; 0,627868; 0,599711; dan 0,627919. Dua definisi itu menjawab pertanyaan yang berbeda; kolom SD utama memakai variasi skor antarresponden. Sumber: table1_measurement_diagnostics.csv [tersedia pada arsip terbatas penulis].

Cronbach alpha dihitung dari kovarians sampel item pada masing-masing domain dan keseluruhan instrumen. Corrected item-total correlation pada keluaran item memakai korelasi setiap item terhadap jumlah **53 item lain dari instrumen penuh**. KMO dan Bartlett memakai matriks korelasi Pearson penuh. PCA diagnostik menggunakan eigenvalue matriks Pearson item terstandar; bukan tahap pembentuk fitur classifier. Formula dan kelompok item yang sebenarnya dihitung dapat diperiksa dalam `measurement_diagnostics` [tersedia pada arsip terbatas penulis].

Hasil utama: alpha keseluruhan 0,990073; KMO 0,991765; Bartlett χ² 103.157,8213 dengan df 1.431; komponen pertama 66,3979% varians; tiga eigenvalue >1 menjelaskan 72,9804%. Skor penuh tepat 5 terdapat pada 416 responden (26,0488%), dan skor ≥4,8 pada 786 (49,2173%). Bartlett p tersimpan nol akibat underflow dan dilaporkan sebagai p <0,001. Bukti lengkap: measurement_summary.json [tersedia pada arsip terbatas penulis].

## 5. Korelasi polikorik dan CFA

### Estimasi polikorik

Matriks dihitung secara terpisah pada development dan validation. Setiap pasangan item memakai tabel frekuensi 5×5. Threshold berasal dari kuantil normal proporsi kumulatif marginal, tanpa pseudocount. Setelah threshold tetap, korelasi laten rho dipilih dengan memaksimalkan likelihood pasangan dalam batas −0,999 sampai 0,999. Jadi prosedur ini adalah two-step, bukan estimasi bersama seluruh threshold dan korelasi. Penjelasan keluarga estimator two-step tersedia dalam manual resmi polycor [tersedia pada arsip terbatas penulis]; paket ini mengimplementasikannya sendiri dalam Python, tidak menjalankan R/polycor.

Integral normal bivariat dihitung secara deterministik dengan kuadratur Gauss–Legendre 192 node. Probabilitas likelihood memiliki floor 10⁻¹⁴, toleransi optimasi rho 10⁻⁶, dan batas 150 iterasi. Kategori kosong menghasilkan threshold yang berimpit atau mencapai batas tak hingga sesuai frekuensi marginal; tidak diisi dengan data buatan. Threshold, category counts, status tiap pasangan, dan matriks mentah disimpan dalam `psychometrics/development/` serta `psychometrics/validation/`. Kode: `empirical_thresholds`, `_polychoric_pair`, dan `polychoric_matrix` [tersedia pada arsip terbatas penulis].

### Perbaikan positif-definit

Matriks 54 item mentah dapat tidak positif-definit. Prosedur utama mensimetriskan matriks, mengganti eigenvalue yang lebih kecil dari **10⁻⁶** dengan batas itu, lalu melakukan rescaling diagonal menjadi satu. Submatriks 15 item diambil dari matriks polikorik mentah dan diperbaiki secara terpisah; bukan diambil setelah perbaikan matriks 54 item. Cara tersebut mencegah perbaikan penuh mengubah korelasi panel yang sebenarnya sudah memenuhi syarat.

Dua matriks 54 item memang memerlukan perbaikan. Besarnya perubahan, eigenvalue minimum, jumlah eigenvalue yang diubah, dan condition number tersedia pada positive_definite_repairs.csv [tersedia pada arsip terbatas penulis] serta setiap `positive_definite_repair.json`. Kode perbaikan: `positive_definite_correlation` [tersedia pada arsip terbatas penulis].

### Model CFA dan identifikasi

Delapan fit utama mencakup dua subset (development/validation), dua ukuran (54/15 item), dan dua struktur (satu faktor/tiga faktor berkorelasi). Struktur tiga faktor mengikuti domain tetap; cross-loading dan korelasi residual dibatasi nol. Varians faktor tetap satu. Model kovarians adalah:

\[
\Sigma(\theta)=\Lambda\Phi\Lambda^T+\operatorname{diag}(\psi).
\]

Loading bebas positif dalam [10⁻⁶, 2]. Residual variance diparameterkan pada skala log dengan batas [10⁻⁶, 5]. Matriks korelasi tiga faktor dibentuk dari korelasi parsial melalui transformasi tanh dengan parameter dalam [−5, 5], sehingga tetap positif-definit. Batas dan bentuk parameterisasi merupakan pilihan numerik rekonstruksi yang tidak diklaim berasal dari kode historis.

Fungsi yang diminimalkan adalah discrepancy ML pada matriks polikorik PD R:

\[
F_{ML}=\log|\Sigma|+\operatorname{tr}(R\Sigma^{-1})-\log|R|-p.
\]

Optimasi memakai SciPy L-BFGS-B dengan gradien analitik. Tiga pasangan start adalah (loading 0,60, korelasi faktor 0,50), (0,80, 0,80), dan (0,95, 0,90). `maxiter=3000`, `maxls=50`, `ftol=1e-11`, dan `gtol=1e-6`. Start dengan objective minimum di antara yang konvergen dipilih; jika tidak ada yang konvergen tetapi masih ada nilai finite, nilai terbaik tetap dicatat dengan status tidak konvergen. Seluruh start dan gradien disimpan. Implementasi SciPy ini menggantikan detail implementasi PyTorch yang disebut tetapi tidak tersedia dalam sumber historis; fungsi objektif tetap dinyatakan eksplisit.

Jumlah parameter adalah 2p + q(q−1)/2 dan df = p(p+1)/2 dikurangi jumlah parameter. Untuk 54 item, df adalah 1.377 (satu faktor) atau 1.374 (tiga faktor); untuk 15 item, 90 atau 87. Statistik deskriptif χ² memakai (n−1)FML. Baseline independence menggunakan discrepancy −log|R| dengan df p(p−1)/2. CFI, TLI, dan RMSEA dihitung dari angka tersebut. SRMR adalah akar rata-rata kuadrat residual antara R dan matriks implied yang distandardisasi, pada segitiga bawah termasuk diagonal. Rumus implementasi lengkap berada pada `_fit_indices` [tersedia pada arsip terbatas penulis], dan formula tersimpan pada setiap `fit.json`.

**Tidak ada koreksi robust WLSMV, matriks bobot asimtotik ordinal, atau standard error threshold yang digunakan.** Karena itu, indeks adalah deskripsi ML pada polikorik yang telah diperbaiki; tidak boleh dilabel sebagai hasil WLSMV atau diperlakukan seolah mempunyai inferensi ordinal robust. Loading, residual, korelasi faktor, matriks implied, residual korelasi, dan log optimizer disediakan agar asumsi tersebut dapat diperiksa.

### Sensitivitas tambahan terhadap floor

Setelah perbaikan PD teridentifikasi sebagai sumber ketidakpastian, analisis sensitivitas tambahan menghitung model 54 item tiga faktor dengan floor 10⁻⁶, 10⁻⁵, 10⁻⁴, dan 10⁻³ pada kedua subset. Analisis ini didokumentasikan terpisah dalam sensitivity_protocol.json [tersedia pada arsip terbatas penulis]. Hasil utama 10⁻⁶ tetap dipertahankan; tidak dipilih ulang berdasarkan kecocokan dengan angka paper.

CFI development berubah dari 0,662278 menjadi 0,743946 ketika floor bergerak dari 10⁻⁶ ke 10⁻³; CFI validation berubah dari 0,693647 menjadi 0,778086. Pada validation, RMSEA berubah dari 0,168321 menjadi 0,135248, sedangkan SRMR hampir tetap sekitar 0,026. Perubahan log-determinan matriks memengaruhi indeks turunan χ². Temuan ini menunjukkan sensitivitas keputusan numerik, bukan bukti bahwa penulis dahulu memakai floor tertentu. Seluruh delapan skenario dan konvergensinya tercatat pada cfa_eigenvalue_floor_sensitivity.csv [tersedia pada arsip terbatas penulis].

## 6. Tujuh selector dan evaluator yang sama

Setiap selector mengembalikan 15 item unik. Tie pada ranking diselesaikan dengan kode item lebih awal. Balanced MI menjaga urutan domain, lalu ranking dalam domain. Seluruh selector fit hanya pada training. Kode utama: `SurveySelector` [tersedia pada arsip terbatas penulis]; parameter: `ml.selector_options` di konfigurasi [tersedia pada arsip terbatas penulis].

| Selector | Skor/rule | Parameter rekonstruksi |
| --- | --- | --- |
| Balanced MI | Mutual information item dengan profil, kuota 5/6/4 | `discrete_features=True`; semua empat item Sistem masuk karena kuotanya empat |
| Unconstrained MI | MI tertinggi tanpa kuota | Pengaturan MI sama, 15 tertinggi global |
| L1 logistic | Jumlah absolut koefisien tiga classifier one-versus-rest | StandardScaler training; liblinear, L1, C=0,1, class_weight=balanced, max_iter=5000 |
| RFE logistic | Subset yang dipertahankan recursive elimination | StandardScaler training; lbfgs, C=1, class_weight=balanced, step=1, max_iter=3000 |
| RF importance | Impurity feature importance | 200 pohon, depth=None, leaf=1, class_weight=balanced_subsample |
| SHAP XGBoost | Rerata absolut kontribusi seluruh responden training dan kelas | 200 pohon, depth=3, learning_rate=0,1, min_child_weight=1, native exact TreeSHAP |
| Factor communality | Jumlah kuadrat loading tiga faktor | StandardScaler training; FactorAnalysis tiga faktor, tanpa rotasi, LAPACK, max_iter=1000, tol=0,0001 |

L1 menentukan ranking kontinu dari koefisien absolut, lalu memilih 15 item; jika sejumlah koefisien nol, stable tie-break masih menentukan jumlah 15. RFE mempertahankan subset RFE sebenarnya; magnitude koefisien hanya menentukan urutan tampilan anggota subset. Komunalitas memakai model FactorAnalysis eksploratif dalam training dan berbeda tujuan/estimator dari CFA polikorik.

Semua panel diuji menggunakan evaluator RF identik: 200 pohon, gini, depth=None, min_samples_split=2, leaf=1, max_features=sqrt, bootstrap=True, class_weight=balanced_subsample, satu thread, seed 20261001. Evaluator tidak dituning secara terpisah untuk memenangkan selector tertentu. Dengan 25 outer fold terdapat 175 evaluasi. Hasil dan ranking per fold terdapat di selectors/ [tersedia pada arsip terbatas penulis], termasuk `selection_audit.json` dan `evaluator_parameters.json`.

## 7. Model, grid, dan pemilihan hiperparameter

Ketiga model memakai balanced MI sebagai selector utama. Logistic Regression menambahkan StandardScaler yang dipasang pada training setelah seleksi. RF dan XGBoost menerima skor item tanpa scaling. Tidak ada SMOTE, resampling kelas, atau early stopping pada data uji. Parameter seed diteruskan secara tetap sebagai 20261001.

| Model | Parameter tetap utama | Grid inner CV | Kandidat |
| --- | --- | --- | ---: |
| Logistic Regression | lbfgs, max_iter=5000, tol=1e-4, intercept=True, warm_start=False | C ∈ {0,1; 1; 10}; class_weight ∈ {None; balanced} | 6 |
| Random Forest | 200 pohon, gini, min_samples_split=2, max_features=sqrt, bootstrap=True, oob_score=False, n_jobs=1 | max_depth ∈ {None; 6; 12}; leaf ∈ {1; 3}; class_weight ∈ {None; balanced_subsample} | 12 |
| XGBoost | 200 pohon, multi:softprob, num_class=3, mlogloss, subsample=1, colsample_bytree=1, alpha=0, lambda=1, gamma=0, max_bin=256, hist, CPU, n_jobs=1 | max_depth ∈ {2; 4}; learning_rate ∈ {0,05; 0,1}; min_child_weight ∈ {1; 3} | 8 |

Kandidat dievaluasi pada tiga inner fold dengan macro-F1. Skor terbaik adalah rerata fold tertinggi. Tie skor persis diselesaikan oleh urutan pertama `sklearn.model_selection.ParameterGrid`; tidak memakai skor outer atau validation. Seluruh skor kandidat, fold, dan parameter efektif disimpan. Parameter estimator yang tidak tercantum dalam tabel ringkas tetap tercatat melalui `get_params` dalam `fitted_parameters.json`.

Pada panel terkunci, kandidat development yang terpilih adalah LR C=1/class_weight=None; RF depth=None/leaf=3/class_weight=None; serta XGB depth=2/learning_rate=0,1/min_child_weight=1. Semua parameter tetap di atas masih berlaku. Angka ini adalah **hiperparameter yang benar-benar dipakai oleh analisis ulang**, dengan bukti tuning_candidates.csv [tersedia pada arsip terbatas penulis], frozen choices [tersedia pada arsip terbatas penulis], dan fitted parameters [tersedia pada arsip terbatas penulis]. Nested CV dan LOUO memiliki pilihan per fold/unit; satu daftar parameter locked tidak boleh diperlakukan sebagai parameter semua eksperimen.

## 8. Metrik, OOF, dan uji antarunit

Metrik dihitung untuk urutan kelas [0,1,2]: accuracy, macro-F1, balanced accuracy berupa rerata tiga recall, MCC multiclass, dan recall kelas Rendah. Nilai pembagian nol ditetapkan nol. Ringkasan repeated CV adalah rerata dan SD sampel (`ddof=1`) dari 25 nilai fold, bukan interval kepercayaan atau standard error dari 25 percobaan independen. Semua prediksi dan probabilitas tersimpan agar definisi dapat dihitung ulang secara terpisah; auditor menggunakan formula confusion counts yang berbeda dari fungsi training. Sumber: `metrics` [tersedia pada arsip terbatas penulis] dan `_confusion_metrics` [tersedia pada arsip terbatas penulis].

Untuk setiap model, lima prediksi OOF setiap responden digabung dengan majority vote. Lima suara pada tiga kelas tetap dapat mempunyai tie 2–2–1; jika tie terjadi, pilih kelas yang memiliki rerata probabilitas lebih besar di antara kelas terikat, lalu kode kelas terkecil jika masih sama. RF pada run ini tidak mengalami tie. Matriks RF setelah voting adalah [[27,6,0],[1,377,31],[0,28,1127]], baris aktual dan kolom prediksi; recall Rendah 27/33. Metrik mayoritas tersebut berbeda objek dari rerata metrik 25 fold. Bukti: oof_majority_metrics.json [tersedia pada arsip terbatas penulis].

LOUO menahan satu unit sebagai test dan memasang ulang selector, tuning RF, serta model akhir menggunakan enam unit lainnya. Inner tuning tetap stratified tiga fold menurut kelas pada training, bukan grouped CV menurut unit. Prediksi tujuh test-unit digabung terlebih dahulu untuk metrik utama; hasil per unit juga tersedia. Ukuran unit berbeda, sehingga rerata sederhana tujuh metrik unit tidak identik dengan pooled metric. Hasil gabungan: accuracy 0,957420, macro-F1 0,935892, balanced accuracy 0,911310, MCC 0,895342, recall Rendah 28/33. Bukti: louo/result.json [tersedia pada arsip terbatas penulis], unit_metrics.csv [tersedia pada arsip terbatas penulis], dan jejak indeks LOUO.

## 9. SHAP dan model tersimpan

Setelah evaluasi locked selesai, XGBoost memakai panel terkunci dan parameter development terpilih, lalu dipasang ulang pada seluruh 1.597 responden **untuk interpretasi**. Model ini disimpan terpisah dari model locked development. Kontribusi dihitung melalui `Booster.predict(pred_contribs=True, approx_contribs=False, strict_shape=True)`; dokumentasi XGBoost Python API [tersedia pada arsip terbatas penulis] menjelaskan output kontribusi dan raw margin.

Array kontribusi memiliki sumbu responden × kelas × (item+bias). Bias dikeluarkan dari ranking item. Global importance adalah rata-rata absolut kontribusi atas responden dan ketiga kelas. Jumlah kontribusi termasuk bias diperiksa terhadap raw margin; audit juga membandingkan backend native dengan SHAP. Hasil bukan kontribusi langsung dalam satuan probabilitas dan tidak menunjukkan hubungan kausal.

Ranking teratas hasil ulang adalah Q40, Q25, Q46, Q43, Q35. Perbedaan dari ranking paper dipertahankan. Artefak: global_importance.csv [tersedia pada arsip terbatas penulis], `shap_values_and_margins.npz`, `interpretation_xgboost.json`, `interpretation_xgboost.joblib`, dan shap/result.json [tersedia pada arsip terbatas penulis]. Model interpretasi tidak menghasilkan pengganti metrik OOF/held-out yang telah dikumpulkan.

Ketiga model operasional dalam `locked/locked_*.joblib` menyimpan selector development dan estimator akhir. XGBoost juga mempunyai format model native JSON. CLI `predict_profiles.py` [tersedia pada arsip terbatas penulis] mendukung CSV dengan 15 item bernama atau semua 54 item, memilih urutan panel dari model, lalu melakukan inferensi tanpa fitting. Probabilitas adalah profil survei. Kalibrasi probabilitas risiko insiden tidak dilakukan.

## 10. Riwayat insiden sebagai kriteria retrospektif

Prevalensi insiden dihitung pada ketiga profil: Rendah 4/33, Sedang 8/409, Tinggi 20/1.155. Untuk Fisher, profil Rendah dibanding gabungan Sedang/Tinggi, dengan tabel [[4,29],[28,1536]], baris kelompok dan kolom insiden/tidak insiden. OR cross-product = 7,566502; Fisher two-sided p = 0,00361638. Interval 95% dihitung dengan formula Wald pada log odds, menghasilkan 2,493132–22,963873. Interval tersebut **bukan conditional exact confidence interval**. API uji: SciPy fisher_exact [tersedia pada arsip terbatas penulis]; pilihan CI dan orientasi dapat diperiksa langsung dalam `criterion.py` [tersedia pada arsip terbatas penulis].

Regresi logistik kriteria menggunakan GLM binomial dengan link logit dan intercept, tanpa penalti. Skor penuh atau rerata panel distandardisasi memakai mean dan sample SD seluruh 1.597 responden. Model hanya memiliki satu prediktor skor, sehingga OR adalah asosiasi univariat per kenaikan satu SD; tidak disesuaikan terhadap kovariat demografi/unit. Standard error dan CI memakai covariance model-based serta pendekatan Wald. API: statsmodels GLM [tersedia pada arsip terbatas penulis].

OR skor 54 item = 0,741469, CI 0,584323–0,940877, p=0,0138374. OR panel 15 hasil seleksi = 0,741269, CI 0,578096–0,950500, p=0,0182662. Panel historis dari paper dihitung sebagai referensi terpisah; pada run ini panelnya identik sehingga hasil OR sama. Bukti: logistic_incident_per_sd.csv [tersedia pada arsip terbatas penulis].

Riwayat insiden tahun 2023 ditanyakan pada survei tahun 2024. Arah waktu ini, self-report, serta hanya 32 kejadian membatasi interpretasi. Hasil menunjukkan asosiasi retrospektif; tidak menetapkan bahwa skor survei memprediksi insiden berikutnya atau bahwa perubahan skor menyebabkan perubahan risiko.

## 11. Diagnostik tambahan skor sederhana

Modul laporan menghitung rata-rata 15 item locked pada validation, lalu memakai ambang tetap 3,50 dan 4,25 tanpa tuning. Ini merupakan diagnostik tambahan setelah eksperimen utama, bukan hasil asli paper atau keluarga model yang dipilih untuk mengganti hasil utama. Accuracy 0,976220, macro-F1 0,967267, dan recall Rendah 13/13 tersedia dalam arithmetic_panel_diagnostic.json [tersedia pada arsip terbatas penulis].

Target asli adalah fungsi rata-rata 54 item; klasifikasi menggunakan seluruh 54 item dengan aturan target akan sempurna menurut definisi. Oleh sebab itu, performa tinggi panel/ML mengukur kemampuan merekonstruksi label internal dari subset pertanyaan. Perbandingan terhadap skor panel sederhana membantu menilai nilai tambah classifier, tetapi pada run ini tidak dilakukan pengujian inferensial superiority atau validasi prospektif. Hindari klaim bahwa algoritma secara umum lebih unggul dari skor sederhana hanya karena nilainya tinggi.

## 12. Verifikasi dan artefak reproduksi

Audit independen mencakup hash data dan versi; batas label; disjoint development/validation; cakupan OOF lima kali; pembatasan train-only selector pada outer dan inner; seluruh kandidat tuning; best-parameter selection; voting; metrik dari confusion counts; replay model locked; konsistensi Fisher/GLM; dan konsistensi CFA/SHAP. Pengujian numerik CFA memeriksa gradien terhadap finite difference serta kasus kovarians yang diketahui. Fixture sintetis hanya digunakan untuk tes, tidak menjadi data penelitian. Bukti: test_integrity.py [tersedia pada arsip terbatas penulis], implementation_audit.md [tersedia pada arsip terbatas penulis], numerical_selftest.json [tersedia pada arsip terbatas penulis], dan validation_report.json [tersedia pada arsip terbatas penulis].

Run referensi lulus 16 pemeriksaan hasil, tanpa FAIL/WARN, dengan satu INFO tentang perbaikan PD. Delapan fit CFA utama dan seluruh skenario sensitivitas menyimpan konvergensi masing-masing. Kelulusan audit adalah bukti konsistensi komputasi dalam lingkup pemeriksaan, bukan bukti kesetaraan kode historis, generalisasi eksternal, atau validitas konstruk penuh.

Seluruh input numerik untuk Tabel 1–6 dan Gambar 1–5 dapat ditelusuri ke CSV/JSON pada tahap terkait. paper_vs_reanalysis.csv [tersedia pada arsip terbatas penulis] menyimpan perbedaan hasil tanpa menyesuaikan model kepada target. Model, prediksi, panel per fold, parameter, threshold, matriks, loading, dan provenance disertakan. Cara membuat ulang semua artefak dan melanjutkan run tersedia pada RUNBOOK [tersedia pada arsip terbatas penulis].

Untuk pelaporan naskah, angka baru harus disebut sebagai analisis ulang. Paragraf metode yang kurang rinci dapat dilengkapi dengan setting yang benar-benar digunakan dalam paket ini; angka yang bergantung pada hasil harus diselaraskan di tabel, gambar, abstrak, dan kesimpulan. Bagian yang tidak terpengaruh tetap dipertahankan agar minimal perubahan dan traceability naskah terjaga.
