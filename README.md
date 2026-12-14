# Materi tambahan reproduksi untuk editor dan reviewer JTIIK — Article 12194

Run: `JTIIK_REANALYSIS_20261213_V1`. Materi ini mendampingi naskah R8. Ini adalah implementasi ulang pada dataset penelitian yang sama, bukan pemulihan kode historis. Hasil analisis ulang diadopsi secara konsisten dalam naskah. Konfigurasi utama dibekukan sebelum evaluasi ulang; target angka lama bukan sasaran tuning.

## Isi
- `src/`, `run_reproduction.py`, `tests/`: kode implementasi dan pengujian.
- `protocol/`: konfigurasi, checksum, dan target numerik lama untuk perbandingan.
- `results/full_run/`: hasil agregat, tabel 1–6, gambar, kandidat tuning, parameter, perbandingan dengan paper, bukti pemeriksaan integritas dan ringkasan replay. `louo/pooled_metrics.json` berisi hasil gabungan.
- `docs/METODE_REKONSTRUKSI.md`: pemetaan metode dan keputusan implementasi. Rujukan ke artefak yang tidak disertakan ditandai sebagai arsip terbatas.

## Kerahasiaan dan batas akses
Data respons asli tingkat individu, urutan keanggotaan split, prediksi individual, tensor SHAP individual, cache, serta model serialisasi tidak disertakan. Nama unit asli dan demografi juga tidak disertakan. Data lengkap hanya dapat diakses sesuai izin penelitian, persetujuan pemilik data dan ketentuan kerahasiaan; tidak ada izin publik yang diasumsikan. Paket ini memungkinkan pemeriksaan kode, konfigurasi dan keluaran agregat yang sudah diarsipkan, tetapi **tidak memungkinkan reproduksi empiris penuh tanpa data berizin**. Data yang diminta adalah `analysis_input.csv` dengan hash yang tercatat pada `data/data_manifest.json`.

## Pemeriksaan integritas arsip
Ekstrak ZIP. Dari direktori yang memuat file ini, jalankan `python tools/verify_package.py`. Ini memeriksa checksum file yang disertakan, bukan menjalankan ulang eksperimen.

## Eksekusi dengan akses data berizin
Lingkungan referensi Python 3.13.5 Linux CPU. Setelah akses disetujui, letakkan salinan tepat `analysis_input.csv` pada folder `data/`, tanpa mengubah manifest. Alternatif: gunakan sumber Excel yang berizin dan cocok checksum dengan `python run_reproduction.py --prepare-from-excel /path/02_data_bersih.xlsx --dictionary /path/01_kamus_variabel.xlsx`. Gunakan lingkungan terisolasi dan jangan menyebarkan hasil tingkat individu.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-reference.txt
python run_reproduction.py --stage all --output results/reproduced
```

Bandingkan tabel `results/reproduced/tables/` dengan `results/full_run/tables/` serta hasil agregat lainnya. Arsip full run privat telah menjalani clean replay; ringkasan bukti 79 CSV dan 63 JSON dengan selisih numerik ilmiah maksimum 0.0 disertakan. Ini membuktikan keterulangan run baru pada lingkungan yang diuji, bukan kesamaan konfigurasi historis, validitas prospektif, atau validitas eksternal. ZIP yang disaring ini tidak dieksekusi penuh karena sengaja tidak memuat data aktual.

## Interpretasi
MI berimbang domain tetap menghasilkan panel yang sama. LR memperoleh rerata macro-F1 tertinggi pada nested CV; RF tertinggi pada validasi panel terkunci. Hasil CFA sensitif terhadap penanganan matriks polikorik. Skor panel sederhana merupakan pemeriksaan tambahan post hoc; nilai tambah ML belum terbukti secara umum. Hubungan insiden bersifat retrospektif.
