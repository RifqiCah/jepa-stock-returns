# Paket Lampiran Skripsi

Paket ini dibangun langsung dari artefak prediksi ID-100 context 21, seed 42.

## Gambar

Lima gambar menyajikan H1, H21, H42, H63, dan H100. Setiap gambar memakai tiga saham contoh yang sudah tercantum pada naskah: BBRI.JK, PGAS.JK, dan ANTM.JK. Paket ini tidak menyimpulkan kembali dasar pemilihan ketiga saham tersebut.

Garis yang dibandingkan: Aktual, Zero-Return, Random, ID100-FT, dan US100-FT. Harga prediksi merupakan rekonstruksi dari prediksi cumulative log-return, bukan keluaran model harga yang terpisah.

## Tabel

- `errors_selected_stocks_long.csv`: angka presisi penuh untuk harga dan return.
- `table_price_mae.csv` dan `table_price_rmse.csv`: tabel siap-lampiran.
- `sample_ohlcv_10_stocks.csv`: sepuluh saham pertama dalam urutan tensor pada 2022-09-29.
- `sample_28_features_10_stocks.csv`: 28 fitur final setelah normalisasi pada tanggal yang sama.
- `sample_features_01_14.csv` dan `sample_features_15_28.csv`: versi terpisah agar muat di Word.
- `sample_predictions_10_rows.csv`: contoh aktual dan prediksi.
- `artifact_source_manifest.csv`: lokasi sumber dan hash.

CSV menyimpan presisi penuh. Markdown membulatkan angka untuk penyajian. Tidak ada DOCX yang diubah.
