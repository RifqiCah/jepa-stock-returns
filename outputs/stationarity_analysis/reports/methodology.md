# Metodologi Analisis Stasioneritas

Analisis menggunakan data asli panel ID-100 dan US-100 pada split latih 2 Januari 2015–29 September 2022. Seri berasal dari kolom `Close` Yahoo Finance yang tercatat pada konfigurasi penelitian sebagai `auto_adjust=false`, split-adjusted tanpa dividen. Pengujian dilakukan sebelum normalisasi penampang lintas dan z-score temporal. Log harga didefinisikan sebagai `ln(Close_t)`, sedangkan log-return harian adalah selisih log harga ketika kedua harga berada pada dua sesi berurutan dalam kalender panel. Nilai hilang tidak diimputasi; pasangan yang melintasi sesi hilang dikeluarkan dari deret return dan jumlahnya dicatat dalam audit.

Keterlacakan implementasi bersumber dari `configs/data.yaml`, manifest dan kalender pada `data/processed/ipo_before_2015/<panel>/`, CSV OHLCV pada `data/raw_with_warmup/<market>/`, pemuatan Yahoo pada `src/jepa_skripsi/data/yahoo.py`, serta pembentukan fitur pada `src/jepa_skripsi/data/features.py`. Hash sumber metadata dan setiap CSV saham disimpan dalam artefak audit.

ADF utama dijalankan dengan `maxlag=None`, `regression="c"`, dan `autolag="AIC"`. Pada statsmodels 0.14.6, `maxlag=None` memakai batas maksimum berbasis ukuran sampel, kemudian AIC memilih lag di antara kandidat. Sensitivitas memakai `maxlag=12` dengan AIC; artinya 12 adalah batas maksimum kandidat, bukan fixed lag. KPSS menggunakan `regression="c"` dan `nlags="auto"`. Taraf signifikansi nominal adalah 5%. ADF menguji H0 akar unit; KPSS menguji H0 stasioneritas level.

Koreksi Holm diterapkan secara terpisah untuk setiap kombinasi panel, jenis deret, dan jenis uji. P-value KPSS dari statsmodels diinterpolasi dari tabel dan dapat dilaporkan sebagai batas. Keputusan Holm berbasis angka tabel tetap disimpan, disertai status kepastian agar nilai yang tersensor tidak diperlakukan sebagai p-value eksak.

Aturan minimum 252 observasi merupakan keputusan desain penelitian untuk menjaga panjang deret sekurang-kurangnya sekitar satu tahun sesi perdagangan; aturan ini bukan syarat baku ADF atau KPSS. Seluruh keputusan dan jumlah saham terdampak dicatat dalam CSV audit.
