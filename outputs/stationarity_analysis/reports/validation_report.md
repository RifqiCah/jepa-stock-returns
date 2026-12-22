# Laporan Validasi

**Status: PASS**

- PASS — Jumlah ticker tiap panel = 100 dan unik
- PASS — Tidak ada ticker yang diuji ganda per jenis deret
- PASS — Periode utama hanya split latih
- PASS — P-value ADF valid
- PASS — P-value KPSS tabel valid
- PASS — Keputusan ADF p-value dan nilai kritis konsisten
- PASS — Keputusan KPSS p-value dan nilai kritis konsisten
- PASS — Warning/batas KPSS disimpan
- PASS — Sensitivitas ADF tersedia untuk semua deret
- PASS — Semua uji utama berhasil
- PASS — Panjang log harga sesuai jumlah Close valid
- PASS — Panjang log-return sesuai pasangan sesi panel berurutan

Saham dikecualikan: 0. Lihat `data/excluded_stocks.csv`.

Koreksi Holm KPSS memakai p-value tabel yang dilaporkan statsmodels. Baris dengan p-value di luar rentang tabel memiliki status kepastian tersendiri di CSV; angka Holm tersebut tidak boleh diperlakukan sebagai hasil eksak tanpa membaca kolom itu.
