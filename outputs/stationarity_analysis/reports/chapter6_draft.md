# 6.1.x Analisis Stasioneritas

Analisis stasioneritas dilakukan sebagai pemeriksaan pendukung karakteristik dataset pada panel ID-100 dan US-100. Pengujian dibatasi pada periode latih 2 Januari 2015 sampai 29 September 2022 sehingga konfigurasi dan interpretasinya tidak menggunakan informasi validasi atau pengujian. Deret yang dianalisis adalah log harga penutupan dan log-return harian sebelum normalisasi penampang lintas maupun z-score temporal.

Augmented Dickey–Fuller (ADF) digunakan dengan konstanta, pemilihan lag berbasis AIC, dan batas lag maksimum bawaan statsmodels, sedangkan Kwiatkowski–Phillips–Schmidt–Shin (KPSS) digunakan untuk stasioneritas level dengan pemilihan lag otomatis. Pada taraf 5%, ADF menguji hipotesis nol keberadaan akar unit, sedangkan KPSS menguji hipotesis nol stasioneritas level. Karena 100 saham diuji pada setiap panel, jenis deret, dan uji, koreksi Holm dihitung sebagai analisis tambahan pada masing-masing kelompok tersebut.

| panel | jenis_deret | jenis_uji | jumlah_saham_diuji | jumlah_penolakan_nominal_5pct | persentase_penolakan_nominal_5pct | jumlah_penolakan_holm | jumlah_pvalue_terbatas_atau_tersensor | status_keterbatasan_holm |
|---|---|---|---|---|---|---|---|---|
| ID-100 | log_price | ADF | 100 | 7 | 7.00 | 0 | 0 | none |
| ID-100 | log_price | KPSS | 100 | 97 | 97.00 | 0 | 96 | reported-bound calculation; inconclusive=98; inspect kpss_holm_certainty |
| ID-100 | log_return | ADF | 100 | 100 | 100.00 | 100 | 0 | none |
| ID-100 | log_return | KPSS | 100 | 5 | 5.00 | 0 | 91 | boundary p-values present; Holm decisions remain determinate; inspect kpss_holm_certainty |
| US-100 | log_price | ADF | 100 | 2 | 2.00 | 0 | 0 | none |
| US-100 | log_price | KPSS | 100 | 100 | 100.00 | 0 | 99 | reported-bound calculation; inconclusive=100; inspect kpss_holm_certainty |
| US-100 | log_return | ADF | 100 | 100 | 100.00 | 100 | 0 | none |
| US-100 | log_return | KPSS | 100 | 2 | 2.00 | 0 | 95 | boundary p-values present; Holm decisions remain determinate; inspect kpss_holm_certainty |

Perbedaan hasil log harga dan log-return perlu dibaca bersama hipotesis nol kedua uji. Klasifikasi gabungan disajikan dalam `stationarity_joint_summary.csv`. Hasil yang konsisten dengan stasioneritas level pada return harian tidak berarti volatilitas konstan, karena autokorelasi nilai absolut return tetap dapat menunjukkan persistensi volatilitas. Selain itu, hasil return satu hari tidak otomatis berlaku pada target cumulative log-return H1–H100.

Perbandingan ID-100 dan US-100 menunjukkan konteks statistik univariat masing-masing panel sebagaimana tercermin pada proporsi penolakan dan klasifikasi gabungan. Temuan ini dapat mendukung deskripsi kemiripan atau perbedaan karakteristik temporal pasar sumber. Namun, pengujian tidak mengendalikan komposisi saham, kalender perdagangan, presisi pre-training, struktur korelasi lintas saham, maupun distribusi keseluruhan 28 fitur.

Oleh sebab itu, analisis stasioneritas diposisikan sebagai konteks bagi penggunaan return dan interpretasi transfer representasi, bukan sebagai penjelasan kausal terhadap hasil RM1 atau RM2. Analisis ini tidak membuktikan bahwa stasioneritas menyebabkan Zero-Return unggul, tidak mengukur kualitas embedding JEPA, dan tidak membuktikan bahwa kesamaan stasioneritas menjamin keberhasilan transfer lintas pasar.
