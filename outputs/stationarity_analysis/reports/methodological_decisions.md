# Keputusan Metodologis

| keputusan | implementasi | justifikasi |
|---|---|---|
| Cakupan data | Hanya split latih 2015-01-02 s.d. 2022-09-29 | Mencegah penggunaan validation/test pada konfigurasi analisis pendukung. |
| Harga | Kolom Close Yahoo sesuai configs/data.yaml | Konsisten dengan Close yang dipakai membentuk fitur dan target penelitian. |
| Missing | Tidak diimputasi; semua Close positif berhingga yang teramati dipakai berurutan | Menghindari penciptaan nilai sintetis; return yang melintasi gap dicatat. |
| Minimum observasi | 252 | Keputusan desain untuk memastikan sekurang-kurangnya sekitar satu tahun sesi; bukan syarat baku ADF/KPSS. |
| ADF utama | regression=c, autolag=AIC, maxlag=None | Sesuai parameter yang diminta dan default statsmodels 0.14.6. |
| ADF sensitivitas | regression=c, autolag=AIC, maxlag=12 | Membatasi kandidat lag maksimum menjadi 12; bukan fixed lag 12 dan bukan hasil utama. |
| KPSS | regression=c, nlags=auto | Uji stasioneritas level dengan lag data-dependent statsmodels. |
| Holm | Per panel × jenis deret × jenis uji | Menjaga keluarga hipotesis yang substantif dan tidak mencampur panel/transformasi/uji. |
