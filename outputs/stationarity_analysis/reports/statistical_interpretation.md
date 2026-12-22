# Interpretasi Statistik

## Ringkasan nominal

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

## Klasifikasi gabungan ADF–KPSS

- ID-100 log_price: Hasil bertentangan=6; Konsisten dengan nonstasioneritas=91; Konsisten dengan stasioneritas level=1; Tidak konklusif=2
- ID-100 log_return: Hasil bertentangan=5; Konsisten dengan stasioneritas level=95
- US-100 log_price: Hasil bertentangan=2; Konsisten dengan nonstasioneritas=98
- US-100 log_return: Hasil bertentangan=2; Konsisten dengan stasioneritas level=98

ADF dan KPSS memiliki hipotesis nol yang berlawanan. Kombinasi penolakan dipakai sebagai bukti yang saling melengkapi, bukan sebagai pembuktian seluruh sifat distribusi. Stasioneritas level tidak menjamin varians konstan, dan indikasi persistensi pada nilai absolut return tetap dapat muncul pada deret return yang konsisten dengan stasioneritas level. Pengujian return harian juga tidak menetapkan stasioneritas target cumulative log-return H1–H100.
