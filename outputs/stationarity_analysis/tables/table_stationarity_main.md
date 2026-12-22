# Tabel Ringkasan Pengujian Stasioneritas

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
