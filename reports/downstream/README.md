# Ringkasan Hasil Downstream

Ringkasan eksperimen awal di bawah mencakup run yang selesai sampai
**7 Desember 2026**. Hasil follow-up multi-seed return, XGBoost cumulative
log-return, dan XGBoost volatilitas yang selesai pada **10 Desember 2026**
ditambahkan sebagai bagian terpisah.
Eksperimen awal memakai context length 1 atau 21 hari, seed 42, checkpoint
pretraining epoch 200, dan checkpoint downstream yang dipilih berdasarkan
validation masked MSE. Tabel utama dan eksperimen label fraction mencatat
context length 21; bagian context length 1 mencatat run tambahan dengan label
fraction 1.0 dan perbandingan test pada origin yang sama. Angka yang dilaporkan
adalah hasil test.

## Eksperimen lanjutan — prediksi volatilitas 21 hari ID-100

Eksperimen ini merupakan downstream task terpisah dari forecasting return.
Target adalah sample standard deviation (`ddof=1`) dari 21 return harian
berikutnya, dihitung dari harga Close dan tidak diannualisasi. Baseline
persistence menggunakan standar deviasi 21 return harian terakhir pada origin
yang sama. Keduanya dinilai dengan MAE/RMSE pada tanggal dan saham yang sama.
Target model dilatih dalam skala `log(volatility + epsilon)` lalu prediksi
dikembalikan ke skala volatilitas harian untuk evaluasi.

Tidak perlu membuat ulang Zarr atau menormalisasi ulang fitur: runner
membangun label masa depan dari Close dalam dataset ID-100 yang sudah ada.
`rvol_21` yang tersimpan di tensor fitur telah dinormalisasi, sehingga baseline
dihitung kembali dari harga Close mentah. Semua 21 return historis untuk
baseline dan semua 21 return target dijaga di dalam split yang sama.

Matriks yang disiapkan memakai context downstream 21, label fraction 1.0, seed
42, dan target ID-100: tiga backbone pretrained (JEPA-ID-100, JEPA-US-100,
JEPA-US-200) masing-masing dengan frozen probe dan full fine-tuning, satu
Random Initialization, satu historical-volatility persistence baseline, serta
XGBoost volatilitas. Jumlahnya **9 konfigurasi evaluasi, 8 training run**;
baseline persistence tidak dilatih. Zero-Return tidak dimasukkan karena
merupakan baseline return, bukan volatilitas.

### Hasil test

Seluruh konfigurasi dievaluasi pada 594 forecast origin dan 100 saham
(`n_valid = 59.400`). Kolom selisih menunjukkan perubahan error relatif terhadap
baseline persistence: nilai negatif berarti error lebih rendah (lebih baik),
sedangkan nilai positif berarti error lebih tinggi (lebih buruk).

| Model | MAE | Selisih MAE vs baseline | RMSE | Selisih RMSE vs baseline |
|---|---:|---:|---:|---:|
| JEPA-ID100 — Frozen Probe | 0.011694 | +3.82% | 0.020547 | +28.21% |
| JEPA-ID100 — Full Fine-Tuning | 0.011863 | +5.32% | 0.017907 | +11.74% |
| JEPA-US100 — Frozen Probe | 0.011861 | +5.31% | 0.026556 | +65.71% |
| JEPA-US100 — Full Fine-Tuning | 0.011345 | +0.72% | 0.017035 | +6.30% |
| JEPA-US200 — Frozen Probe | 0.011758 | +4.39% | 0.018293 | +14.15% |
| JEPA-US200 — Full Fine-Tuning | **0.010728** | **−4.75%** | 0.016340 | +1.96% |
| Random Initialization | 0.010833 | −3.81% | 0.019563 | +22.08% |
| XGBoost volatility (seed 42) | 0.011331 | +0.61% | 0.017799 | +11.06% |
| Historical volatility — persistence baseline | 0.011263 | 0.00% | **0.016025** | **0.00%** |

JEPA-US200 dengan full fine-tuning menghasilkan MAE terendah, 4.75% lebih
rendah daripada persistence. Namun, persistence tetap menghasilkan RMSE
terendah; RMSE JEPA-US200 full fine-tuning lebih tinggi 1.96%. Dengan demikian,
belum ada model terlatih yang mengungguli baseline pada kedua metrik sekaligus.
Random Initialization juga memiliki MAE lebih rendah daripada baseline, tetapi
RMSE-nya lebih tinggi 22.08%. Seluruh frozen probe memiliki MAE dan RMSE lebih
tinggi daripada persistence. XGBoost volatility memiliki MAE 0.61% dan RMSE
11.06% lebih tinggi daripada persistence pada test; jadi, XGBoost juga belum
mengungguli baseline persistence pada kedua metrik.

Gunakan konfigurasi [`volatility_id_100.yaml`](../../configs/downstream/volatility_id_100.yaml)
dan runner [`run_volatility_downstream.py`](../../scripts/run_volatility_downstream.py).
Preflight, smoke test, dan perintah Kaggle dicantumkan di
[`README.md`](../../README.md#downstream-baru--prediksi-volatilitas-21-hari-id-100).
Output ditulis ke
`artifacts/results/downstream/volatility/id_100/<run_name>/` dengan checkpoint
dan history untuk run terlatih, metrik per split, metadata/config, serta
`predictions.npz` yang menyimpan prediksi JEPA, baseline, target aktual,
mask, ticker, dan tanggal origin.

## Hasil follow-up — multi-seed return dan XGBoost volatilitas

Follow-up ini tetap menggunakan **downstream ID-100**. Multi-seed menguji
cumulative log-return H1–H100; XGBoost adalah eksperimen terpisah untuk
volatilitas realized 21 hari ke depan. Metrik kedua task tidak dibandingkan
langsung satu sama lain.

### Cumulative log-return ID-100 — test

Tabel berikut merangkum seluruh horizon H1–H100. Seed 63 dan 73 JEPA dijalankan
oleh bundle; seed 42 lama ditambahkan terpisah setelah konfigurasi run efektif
dan prediction artifacts diverifikasi selaras. Ketiga seed JEPA memakai target,
context 21, dropout 0.1, serta target, mask, ticker, dan tanggal origin test
yang sama. Nilai setelah `±` adalah simpangan baku sampel. XGBoost memakai
seed 42, 63, dan 73 pada split test dan target valid yang sama. Zero-return
adalah baseline deterministik, sehingga tidak memiliki simpangan baku seed.

| Model | MAE | RMSE |
|---|---:|---:|
| Zero-Return baseline | **0.148256** | **0.223721** |
| JEPA-ID100 — Full Fine-Tuning | 0.154099 ± 0.001416 | 0.229431 ± 0.001711 |
| JEPA-US100 — Full Fine-Tuning | 0.149950 ± 0.001403 | 0.226141 ± 0.001825 |
| JEPA-US200 — Full Fine-Tuning | 0.151507 ± 0.000214 | 0.226613 ± 0.000137 |
| Random Initialization | 0.150983 ± 0.003038 | 0.229420 ± 0.003409 |
| XGBoost direct per-horizon | 0.149083 ± 0.000033 | 0.226143 ± 0.000077 |

Zero-Return menghasilkan MAE/RMSE agregat lebih rendah daripada seluruh model
terlatih: XGBoost memiliki MAE test 0.56% lebih tinggi dan RMSE 1.08% lebih
tinggi daripada Zero-Return. Di antara model terlatih, XGBoost mencatat MAE
rata-rata terendah, sementara RMSE-nya praktis sama dengan JEPA-US100 full
fine-tuning pada presisi tabel. Perbedaan kecil ini bersifat deskriptif, bukan
bukti keunggulan statistik. XGBoost juga lebih baik daripada Random
Initialization pada kedua metrik agregat. Secara per-horizon, Zero-Return
memiliki RMSE lebih rendah daripada XGBoost di seluruh H1–H100; XGBoost hanya
memiliki MAE lebih rendah pada H30.

Perbandingan ini memakai test set yang sama (516 origin, 100 ticker, 5.160.000
target valid), tetapi **bukan perbandingan input-matched**. Hasil XGBoost pada
folder `xgboost_return_id100_20261210_174636` adalah metode
`xgboost_direct_per_horizon`: tiap baris input menggunakan histori ticker yang
diprediksi, validity flags, dan ticker one-hot; tidak menggunakan fitur seluruh
panel seperti backbone JEPA. Run ini menghasilkan 300 booster final (100
horizon × 3 seed), setelah 24 fit tuning (6 kandidat × 4 horizon representatif).
Karena input dan arsitektur berbeda, hasilnya adalah baseline pembanding,
bukan bukti langsung bahwa satu pendekatan unggul dengan informasi yang sama.
Ini juga **bukan** eksperimen global low-rank PCA XGBoost yang didokumentasikan
di README utama.

Tabel tiga-seed yang telah diselaraskan tetap bersifat deskriptif, bukan uji
signifikansi. File bundle JEPA seed 63/73 saja memiliki `n=2`; seed 42
ditambahkan setelah prediction artifacts-nya diverifikasi sepadan.

### Volatilitas realized 21 hari ID-100 — XGBoost dan persistence

XGBoost memakai 21 hari konteks, target simpangan baku sampel (`ddof=1`) dari
21 daily log-return berikutnya, dan tidak menganualisasi volatilitas. Pemilihan
jumlah boosting round memakai validation RMSE; `best_iteration=120`.

| Split | Model | MAE | RMSE |
|---|---|---:|---:|
| Validation | XGBoost | 0.006857 | 0.010203 |
| Validation | Historical-volatility persistence | 0.007411 | 0.011328 |
| Test | XGBoost | 0.011331 | 0.017799 |
| Test | Historical-volatility persistence | **0.011263** | **0.016025** |

Pada validation XGBoost mengungguli persistence, tetapi pada test hasilnya
sedikit lebih buruk pada MAE dan lebih buruk pada RMSE. Test mencakup 594
forecast origin dan 59.400 target ticker-origin valid. Target, mask, ticker,
dan tanggal origin test sama dengan artefak eksperimen JEPA-volatilitas dan
persistence terdahulu. Hasil ini tidak boleh ditafsirkan sebagai perbandingan
terhadap model cumulative log-return.

Artefak sumber lokal:

- Multi-seed 63/73: [`seed_total_summary.csv`](../../artifacts/results/downstream/return/return_id100_multiseed_20261210_111445/seed_total_summary.csv)
  dan [`seed_horizon_summary.csv`](../../artifacts/results/downstream/return/return_id100_multiseed_20261210_111445/seed_horizon_summary.csv).
- XGBoost direct per-horizon: [`seed_total_summary.csv`](../../artifacts/results/downstream/xgboost_return_id100_20261210_174636/seed_total_summary.csv),
  [`seed_horizon_summary.csv`](../../artifacts/results/downstream/xgboost_return_id100_20261210_174636/seed_horizon_summary.csv),
  dan [`metadata.json`](../../artifacts/results/downstream/xgboost_return_id100_20261210_174636/metadata.json).
- Zero-Return ID-100: [`split_total_metrics.csv`](../../artifacts/results/downstream/id_100/id_100_context_21_none_zero_return_baseline_labels_na/split_total_metrics.csv).
- XGBoost dan persistence: [`split_metrics.csv`](../../artifacts/results/downstream/volatility_xgboost/split_metrics.csv).

Direktori `artifacts/results/` berisi artefak lokal dan tidak disertakan dalam
Git. Nilai ringkasan di atas dicatat di README agar tetap terbaca tanpa
mengunduh model/checkpoint.

## Konfigurasi eksperimen — ringkasan siap-slide

### Slide 1 — Pretraining JEPA

| Komponen | Konfigurasi |
|---|---|
| Dataset pretraining | ID-100 (100 saham Indonesia), US-100 (100 saham AS), US-200 (200 saham AS) |
| Input | 28 fitur finansial per saham; clip length 21 bar harian; maksimal 100/200 aset sesuai universe |
| Model bersama | Tokenizer 28→128, 24 tokens; encoder 6 layer, dimensi 128, 4 attention heads; predictor dimensi 64, 6 layer |
| Objective & masking | JEPA; minimum visible 0.3, causal ratio 0.3; stride curriculum: 30 epoch stride 1 → 50 epoch {1,3,7} → 120 epoch {1,3,7,21} |
| Training | AdamW + WSD; 200 epoch; batch 32; 8.192 sampel/epoch; LR 5e-4 (start 1e-6, final 1e-5); warmup/anneal 10/20 epoch; weight decay 0.04; grad clip 1.0; EMA 0.996→0.9999; bfloat16; seed 42 |
| Data split | Train 2015-01-02–2022-09-29; validation 2022-09-30–2024-03-26; test 2024-03-27–2026-11-30 |

Ketiga run pretraining memakai arsitektur, panjang clip, jadwal stride, dan
setelan training yang sama. Variasi utamanya adalah **pasar/universe dan
jumlah aset**. Checkpoint epoch 200 dari ketiganya dipakai sebagai sumber
backbone downstream. Rincian konfigurasi: [ID-100](../../configs/pretrain/pretrain_id_100.yaml),
[US-100](../../configs/pretrain/pretrain_us_100.yaml), dan
[US-200](../../configs/pretrain/pretrain_us_200.yaml).

### Slide 2 — Downstream forecasting

| Komponen | Konfigurasi/variasi yang diuji |
|---|---|
| Target downstream | ID-100 (100 saham, IDR) dan US-100 (100 saham, USD) |
| Input & target | 28 fitur; context 1 atau 21 bar harian; target cumulative log-return untuk horizon 1–100 |
| Backbone pretrained | JEPA-ID-100, JEPA-US-100, JEPA-US-200 |
| Metode | Frozen-backbone probe (LP), full fine-tuning (FT), random initialization, Zero-Return |
| Label fraction | Context 1: hanya 1.0. Context 21: sweep 1.0/0.5/0.25/0.1 pada train; validation/test tidak difraksikan |
| Training downstream | Masked MSE; AdamW; maksimal 200 epoch; batch 32; LR backbone 1e-5, ticker/head 5e-4; weight decay 0.01; WSD warmup/decay 10/20 epoch; patience 10; seed 42 |
| Evaluasi | Return dan harga: MAE/RMSE; semua horizon H1–H100, dengan ringkasan H1, H21, H63, H100 |

Pada fraction 1.0, setiap target menguji enam kombinasi backbone pretrained ×
LP/FT, ditambah Random Initialization dan Zero-Return. Sweep fraction tambahan
hanya dilakukan pada context 21: 21 run untuk ID-100 mencakup tiga backbone
pretrained × LP/FT serta Random Initialization; 15 run untuk US-100 mencakup
backbone US-100/US-200 × LP/FT serta Random Initialization. Transfer
ID-100→US-100 hanya diuji pada fraction 1.0. Jadi bukan hanya context length
yang berbeda: **target/pasar, sumber backbone, metode adaptasi, dan cakupan
label fraction** juga bervariasi di keseluruhan matriks eksperimen.

Untuk perbandingan khusus context 1 vs 21, pasangan run menggunakan target,
backbone, metode, dan fraction 1.0 yang sama. Namun jumlah forecast origin
berbeda karena context 21 memerlukan riwayat input lebih panjang: test memiliki
552 vs 572 origin pada US-100 dan 516 vs 536 pada ID-100 (context 21 vs 1).
Karena itu bagian perbandingan di bawah menghitung ulang skor pada tanggal test
yang sama. Train/validation origin tetap berbeda. Rincian target:
[ID-100](../../configs/downstream/forecast_id.yaml),
[US-100](../../configs/downstream/forecast_us_100.yaml), dan
[US-200 config](../../configs/downstream/forecast_us_200.yaml); target US-200
memiliki konfigurasi, tetapi tidak termasuk hasil downstream yang dirangkum
di laporan ini.

## Narasi dan pengelompokan eksperimen untuk presentasi

### Tujuan penelitian

Penelitian inti menguji apakah representasi JEPA hasil pretraining membantu
forecasting saham Indonesia, dan bagaimana hasilnya dipengaruhi asal pasar
pretraining, jumlah saham pretraining, metode adaptasi, serta jumlah label
downstream. Untuk menjaga interpretasi, perbandingan inti memakai **target
downstream ID-100**, context 21, split data yang sama, dan fraction 1.0 sebagai
acuan penuh; faktor yang dibandingkan dijelaskan satu per satu di bawah.

### Eksperimen inti — sesuai Analisis Perbandingan Hasil

| Kelompok | Perbandingan dan kontrol | Pertanyaan yang dijawab |
|---|---|---|
| A. Asal data pretraining | JEPA-ID-100 vs JEPA-US-100 pada target ID-100; masing-masing LP dan FT | Apakah pretraining dari saham AS memberi representasi yang lebih berguna daripada pretraining dari saham Indonesia? |
| B. Jumlah saham pretraining | JEPA-US-100 vs JEPA-US-200 pada target ID-100; masing-masing LP dan FT | Apakah memperbesar universe pretraining AS dari 100 ke 200 saham membantu? |
| C. Metode adaptasi | LP vs FT untuk setiap pretrained backbone pada target ID-100 | Apakah memperbarui backbone saat downstream lebih bermanfaat daripada membekukannya? |
| D. Baseline | JEPA, Random Initialization, dan Zero-Return pada target ID-100 | Apakah hasil memerlukan representasi pretrained, atau dapat dijelaskan oleh model tanpa pretraining/baseline sederhana? |
| E. Ketersediaan label | Fraction train 1.0 vs 0.5, 0.25, dan 0.1; context 21, target ID-100 | Seberapa sensitif hasil terhadap pengurangan data berlabel downstream? |

Eksperimen inti pada fraction 1.0 terdiri dari **enam kombinasi pretrained
backbone × LP/FT**, ditambah Random Initialization dan Zero-Return. Untuk
kelompok E, fraction 0.5/0.25/0.1 hanya mengurangi origin train; validation
dan test tetap penuh. Sweep Indonesia menambahkan 21 run: tiga backbone
pretrained × dua metode adaptasi pada tiga fraction tambahan, serta Random
Initialization pada ketiga fraction.

### Narasi hasil inti

- **A — Asal pretraining:** pada hasil agregat ID-100, backbone JEPA-US-100
  lebih baik daripada JEPA-ID-100 untuk LP maupun FT pada cumulative
  log-return. Contoh, US100-FT mencatat MAE/RMSE 0.149330/0.225484, sedangkan
  ID100-FT 0.153614/0.228795. Ini mendukung manfaat transfer lintas pasar pada
  eksperimen ini, tetapi belum membuktikan keunggulan universal.
- **B — Jumlah saham pretraining:** JEPA-US-200 tidak mengungguli JEPA-US-100
  pada agregat return target ID-100. Misalnya, US200-FT mencatat
  0.151488/0.226716 dibanding US100-FT 0.149330/0.225484. Menambah jumlah saham
  pretraining saja tidak otomatis meningkatkan hasil.
- **C — Adaptasi:** FT memberi error return agregat lebih rendah daripada LP
  untuk ketiga sumber backbone pretrained pada target ID-100. Jadi pembaruan
  backbone membantu pada hasil agregat ini, meskipun besarnya perbaikan
  berbeda menurut sumber pretraining dan metrik.
- **D — Baseline:** Zero-Return menjadi yang terbaik pada MAE/RMSE cumulative
  log-return agregat (0.148256/0.223721). Di antara pretrained backbone,
  US100-FT paling kompetitif; Random Initialization memiliki MAE harga
  terendah, sementara Zero-Return memiliki RMSE harga terendah.
- **E — Pengurangan label:** tidak terlihat pola bahwa error selalu meningkat
  ketika fraction train dikurangi. Zero-Return tidak berubah karena tidak
  dilatih; pemenang di antara model terlatih bervariasi menurut fraction dan
  metrik. Karena tiap konfigurasi hanya satu seed/run, hasil sweep ini
  eksploratif, bukan bukti bahwa data lebih sedikit lebih baik.

### Eksperimen tambahan — perlu dipisahkan dari klaim inti

| Eksperimen tambahan | Cakupan | Cara memosisikannya di PPT |
|---|---|---|
| Context length 1 vs 21 | Target ID-100 dan US-100, fraction 1.0; skor test dihitung pada origin tanggal yang sama | Ablasi konteks/analisis sensitivitas; bukan bagian utama A–E. Train dan validation origin tetap berbeda, jadi jangan menyebut context sebagai satu-satunya faktor yang terisolasi. |
| Target downstream US-100 | Delapan skenario utama serta sweep tambahan 15 run; termasuk transfer JEPA-ID-100→US-100 | Uji transfer/generalitas tambahan. Ini bukan jawaban langsung untuk tujuan utama forecasting saham Indonesia. |
| Harga dan horizon terpilih | Harga per saham serta H1, H21, H63, H100 dari run yang sama | Analisis pendukung untuk memperjelas skala error dan perubahan performa menurut horizon; bukan eksperimen training terpisah. |

### Alur narasi PPT yang disarankan

1. **Motivasi dan desain:** tujuan forecasting ID-100; jelaskan tiga sumber
   pretraining dan empat jenis metode downstream.
2. **Konfigurasi:** tampilkan ringkasan pretraining dan downstream pada dua
   slide konfigurasi di atas. Tegaskan context pretraining tetap 21 bar,
   sedangkan context 1/21 adalah variasi input downstream.
3. **Eksperimen inti A–D:** bandingkan asal pretraining, ukuran universe,
   LP/FT, dan baseline dengan target ID-100, context 21, fraction 1.0.
4. **Eksperimen inti E:** lanjutkan dengan sweep label fraction pada data train
   Indonesia, lalu jelaskan bahwa hasilnya tidak monoton.
5. **Eksperimen tambahan dan batasan:** tampilkan context 1 vs 21 serta target
   US-100 sebagai analisis tambahan; sebutkan matched test origin, train/
   validation yang berbeda, satu seed, dan bahwa hasil bukan uji signifikansi.

MAE/RMSE return menggunakan cumulative log-return, bukan persen langsung.
MAE/RMSE harga mengukur selisih harga per saham dalam mata uang pasar (USD atau
IDR), bukan return atau kerugian portofolio. Metrik total menggabungkan semua
origin, aset, dan horizon H1-H100 yang valid. Tabel horizon merangkum H1, H21,
H63, dan H100. Untuk setiap tabel per horizon, nilai yang lebih rendah lebih
baik. Nilai terbaik pada setiap metrik atau horizon dicetak **tebal**.

## Target downstream US-100

Run yang tersedia: transfer JEPA-ID-100 (ID100-LP dan ID100-FT), JEPA-US-100
(US100-LP dan US100-FT), JEPA-US-200 (US200-LP dan US200-FT), Random
Initialization, dan Zero-Return. Jumlah target valid: 5,520,000 untuk agregat
H1-H100; 55,200 per horizon.

### Cumulative log-return — total

| Skenario | MAE | RMSE |
|---|---:|---:|
| ID100-LP | 0.107070 | 0.152304 |
| ID100-FT | 0.106136 | 0.151101 |
| US100-LP | 0.105571 | 0.150525 |
| US100-FT | **0.105461** | **0.150510** |
| US200-LP | 0.106295 | 0.151510 |
| US200-FT | 0.105877 | 0.151049 |
| Random Initialization | 0.105587 | 0.150765 |
| Zero-Return | 0.107320 | 0.153341 |

### Cumulative log-return — MAE per horizon

| Horizon | ID100-LP | ID100-FT | US100-LP | US100-FT | US200-LP | US200-FT | Random | Zero-Return |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| H1 | 0.019545 | 0.020729 | 0.016726 | 0.016502 | 0.019070 | 0.017506 | 0.015320 | **0.014745** |
| H21 | 0.073977 | 0.073088 | 0.072162 | **0.071855** | 0.072952 | 0.072452 | 0.072116 | 0.072410 |
| H63 | 0.126063 | **0.125328** | 0.125672 | 0.125689 | 0.125835 | 0.125881 | 0.125688 | 0.127957 |
| H100 | 0.156100 | 0.155167 | 0.154486 | **0.154273** | 0.154652 | 0.154393 | 0.154662 | 0.159049 |

### Cumulative log-return — RMSE per horizon

| Horizon | ID100-LP | ID100-FT | US100-LP | US100-FT | US200-LP | US200-FT | Random | Zero-Return |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| H1 | 0.027198 | 0.028403 | 0.024428 | 0.024091 | 0.026643 | 0.025024 | 0.023098 | **0.022492** |
| H21 | 0.101245 | 0.100257 | 0.099129 | **0.098895** | 0.099903 | 0.099492 | 0.099178 | 0.099509 |
| H63 | 0.169596 | **0.168597** | 0.168649 | 0.168877 | 0.169586 | 0.169525 | 0.168935 | 0.171779 |
| H100 | 0.210612 | 0.209492 | 0.208585 | **0.208302** | 0.209144 | 0.208718 | 0.208915 | 0.214237 |

### Harga saham (USD) — total

| Skenario | MAE (USD/saham) | RMSE (USD/saham) |
|---|---:|---:|
| ID100-LP | 22.6039 | 43.7389 |
| ID100-FT | 22.4975 | 43.5413 |
| US100-LP | 22.3488 | 43.3297 |
| US100-FT | **22.3262** | **43.2929** |
| US200-LP | 22.4618 | 43.5314 |
| US200-FT | 22.3956 | 43.4629 |
| Random Initialization | 22.3519 | 43.3602 |
| Zero-Return | 22.5174 | 43.7518 |

### Harga saham (USD) — MAE per horizon

| Horizon | ID100-LP | ID100-FT | US100-LP | US100-FT | US200-LP | US200-FT | Random | Zero-Return |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| H1 | 4.063 | 4.257 | 3.402 | 3.413 | 3.969 | 3.613 | 3.118 | **2.995** |
| H21 | 15.394 | 15.229 | 14.965 | **14.903** | 15.081 | 15.018 | 14.970 | 14.956 |
| H63 | 26.538 | **26.468** | 26.536 | 26.510 | 26.494 | 26.546 | 26.514 | 26.777 |
| H100 | 33.879 | 33.876 | 33.638 | 33.623 | **33.620** | 33.632 | 33.739 | 34.186 |

### Harga saham (USD) — RMSE per horizon

| Horizon | ID100-LP | ID100-FT | US100-LP | US100-FT | US200-LP | US200-FT | Random | Zero-Return |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| H1 | 7.675 | 7.888 | 6.653 | 6.670 | 7.619 | 6.990 | 6.298 | **6.134** |
| H21 | 28.753 | 28.373 | 27.894 | 27.754 | **27.702** | 27.805 | 27.777 | 27.792 |
| H63 | 48.454 | **48.267** | 48.370 | 48.329 | 48.492 | 48.521 | 48.379 | 48.895 |
| H100 | 61.908 | 61.863 | 61.449 | **61.416** | 61.556 | 61.548 | 61.742 | 62.363 |

## Target downstream ID-100

Run yang tersedia membandingkan tiga sumber pretraining (JEPA-ID-100,
JEPA-US-100, JEPA-US-200), masing-masing dengan frozen probe (LP) dan
fine-tuning penuh (FT), serta Random Initialization dan Zero-Return.
Jumlah target valid: 5,160,000 untuk agregat H1-H100; 51,600 per horizon.

### Cumulative log-return — total

| Skenario | MAE | RMSE |
|---|---:|---:|
| ID100-LP | 0.155886 | 0.231058 |
| ID100-FT | 0.153614 | 0.228795 |
| US100-LP | 0.150689 | 0.226942 |
| US100-FT | 0.149330 | 0.225484 |
| US200-LP | 0.152045 | 0.227291 |
| US200-FT | 0.151488 | 0.226716 |
| Random Initialization | 0.149400 | 0.228109 |
| Zero-Return | **0.148256** | **0.223721** |

### Cumulative log-return — MAE per horizon

| Horizon | ID100-LP | ID100-FT | US100-LP | US100-FT | US200-LP | US200-FT | Random | Zero-Return |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| H1 | 0.031818 | 0.030013 | 0.023633 | 0.023245 | 0.026127 | 0.024094 | 0.022066 | **0.021256** |
| H21 | 0.101734 | 0.101681 | 0.102199 | 0.100980 | 0.102712 | 0.101709 | 0.101129 | **0.100925** |
| H63 | 0.186828 | 0.183329 | 0.179851 | 0.176845 | 0.178952 | 0.177280 | 0.176562 | **0.174471** |
| H100 | 0.234110 | 0.231266 | 0.223130 | 0.222541 | 0.222217 | 0.222259 | **0.222063** | 0.222083 |

### Cumulative log-return — RMSE per horizon

| Horizon | ID100-LP | ID100-FT | US100-LP | US100-FT | US200-LP | US200-FT | Random | Zero-Return |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| H1 | 0.044224 | 0.041936 | 0.035528 | 0.035034 | 0.037825 | 0.035955 | 0.034282 | **0.033836** |
| H21 | 0.150149 | 0.149855 | 0.151000 | 0.149673 | 0.151361 | 0.150471 | 0.150199 | **0.149434** |
| H63 | 0.259840 | 0.256299 | 0.254217 | 0.251133 | 0.252063 | 0.250130 | 0.254027 | **0.247934** |
| H100 | 0.322697 | 0.319924 | 0.313333 | 0.312737 | 0.311627 | **0.311517** | 0.316710 | 0.311677 |

### Harga saham (IDR) — total

| Skenario | MAE (IDR/saham) | RMSE (IDR/saham) |
|---|---:|---:|
| ID100-LP | 278.8488 | 671.0905 |
| ID100-FT | 273.9301 | 659.3633 |
| US100-LP | 266.7412 | 647.4456 |
| US100-FT | 264.1286 | 642.0900 |
| US200-LP | 271.4027 | 655.2847 |
| US200-FT | 270.7516 | 653.6909 |
| Random Initialization | **262.1517** | 646.5971 |
| Zero-Return | 263.5962 | **638.3866** |

### Harga saham (IDR) — MAE per horizon

| Horizon | ID100-LP | ID100-FT | US100-LP | US100-FT | US200-LP | US200-FT | Random | Zero-Return |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| H1 | 60.800 | 57.001 | 42.963 | 42.283 | 49.689 | 44.879 | 39.821 | **38.464** |
| H21 | 178.859 | 179.077 | 180.367 | **178.291** | 183.947 | 181.304 | 178.737 | 178.945 |
| H63 | 333.151 | 326.546 | 319.078 | 313.902 | 320.250 | 317.411 | **311.335** | 311.598 |
| H100 | 411.086 | 406.403 | 388.050 | 386.548 | 389.569 | 390.241 | **379.695** | 387.436 |

### Harga saham (IDR) — RMSE per horizon

| Horizon | ID100-LP | ID100-FT | US100-LP | US100-FT | US200-LP | US200-FT | Random | Zero-Return |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| H1 | 154.422 | 142.417 | 112.613 | 111.018 | 126.952 | 116.874 | 107.114 | **105.335** |
| H21 | **443.990** | 446.426 | 451.678 | 447.135 | 461.247 | 455.272 | 449.365 | 447.434 |
| H63 | 757.516 | 743.310 | 727.807 | 717.792 | 726.167 | 721.256 | 723.054 | **709.877** |
| H100 | 906.071 | 893.405 | 858.336 | 855.635 | 860.740 | 860.895 | 857.895 | **854.732** |

## Eksperimen context length 1 dan perbandingan dengan context 21

Semua run context 1 memakai label fraction 1.0 dan seed 42. Tabel berikut
merangkum metrik dari seluruh test origin yang tersedia pada masing-masing
run; nilai terendah per kolom dicetak **tebal**.

### Target downstream US-100 — semua test origin context 1

| Skenario | Return MAE | Return RMSE | Price MAE (USD/saham) | Price RMSE (USD/saham) |
|---|---:|---:|---:|---:|
| ID100-LP | 0.105243 | 0.149929 | 22.1641 | 42.9363 |
| ID100-FT | 0.105137 | 0.149877 | 22.1372 | 42.9255 |
| US100-LP | 0.105054 | 0.149866 | 22.1234 | 42.9303 |
| US100-FT | 0.104839 | 0.149534 | 22.0985 | **42.8450** |
| US200-LP | **0.104752** | **0.149298** | 22.1086 | 42.9059 |
| US200-FT | 0.104903 | 0.149581 | 22.1380 | 42.9700 |
| Random Initialization | 0.104888 | 0.149725 | 22.1245 | 42.9324 |
| Zero-Return | 0.106762 | 0.152493 | 22.2922 | 43.3517 |

### Target downstream ID-100 — semua test origin context 1

| Skenario | Return MAE | Return RMSE | Price MAE (IDR/saham) | Price RMSE (IDR/saham) |
|---|---:|---:|---:|---:|
| ID100-LP | 0.159454 | 0.238022 | 279.9817 | 681.4431 |
| ID100-FT | 0.153552 | 0.228678 | 272.9885 | 657.6702 |
| US100-LP | 0.148522 | 0.224293 | 262.3746 | 637.1017 |
| US100-FT | 0.147762 | 0.223601 | 260.8267 | 633.7143 |
| US200-LP | 0.149658 | 0.225464 | 265.5094 | 644.8586 |
| US200-FT | 0.148955 | 0.224728 | 263.9363 | 640.3639 |
| Random Initialization | 0.149437 | 0.228843 | 261.8252 | 643.1372 |
| Zero-Return | **0.147233** | **0.222637** | **261.2297** | **632.7717** |

### Perbandingan test pada origin yang sama

Metrik dihitung ulang dari `predictions.npz` pada irisan tanggal origin context
1 dan context 21, sehingga setiap pasangan dibandingkan pada tanggal test yang
sama. Terdapat 552 origin bersama untuk target US-100 dan 516 untuk ID-100.
Nilai minimum per kolom dicetak **tebal**.

#### Target downstream US-100 — cumulative log-return

| Skenario | MAE ctx 1 | MAE ctx 21 | RMSE ctx 1 | RMSE ctx 21 |
|---|---:|---:|---:|---:|
| ID100-LP | 0.105798 | 0.107070 | 0.150757 | 0.152304 |
| ID100-FT | 0.105699 | 0.106136 | 0.150711 | 0.151101 |
| US100-LP | 0.105638 | 0.105571 | 0.150713 | 0.150525 |
| US100-FT | 0.105430 | 0.105461 | 0.150389 | 0.150510 |
| US200-LP | **0.105331** | 0.106295 | **0.150142** | 0.151510 |
| US200-FT | 0.105479 | 0.105877 | 0.150423 | 0.151049 |
| Random Initialization | 0.105478 | 0.105587 | 0.150581 | 0.150765 |
| Zero-Return | 0.107320 | 0.107320 | 0.153341 | 0.153341 |

#### Target downstream US-100 — harga saham

| Skenario | MAE ctx 1 (USD) | MAE ctx 21 (USD) | RMSE ctx 1 (USD) | RMSE ctx 21 (USD) |
|---|---:|---:|---:|---:|
| ID100-LP | 22.3938 | 22.6039 | 43.3467 | 43.7389 |
| ID100-FT | 22.3711 | 22.4975 | 43.3475 | 43.5413 |
| US100-LP | 22.3652 | 22.3488 | 43.3733 | 43.3297 |
| US100-FT | 22.3402 | **22.3262** | **43.2877** | 43.2929 |
| US200-LP | 22.3499 | 22.4618 | 43.3489 | 43.5314 |
| US200-FT | 22.3793 | 22.3956 | 43.4116 | 43.4629 |
| Random Initialization | 22.3714 | 22.3519 | 43.3869 | 43.3602 |
| Zero-Return | 22.5174 | 22.5174 | 43.7518 | 43.7518 |

#### Target downstream ID-100 — cumulative log-return

| Skenario | MAE ctx 1 | MAE ctx 21 | RMSE ctx 1 | RMSE ctx 21 |
|---|---:|---:|---:|---:|
| ID100-LP | 0.160567 | 0.155886 | 0.239312 | 0.231059 |
| ID100-FT | 0.154550 | 0.153615 | 0.229794 | 0.228795 |
| US100-LP | 0.149583 | 0.150689 | 0.225449 | 0.226942 |
| US100-FT | 0.148797 | 0.149330 | 0.224725 | 0.225484 |
| US200-LP | 0.150733 | 0.152045 | 0.226631 | 0.227291 |
| US200-FT | 0.150013 | 0.151488 | 0.225867 | 0.226716 |
| Random Initialization | 0.150343 | 0.149400 | 0.229974 | 0.228109 |
| Zero-Return | **0.148256** | **0.148256** | **0.223721** | **0.223721** |

#### Target downstream ID-100 — harga saham

| Skenario | MAE ctx 1 (IDR) | MAE ctx 21 (IDR) | RMSE ctx 1 (IDR) | RMSE ctx 21 (IDR) |
|---|---:|---:|---:|---:|
| ID100-LP | 282.8450 | 278.8488 | 688.0815 | 671.0905 |
| ID100-FT | 275.4830 | 273.9301 | 663.4307 | 659.3633 |
| US100-LP | 264.8543 | 266.7412 | 643.0943 | 647.4456 |
| US100-FT | **263.2303** | 264.1286 | 639.5518 | 642.0900 |
| US200-LP | 268.0440 | 271.4027 | 651.0048 | 655.2847 |
| US200-FT | 266.4224 | 270.7516 | 646.3917 | 653.6909 |
| Random Initialization | 264.1915 | **262.1517** | 649.3112 | 646.5971 |
| Zero-Return | 263.5962 | 263.5962 | **638.3866** | **638.3866** |

#### Poin penting

- Pada target US-100, context 1 memberi cumulative log-return MAE/RMSE
  terendah pada origin yang sama dengan US200-LP (0.105331/0.150142);
  context 21 terendah dengan US100-FT (0.105461/0.150510). Selisihnya kecil.
  Untuk error harga, context 21 sedikit lebih baik pada MAE, sedangkan context
  1 sedikit lebih baik pada RMSE; keduanya dimenangkan US100-FT.
- Pada target ID-100, Zero-Return tetap memberi error cumulative log-return
  terendah pada origin bersama dan nilainya sama untuk kedua context. Di antara
  model pretrained, context 1 dengan US100-FT sedikit lebih baik daripada
  context 21 (MAE/RMSE 0.148797/0.224725 vs 0.149330/0.225484). Untuk MAE
  harga, Random Initialization context 21 masih terendah.
- Tidak ada context yang unggul untuk semua target dan metrik; pola di horizon
  terpilih juga bervariasi. Perbandingan ini menyamakan tanggal test saja.
  Origin train/validation dan checkpoint tiap run tidak disamakan, jadi hasil
  ini bukan isolasi sempurna pengaruh panjang input.
- Metrik context 1 pada tabel pertama memakai seluruh test origin: 572 untuk
  US-100 dan 536 untuk ID-100. Context 21 memiliki 552 dan 516 origin. Karena
  itu, gunakan tabel matched-origin di atas untuk membandingkan context, bukan
  membandingkan skor semua-origin secara langsung.

#### Pemenang per horizon pada origin test yang sama

Setiap sel menampilkan metode dengan error terendah di antara seluruh skenario
pada context tersebut. Nilai error yang lebih rendah antara context 1 dan 21
pada setiap horizon dicetak **tebal**. Return adalah cumulative log-return;
harga dalam USD/saham untuk US-100 dan IDR/saham untuk ID-100.

##### Target US-100 — cumulative log-return

| Horizon | Context 1 MAE | Context 21 MAE | Context 1 RMSE | Context 21 RMSE |
|---|---|---|---|---|
| H1 | Zero-Return (**0.014745**) | Zero-Return (**0.014745**) | Zero-Return (**0.022492**) | Zero-Return (**0.022492**) |
| H21 | US100-FT (0.071982) | US100-FT (**0.071855**) | US100-FT (0.098993) | US100-FT (**0.098895**) |
| H63 | US200-LP (**0.125228**) | ID100-FT (0.125328) | US200-LP (**0.168441**) | ID100-FT (0.168597) |
| H100 | US100-FT (**0.154193**) | US100-FT (0.154273) | US100-FT (**0.208030**) | US100-FT (0.208302) |

##### Target US-100 — harga saham

| Horizon | Context 1 MAE | Context 21 MAE | Context 1 RMSE | Context 21 RMSE |
|---|---|---|---|---|
| H1 | Zero-Return (**2.995**) | Zero-Return (**2.995**) | Zero-Return (**6.134**) | Zero-Return (**6.134**) |
| H21 | US100-FT (14.934) | US100-FT (**14.903**) | US100-FT (27.738) | US200-LP (**27.702**) |
| H63 | US200-LP (**26.447**) | ID100-FT (26.468) | US200-LP (**48.211**) | ID100-FT (48.267) |
| H100 | US200-LP (**33.613**) | US200-LP (33.620) | US100-FT (61.441) | US100-FT (**61.416**) |

##### Target ID-100 — cumulative log-return

| Horizon | Context 1 MAE | Context 21 MAE | Context 1 RMSE | Context 21 RMSE |
|---|---|---|---|---|
| H1 | Zero-Return (**0.021256**) | Zero-Return (**0.021256**) | Zero-Return (**0.033836**) | Zero-Return (**0.033836**) |
| H21 | US100-FT (**0.100720**) | Zero-Return (0.100925) | US200-FT (**0.148825**) | Zero-Return (0.149434) |
| H63 | Zero-Return (**0.174471**) | Zero-Return (**0.174471**) | Zero-Return (**0.247934**) | Zero-Return (**0.247934**) |
| H100 | US200-FT (**0.221838**) | Random (0.222063) | Zero-Return (0.311677) | US200-FT (**0.311517**) |

##### Target ID-100 — harga saham

| Horizon | Context 1 MAE | Context 21 MAE | Context 1 RMSE | Context 21 RMSE |
|---|---|---|---|---|
| H1 | Zero-Return (**38.464**) | Zero-Return (**38.464**) | Zero-Return (**105.335**) | Zero-Return (**105.335**) |
| H21 | US200-FT (**177.373**) | US100-FT (178.291) | US200-FT (**443.265**) | ID100-LP (443.990) |
| H63 | US200-FT (**310.550**) | Random (311.335) | US200-FT (**707.106**) | Zero-Return (709.877) |
| H100 | US100-FT (384.807) | Random (**379.695**) | US100-FT (**852.966**) | Zero-Return (854.732) |

## Eksperimen label fraction (context 21)

Eksperimen ini memakai fraction 0.5, 0.25, dan 0.1 pada **data train saja**. Setiap target tetap memakai 100 saham; validation dan test tidak dikurangi. Hasil fraction 1.0 dan Zero-Return ada pada tabel utama di atas. Sweep ini menambahkan 21 run untuk ID-100 dan 15 run untuk US-100; Zero-Return tidak dijalankan ulang.

Pada tabel agregat, nilai terbaik dibold untuk setiap fraction dan metrik. Pada tabel horizon, nilai terbaik dibold untuk setiap kombinasi fraction, horizon, dan metrik.

### Target downstream US-100

#### Metrik test agregat cumulative log-return dan harga

| Fraction | Skenario | Train origins | Return MAE | Return RMSE | Price MAE (USD/saham) | Price RMSE (USD/saham) |
|---:|---|---:|---:|---:|---:|---:|
| 0.5 | US100-LP | 915 | 0.105441 | **0.150332** | 22.3777 | 43.3768 |
| 0.5 | US100-FT | 915 | 0.105680 | 0.150831 | **22.3367** | **43.3406** |
| 0.5 | US200-LP | 915 | 0.106320 | 0.151425 | 22.4975 | 43.5970 |
| 0.5 | US200-FT | 915 | **0.105357** | 0.150386 | 22.3430 | 43.4093 |
| 0.5 | Random Initialization | 915 | 0.105476 | 0.150581 | 22.3571 | 43.3698 |
| 0.25 | US100-LP | 458 | 0.105608 | 0.150674 | 22.3396 | 43.3600 |
| 0.25 | US100-FT | 458 | **0.105429** | **0.150450** | **22.3086** | **43.2758** |
| 0.25 | US200-LP | 458 | 0.106068 | 0.151156 | 22.4289 | 43.5288 |
| 0.25 | US200-FT | 458 | 0.105661 | 0.150788 | 22.3576 | 43.4378 |
| 0.25 | Random Initialization | 458 | 0.105506 | 0.150633 | 22.3520 | 43.3574 |
| 0.1 | US100-LP | 183 | 0.105827 | **0.150852** | 22.4046 | 43.5037 |
| 0.1 | US100-FT | 183 | 0.105828 | 0.150992 | 22.3892 | 43.4768 |
| 0.1 | US200-LP | 183 | 0.106800 | 0.152227 | 22.5132 | 43.6108 |
| 0.1 | US200-FT | 183 | 0.106224 | 0.151572 | 22.4226 | 43.5027 |
| 0.1 | Random Initialization | 183 | **0.105805** | 0.150997 | **22.3734** | **43.3653** |

#### Metrik test pada horizon terpilih

| Fraction | Skenario | Horizon | Return MAE | Return RMSE | Price MAE (USD/saham) | Price RMSE (USD/saham) |
|---:|---|---:|---:|---:|---:|---:|
| 0.5 | US100-LP | H1 | 0.017709 | 0.025262 | 3.703 | 7.113 |
| 0.5 | US100-FT | H1 | 0.016189 | 0.023869 | 3.317 | 6.535 |
| 0.5 | US200-LP | H1 | 0.019964 | 0.027510 | 4.129 | 7.759 |
| 0.5 | US200-FT | H1 | 0.017279 | 0.024799 | 3.548 | 6.861 |
| 0.5 | Random Initialization | H1 | **0.015438** | **0.023143** | **3.161** | **6.360** |
| 0.5 | US100-LP | H21 | 0.071996 | 0.098918 | 14.950 | 27.790 |
| 0.5 | US100-FT | H21 | **0.071849** | **0.098906** | **14.898** | 27.784 |
| 0.5 | US200-LP | H21 | 0.073035 | 0.099986 | 15.102 | **27.755** |
| 0.5 | US200-FT | H21 | 0.072296 | 0.099310 | 15.007 | 27.774 |
| 0.5 | Random Initialization | H21 | 0.072074 | 0.099146 | 14.954 | 27.765 |
| 0.5 | US100-LP | H63 | **0.125431** | **0.168329** | 26.564 | **48.356** |
| 0.5 | US100-FT | H63 | 0.126503 | 0.169831 | 26.609 | 48.561 |
| 0.5 | US200-LP | H63 | 0.125649 | 0.169322 | 26.553 | 48.552 |
| 0.5 | US200-FT | H63 | 0.125454 | 0.168980 | **26.529** | 48.487 |
| 0.5 | Random Initialization | H63 | 0.125549 | 0.168753 | 26.532 | 48.387 |
| 0.5 | US100-LP | H100 | 0.154065 | **0.208013** | 33.702 | 61.533 |
| 0.5 | US100-FT | H100 | 0.154664 | 0.208820 | 33.645 | **61.470** |
| 0.5 | US200-LP | H100 | 0.154395 | 0.208761 | 33.617 | 61.549 |
| 0.5 | US200-FT | H100 | **0.153958** | 0.208078 | **33.594** | 61.516 |
| 0.5 | Random Initialization | H100 | 0.154484 | 0.208568 | 33.796 | 61.819 |
| 0.25 | US100-LP | H1 | 0.016500 | 0.024257 | 3.362 | 6.594 |
| 0.25 | US100-FT | H1 | 0.015727 | 0.023460 | 3.193 | 6.367 |
| 0.25 | US200-LP | H1 | 0.018863 | 0.026473 | 3.942 | 7.595 |
| 0.25 | US200-FT | H1 | 0.017239 | 0.024822 | 3.536 | 6.842 |
| 0.25 | Random Initialization | H1 | **0.015166** | **0.023001** | **3.084** | **6.251** |
| 0.25 | US100-LP | H21 | 0.072119 | 0.099161 | 14.956 | 27.931 |
| 0.25 | US100-FT | H21 | **0.071892** | **0.098958** | **14.903** | 27.778 |
| 0.25 | US200-LP | H21 | 0.072958 | 0.099983 | 15.093 | **27.745** |
| 0.25 | US200-FT | H21 | 0.072361 | 0.099468 | 14.991 | 27.799 |
| 0.25 | Random Initialization | H21 | 0.072034 | 0.099092 | 14.940 | 27.750 |
| 0.25 | US100-LP | H63 | 0.125961 | 0.169075 | 26.562 | 48.494 |
| 0.25 | US100-FT | H63 | **0.125416** | **0.168459** | **26.490** | **48.253** |
| 0.25 | US200-LP | H63 | 0.125946 | 0.169742 | 26.507 | 48.506 |
| 0.25 | US200-FT | H63 | 0.125772 | 0.169365 | 26.543 | 48.530 |
| 0.25 | Random Initialization | H63 | 0.125488 | 0.168630 | 26.534 | 48.363 |
| 0.25 | US100-LP | H100 | 0.154224 | 0.208226 | 33.623 | 61.489 |
| 0.25 | US100-FT | H100 | 0.154262 | **0.208177** | 33.617 | **61.410** |
| 0.25 | US200-LP | H100 | **0.154173** | 0.208512 | **33.567** | 61.543 |
| 0.25 | US200-FT | H100 | 0.154181 | 0.208381 | 33.615 | 61.552 |
| 0.25 | Random Initialization | H100 | 0.154467 | 0.208512 | 33.794 | 61.803 |
| 0.1 | US100-LP | H1 | 0.016457 | 0.024373 | 3.328 | 6.532 |
| 0.1 | US100-FT | H1 | 0.015940 | 0.023783 | 3.233 | 6.411 |
| 0.1 | US200-LP | H1 | 0.019215 | 0.026829 | 3.978 | 7.555 |
| 0.1 | US200-FT | H1 | 0.017430 | 0.024933 | 3.568 | 6.871 |
| 0.1 | Random Initialization | H1 | **0.014987** | **0.022813** | **3.052** | **6.212** |
| 0.1 | US100-LP | H21 | 0.072915 | 0.099976 | 15.116 | 28.176 |
| 0.1 | US100-FT | H21 | 0.072786 | 0.099929 | 15.079 | 28.109 |
| 0.1 | US200-LP | H21 | 0.073587 | 0.100815 | 15.168 | 27.995 |
| 0.1 | US200-FT | H21 | 0.072620 | 0.099827 | 15.041 | 27.943 |
| 0.1 | Random Initialization | H21 | **0.072456** | **0.099628** | **14.970** | **27.850** |
| 0.1 | US100-LP | H63 | **0.125650** | **0.168641** | 26.557 | 48.485 |
| 0.1 | US100-FT | H63 | 0.125859 | 0.169094 | 26.567 | 48.479 |
| 0.1 | US200-LP | H63 | 0.126134 | 0.169979 | **26.499** | 48.493 |
| 0.1 | US200-FT | H63 | 0.126141 | 0.169819 | 26.560 | 48.456 |
| 0.1 | Random Initialization | H63 | 0.125761 | 0.168824 | 26.537 | **48.303** |
| 0.1 | US100-LP | H100 | 0.155418 | 0.209588 | 33.813 | 61.757 |
| 0.1 | US100-FT | H100 | 0.155274 | 0.209506 | **33.784** | 61.716 |
| 0.1 | US200-LP | H100 | 0.157205 | 0.212156 | 33.940 | 62.007 |
| 0.1 | US200-FT | H100 | 0.156184 | 0.210809 | 33.827 | 61.752 |
| 0.1 | Random Initialization | H100 | **0.155238** | **0.209383** | 33.790 | **61.655** |

### Target downstream ID-100

#### Metrik test agregat cumulative log-return dan harga

| Fraction | Skenario | Train origins | Return MAE | Return RMSE | Price MAE (IDR/saham) | Price RMSE (IDR/saham) |
|---:|---|---:|---:|---:|---:|---:|
| 0.5 | ID100-LP | 907 | 0.155435 | 0.230707 | 278.1117 | 669.9635 |
| 0.5 | ID100-FT | 907 | 0.153680 | 0.229062 | 273.9622 | 660.4068 |
| 0.5 | US100-LP | 907 | **0.149305** | **0.225544** | 263.9205 | **641.7260** |
| 0.5 | US100-FT | 907 | 0.149502 | 0.226005 | 264.0313 | 642.7564 |
| 0.5 | US200-LP | 907 | 0.152901 | 0.227642 | 273.6043 | 657.8589 |
| 0.5 | US200-FT | 907 | 0.151450 | 0.226584 | 270.3386 | 651.8573 |
| 0.5 | Random Initialization | 907 | 0.150819 | 0.231099 | **263.3821** | 649.7996 |
| 0.25 | ID100-LP | 454 | 0.152854 | 0.228372 | 272.1881 | 657.7262 |
| 0.25 | ID100-FT | 454 | 0.151463 | 0.227106 | 268.9953 | 650.7355 |
| 0.25 | US100-LP | 454 | 0.149187 | 0.225001 | 264.0619 | 640.8165 |
| 0.25 | US100-FT | 454 | 0.148916 | 0.224814 | 263.4360 | 639.7041 |
| 0.25 | US200-LP | 454 | 0.151882 | 0.227157 | 270.8106 | 652.8323 |
| 0.25 | US200-FT | 454 | 0.151590 | 0.227240 | 270.2669 | 652.9620 |
| 0.25 | Random Initialization | 454 | **0.148346** | **0.224652** | **261.6888** | **637.4009** |
| 0.1 | ID100-LP | 182 | 0.156319 | 0.231278 | 280.3893 | 674.9127 |
| 0.1 | ID100-FT | 182 | 0.153997 | 0.229078 | 274.9252 | 662.2283 |
| 0.1 | US100-LP | 182 | 0.150025 | 0.225205 | 266.5444 | 644.6648 |
| 0.1 | US100-FT | 182 | 0.149600 | 0.224956 | 265.5504 | 642.9474 |
| 0.1 | US200-LP | 182 | 0.153857 | 0.228158 | 276.0803 | 665.5030 |
| 0.1 | US200-FT | 182 | 0.151915 | 0.226708 | 271.6157 | 656.0495 |
| 0.1 | Random Initialization | 182 | **0.148588** | **0.224437** | **262.8196** | **638.4141** |

#### Metrik test pada horizon terpilih

| Fraction | Skenario | Horizon | Return MAE | Return RMSE | Price MAE (IDR/saham) | Price RMSE (IDR/saham) |
|---:|---|---:|---:|---:|---:|---:|
| 0.5 | ID100-LP | H1 | 0.033510 | 0.045919 | 64.571 | 161.054 |
| 0.5 | ID100-FT | H1 | 0.033312 | 0.045268 | 64.532 | 159.505 |
| 0.5 | US100-LP | H1 | 0.025009 | 0.036561 | 46.396 | 119.086 |
| 0.5 | US100-FT | H1 | 0.022976 | 0.034963 | 41.520 | 109.542 |
| 0.5 | US200-LP | H1 | 0.030437 | 0.042689 | 59.441 | 150.573 |
| 0.5 | US200-FT | H1 | 0.026376 | 0.038154 | 50.383 | 129.798 |
| 0.5 | Random Initialization | H1 | **0.022049** | **0.034451** | **39.536** | **106.570** |
| 0.5 | ID100-LP | H21 | 0.101959 | 0.150268 | 179.137 | **444.052** |
| 0.5 | ID100-FT | H21 | 0.101591 | 0.150063 | 178.598 | 445.036 |
| 0.5 | US100-LP | H21 | 0.101275 | 0.150217 | 178.778 | 448.490 |
| 0.5 | US100-FT | H21 | **0.100973** | **0.149758** | **178.127** | 447.048 |
| 0.5 | US200-LP | H21 | 0.103738 | 0.152803 | 186.498 | 468.383 |
| 0.5 | US200-FT | H21 | 0.102344 | 0.151519 | 182.414 | 458.726 |
| 0.5 | Random Initialization | H21 | 0.101145 | 0.150467 | 178.739 | 449.166 |
| 0.5 | ID100-LP | H63 | 0.185893 | 0.259435 | 331.476 | 757.135 |
| 0.5 | ID100-FT | H63 | 0.182717 | 0.256240 | 325.326 | 743.805 |
| 0.5 | US100-LP | H63 | 0.176845 | 0.251429 | 313.751 | 718.935 |
| 0.5 | US100-FT | H63 | 0.177310 | 0.252305 | 314.120 | 720.518 |
| 0.5 | US200-LP | H63 | 0.179039 | 0.252253 | 320.172 | 725.194 |
| 0.5 | US200-FT | H63 | **0.175975** | **0.249571** | **313.609** | **715.481** |
| 0.5 | Random Initialization | H63 | 0.179368 | 0.259020 | 314.904 | 732.361 |
| 0.5 | ID100-LP | H100 | 0.233715 | 0.322276 | 412.025 | 908.173 |
| 0.5 | ID100-FT | H100 | 0.230267 | 0.319315 | 404.468 | 890.555 |
| 0.5 | US100-LP | H100 | 0.221652 | 0.311943 | 385.004 | 852.794 |
| 0.5 | US100-FT | H100 | 0.221686 | 0.312972 | 382.693 | 852.841 |
| 0.5 | US200-LP | H100 | 0.220466 | 0.309883 | 386.614 | 856.900 |
| 0.5 | US200-FT | H100 | **0.219681** | **0.309508** | 383.540 | **850.177** |
| 0.5 | Random Initialization | H100 | 0.224629 | 0.321896 | **380.719** | 862.831 |
| 0.25 | ID100-LP | H1 | 0.032244 | 0.044317 | 61.711 | 152.141 |
| 0.25 | ID100-FT | H1 | 0.030939 | 0.042806 | 58.510 | 143.931 |
| 0.25 | US100-LP | H1 | 0.027734 | 0.039556 | 51.412 | 128.022 |
| 0.25 | US100-FT | H1 | 0.026523 | 0.038234 | 49.232 | 123.322 |
| 0.25 | US200-LP | H1 | 0.027199 | 0.038913 | 52.440 | 134.869 |
| 0.25 | US200-FT | H1 | 0.023988 | 0.035860 | 44.630 | 117.281 |
| 0.25 | Random Initialization | H1 | **0.023269** | **0.035362** | **41.649** | **110.112** |
| 0.25 | ID100-LP | H21 | **0.101487** | **0.150121** | **178.145** | **443.001** |
| 0.25 | ID100-FT | H21 | 0.101492 | 0.150295 | 178.542 | 446.243 |
| 0.25 | US100-LP | H21 | 0.101895 | 0.150720 | 180.364 | 452.615 |
| 0.25 | US100-FT | H21 | 0.101537 | 0.150213 | 179.553 | 450.498 |
| 0.25 | US200-LP | H21 | 0.103080 | 0.151914 | 184.858 | 463.136 |
| 0.25 | US200-FT | H21 | 0.102175 | 0.151195 | 181.948 | 456.764 |
| 0.25 | Random Initialization | H21 | 0.101502 | 0.150720 | 178.220 | 448.361 |
| 0.25 | ID100-LP | H63 | 0.182079 | 0.256085 | 323.876 | 743.139 |
| 0.25 | ID100-FT | H63 | 0.179260 | 0.253523 | 318.330 | 732.670 |
| 0.25 | US100-LP | H63 | 0.175786 | 0.250163 | 312.685 | 718.471 |
| 0.25 | US100-FT | H63 | 0.175545 | 0.249545 | 312.399 | 715.874 |
| 0.25 | US200-LP | H63 | 0.179379 | 0.252450 | 320.703 | 722.274 |
| 0.25 | US200-FT | H63 | 0.177173 | 0.250731 | 315.716 | 717.628 |
| 0.25 | Random Initialization | H63 | **0.174164** | **0.248856** | **308.718** | **708.426** |
| 0.25 | ID100-LP | H100 | 0.227645 | 0.317797 | 396.781 | 881.270 |
| 0.25 | ID100-FT | H100 | 0.226069 | 0.316465 | 393.472 | 873.591 |
| 0.25 | US100-LP | H100 | **0.220527** | 0.311550 | **381.057** | 848.679 |
| 0.25 | US100-FT | H100 | 0.220749 | 0.311462 | 381.778 | **848.502** |
| 0.25 | US200-LP | H100 | 0.221014 | **0.310558** | 386.189 | 853.759 |
| 0.25 | US200-FT | H100 | 0.222101 | 0.312148 | 388.047 | 858.526 |
| 0.25 | Random Initialization | H100 | 0.221018 | 0.311492 | 382.668 | 849.062 |
| 0.1 | ID100-LP | H1 | 0.034180 | 0.046633 | 64.931 | 160.360 |
| 0.1 | ID100-FT | H1 | 0.033483 | 0.045521 | 63.640 | 155.969 |
| 0.1 | US100-LP | H1 | 0.031596 | 0.043293 | 61.807 | 151.143 |
| 0.1 | US100-FT | H1 | 0.029487 | 0.040958 | 56.456 | 137.722 |
| 0.1 | US200-LP | H1 | 0.035351 | 0.048206 | 70.424 | 178.525 |
| 0.1 | US200-FT | H1 | 0.030483 | 0.042508 | 60.836 | 159.116 |
| 0.1 | Random Initialization | H1 | **0.023467** | **0.035418** | **41.470** | **109.743** |
| 0.1 | ID100-LP | H21 | 0.101852 | 0.149798 | 178.801 | **442.151** |
| 0.1 | ID100-FT | H21 | 0.101521 | **0.149640** | 178.263 | 442.651 |
| 0.1 | US100-LP | H21 | 0.102601 | 0.151115 | 182.158 | 456.066 |
| 0.1 | US100-FT | H21 | 0.102705 | 0.150767 | 183.272 | 455.742 |
| 0.1 | US200-LP | H21 | 0.106777 | 0.155414 | 194.330 | 481.841 |
| 0.1 | US200-FT | H21 | 0.104418 | 0.153109 | 188.289 | 469.128 |
| 0.1 | Random Initialization | H21 | **0.101124** | 0.149925 | **178.016** | 445.833 |
| 0.1 | ID100-LP | H63 | 0.187702 | 0.260624 | 335.436 | 767.180 |
| 0.1 | ID100-FT | H63 | 0.184594 | 0.257522 | 329.115 | 751.354 |
| 0.1 | US100-LP | H63 | 0.176728 | 0.250628 | 316.014 | 726.284 |
| 0.1 | US100-FT | H63 | 0.176130 | 0.250381 | 314.142 | 723.123 |
| 0.1 | US200-LP | H63 | 0.179953 | 0.252564 | 322.999 | 729.518 |
| 0.1 | US200-FT | H63 | 0.176393 | 0.249148 | 314.935 | 715.431 |
| 0.1 | Random Initialization | H63 | **0.174351** | **0.248569** | **310.149** | **709.167** |
| 0.1 | ID100-LP | H100 | 0.234202 | 0.322130 | 412.842 | 907.030 |
| 0.1 | ID100-FT | H100 | 0.229928 | 0.318589 | 403.339 | 886.130 |
| 0.1 | US100-LP | H100 | 0.222173 | 0.311489 | 388.137 | 855.179 |
| 0.1 | US100-FT | H100 | 0.221046 | 0.310928 | **383.329** | **848.531** |
| 0.1 | US200-LP | H100 | 0.220286 | 0.307977 | 389.690 | 862.236 |
| 0.1 | US200-FT | H100 | **0.219246** | **0.307584** | 385.747 | 853.452 |
| 0.1 | Random Initialization | H100 | 0.222628 | 0.311753 | 388.912 | 856.416 |

## Catatan pembacaan

- Pada hasil utama context 21 untuk target US-100 dengan label fraction 1.0,
  US100-FT memiliki
  error agregat terendah, tetapi
  Zero-Return lebih baik pada H1. Perbedaan US100-FT dan US100-LP secara total
  kecil. Transfer JEPA-ID-100 ke US-100 juga telah dijalankan: full fine-tuning
  lebih baik daripada frozen probe secara agregat, tetapi keduanya belum
  mengalahkan US100-FT. ID100-FT memiliki MAE dan RMSE harga terendah pada H63;
  US200-LP unggul pada MAE harga H100 dan RMSE harga H21.
- Pada hasil utama context 21 untuk target ID-100 dengan label fraction 1.0,
  Zero-Return
  memiliki error cumulative log-return total terendah. Beberapa model terlatih
  mengungguli baseline pada horizon tertentu, tetapi belum ada satu metode
  yang unggul di seluruh horizon dan metrik.
- Pada perbandingan origin test yang sama, context 1 dan 21 bergantian unggul
  bergantung pada target, skenario, dan metrik. Untuk target US-100, context 1
  sedikit menurunkan return MAE/RMSE terbaik; untuk target ID-100, Zero-Return
  tetap terbaik pada return agregat dan nilainya sama untuk kedua context.
  Jangan menyimpulkan satu context selalu lebih baik.
- Harga IDR dan USD tidak dibandingkan lintas pasar. Untuk perbandingan model,
  cumulative log-return lebih sesuai karena tidak bergantung pada skala harga
  saham.
- Semua hasil memakai satu seed (42) dan satu run per konfigurasi; selisih
  kecil belum menunjukkan signifikansi statistik. Sweep label fraction juga
  tidak menunjukkan pola error yang monoton saat jumlah origin train dikurangi.
  Grafik performa H1-H100 belum disertakan.
- Dataset hasil dan checkpoint berada di `artifacts/results/` dan
  `artifacts/checkpoints/` dan tidak dilacak Git; nilai di tabel ini merupakan
  snapshot hasil eksperimen pada tanggal di atas.

## Kesimpulan keseluruhan

### Eksperimen utama: label fraction 1.0

- **Target US-100, context 21:** US100-FT menghasilkan error agregat terendah pada
  cumulative log-return (MAE 0.105461; RMSE 0.150510) dan harga
  (MAE USD 22.3262; RMSE USD 43.2929). Keunggulannya atas US100-LP kecil.
  Transfer JEPA-ID-100 menghasilkan return MAE/RMSE 0.107070/0.152304 untuk
  LP dan 0.106136/0.151101 untuk FT; FT lebih baik dari LP, tetapi belum
  mengungguli US100-FT secara agregat. Zero-Return tetap terbaik pada H1.
  ID100-FT terbaik pada MAE dan RMSE harga H63, sementara US200-LP unggul pada
  beberapa metrik harga horizon lain, tetapi tidak secara agregat.
- **Target ID-100, context 21:** Zero-Return menghasilkan MAE/RMSE cumulative log-return
  agregat terendah (0.148256/0.223721). Random Initialization memiliki MAE
  harga terendah (IDR 262.1517), sedangkan Zero-Return memiliki RMSE harga
  terendah (IDR 638.3866). Di antara backbone pretrained, US100-FT memiliki
  error return agregat terendah, tetapi tidak mengalahkan Zero-Return secara
  agregat.
- Hasil utama menunjukkan manfaat pretraining bergantung pada target dan
  metrik. Tidak ada satu metode yang unggul pada semua pasar, horizon, dan
  metrik.

### Perbandingan context 1 dengan context 21

Perbandingan matched-origin menunjukkan perbedaan kecil dan tidak konsisten
antar target. Pada US-100, context 1 dengan US200-LP memiliki return
MAE/RMSE terendah (0.105331/0.150142), sedikit di bawah hasil terbaik context
21 dengan US100-FT (0.105461/0.150510). Pada ID-100, Zero-Return tetap
menghasilkan return MAE/RMSE terendah dan identik pada kedua context.
Perbandingan ini hanya menyamakan tanggal test; jumlah origin train/validation
dan proses pelatihan tidak disamakan.

### Eksperimen pendukung: label fraction

Sweep mencakup 21 run untuk target ID-100 dan 15 run untuk US-100. Target
downstream tetap 100 saham; yang dikurangi hanya jumlah forecast origin train.
Jumlah origin berubah dari 1.813 menjadi 907, 454, dan 182 untuk ID-100, serta
dari 1.830 menjadi 915, 458, dan 183 untuk US-100 pada fraction 1.0, 0.5, 0.25,
dan 0.1. Validation dan test tetap menggunakan seluruh datanya. Zero-Return
tidak dilatih ulang karena tidak bergantung pada label fraction.

Tabel berikut merangkum skenario dengan error agregat terendah untuk setiap
target dan fraction. Untuk fraction di bawah 1.0, Zero-Return adalah baseline
tetap yang digunakan kembali.

| Target | Fraction | Return MAE terbaik | Return RMSE terbaik | Price MAE terbaik | Price RMSE terbaik |
|---|---:|---|---|---|---|
| US-100 | 1.0 | US100-FT (0.105461) | US100-FT (0.150510) | US100-FT (USD 22.3262) | US100-FT (USD 43.2929) |
| US-100 | 0.5 | US200-FT (0.105357) | US100-LP (0.150332) | US100-FT (USD 22.3367) | US100-FT (USD 43.3406) |
| US-100 | 0.25 | US100-FT (0.105429) | US100-FT (0.150450) | US100-FT (USD 22.3086) | US100-FT (USD 43.2758) |
| US-100 | 0.1 | Random Initialization (0.105805) | US100-LP (0.150852) | Random Initialization (USD 22.3734) | Random Initialization (USD 43.3653) |
| ID-100 | 1.0 | Zero-Return (0.148256) | Zero-Return (0.223721) | Random Initialization (IDR 262.1517) | Zero-Return (IDR 638.3866) |
| ID-100 | 0.5 | Zero-Return (0.148256) | Zero-Return (0.223721) | Random Initialization (IDR 263.3821) | Zero-Return (IDR 638.3866) |
| ID-100 | 0.25 | Zero-Return (0.148256) | Zero-Return (0.223721) | Random Initialization (IDR 261.6888) | Random Initialization (IDR 637.4009) |
| ID-100 | 0.1 | Zero-Return (0.148256) | Zero-Return (0.223721) | Random Initialization (IDR 262.8196) | Zero-Return (IDR 638.3866) |

- Hasil label fraction tidak membentuk pola bahwa error selalu meningkat
  ketika data train dikurangi. Pada US-100, fraction 0.25 dengan US100-FT
  sedikit mengungguli fraction 1.0 pada keempat metrik agregat; pada fraction
  0.1, hasil terbaik berbeda menurut metrik. Pada ID-100, Zero-Return tetap
  terbaik untuk return agregat di semua fraction, sementara Random
  Initialization kompetitif pada metrik harga dan menjadi yang terbaik pada
  fraction 0.25.
- Kemenangan pada beberapa nilai fraction tidak membuktikan bahwa data lebih
  sedikit lebih baik. Perbedaan dapat dipengaruhi subset origin yang terpilih
  dan variasi training; hasil ini masih bersifat eksploratif.

### Batas interpretasi dan cakupan

- Seluruh perbandingan memakai satu seed (42) dan satu run per konfigurasi.
  Belum ada pengulangan beberapa seed, confidence interval, atau uji
  signifikansi; selisih kecil tidak boleh dianggap sebagai keunggulan yang
  pasti.
- Kesimpulan hanya berlaku untuk context length 1 dan 21, target downstream
  ID-100 dan US-100, serta backbone/metode yang tercantum di tabel. Target
  downstream US-200 belum dievaluasi. Fraction di bawah 1.0 untuk transfer
  JEPA-ID-100 ke target US-100 juga belum dievaluasi dalam hasil ini.
- MAE/RMSE harga adalah error harga per saham dalam mata uang pasar, bukan
  profitabilitas portofolio; nilai USD dan IDR tidak dibandingkan langsung.
  Cumulative log-return lebih sesuai untuk perbandingan lintas pasar.
- Checkpoint dipilih memakai validation masked MSE, sedangkan angka di tabel
  adalah hasil test. Karena itu tabel ini merangkum performa pada split test
  yang ditetapkan, bukan hasil tuning berdasarkan test.
