# JEPA Saham: Kode dan Artefak Penelitian

Panduan pengumpulan kode, data, checkpoint, dan hasil penelitian ada di
[`docs/PANDUAN_ARTIFAK.md`](docs/PANDUAN_ARTIFAK.md). Kode eksperimen berada di
`src/`, `scripts/`, `configs/`, dan notebook Kaggle di `notebooks/`.
Direktori `outputs/` berisi dokumen dan visual hasil olahan lokal sehingga
dikumpulkan sebagai artefak terpisah.

Repositori penelitian untuk pretraining JEPA pada saham AS dan Indonesia, lalu
mengevaluasi representasinya pada forecasting saham Indonesia dan AS. Implementasi
referensi Mahns disertakan di `third_party/equities-jepa` beserta lisensinya;
dataset dari repositori upstream tidak disalin.

## Keputusan metodologi yang sudah ditetapkan

### Sumber dan periode data

- Sumber OHLCV: Yahoo Finance melalui `yfinance`.
- Periode yang masuk ke model dimulai **2015-01-02**; tidak menggunakan data
  pra-2015 sebagai observasi train.
- Unduh OHLCV mulai **2014-06-02** hanya untuk warm-up fitur dengan lookback
  126 sesi. Data pra-2015 dibuang sebelum tensor model dibuat.
- Akhir periode yang direncanakan: **2026-11-30**.
- Gunakan `auto_adjust=False` dan `actions=True` secara eksplisit. Gunakan
  kolom OHLC/`Close` split-adjusted dari Yahoo; jangan gunakan `Adj Close` untuk
  fitur atau target karena kolom tersebut juga menyesuaikan dividen. Tidak
  perlu menghitung penyesuaian split atau dividen secara manual. Simpan
  parameter dan waktu pengunduhan sebagai metadata.
- Paper Mahns juga tidak memasukkan dividen dan menggunakan harga yang
  disesuaikan terhadap split. Yahoo menjadi sumber data yang berbeda, jadi
  perlakuan dividennya selaras, tetapi faktor penyesuaiannya tidak dijamin
  identik dengan data point-in-time dari paper.
- Pemeringkatan ADV untuk fixed universe menggunakan periode train saja,
  **2015-01-02 sampai 2022-09-29**.

### Pembagian data

| Split | Periode | Penggunaan |
|---|---|---|
| Train | 2015-01-02 – 2022-09-29 | Statistik normalisasi; JEPA pretraining; training downstream |
| Validation | 2022-09-30 – 2024-03-26 | Pemilihan checkpoint dan tuning downstream |
| Test | 2024-03-27 – 2026-11-30 | Evaluasi akhir downstream saja |

Batas tanggal tersebut inklusif pada konfigurasi penelitian. Saat membuat
manifest, konversikan tanggal menjadi indeks dengan batas akhir eksklusif.
Data validation dan test tidak digunakan untuk JEPA pretraining. Contoh
downstream dan target H1–H100 tidak boleh melintasi batas split.

### Eksperimen

- Pretraining terpisah: `JEPA-US-100`, `JEPA-ID-100`, dan `JEPA-US-200`.
- Downstream: ID-100, US-100, dan US-200; masing-masing diuji dengan context
  length **21 hari** dan **1 hari**.
- Target downstream: cumulative log-return H1–H100. Harga prediksi
  direkonstruksi dari return dan harga `Close` pada origin, lalu dilaporkan
  dalam mata uang pasar dataset: IDR untuk Indonesia dan USD untuk AS.
- Pembanding: frozen-backbone probing, full fine-tuning, random initialization,
  dan zero-return baseline.

## Isi repository dan setup laptop GPU

Repository ini menyertakan tiga dataset Zarr final yang diperlukan: ID-100,
US-100, dan US-200, beserta manifest, ticker, nama fitur, dan statistik
normalisasinya di `data/processed/ipo_before_2015/`. Data OHLCV mentah,
intermediate, log, dan hasil eksperimen disimpan lokal. Tiga checkpoint
`epoch_200.pt` saat ini masih terlacak Git karena digunakan oleh alur
reproduksi yang ada. Lihat panduan artefak sebelum mengubah lokasi data atau
checkpoint agar notebook dan runner tetap dapat dijalankan.
Repository disiapkan untuk penggunaan privat bersama kolaborator; jangan
mendistribusikan ulang dataset di luar izin yang dimiliki.

Gunakan Python 3.12 dan PowerShell pada Windows. Setelah clone repository:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install PyTorch build yang sesuai dengan GPU/CUDA laptop melalui
[selector resmi PyTorch](https://pytorch.org/get-started/locally/), lalu
jalankan perintah instalasi PyTorch yang diberikan selector. Setelah itu,
install dependency proyek dan package lokal:

```powershell
python -m pip install -r requirements.txt
python -m pip install -e .
```

Pastikan instalasi PyTorch melihat GPU dan GPU mendukung bfloat16:

```powershell
python -c "import torch; print('torch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'tidak tersedia'); print('bfloat16:', torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)"
```

Tidak perlu mengunduh atau membangun ulang dataset untuk menjalankan eksperimen.
Periksa instalasi, ketiga dataset pretraining, dan dataset downstream:

```powershell
python -m pytest -q
python scripts\pretrain.py --config configs\pretrain\pretrain_id_100.yaml --preflight
python scripts\pretrain.py --config configs\pretrain\pretrain_us_100.yaml --preflight
python scripts\pretrain.py --config configs\pretrain\pretrain_us_200.yaml --preflight
python scripts\run_downstream.py --config configs\downstream\forecast_id.yaml --preflight
python scripts\run_downstream.py --config configs\downstream\forecast_us_100.yaml --preflight
python scripts\run_downstream.py --config configs\downstream\forecast_us_200.yaml --preflight
python scripts\pretrain.py --config configs\pretrain\pretrain_id_100.yaml --smoke
python scripts\run_downstream.py --config configs\downstream\forecast_id.yaml --smoke
python scripts\run_downstream.py --config configs\downstream\forecast_us_100.yaml --smoke
python scripts\run_downstream.py --config configs\downstream\forecast_us_200.yaml --smoke
```

Setelah preflight lulus dan GPU mendukung bfloat16, jalankan pretraining penuh.
Perintah tanpa `--preflight` atau `--smoke` memulai training 200 epoch. Jika
terhenti, tambahkan `--resume` untuk melanjutkan dari `latest.pt`. Output
training penuh tetap tampil di terminal dan otomatis disimpan sebagai log
gabungan stdout/stderr di `artifacts/logs/`, dengan nama berdasarkan config dan
waktu mulai run. Log tetap dibuat jika training gagal.

```powershell
python scripts\pretrain.py --config configs\pretrain\pretrain_id_100.yaml
python scripts\pretrain.py --config configs\pretrain\pretrain_us_100.yaml
python scripts\pretrain.py --config configs\pretrain\pretrain_us_200.yaml
```

Pretraining menghasilkan snapshot `epoch_200.pt` di direktori checkpoint
masing-masing konfigurasi. Setelah ketiga snapshot tersedia, jalankan matriks
downstream untuk setiap universe (dua context length, tiga backbone, tiga
metode supervised, semua label fraction yang dikonfigurasi, ditambah
zero-return baseline):

```powershell
python scripts\run_downstream.py --config configs\downstream\forecast_id.yaml --run --device cuda --backbone all --method all
python scripts\run_downstream.py --config configs\downstream\forecast_us_100.yaml --run --device cuda --backbone all --method all
python scripts\run_downstream.py --config configs\downstream\forecast_us_200.yaml --run --device cuda --backbone all --method all
```

Matriks penuh berisi 74 run per universe (222 untuk ketiganya). Untuk
menjalankan satu eksperimen dahulu, tentukan konfigurasi universe, context,
backbone, method, dan label fraction, misalnya:

```powershell
python scripts\run_downstream.py --config configs\downstream\forecast_id.yaml --run --context 21 --backbone jepa_id_100 --method frozen_backbone_probe --label-fraction 1.0 --device cuda
```

Hasil downstream disimpan terpisah di
`artifacts/results/downstream/{id_100,us_100,us_200}/`. Setiap run menyimpan
MAE/RMSE cumulative log-return dan harga dalam mata uang pasar untuk split
train, validation, dan test, baik agregat semua horizon maupun per horizon.
`split_total_metrics.csv` dan `split_price_total_metrics.csv` berisi agregat
semua split; `split_metrics.csv` dan `split_price_metrics.csv` berisi hasil per
horizon dan split. File lama `total_metrics.csv`, `price_total_metrics.csv`,
`metrics.csv`, dan `price_metrics.csv` tetap berisi hasil test. Prediksi mentah
hanya disimpan untuk test di `predictions.npz`; `history.csv` mencatat loss
train/validation per epoch. Training juga mencetak MSE train/validation sesudah
setiap epoch; setelah itu terminal menampilkan metrik cumulative log-return
untuk split train, validation, dan test, termasuk matriks horizon pilihan.
Run metadata dan konfigurasi efektif juga disimpan. Output bersifat lokal dan
diabaikan Git.

### Downstream baru — prediksi volatilitas 21 hari ID-100

Eksperimen volatilitas memakai dataset processed ID-100 dan checkpoint JEPA
yang sama seperti downstream return; dataset Zarr baru tidak perlu dibuat.
Target dibentuk saat runtime dari harga Close: sample standard deviation
(`ddof=1`) dari 21 return harian berikutnya. Baseline persistence memakai
sample standard deviation dari 21 return terakhir pada tanggal prediksi.
Keduanya tidak diannualisasi, dan label/riwayat baseline dijaga tetap di dalam
split. JEPA dilatih pada `log(volatility + epsilon)`; MAE/RMSE dan file prediksi
dilaporkan kembali dalam skala volatilitas harian.

Preflight memeriksa dataset serta checkpoint ketiga backbone:

```powershell
python scripts\run_volatility_downstream.py --config configs\downstream\volatility_id_100.yaml --preflight
```

Jalankan smoke test CPU sebelum eksperimen penuh:

```powershell
python scripts\run_volatility_downstream.py --config configs\downstream\volatility_id_100.yaml --smoke
```

Matriks penuh menjalankan LP/FT untuk tiga backbone, satu Random Initialization,
dan baseline volatilitas historis (delapan konfigurasi evaluasi; tujuh training
run):

```powershell
python scripts\run_volatility_downstream.py --config configs\downstream\volatility_id_100.yaml --run --device cuda --backbone all --method all
```

Hasil disimpan terpisah di
`artifacts/results/downstream/volatility/id_100/<run_name>/`, dengan
`best.pt` dan `history.csv` untuk run terlatih, metrik MAE/RMSE per split,
`predictions.npz`, `experiment_config.yaml`, dan `metadata.json`. Setiap run
JEPA juga melaporkan baseline persistence pada tanggal/saham yang sama.

#### Menjalankan di Kaggle dan mengunduh ZIP hasil

Clone repository memakai alur GitHub PAT yang sudah digunakan sebelumnya;
simpan PAT sebagai Kaggle Secret, jangan tulis atau tampilkan token di cell.
Tambahkan sebagai Kaggle Input dataset yang berisi direktori processed
`data/processed/ipo_before_2015/id_100/` dan tiga checkpoint
`artifacts/checkpoints/{id_100,us_100,us_200}/epoch_200.pt`. Setelah repo dan
input tersedia, sesuaikan `input_root` dengan mount Kaggle Input:

```python
from pathlib import Path
import yaml

repo = Path("/kaggle/working/jepa-stock-returns")
input_root = Path("/kaggle/input/your-volatility-input")  # sesuaikan dengan dataset Kaggle

config_path = repo / "configs" / "downstream" / "volatility_id_100.yaml"
with config_path.open(encoding="utf-8") as file:
    config = yaml.safe_load(file)

config["data"]["zarr_path"] = str(
    input_root / "data" / "processed" / "ipo_before_2015" / "id_100" / "features.zarr"
)
for backbone in ("id_100", "us_100", "us_200"):
    config["pretraining"]["checkpoints"][f"jepa_{backbone}"] = str(
        input_root / "artifacts" / "checkpoints" / backbone / "epoch_200.pt"
    )
config["output"]["directory"] = str(
    repo / "artifacts" / "results" / "downstream" / "volatility" / "id_100"
)
kaggle_config = Path("/kaggle/working/volatility_id_100_kaggle.yaml")
with kaggle_config.open("w", encoding="utf-8") as file:
    yaml.safe_dump(config, file, sort_keys=False)
print("Config:", kaggle_config)
```

Install dependency satu kali, lalu jalankan command berikut dari direktori repo
di terminal/notebook Kaggle:

```bash
cd /kaggle/working/jepa-stock-returns
python -m pip install -r requirements.txt
python -m pip install -e .
python scripts/run_volatility_downstream.py --config /kaggle/working/volatility_id_100_kaggle.yaml --preflight
python scripts/run_volatility_downstream.py --config /kaggle/working/volatility_id_100_kaggle.yaml --smoke
python scripts/run_volatility_downstream.py --config /kaggle/working/volatility_id_100_kaggle.yaml --run --device cuda --backbone all --method all
```

Setelah run selesai, buat ZIP agar satu file dapat diunduh dari Kaggle Output;
isi ZIP mempertahankan struktur `downstream/volatility/id_100/<run_name>/`:

```python
from pathlib import Path
import zipfile

results_root = repo / "artifacts" / "results"
archive_path = Path("/kaggle/working/id100_volatility21_results.zip")
with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
    for result_file in (results_root / "downstream" / "volatility" / "id_100").rglob("*"):
        if result_file.is_file():
            archive.write(result_file, result_file.relative_to(results_root))
print(f"ZIP siap di Kaggle Output: {archive_path}")
```

#### Multi-seed JEPA — cumulative log-return ID-100

Multi-seed ini khusus untuk target **cumulative log-return**, bukan volatilitas.
Runner mengulang Full Fine-Tuning untuk tiga backbone (JEPA-ID100, JEPA-US100,
JEPA-US200) dan Random Initialization, dengan context 21, label fraction 1.0,
dropout 0.1, dan seed baru 63 serta 73. Runner hanya merangkum seed 63 dan 73;
hasil seed 42 lama tidak dibaca, dilatih ulang, atau disalin oleh bundle.

Jalankan dari root repository di Kaggle:

```bash
python scripts/run_return_multiseed.py --device cuda --seeds 63 73
```

Output return disimpan terpisah di
`artifacts/results/downstream/id_100/return_id100_multiseed_<timestamp>/`,
dengan folder per seed serta ZIP baru di `/kaggle/working/`. Runner menolak
menimpa folder/ZIP yang sudah ada. Ringkasan melaporkan mean dan simpangan baku
MAE/RMSE per horizon dan kelompok volatilitas untuk seed 63 dan 73 saja. Seed 42
lama tidak dibaca, disalin, atau diubah; hasilnya dapat dibandingkan nanti
secara terpisah di VS Code.

#### XGBoost — volatilitas 21 hari ID-100

XGBoost adalah eksperimen **terpisah** dengan target volatilitas 21 hari ke
depan—bukan cumulative log-return. Fitur input hanya memakai riwayat sampai
akhir hari prediksi. Runner memakai split dan sampel valid yang sama dengan
pipeline volatilitas JEPA/persistence, memilih jumlah boosting round dari
validation RMSE, lalu mengevaluasi test satu kali.

Preflight dan run XGBoost:

```bash
python scripts/run_volatility_xgboost.py --config configs/downstream/volatility_id_100_xgboost.yaml --preflight
python scripts/run_volatility_xgboost.py --config configs/downstream/volatility_id_100_xgboost.yaml
```

Output XGBoost dan ZIP disimpan terpisah dari eksperimen return dan dari hasil
volatilitas sebelumnya. XGBoost memerlukan dependency `xgboost` yang tercantum
di `requirements.txt`.

#### XGBoost direct cumulative log-return — ID-100, tiga seed

Runner ini adalah baseline XGBoost per saham untuk target **cumulative
log-return** ID-100, bukan target volatilitas. Setiap baris hanya memakai
riwayat 21 hari saham yang diprediksi, validity flags, dan ticker one-hot;
karena tidak menerima panel seluruh saham seperti downstream forecaster,
runner ini bukan perbandingan input-matched. Untuk versi dengan informasi panel
yang sama, gunakan runner multi-output di bawah.

Preflight dan run penuh di Kaggle:

```bash
python scripts/run_return_xgboost.py --config configs/downstream/forecast_id_xgboost.yaml --preflight
python scripts/run_return_xgboost.py --config configs/downstream/forecast_id_xgboost.yaml --seeds 42 63 73
```

Sebelum fit final, runner mencoba enam kombinasi `max_depth` (3, 4, 6) dan
`learning_rate` (0.03, 0.05), pada horizon representatif H1, H21, H63, H100
dengan tuning seed 42. Kombinasi dipilih dari pooled validation RMSE pada
keempat horizon, lalu parameter tersebut dikunci untuk seluruh horizon dan
seed final. Jadi run penuh melakukan 24 fit tuning dan 300 fit final (324
seluruhnya). Train set tetap digunakan untuk fitting; validation dipakai untuk
memilih konfigurasi dan best boosting iteration. `reg:squarederror` melatih
dengan squared error/MSE; `eval_metric: rmse` hanya memantau akar MSE, yang
memberi urutan model sama untuk early stopping dan pemilihan konfigurasi.
Maksimum 1.000 rounds adalah batas, bukan jumlah rounds yang pasti: tiap model
berhenti setelah 50 rounds tanpa perbaikan. Test tidak ikut tuning dan hanya
digunakan untuk evaluasi akhir.

`tuning/hyperparameter_search.csv` menyimpan validation RMSE per kandidat dan
horizon; `tuning/candidate_summary.csv` menyimpan pooled score dan
`tuning/selected_parameters.json` mencatat parameter terpilih. Model final dan
`horizon_models.csv` mencatat kandidat terpilih, best iteration, serta riwayat
validation masing-masing horizon. CPU digunakan (`tree_method=hist`,
`n_jobs=4`); konfigurasi ini tidak meminta GPU. Untuk mengukur waktu fit final
pada horizon representatif (selain 24 fit tuning), jalankan pilot:

```bash
python scripts/run_return_xgboost.py --config configs/downstream/forecast_id_xgboost.yaml --seeds 42 --horizons 1 21 63 100
```

Setiap eksekusi membuat output dan ZIP bertimestamp yang terpisah. Jika run
terputus, jalankan kembali dengan seed/horizon yang sama, `--resume`, dan
`--output-directory` yang ditampilkan saat run dimulai. Artefak tuning yang
sudah selesai akan digunakan kembali; jangan mengubah YAML atau daftar
seed/horizon saat melanjutkan run yang sama.

#### XGBoost global full-panel low-rank multi-output — ID-100

Runner ini menggunakan seluruh panel input pada setiap origin:
21 hari × 100 saham × 28 fitur, ditambah validity flag seluruh saham
(60.900 fitur). Direct XGBoost multi-output dengan 10.000 target terhenti
karena batas resource Kaggle, sehingga runner memakai PCA yang di-fit pada
target train saja. Satu global booster per seed memprediksi 32 komponen target;
decoder PCA merekonstruksi prediksi ke panel penuh 100 saham × H1–H100 untuk
evaluasi. Input panel dan bentuk prediksi evaluasi tetap sama dengan downstream
lainnya, tetapi pendekatan target ini merupakan aproksimasi low-rank dan perlu
dilaporkan sebagai keterbatasan. Arsitekturnya tetap berbeda dari backbone
pretrained JEPA.

Strategi `multi_output_tree` masih berstatus experimental di XGBoost. Target
yang tidak valid diimputasi dengan rata-rata target train sebelum proyeksi PCA;
validasi dan evaluasi akhir tetap memakai mask asli pada panel hasil dekode.
Pemilihan boosting round memakai latent RMSE, sedangkan pemilihan kandidat dan
pelaporan memakai masked RMSE hasil rekonstruksi panel. Jalankan preflight dan
pilot secara terpisah; pilot memeriksa fit low-rank pada sampel origin dan
melaporkan explained variance PCA serta skor validasi:

```bash
python scripts/run_return_xgboost_panel.py --config configs/downstream/forecast_id_xgboost_panel.yaml --preflight
python scripts/run_return_xgboost_panel.py --config configs/downstream/forecast_id_xgboost_panel.yaml --pilot
```

Di Kaggle, mulai dengan `--full-size-pilot` pada GPU. Pemeriksaan ini memakai
seluruh origin train dan validation serta kandidat dengan kedalaman terbesar
dari konfigurasi tuning. Runner melatih maksimal lima putaran dan memakai
direktori sementara. Split test baru dimuat pada preflight atau run evaluasi
lengkap. Mode `--pilot` tetap tersedia untuk memeriksa instalasi pada sampel.
Pemeriksaan dukungan CUDA dilakukan sebelum dataset dimuat.

```bash
python scripts/run_return_xgboost_panel.py --config configs/downstream/forecast_id_xgboost_panel.yaml --device cuda --full-size-pilot
python scripts/run_return_xgboost_panel.py --config configs/downstream/forecast_id_xgboost_panel.yaml --device cuda --seeds 42 63 73
```

Train dan validation memakai `QuantileDMatrix` dengan `max_bin` yang sama
seperti booster. Validation memakai batas bin dari train. Jika VRAM masih
habis, coba perintah pilot dengan `--device cpu`. XGBoost tetap membutuhkan
ruang untuk histogram dan array lain selama pelatihan. Keberhasilan lima
putaran belum menjamin kebutuhan memori dan waktu seluruh run.

Gunakan direktori hasil baru untuk pelatihan dengan `QuantileDMatrix`.
Manifest membedakan jenis matriks sehingga fit dari run lama tidak ikut
dipakai saat melanjutkan run baru dengan `--resume`.

Tuning mencoba enam kombinasi pada target low-rank dan memilih setelan dari
pooled validation masked RMSE setelah dekode; test tidak digunakan untuk
memilih parameter. Untuk tiga seed, ada **3 model final** (satu per seed) dan
**6 fit tuning** (satu per kandidat), jadi **9 fit total**. ZIP menyimpan tiga
booster final dan transform PCA train-only. Pilot memakai subset origin, jadi
tidak menjamin full-run pasti muat. Tinjau explained variance dan skor pilot
sebelum menjalankan full run. Hasil dan ZIP ditulis ke direktori panel XGBoost
yang terpisah dari baseline per-saham di atas.

#### Menjalankan keduanya dan mengunduh satu bundle ZIP di Kaggle

Jika ingin menjalankan seluruh run follow-up dalam satu proses, gunakan
`run_followup_bundle.py`. Script ini menjalankan seed 63/73 untuk cumulative
log-return dan satu XGBoost untuk volatilitas, tetapi menyimpan keduanya pada
subfolder terpisah. ZIP final turut memuat log, summary seed, konfigurasi sumber
dan efektif (termasuk YAML XGBoost), serta kode runner. Seed 42 tidak diperlukan
dan tidak dimasukkan ke ringkasan bundle ini.

```bash
python scripts/run_followup_bundle.py --device cuda --seeds 63 73
```

Bundle dibuat dengan nama timestamp di `/kaggle/working/`; script menolak
menimpa folder atau ZIP yang sudah ada.

## Rencana kerja end-to-end

Pekerjaan dilakukan berurutan. Setiap tahap menghasilkan artefak yang
divalidasi sebelum menjadi input tahap berikutnya.

### Tahap 1 — Struktur kode dan konfigurasi

- Pertahankan pemisahan kode referensi Mahns (`third_party`), kode penelitian
  (`src/jepa_skripsi`), dan command runner (`scripts`).
- Lengkapi konfigurasi untuk sumber data, periode/split, universe, fitur,
  normalisasi, pretraining, dan downstream.
- Jangan menyalin implementasi model upstream ke modul penelitian tanpa alasan;
  adapter penelitian ditempatkan terpisah.

**Kriteria selesai:** konfigurasi dapat dibaca dan divalidasi tanpa mengunduh
data atau menjalankan model.

### Tahap 2 — Pengunduhan dan pemeriksaan OHLCV (CPU)

- Ambil daftar saham aktif dari direktori Nasdaq Trader (Nasdaq, NYSE, NYSE
  American) dan daftar perusahaan tercatat IDX.
- Tetapkan kelayakan universe: saham harus sudah mulai diperdagangkan sebelum
  tanggal pertama train, **2015-01-02**, baik untuk AS maupun Indonesia.
  Tanggal IDX diambil dari `TanggalPencatatan` pada profil resmi IDX; tanggal
  AS menggunakan first-trade date metadata Yahoo Finance.
- Simpan audit tanggal IPO dan daftar ticker yang lolos. Tanggal yang tidak
  tersedia tidak dianggap memenuhi syarat dan dicatat untuk pemeriksaan.
- Unduh OHLCV periode train saja untuk menghitung ADV semua kandidat yang lolos
  syarat tanggal IPO.
- Setelah ranking terbentuk, unduh OHLCV mulai 2014-06-02 sampai 2026-11-30
  hanya untuk universe terpilih. History pra-2015 hanya dipakai menghitung
  warm-up fitur; tensor hasil tetap dibatasi ke periode mulai 2015-01-02.
- Simpan hasil per ticker dan status; ticker tanpa riwayat pada periode ADV
  dicatat dan dikecualikan secara eksplisit.
- Periksa kolom, tanggal duplikat, nilai tidak valid, serta cakupan historis.

**Kriteria selesai:** data dapat diunduh/diulang, dan laporan kualitas
menunjukkan cakupan serta masalah setiap ticker.

### Tahap 3 — Seleksi fixed universe

- Hitung ADV dari `Close × Volume` hanya pada periode train.
- Pilih dan simpan daftar/ranking 100 ticker AS, 200 ticker AS, dan 100 ticker
  Indonesia.
- Jangan menggunakan validation atau test untuk memilih ticker.

**Kriteria selesai:** universe, periode penghitungan ADV, dan aturan pemilihan
tersimpan sebagai metadata yang dapat direproduksi.

### Tahap 4 — Pembersihan panel dan feature engineering (CPU)

- Selaraskan OHLCV terpilih ke kalender perdagangan per pasar; simpan validity
  mask dan jangan menganggap observasi hilang sebagai observasi bernilai nol.
- Implementasikan 28 fitur dalam `configs/feature_spec.yaml`, dalam urutan yang
  tetap.
- Gunakan hanya informasi yang tersedia pada waktu `t`; tangani warm-up
  historis dan nilai tidak valid secara eksplisit.
- Terapkan robust scaling lintas saham per tanggal, kemudian temporal
  standardization dengan statistik train saja.
- Simpan data antara dan statistik di `data/interim/` dan `data/metadata/`.

**Kriteria selesai:** tes fitur, urutan kolom, mask, normalisasi, dan pencegahan
data leakage lulus pada contoh kecil.

### Tahap 5 — Dataset siap model (CPU)

- Bentuk tensor `X` berukuran `[T, N, 28]` untuk US-100, ID-100, dan US-200.
- Simpan Zarr berisi `X`, `Close` split-adjusted, dan validity mask; sertakan
  ticker, kalender/tanggal, statistik normalisasi, dan manifest split di
  `data/processed/`.
- Validasi jumlah aset/fitur, tanggal dan indeks split, NaN/Inf, serta kesesuaian
  dengan loader `equitiesjepa`.

**Kriteria selesai:** dataset Zarr dapat dibuka dan batch kecil dapat dibaca
tanpa menjalankan training atau membutuhkan GPU.

### Menjalankan pipeline data otomatis

Dataset final untuk menjalankan pretraining/downstream sudah disertakan di
repository, jadi tahap berikut bersifat opsional jika ingin membangun ulang
dataset dari sumber OHLCV atau memperbaruinya.

Daftar ticker aktif dibangun oleh skrip dari direktori bursa, tidak perlu
menyusun CSV kandidat manual.

```powershell
python -m pip install -r requirements-data.txt
python -m pip install -e .
python scripts\build_candidate_tickers.py --market us
python scripts\build_candidate_tickers.py --market id
python scripts\filter_ipo_candidates.py --market us
python scripts\filter_ipo_candidates.py --market id
python scripts\download_ohlcv.py --market us --stage adv
python scripts\download_ohlcv.py --market id --stage adv
python scripts\select_universe.py --market us
python scripts\select_universe.py --market id
python scripts\download_ohlcv.py --market us --stage selected --universe-size 200
python scripts\download_ohlcv.py --market id --stage selected --universe-size 100
python scripts\prepare_dataset.py --market us --universe-size 100
python scripts\prepare_dataset.py --market us --universe-size 200
python scripts\prepare_dataset.py --market id --universe-size 100
```

Filter IPO dijalankan sebelum unduhan ADV pada run baru. Untuk data yang sudah
ada, file OHLCV di `data/raw_adv/` dapat digunakan ulang untuk menghitung
ranking yang sudah disaring; file tidak perlu dihapus atau diunduh ulang.
Unduhan periode penuh yang sudah ada juga dapat digunakan ulang untuk ticker
yang tetap terpilih. History OHLCV dengan warm-up tersimpan terpisah di
`data/raw_with_warmup/`; data raw lama tetap dipertahankan. Dataset model
ditulis ke `data/processed/ipo_before_2015/`.

### Status pipeline data CPU

Filter IPO ketat (`tanggal IPO < 2015-01-02`) sudah diterapkan sebelum ranking.
Hasil seleksi saat ini:

- AS: 5.297 kandidat common stock, 2.660 lolos filter IPO, dan 2.659 memiliki
  data ADV valid; universe top-100 dan top-200 sudah dibuat ulang.
- Indonesia: 943 kandidat, 450 lolos filter IPO, dan 432 memiliki data ADV
  valid; universe top-100 sudah dibuat ulang.
- Zarr filtered tersedia di `data/processed/ipo_before_2015/`:
  US-100 `[2995, 100, 28]`, US-200 `[2995, 200, 28]`, dan ID-100
  `[2930, 100, 28]`. Ketiganya mencakup tanggal model 2015-01-02–2026-11-30;
  history mulai 2014-06-02 hanya dipakai untuk warm-up fitur.
- Loader downstream CPU sudah diuji untuk ID-100, US-100, dan US-200 dengan
  context length 1 dan 21 pada train, validation, dan test; target H1-H100
  tetap dimask dan dibatasi per split.
- Setelah dataset baru tervalidasi, Zarr dan ranking lama yang belum memakai
  filter IPO dihapus. Data raw dan audit IPO tetap dipertahankan.

Catatan sumber: refresh live direktori Nasdaq Trader gagal karena koneksi
terputus. Daftar AS yang dipakai adalah snapshot kandidat yang sebelumnya
berhasil diambil, dengan filter common-stock yang sudah diperbaiki. Segarkan
daftar dengan `build_candidate_tickers.py --market us` sebelum pembaruan
universe berikutnya. Pretraining GPU untuk ketiga universe telah selesai;
hasil downstream awal tersedia di laporan hasil.

Daftar kandidat mencerminkan perusahaan yang aktif saat daftar diambil; emiten
yang sudah delisting dan tidak ada lagi di daftar aktif tidak termasuk. Karena
itu hasilnya memiliki keterbatasan survivorship bias. Unduhan dapat diulang:
ticker yang sudah memiliki CSV lokal dilewati kecuali opsi `--force` digunakan.
Periksa status unduhan, `missing_adv_data.csv`, dan ranking sebelum membangun
dataset.

### Tahap 6 — Downstream dataset dan model

- Bentuk sliding window untuk ID-100, US-100, dan US-200 dengan context length
  21 dan 1 hari.
- Hitung target `log(Close[t+h] / Close[t])`, `h=1..100`, dari OHLC Yahoo yang
  split-adjusted dan tidak disesuaikan terhadap dividen. Jangan gunakan
  `Adj Close`.
- Rekonstruksi harga forecast dengan `Close[t] × exp(predicted_log_return)` dan
  evaluasi dalam mata uang native dataset: IDR untuk ID, USD untuk US.
- Mask target yang tidak tersedia atau keluar dari split.
- Loader sliding-window membatasi konteks dan seluruh target H1–H100 pada split
  yang sama.
- Model menggabungkan CLS pasar dari temporal encoder JEPA (128 dimensi),
  fitur 28-dimensi pada hari terakhir, dan ticker embedding (16 dimensi).
  Vektor 172-dimensi masuk ke shared head `172 → 128 → 64 → 100`; setiap
  hidden block memakai Linear, LayerNorm, GELU, dan Dropout 0.1. Tidak ada GRU
  per aset. Probe membekukan tokenizer dan encoder JEPA; full fine-tuning
  melatih backbone; random initialization memakai arsitektur yang sama tanpa
  bobot pretraining.
- Trainer memakai AdamW (batch 32, maksimum 200 epoch, weight decay 0.01),
  masked MSE, gradient clipping 1.0, dan early stopping patience 10. WSD
  memakai warmup 10 epoch, stabil sampai 20 epoch terakhir, lalu decay 20
  epoch. Karena rancangan tidak menetapkan batas LR warmup/decay, dipakai
  rasio yang dipilih: awal `0.002 × peak` dan akhir `0.02 × peak`. LR peak
  backbone adalah `1e-5`; ticker embedding dan head masing-masing `5e-4`.
  Checkpoint JEPA downstream-nya adalah snapshot epoch 200; checkpoint
  downstream terbaik dan early stopping dipilih hanya dari validation loss.
  Label fractions memakai subset forecast origins yang tetap/deterministik.
- Evaluasi menyimpan MAE/RMSE cumulative log-return dan harga, baik agregat
  semua horizon maupun per horizon, ringkasan H1/H21/H63/H100, prediksi test,
  dan kelompok volatilitas tertil yang dibentuk dari train saja. Zero-return
  baseline tidak dilatih.

Jalankan validasi dan smoke test CPU:

```powershell
python scripts\run_downstream.py --config configs\downstream\forecast_id.yaml --preflight
python scripts\run_downstream.py --config configs\downstream\forecast_us_100.yaml --preflight
python scripts\run_downstream.py --config configs\downstream\forecast_us_200.yaml --preflight
python scripts\run_downstream.py --config configs\downstream\forecast_id.yaml --smoke
python scripts\run_downstream.py --config configs\downstream\forecast_us_100.yaml --smoke
python scripts\run_downstream.py --config configs\downstream\forecast_us_200.yaml --smoke
```

Smoke test memakai dua sampel dan random initialization; ini memvalidasi
integrasi, bukan kualitas prediksi. Eksperimen penuh harus dinyatakan eksplisit
dengan `--run`, misalnya:

```powershell
python scripts\run_downstream.py --config configs\downstream\forecast_id.yaml --run --context 21 --backbone jepa_id_100 --method frozen_backbone_probe --label-fraction 1.0 --device cuda
```

Eksperimen frozen/full fine-tuning membutuhkan checkpoint pretraining
`epoch_200.pt`; ketiga checkpoint ID-100, US-100, dan US-200 telah tersedia.
Random initialization tidak memuat bobot pretrained, sedangkan Zero-Return
tidak melatih model. Label fraction mengatur jumlah forecast origins train yang
dipakai, bukan jumlah sel target valid; jumlah origin aktual dicatat di
metadata hasil.

**Kriteria selesai:** tes CPU untuk bentuk input/target, masking split, forward
model, loss, pemuatan checkpoint, konfigurasi optimizer/WSD, preflight data
aktual, dan downstream CPU-smoke test lulus. Eksperimen GPU awal dengan
context 21 dan label fraction 1.0 untuk target US-100 dan ID-100 telah selesai;
matriks lain masih perlu dijalankan.

### Tahap 7 — Pretraining dan training downstream

- Runner `scripts/pretrain.py` menghubungkan ketiga konfigurasi dengan trainer
  upstream dan adapter Zarr/masking milik proyek.
- Training mengikuti tabel: AdamW, LR maksimum `5e-4`, awal `1e-6`, akhir
  `1e-5`, weight decay `0.04`, betas `(0.9, 0.999)`, clipping `1.0`, batch
  `128`, 8.192 sampel/epoch, dan 200 epoch. WSD memakai warmup 10, stabil 170,
  dan annealing 20 epoch; EMA bergerak dari `0.996` ke `0.9999`. Scheduler
  menerapkan LR awal sebelum update pertama dan LR akhir pada update terakhir.
  Mixed precision memakai bfloat16 dan runner memeriksa dukungan GPU.
- Pretraining tidak memakai validation untuk memilih checkpoint. `best.pt`
  tetap dicatat berdasarkan training loss, tetapi downstream menggunakan
  snapshot final `epoch_200.pt` dan memilih checkpoint downstream berdasarkan
  validation loss.
- Ketiga konfigurasi menetapkan bobot tiga pola structured mask sama rata
  (`[1, 1, 1]`).
- Jalankan preflight CPU untuk memvalidasi konfigurasi, manifest, split train,
  fitur, dan sampel Zarr tanpa memuat PyTorch:

  ```powershell
  python scripts\pretrain.py --config configs\pretrain\pretrain_id_100.yaml --preflight
  python scripts\pretrain.py --config configs\pretrain\pretrain_us_100.yaml --preflight
  python scripts\pretrain.py --config configs\pretrain\pretrain_us_200.yaml --preflight
  ```

- `--smoke` membatasi training menjadi satu epoch dan dua sampel di CPU dengan
  checkpoint sementara. Training penuh ditolak oleh runner jika CUDA tidak
  tersedia; gunakan `--config ...` tanpa flag mode saat GPU siap.
- Training pretraining ID-100, US-100, dan US-200 telah selesai sampai epoch
  200. Snapshot final digunakan oleh downstream.

**Catatan:** preflight dan satu-epoch CPU smoke test untuk ketiga konfigurasi
telah lulus, bersama tes adapter. Smoke test hanya memverifikasi jalur integrasi
dengan dua sampel; hasil loss/collapse pada batch sekecil ini bukan evaluasi
kualitas model. Hasil downstream awal yang selesai dicatat di
[laporan hasil downstream](reports/downstream/README.md). Grafik H1-H100 dan
eksperimen tambahan belum disertakan.

### Tahap 8 — Evaluasi dan hasil penelitian

- Untuk downstream, pilih checkpoint berdasarkan validation loss dan gunakan
  test sekali untuk evaluasi akhir. Checkpoint JEPA pretraining tetap snapshot
  epoch 200; validation tidak dipakai memilih checkpoint pretraining.
- Hitung MAE dan RMSE untuk H1–H100; laporkan H1, H21, H63, dan H100.
- Laporkan juga MAE/RMSE agregat yang mempool seluruh origin, aset, dan horizon
  valid untuk tabel hasil total.
- Laporkan metrik terpisah untuk cumulative log-return dan harga (IDR untuk
  saham Indonesia, USD untuk saham AS).
- Bandingkan pasar/universe, context length, checkpoint pretraining, baseline,
  proporsi label, dan kelompok volatilitas.
- Simpan tabel, grafik, konfigurasi, dan ringkasan hasil di `artifacts/results/`.
- Snapshot tabel hasil eksperimen awal context 21 tersedia di
  [laporan hasil downstream](reports/downstream/README.md).

**Kriteria selesai:** hasil dapat direproduksi dari konfigurasi, log, dan
metadata; tidak ada keputusan model yang menggunakan test set.

## Pemisahan direktori

- `data/`: hanya dataset final Zarr di `data/processed/ipo_before_2015/` yang
  masuk repository; OHLCV mentah, intermediate, dan audit lokal diabaikan Git.
- `src/jepa_skripsi/`: implementasi reusable untuk data, downstream, dan adapter.
- `scripts/`: entry point untuk menjalankan tahapan; bukan tempat menggandakan
  logika inti.
- `configs/`: parameter eksperimen dan spesifikasi fitur.
- `third_party/equities-jepa/`: kode upstream Mahns dan lisensinya, tanpa
  dataset upstream.
- `artifacts/`: checkpoint epoch 200 masih terlacak Git; log dan hasil
  eksperimen lokal tidak masuk Git.
- `tests/`: tes unit/integrasi untuk pipeline dan pencegahan leakage.

## Status saat ini

- [x] Struktur proyek, konfigurasi awal, dan folder kode upstream telah dibuat.
- [x] Split waktu, periode mulai 2015, harga split-adjusted tanpa dividen, dan dua context
  length ditetapkan untuk rencana.
- [x] Pipeline CPU untuk download, seleksi ADV, 28 fitur, normalisasi, dan
  ekspor Zarr sudah disiapkan beserta tes sintetis.
- [x] Dataset tersimpan juga memuat `Close` split-adjusted dan pembentuk
  sliding window downstream yang menjaga batas split.
- [x] Penemuan otomatis ticker aktif dari direktori Nasdaq Trader dan IDX serta
  ranking ADV bertahap sudah diimplementasikan.
- [x] Filter IPO sebelum 2015-01-02 sudah diimplementasikan. Hasil IDX:
  450 ticker lolos, 432 memiliki ADV valid, dan top-100 filtered sudah
  disiapkan ke Zarr.
- [x] Kandidat AS telah difilter ke 5.297 common stock; 2.660 lolos IPO dan
  2.659 memiliki ADV valid. Top-100/top-200 filtered sudah dibuat.
- [x] History warm-up mulai 2014-06-02 telah diunduh untuk universe terpilih;
  tensor model dimulai tepat pada 2015-01-02.
- [x] Dataset filtered final: US-100 `(2995, 100, 28)`, US-200
  `(2995, 200, 28)`, dan ID-100 `(2930, 100, 28)`.
- [x] Zarr lama tanpa filter IPO dan ranking cadangan lama sudah dihapus setelah
  dataset baru lolos verifikasi. Raw lama, raw warm-up, dan audit IPO tetap ada.
- [x] Status ticker tanpa data train tersimpan di
  `data/metadata/{us,id}/missing_adv_data.csv`; status unduhan tersedia di
  `data/raw_adv/{us,id}/download_status.csv`.
- [x] Adapter Zarr, masking terstruktur, runner preflight, dan konfigurasi
  pretraining ID-100/US-100/US-200 sudah terhubung. Preflight dan CPU smoke
  test lulus untuk ketiganya; pretraining GPU sampai epoch 200 telah selesai.
- [x] Model downstream mendukung ID-100, US-100, dan US-200; frozen probe, full
  fine-tuning, random initialization, zero baseline, WSD, early stopping
  validation, label fractions, metrik return dan harga H1-H100, serta kelompok
  volatilitas sudah diimplementasikan. Tes, preflight, dan smoke CPU lulus.
- [x] Eksperimen downstream awal context 21, label fraction 1.0 untuk target
  US-100 dan ID-100 (termasuk backbone ID-100, US-100, dan US-200 pada target
  ID-100) telah dievaluasi; ringkasan tersedia di laporan hasil.
- [ ] Jalankan context 1, label fraction tambahan, transfer US-200 ke target
  US-100, dan grafik H1-H100.

Prioritas berikutnya adalah melanjutkan matriks downstream yang belum selesai
dan menyajikan analisis hasil test tanpa tuning berdasarkan test.
