# Pipeline data: kontrak dan cara menjalankan

Kode `equitiesjepa` upstream membaca Zarr group dengan array `X` berukuran
`[T, N, 28]` dan `manifest.json` di direktori induk Zarr. Manifest minimal:

```json
{
  "total_days": 0,
  "n_assets": 100,
  "n_features": 28,
  "splits": {
    "train": {"start_idx": 0, "end_idx": 0},
    "val": {"start_idx": 0, "end_idx": 0},
    "test": {"start_idx": 0, "end_idx": 0}
  }
}
```

`end_idx` bersifat eksklusif. Buat satu dataset per konfigurasi:

| Konfigurasi | Lokasi Zarr | Bentuk |
|---|---|---|
| JEPA-US-100 | `data/processed/ipo_before_2015/us_100/features.zarr` | `[T, 100, 28]` |
| JEPA-ID-100 | `data/processed/ipo_before_2015/id_100/features.zarr` | `[T, 100, 28]` |
| JEPA-US-200 | `data/processed/ipo_before_2015/us_200/features.zarr` | `[T, 200, 28]` |

Periode yang masuk ke model adalah 2015-01-02 sampai 2026-11-30. Unduh OHLCV
mulai 2014-06-02 sebagai warm-up fitur 126 sesi; data pra-2015 tidak masuk ke
tensor. Split train 2015-01-02–2022-09-29, validation 2022-09-30–2024-03-26,
dan test 2024-03-27–2026-11-30. Gunakan `yfinance` dengan `auto_adjust=False` dan
`actions=True` secara eksplisit. Gunakan `Open`, `High`, `Low`, dan `Close`
split-adjusted; jangan gunakan `Adj Close` agar dividen tidak masuk ke return.
Tidak perlu menyesuaikan harga secara manual.

Ketiga dataset Zarr final sudah disertakan di repository, sehingga bagian
pengunduhan dan pembangunan ulang di bawah ini hanya diperlukan jika ingin
meregenerasi atau memperbarui dataset.

## Urutan perintah CPU

Bangun daftar saham aktif dari sumber bursa. Universe ini tidak mencakup emiten
delisting yang hilang dari direktori aktif.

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

## Kontrak tahap data

1. Ambil ticker saham aktif dari Nasdaq Trader untuk Nasdaq/NYSE/NYSE American
   atau dari daftar perusahaan tercatat IDX.
2. Saring kandidat ke saham yang mulai diperdagangkan sebelum 2015-01-02.
   Gunakan first-trade date metadata Yahoo Finance untuk AS dan
   `TanggalPencatatan` profil resmi IDX untuk Indonesia. Simpan audit lengkap
   dan gunakan hanya ticker di `eligible_tickers.csv` untuk tahap berikutnya.
3. Unduh OHLCV periode train untuk kandidat eligible menggunakan
   `auto_adjust=False` dan `actions=True`.
4. Pilih fixed universe berdasarkan ADV di periode train; simpan ticker,
   peringkat, periode, dan sumber data sebagai metadata.
5. Unduh history mulai 2014-06-02 untuk ticker terpilih agar fitur ber-lookback
   126 sesi punya warm-up. Hitung fitur dari seluruh history, tetapi trim tensor
   model ke periode split mulai 2015-01-02; pertahankan validity mask.
6. Terapkan robust scaling lintas saham dan standardisasi temporal yang
   statistiknya hanya dipelajari dari train.
7. Simpan `X`, `Close` split-adjusted untuk target downstream, manifest split,
   mask/metadata, daftar ticker, dan statistik normalisasi. Pastikan skema `X`
   cocok dengan input tokenizer.
8. Jalankan preflight, smoke test, lalu training GPU menggunakan konfigurasi
   di `configs/pretrain/`; perintah lengkap ada di root `README.md`.
9. Setelah tersedia checkpoint `epoch_200.pt`, jalankan downstream untuk
   konfigurasi ID-100, US-100, dan US-200 dengan context length 1 atau 21.
   Model, trainer, checkpoint selection via validation, serta evaluasi
   cumulative log-return dan harga native-currency H1-H100 tersedia di
   `jepa_skripsi.downstream`.

Untuk menghindari look-ahead, ranking ADV hanya memakai train. Cross-sectional
scaling dilakukan per tanggal; mean/std temporal hanya difit dari train.
