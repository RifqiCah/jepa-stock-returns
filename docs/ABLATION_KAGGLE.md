# Ablation ID100 di Kaggle

Eksperimen baru hanya melakukan training downstream. Target tetap cumulative log-return ID100, context 21, horizon 1–100, fraksi label 1, seed 42. OHLCV hanya mengganti lima fitur langsung ke head; backbone tetap menerima 28 fitur. Tidak ada pretraining baru.

## Menjalankan notebook

1. Impor `Ablation_ID100_Kaggle.ipynb` ke Kaggle.
2. Buat Dataset Kaggle privat dari `Ablation_ID100_Kaggle_Input.zip`, lalu tambahkan melalui Add Input. ZIP boleh sudah diekstrak oleh Kaggle.
3. Aktifkan GPU dan Internet untuk instalasi dependensi. Jalankan cell 1, 2, 3 secara berurutan.
4. Unduh ZIP akhir dan simpan ZIP progres jika perlu berpindah sesi. Dataset/checkpoint/historical controls sudah disertakan, sehingga tidak perlu push perubahan ke GitHub.

Default `SOURCES = ["jepa_id_100"]` menghasilkan 8 training baru. Untuk 14 training gunakan `["jepa_id_100", "jepa_us_100", "jepa_us_200"]`. `GROUPS` dapat dipilih dari `components`, `features`, `ticker`. Pilihan sumber/kelompok hanya mengatur daftar run. Random dan varian tanpa backbone tidak diulang per sumber.

| Kelompok | Varian | Head | Run ID100 saja | Run tiga sumber |
|---|---|---|---:|---:|
| Komponen | no_cls | fitur terakhir 28 + ticker 16 | 1 | 1 |
| Komponen | no_latest | CLS 128 + ticker 16 | 2 | 4 |
| Komponen | no_ticker | CLS 128 + fitur terakhir 28 | 2 | 4 |
| Fitur | ohlcv_head | CLS 128 + OHLCV 5 + ticker 16 | 2 | 4 |
| Baseline tambahan | ticker_only | ticker 16 | 1 | 1 |
| Total training baru | | | 8 | 14 |

Pada varian yang memakai backbone, angka 2 berarti satu pretrained FT dan satu Random; angka 4 berarti tiga pretrained FT dan satu Random. No-CLS dan ticker-only melatih head/embedding dari bobot acak tanpa backbone. Ticker-only tidak menerima informasi harga/waktu sehingga prediksinya tetap untuk saham dan horizon yang sama setelah training.

Model lengkap pretrained dan Random memakai artefak seed42 lama setelah audit. Persistence/Zero-Return dievaluasi terpisah tanpa training. Tidak ada frozen-backbone probe atau perkalian OHLCV dengan semua ablation komponen pada matriks ini.

## Data dan protokol

OHLCV berasal dari CSV lokal yang sama, disejajarkan dengan tanggal/ticker dataset. Posisi input mengikuti `asset_valid` lama. OHLCV harus tersedia pada semua posisi yang diwajibkan; Close harus cocok dengan dataset proses. Tidak ada pengunduhan ulang, imputasi masa depan, pengurangan target, atau penggantian target mask.

Normalisasi memakai implementasi yang sudah ada: median/MAD lintas saham per tanggal, kemudian z-score temporal yang dipasang hanya pada periode train. Nilai statistik dan checksum sumber disimpan. OHLCV ditambahkan melalui `DirectFeatureDataset`; backbone dan target menggunakan `ForecastWindowDataset` lama.

Hyperparameter mengikuti eksperimen utama: batch32, maksimum200 epoch, patience10, AdamW, WSD, LR backbone1e-5, head/ticker5e-4. Pengaturan lengkap ada dalam YAML dan snapshot setiap run. Checkpoint terbaik dipilih melalui validation; hasil test tidak dipakai untuk mengubah hyperparameter atau memilih sumber pretrained.

Komponen dilepas secara struktural. Lebar head penuh172, no_cls44, no_latest144, no_ticker156, ticker_only16, ohlcv_head149. Jumlah parameter total/trainable dihitung dari model aktual dalam metadata. Kapasitas model berbeda dan tidak dinyatakan terkontrol identik. Ini mengukur kontribusi komponen dalam arsitektur yang berubah.

## Pemeriksaan GPU dan perkiraan waktu

Cell2 melakukan preflight, lalu satu epoch train+validation dengan seluruh origin dan batch32 untuk setiap bentuk arsitektur yang dipilih. Pilot memiliki direktori/checkpoint tersendiri, selalu dimulai ulang, dan tidak menjadi bobot awal run final. Pilot tidak memakai test untuk menilai performa.

Notebook menampilkan waktu epoch pertama, puncak CUDA allocated/reserved dari runner, dan ilustrasi biaya200 epoch. Itu bukan jaminan ETA; early stopping, overhead, jenis GPU, dan perubahan waktu antarepoch dapat mengubah durasi. Estimasi aktual GPU hanya tersedia setelah Kaggle menjalankan pilot.

Satu GPU menjalankan satu model pada satu waktu. CPU/memori beberapa GPU tidak digabung. OOM menghentikan proses; konfigurasi batch, presisi, atau arsitektur tidak diubah otomatis.

## Resume dan artefak

`last.pt` menyimpan model, optimizer, posisi WSD, epoch, patience, history, RNG Python/NumPy/PyTorch/CUDA, dan generator DataLoader. `best.pt` tetap terpisah. Training dapat dilanjutkan dari akhir epoch terakhir; bagian epoch yang terputus diulang. Run yang lengkap hanya dilewati setelah identitas dan checksum seluruh artefaknya diperiksa.

Identitas mencakup kode, data, OHLCV, checkpoint, protokol, varian, dan versi runtime utama. Sumber/kelompok dapat diperluas pada direktori hasil yang sama tanpa mengulang run selesai, selama identitas lainnya cocok. Perubahan input/kode/runtime menghasilkan CONFLICT, bukan overwrite hasil lama.

Untuk sesi baru, tambahkan ZIP progres sebagai input, isi `RESUME_LOCATION` pada cell1 dengan ZIP atau direktori hasil ekstraksinya, lalu jalankan kembali ketiga cell. Untuk sesi yang sama, pertahankan `RUN_ROOT`. Simpan paket input dan notebook pasangan yang sama.

ZIP progres diperbarui setelah setiap run selesai. ZIP akhir memuat manifest, source/config snapshot, audit pembanding, data OHLCV/normalisasi, log, metadata, checkpoint, prediksi NPZ, metrik CSV dan perbandingan horizon/agregat. Status gagal menghasilkan arsip parsial jika proses Python sempat menangani kegagalan. Matinya kernel/mesin secara paksa tidak menjamin arsip baru sempat ditulis; berkas pada disk dan ZIP progres sebelumnya hanya dapat dipulihkan jika disimpan oleh Kaggle/pengguna.

## Dokumentasi perubahan

| Sebelum | Sesudah | Alasan / sumber bukti | Dampak |
|---|---|---|---|
| Model selalu memakai CLS, fitur28, ticker | Sakelar struktural dan masukan head opsional | `downstream/model.py`; definisi matriks yang disepakati | Head dan jumlah parameter berbeda; model penuh default tetap kompatibel |
| Training mengasumsikan semua modul tersedia | Optimizer hanya memasukkan modul aktif | `downstream/training.py` | No-CLS/ticker-only tidak memuat backbone; no-ticker tanpa embedding |
| Hanya checkpoint terbaik | Checkpoint terbaik + state kelanjutan per epoch | Training/checkpoint utilities dan uji resume | Run ablation dapat dilanjutkan; run lama tetap memakai antarmuka default |
| Satu tensor fitur untuk backbone/head | Backbone28 + optional direct-head OHLCV5 | CSV OHLCV lokal, manifest dataset, normalisasi existing | Tidak mengubah pretraining atau target |
| Runner umum per eksperimen | Orkestrator ablation memakai `_run_one` umum | `run_downstream.py` dan `run_return_ablation.py` | Training/evaluasi/ekspor lama digunakan ulang |
| Dataset/checkpoint tidak ikut clone Git | Paket input bersnapshot dan berchecksum | `.gitignore`, data/checkpoint lokal, audit Bab6 | Notebook dapat direproduksi tanpa push GitHub |

Audit pembanding memeriksa protokol, tanggal, urutan ticker, target, mask, harga dasar/masa depan, dan hitung ulang metrik agregat. Target/mask harus identik. Metrik float32 memakai toleransi relatif `16 * eps(float32)` dan absolut1e-10, dengan delta dicatat; jumlah target harus identik. CSV historis dipertahankan. Penyebab spesifik selisih reduksi numerik lintas lingkungan tidak diklaim telah terbukti.

Builder memeriksa checksum tiga checkpoint terhadap audit pretraining Bab6 dan checksum prediksi pembanding terhadap registri eksperimen. Smoke test/pilot diberi identitas terpisah dan tidak boleh digunakan sebagai hasil penelitian final. Dokumen skripsi dan artefak eksperimen utama tidak diubah.

## Status validasi

Lihat `dokumentasi_revisi_skripsi/Audit_Implementasi_Ablation.md` di workspace untuk hasil pemeriksaan aktual. VERIFIED berarti pemeriksaannya sudah dijalankan, bukan sekadar ada tesnya. GPU Kaggle/full training tetap UNVERIFIED sampai dijalankan pada lingkungan tujuan.
