# Panduan pengumpulan artefak penelitian

## Batas paket

Repositori GitHub adalah sumber kode, konfigurasi, tes, notebook, dataset Zarr
siap model, dan tiga checkpoint `epoch_200.pt` yang masih diperlukan oleh alur
yang ada. Folder `outputs/` berisi dokumen, tabel, gambar, arsip, dan ekstraksi
OOXML yang dibangun secara lokal; folder ini diabaikan Git dan disimpan dalam
paket artefak tersendiri. File di disk **tidak dihapus** saat Git berhenti
melacak folder tersebut.

Paket dataset untuk sidang di direktori induk repositori adalah:

- `DATASET_SIDANG_ID100_LENGKAP/`: kandidat, OHLCV, seleksi, fitur, metadata,
  serta data turunan volatilitas ID-100.
- `DATASET_SIDANG_US100_US200_LENGKAP/`: data analog untuk US-100 dan US-200.

Kedua paket memiliki `README.md` dan `package_manifest.json` masing-masing.
Data OHLCV mentah, data siap model, label turunan, dan prediksi adalah tahap
yang berbeda. Jangan mengklaim CSV volatilitas US sebagai hasil eksperimen
downstream US.

## Membuat paket untuk Google Drive

Dari root repositori, jalankan:

```powershell
python scripts/prepare_artifact_handover.py
```

Perintah ini membaca berkas yang sudah ada, tidak menjalankan pelatihan dan
tidak mengubah data sumber. Paket dibuat di direktori induk, pada
`PENGUMPULAN_ARTIFAK_SKRIPSI_20261228/`:

| Arsip | Isi | Peran |
|---|---|---|
| `01_kode_penelitian.zip` | `src`, `scripts`, `configs`, `tests`, `third_party`, `docs`, `notebooks`, dan berkas setup | Kode dan konfigurasi |
| `02_data_id100_lengkap.zip` | Paket sidang ID-100 | Riwayat pembentukan data |
| `03_data_us100_us200_lengkap.zip` | Paket sidang US-100/US-200 | Riwayat pembentukan data |
| `04_data_model_dan_checkpoint.zip` | Tiga dataset Zarr dan tiga checkpoint epoch 200 | Input untuk menjalankan model |
| `05_hasil_volatilitas_id100.zip` | Folder hasil volatilitas ID-100 yang sudah ada | Bukti hasil, termasuk hasil tambahan |
| `06_hasil_analisis_dokumen.zip` | Folder `outputs/` | Dokumen dan visual pendukung |

Setiap ZIP diuji CRC dan dicatat ukuran serta SHA-256-nya dalam
`manifest_paket.json`. Daftar SHA-256 berkas sumber ada di
`manifest_berkas.json`. Setelah unggah, bandingkan ukuran dan hash arsip yang
diunduh dari Google Drive dengan manifest. Jangan taruh token GitHub, `.env`,
atau kredensial di dalam paket.

`artifacts/results/downstream/` berisi juga eksperimen return, ablasi,
XGBoost, dan run lain dengan ukuran besar. Paket di atas hanya mengarsip hasil
volatilitas terpilih. Hasil lain tetap tersimpan lokal dan tidak boleh dianggap
telah dikumpulkan hanya karena sudah ada dalam manifest kode/data. Jika hasil
lain perlu diserahkan, pilih folder run berdasarkan status di
`reports/downstream/README.md` dan arsipkan tanpa mengganti nama run atau
konfigurasinya.

## Pemeriksaan sebelum unggah

1. Pastikan enam ZIP dan dua manifest tercantum di folder paket.
2. Pastikan nama folder run, konfigurasi, log, dan metrik tidak dipisahkan saat
   memilih hasil eksperimen tambahan.
3. Bagikan tautan Google Drive sesuai izin yang kamu pilih. Folder lokal
   `artifacts/results/` tetap menjadi sumber bukti lengkap selama belum ada
   keputusan final tentang run mana yang diserahkan.
