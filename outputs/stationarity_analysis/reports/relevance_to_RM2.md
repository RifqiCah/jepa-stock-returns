# Relevansi terhadap Rumusan Masalah 2

Rumusan resmi naskah: *Bagaimana perbandingan kinerja peramalan cumulative log-return saham Indonesia antara model JEPA yang menjalani pre-training pada pasar saham Indonesia dan Amerika Serikat untuk masing-masing metode Frozen-Backbone Probing dan Full Fine-Tuning berdasarkan nilai MAE dan RMSE?*

**Direct empirical finding:** proporsi penolakan dan klasifikasi gabungan ID-100 serta US-100 tersedia pada tabel dan gambar. Perbandingan ini hanya menggambarkan karakteristik univariat log harga/log-return pada split latih masing-masing pasar.

**Descriptive contextual relationship:** hasil downstream mencatat galat US100-LP/FT lebih rendah daripada ID100-LP/FT pada target ID-100 dalam pengujian utama. Kemiripan atau perbedaan pola stasioneritas dapat dipakai sebagai konteks pasar sumber, tetapi tidak mengukur kualitas embedding JEPA dan tidak mengisolasi komposisi saham, kalender perdagangan, presisi pre-training, atau distribusi fitur lain.

**Unsupported inference:** kesamaan stasioneritas tidak membuktikan transfer berhasil, dan perbedaan stasioneritas tidak membuktikan negative transfer. Jika pola kedua panel serupa sementara performa transfer berbeda, hasil ini justru menunjukkan bahwa ADF/KPSS saja tidak cukup menjelaskan perbedaan performa.
