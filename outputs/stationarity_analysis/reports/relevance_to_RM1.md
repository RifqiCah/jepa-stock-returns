# Relevansi terhadap Rumusan Masalah 1

Rumusan resmi naskah: *Bagaimana perbandingan kinerja peramalan cumulative log-return saham Indonesia antara model yang menggunakan bobot hasil pre-training JEPA dengan metode Full Fine-Tuning dan model tanpa pre-training berdasarkan nilai MAE dan RMSE?*

**Direct empirical finding:** hasil ADF/KPSS pada tabel menunjukkan karakteristik log harga dan log-return harian pada split latih. Hasil ini mendukung alasan statistik untuk membahas return sebagai transformasi harga, tetapi tidak menguji akurasi JEPA.

**Descriptive contextual relationship:** hasil utama downstream yang tercatat menempatkan Zero-Return pada MAE 0,148256 dan RMSE 0,223721, sedangkan US100-FT dan Random memiliki galat yang sangat berdekatan pada sebagian perbandingan. Karakteristik return harian dapat dipakai sebagai konteks bahwa return berfluktuasi di sekitar level yang lebih stabil daripada log harga. Namun, ADF/KPSS tidak menguji distribusi target kumulatif H1–H100, fungsi loss, atau residual peramalan.

**Unsupported inference:** tidak dapat disimpulkan bahwa stasioneritas return menyebabkan Zero-Return unggul, bahwa hasil ADF/KPSS menyebabkan perbedaan MAE/RMSE, atau bahwa stasioneritas membuktikan manfaat pre-training. Klaim tersebut tidak dimasukkan ke draft Bab 6.
