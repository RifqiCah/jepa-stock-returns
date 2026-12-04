# Ringkasan Hasil Downstream

Ringkasan ini mencakup eksperimen downstream yang telah selesai sampai
**4 Desember 2026**. Seluruh eksperimen memakai context length 21 hari, seed
42, checkpoint pretraining epoch 200, dan checkpoint downstream yang dipilih
berdasarkan validation masked MSE. Tabel utama mencatat label fraction 1.0;
bagian eksperimen label fraction mencatat tambahan fraction 0.5, 0.25, dan 0.1.
Angka yang dilaporkan adalah hasil test.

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

- Pada hasil utama target US-100 dengan label fraction 1.0, US100-FT memiliki
  error agregat terendah, tetapi
  Zero-Return lebih baik pada H1. Perbedaan US100-FT dan US100-LP secara total
  kecil. Transfer JEPA-ID-100 ke US-100 juga telah dijalankan: full fine-tuning
  lebih baik daripada frozen probe secara agregat, tetapi keduanya belum
  mengalahkan US100-FT. ID100-FT memiliki MAE dan RMSE harga terendah pada H63;
  US200-LP unggul pada MAE harga H100 dan RMSE harga H21.
- Pada hasil utama target ID-100 dengan label fraction 1.0, Zero-Return
  memiliki error cumulative log-return total terendah. Beberapa model terlatih
  mengungguli baseline pada horizon tertentu, tetapi belum ada satu metode
  yang unggul di seluruh horizon dan metrik.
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

- **Target US-100:** US100-FT menghasilkan error agregat terendah pada
  cumulative log-return (MAE 0.105461; RMSE 0.150510) dan harga
  (MAE USD 22.3262; RMSE USD 43.2929). Keunggulannya atas US100-LP kecil.
  Transfer JEPA-ID-100 menghasilkan return MAE/RMSE 0.107070/0.152304 untuk
  LP dan 0.106136/0.151101 untuk FT; FT lebih baik dari LP, tetapi belum
  mengungguli US100-FT secara agregat. Zero-Return tetap terbaik pada H1.
  ID100-FT terbaik pada MAE dan RMSE harga H63, sementara US200-LP unggul pada
  beberapa metrik harga horizon lain, tetapi tidak secara agregat.
- **Target ID-100:** Zero-Return menghasilkan MAE/RMSE cumulative log-return
  agregat terendah (0.148256/0.223721). Random Initialization memiliki MAE
  harga terendah (IDR 262.1517), sedangkan Zero-Return memiliki RMSE harga
  terendah (IDR 638.3866). Di antara backbone pretrained, US100-FT memiliki
  error return agregat terendah, tetapi tidak mengalahkan Zero-Return secara
  agregat.
- Hasil utama menunjukkan manfaat pretraining bergantung pada target dan
  metrik. Tidak ada satu metode yang unggul pada semua pasar, horizon, dan
  metrik.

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
- Kesimpulan hanya berlaku untuk context length 21, target downstream ID-100
  dan US-100, serta backbone/metode yang tercantum di tabel. Context length 1,
  target downstream US-200, dan fraction di bawah 1.0 untuk transfer
  JEPA-ID-100 ke target US-100 belum dievaluasi dalam hasil ini.
- MAE/RMSE harga adalah error harga per saham dalam mata uang pasar, bukan
  profitabilitas portofolio; nilai USD dan IDR tidak dibandingkan langsung.
  Cumulative log-return lebih sesuai untuk perbandingan lintas pasar.
- Checkpoint dipilih memakai validation masked MSE, sedangkan angka di tabel
  adalah hasil test. Karena itu tabel ini merangkum performa pada split test
  yang ditetapkan, bukan hasil tuning berdasarkan test.
