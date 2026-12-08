# DATASET AUDIT REPORT — RiceLeaf AI

Tanggal Audit: 2026-12-06  
Lokasi Dataset Asli *(Read-Only)*: `Dataset/RiceLeafDiseaseDetection.v4i.yolov8/`

---

## 1. Verifikasi Informasi Dasar Dataset

| Item | Referensi Awal (Halaman Dataset) | Hasil Verifikasi Lokal |
| :--- | :--- | :--- |
| **Jumlah Total Gambar** | ~7.896 gambar | **20.488 gambar** (`train`: 18.888, `valid`: 800, `test`: 800) |
| **Penyebab Perbedaan** | — | Subset `train` berisi hasil augmentasi Roboflow (~3× variasi per gambar dasar dari **6.296 stem unik** di `train`, ditambah 800 `valid` + 800 `test` = **7.896 gambar dasar**) |
| **Jumlah Kelas (`nc`)** | 8 kandidat kelas | **8 kelas** terverifikasi di `data.yaml` |
| **Daftar Kelas** | `BacterialLeafBlight`, `BrownSpot`, `HealthyRiceLeaf`, `LeafFolder`, `NeckBlast`, `RiceBlast`, `RiceTungro`, `SheathBlight` | **Sesuai 100%** dengan `data.yaml` |
| **Resolusi Gambar** | Tidak disebutkan | Seragam **`650 × 650` piksel** pada seluruh 20.488 gambar |

---

## 2. Audit Struktur & Integritas File

Pemeriksaan dilakukan pada seluruh **20.488** pasangan gambar–label menggunakan [audit_dataset.py](file:///c:/Users/radit/Utama%201/UNEJ/Semester%205/Visi%20Komputer/Tugas_Akhir_Visi/research_engine/data/audit_dataset.py):

| Pemeriksaan | `train` | `valid` | `test` | Total | Status |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Jumlah Gambar** | 18.888 | 800 | 800 | **20.488** | Terverifikasi |
| **Jumlah File Label (`.txt`)** | 18.888 | 800 | 800 | **20.488** | Terverifikasi |
| **Gambar tanpa Label** | 0 | 0 | 0 | **0** | Bersih |
| **Label tanpa Gambar** | 0 | 0 | 0 | **0** | Bersih |
| **Gambar Rusak (*Corrupted*)** | 0 | 0 | 0 | **0** | Bersih |
| **Class ID Tidak Terdaftar** | 0 | 0 | 0 | **0** | Bersih |
| **Bounding Box Out-of-Bounds / Non-Positif** | 0 | 0 | 0 | **0** | Bersih |
| **Label Kosong (0 baris)** | 2 | 0 | 0 | **2** | Perlu ditangani di working copy |
| **Label Format Poligon (`>5 token`)** | 10.260 file | 451 file | 431 file | **11.142 file (22.736 baris)** | **Temuan Kritis** |

### Temuan Kritis: Campuran Format Bounding Box & Poligon Segmentasi
Dari **100.582** baris label non-kosong pada seluruh dataset:
- **77.846 baris** menggunakan format YOLOv8 *bounding box* standar (`class_id xc yc w h`, 5 token).
- **22.736 baris** menggunakan format **YOLOv8 *polygon segmentation*** (`class_id x1 y1 x2 y2 ...`, 11–19+ token).
- Hal ini menyebabkan kelas tertentu (`HealthyRiceLeaf`, `RiceTungro`, `LeafFolder`, `SheathBlight`) tampak memiliki sangat sedikit *bounding box* jika hanya membaca baris 5-token.

---

## 3. Analisis Distribusi Kelas

Tabel berikut menyajikan distribusi **77.846 objek bounding box (5-token)** dari [CLASS_DISTRIBUTION.csv](file:///c:/Users/radit/Utama%201/UNEJ/Semester%205/Visi%20Komputer/Tugas_Akhir_Visi/CLASS_DISTRIBUTION.csv) **beserta** jumlah baris **poligon (`>5 token`)** yang terdeteksi pada audit lanjutan:

| ID | Nama Kelas | BBox `train` | BBox `valid` | BBox `test` | Total BBox (%) | Total Gambar (BBox) | Baris Poligon (`>5 token`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | `BacterialLeafBlight` | 19.036 | 674 | 1.019 | **20.729 (26,63%)** | 1.503 (7,34%) | 3.181 |
| 1 | `BrownSpot` | 7.344 | 292 | 284 | **7.920 (10,17%)** | 2.604 (12,71%) | 2 |
| 2 | `HealthyRiceLeaf` | 24 | 0 | 0 | **24 (0,03%)** | 12 (0,06%) | **3.471** |
| 3 | `LeafFolder` | 956 | 32 | 23 | **1.011 (1,30%)** | 146 (0,71%) | **7.143** |
| 4 | `NeckBlast` | 5.926 | 241 | 257 | **6.424 (8,25%)** | 2.594 (12,66%) | 3 |
| 5 | `RiceBlast` | 37.508 | 1.390 | 1.551 | **40.449 (51,96%)** | 2.306 (11,26%) | 1.439 |
| 6 | `RiceTungro` | 39 | 2 | 3 | **44 (0,06%)** | 41 (0,20%) | **4.567** |
| 7 | `SheathBlight` | 1.146 | 53 | 46 | **1.245 (1,60%)** | 634 (3,09%) | **2.930** |

### Analisis *Class Imbalance*
- **Ketimpangan tinggi pada anotasi BBox:** `RiceBlast` mendominasi **51,96%** total *bounding box* (40.449 objek), diikuti `BacterialLeafBlight` (**26,63%**), `BrownSpot` (**10,17%**), dan `NeckBlast` (**8,25%**).
- `HealthyRiceLeaf` dan `RiceTungro` memiliki **0 atau sangat sedikit BBox** pada `valid`/`test` karena hampir seluruh anotasinya berbentuk **poligon** (`3.471` dan `4.567` baris).

---

## 4. Pemeriksaan Visual Sampel Kelas

Visualisasi sampel disimpan pada [dataset_visualization/](file:///c:/Users/radit/Utama%201/UNEJ/Semester%205/Visi%20Komputer/Tugas_Akhir_Visi/dataset_visualization/). Hasil pengamatan visual pada keempat kelas yang diminta serta kelas lainnya:

1. **`RiceBlast`** ([samples_RiceBlast.png](file:///c:/Users/radit/Utama%201/UNEJ/Semester%205/Visi%20Komputer/Tugas_Akhir_Visi/dataset_visualization/samples_RiceBlast.png)):
   - Pada `RiceBlast-10-_png`, terlihat lesi khas berbentuk belah ketupat/oval dengan pusat abu-abu keputihan dan tepi cokelat kemerahan pada daun.
   - **Catatan kualitas:** Terdapat citra bernama `LeafFolder-995-_jpg` yang memiliki anotasi *bounding box* berlabel `RiceBlast` di tepi daun (indikasi *multi-label* atau potensi kebisingan label).
2. **`NeckBlast`** ([samples_NeckBlast.png](file:///c:/Users/radit/Utama%201/UNEJ/Semester%205/Visi%20Komputer/Tugas_Akhir_Visi/dataset_visualization/samples_NeckBlast.png)):
   - Secara biologis, *Neck Blast* menyerang leher malai padi (terlihat malai memutih/kering pada gambar). Namun pada sampel `NeckBlast-1-_jpg` dan `NeckBlast-100-_jpg`, *bounding box* justru ditempatkan pada **bercak kecil di daun hijau**, bukan pada leher malai. Anotasi kelas ini berisiko menimbulkan kebingungan (*label confusion*) dengan `BrownSpot`/`RiceBlast`.
3. **`BrownSpot`** ([samples_BrownSpot.png](file:///c:/Users/radit/Utama%201/UNEJ/Semester%205/Visi%20Komputer/Tugas_Akhir_Visi/dataset_visualization/samples_BrownSpot.png)):
   - Bercak cokelat bulat/oval dengan halo kekuningan pada helai daun (`BrownSpot-10-_jpg`), sesuai dengan gejala *Brown Spot* dan terlokalisasi cukup rapi.
4. **`BacterialLeafBlight`** ([samples_BacterialLeafBlight.png](file:///c:/Users/radit/Utama%201/UNEJ/Semester%205/Visi%20Komputer/Tugas_Akhir_Visi/dataset_visualization/samples_BacterialLeafBlight.png)):
   - Terlihat garis/hawar memanjang kekuningan hingga mengering di sepanjang tepi/helai daun (`BacterialLeafBlight-1000-_jpg`). Pada `BacterialLeafBlight-100-_jpg`, lesi panjang dianotasi sebagai rangkaian banyak kotak kecil berurutan di tepi daun.
5. **Kelas Lainnya (`HealthyRiceLeaf`, `LeafFolder`, `RiceTungro`, `SheathBlight`)**:
   - `HealthyRiceLeaf` hanya memiliki 24 BBox (beberapa berukuran sangat kecil seperti titik pada `HealthyRiceLeaf-516-_jpg`) karena mayoritas anotasinya berbentuk poligon.
   - `LeafFolder`, `RiceTungro`, dan `SheathBlight` umumnya memiliki kotak besar yang mencakup satu helai/bagian daun, dan mayoritas labelnya berbentuk poligon.

---

## 5. Audit Duplikasi & Potensi *Data Leakage*

| Metode Deteksi | Dalam Split yang Sama | Lintas Split (`train` / `valid` / `test`) |
| :--- | :---: | :---: |
| **Exact MD5 Hash** | 0 grup | **0 grup** (tidak ada file identik byte-per-byte lintas split) |
| **Roboflow Base Stem** (sebelum `.rf.`) | 6.296 grup (augmentasi `train`) | **0 grup** (split dilakukan sebelum augmentasi Roboflow) |
| **Exact dHash (Perceptual Hash 64-bit)** | 311 grup | **18 grup** (potensi *near-duplicate* lintas split) |

- **Temuan Penting:** Meskipun Roboflow tidak membocorkan hasil augmentasi dari gambar yang sama ke `valid`/`test` (`roboflow_stem_cross_split = 0`), ditemukan **18 grup *near-duplicate*** lintas split berdasarkan *dHash* (misalnya `BrownSpot-387` di `train` vs `BrownSpot-388` di `valid`; `RiceTungro-495` di `train` vs `RiceTungro-494` di `test`; `RiceTungro-521..524` di `train` vs `525` di `valid`). Ini mengindikasikan foto berurutan (*burst/consecutive shots*) dari daun yang hampir identik masuk ke split berbeda.

---

## 6. Rekomendasi Pemilihan Kelas & Kesimpulan Kelayakan

### Rekomendasi Pemilihan Kelas (Menunggu Persetujuan Anda)
Berdasarkan jumlah data, kualitas anotasi BBox, dan prioritas penelitian Anda:
1. **Opsi 1 — 3 Kelas Prioritas (`BacterialLeafBlight`, `BrownSpot`, `RiceBlast`):**
   - Ketiganya memiliki jumlah BBox terbesar (`20.729`, `7.920`, `40.449`), representasi lengkap di `train`/`valid`/`test`, dan gejala daun yang berbeda secara visual.
   - *Catatan:* Tetap perlu mengonversi `1.439` baris poligon `RiceBlast` dan `3.181` baris poligon `BacterialLeafBlight` menjadi BBox pada *working copy*.
2. **Opsi 2 — 4 Kelas Prioritas (`+ HealthyRiceLeaf`):**
   - **Sangat disarankan** jika ingin aplikasi web *RiceLeaf AI* mampu mengenali daun sehat (*Healthy*) secara eksplisit, **dengan syarat** mengonversi `3.471` baris poligon `HealthyRiceLeaf` menjadi BBox (atau *bounding box* daun utuh) pada *working copy* agar `valid` dan `test` terisi.
3. **Alasan tidak langsung memasukkan `NeckBlast` pada tahap awal:**
   - Dari inspeksi visual, anotasi `NeckBlast` sering menandai bercak kecil pada daun alih-alih leher malai, sehingga berpotensi menurunkan presisi pembedaan terhadap `BrownSpot`/`RiceBlast`.

### Kesimpulan Kelayakan Dataset
**Dataset LAYAK digunakan untuk eksperimen penelitian**, **dengan syarat dilakukan pembersihan non-destruktif pada *working copy*** (tanpa mengubah `Dataset/` asli) sebelum training dimulai:
1. Konversi seluruh label poligon (`>5 token`) menjadi *bounding box* (`xc yc w h`) pada *working copy*.
2. Tangani 2 file label kosong di `train` (`BrownSpot-498-`, `NeckBlast-292-`).
3. Bersihkan atau keluarkan 18 grup *near-duplicate* lintas split dari `train` (atau pindahkan) agar evaluasi `valid`/`test` bebas dari *data leakage*.
4. Konfirmasi pilihan kelas (Opsi 1: 3 kelas penyakit, Opsi 2: 4 kelas + `HealthyRiceLeaf`, atau 8 kelas penuh).
