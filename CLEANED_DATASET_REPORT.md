# CLEANED DATASET REPORT — RiceLeaf AI (4 Kelas Prioritas)

Tanggal Pembuatan: 2026-12-06  
Dataset Original *(Read-Only, Utuh)*: `Dataset/RiceLeafDiseaseDetection.v4i.yolov8/`  
Working Copy *(Cleaned 4-Class)*: `dataset_working/riceleaf_4classes/`  
Script Pemrosesan: [prepare_working_dataset.py](file:///c:/Users/radit/Utama%201/UNEJ/Semester%205/Visi%20Komputer/Tugas_Akhir_Visi/research_engine/data/prepare_working_dataset.py)

---

## 1. Ringkasan Pemetaan Kelas (0-Indexed)

| New Class ID | Nama Kelas | Original Class ID | Status |
| :---: | :--- | :---: | :--- |
| **0** | `BacterialLeafBlight` | 0 | Dipertahankan + konversi poligon |
| **1** | `BrownSpot` | 1 | Dipertahankan + konversi poligon |
| **2** | `RiceBlast` | 5 | Dipertahankan + konversi poligon |
| **3** | `HealthyRiceLeaf` | 2 | Dipertahankan + konversi poligon |

---

## 2. Perbandingan Sebelum & Sesudah Pembersihan

### A. Jumlah Gambar & Bounding Box per Split

| Split | Sebelum (8 Kelas Asli) | Dikeluarkan: Label Kosong | Dikeluarkan: Hanya Kelas Non-Prioritas | Dikeluarkan: Near-Duplicate Lintas Split | Sesudah (4 Kelas Bersih) | Total BBox Sesudah |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`train`** | 18.888 | 2 | 9.464 | 1 | **9.421** | **71.335** |
| **`valid`** | 800 | 0 | 429 | 0 *(di 4 kelas)* | **371** | **2.686** |
| **`test`** | 800 | 0 | 400 | 0 | **400** | **3.191** |
| **Total** | **20.488** | **2** | **10.293** | **1** | **10.192** | **77.212** |

### B. Penanganan 2 File Label Kosong (`train`)
1. `train/BrownSpot-498-_jpg.rf.0aa5ae6a8d1c8f052f6ef34469ce5a2a.jpg`: Setelah diperiksa secara visual, citra **memiliki bercak cokelat (*BrownSpot*) pada daun**, namun label `.txt`-nya kosong. **Keputusan:** Dikeluarkan dari *working copy* agar tidak melatih model menganggap lesi `BrownSpot` sebagai latar belakang.
2. `train/NeckBlast-292-_jpg.rf.981910bf5b943d4447ef0c87f363eb70.jpg`: Menampilkan malai padi (*NeckBlast*) yang tidak termasuk dalam 4 kelas prioritas. **Keputusan:** Dikeluarkan dari *working copy*.

---

## 3. Distribusi Kelas Setelah Pembersihan

| ID | Nama Kelas | `train` (Obj / Img) | `valid` (Obj / Img) | `test` (Obj / Img) | Total Objek (%) | Total Gambar (%) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **0** | `BacterialLeafBlight` | 21.946 / 2.388 | 797 / 85 | 1.167 / 116 | **23.910 (30,97%)** | **2.589 (25,40%)** |
| **1** | `BrownSpot` | 7.341 / 2.404 | 292 / 99 | 286 / 101 | **7.919 (10,26%)** | **2.604 (25,55%)** |
| **2** | `RiceBlast` | 38.805 / 2.361 | 1.459 / 96 | 1.624 / 106 | **41.888 (54,25%)** | **2.563 (25,15%)** |
| **3** | `HealthyRiceLeaf` | 3.243 / 2.268 | 138 / 91 | 114 / 77 | **3.495 (4,53%)** | **2.436 (23,90%)** |

---

## 4. Validasi Pasca-Pembersihan
`missing_pairs`: **0** | `empty_labels`: **0** | `non_5_token_lines`: **0** | `out_of_bounds_boxes`: **0** | `cross_split_md5`: **0** | `cross_split_dhash`: **0**.
