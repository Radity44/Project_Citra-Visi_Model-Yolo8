# DATASET ISSUES LOG

Daftar masalah yang ditemukan selama audit non-destruktif pada `Dataset/RiceLeafDiseaseDetection.v4i.yolov8/`.

---

## 1. Masalah Kritis (Wajib Ditangani Sebelum Training)

### Issue #1: Campuran Label Format Poligon Segmentasi dan Bounding Box
- **Dampak:** **22.736 baris label** pada **11.142 file** (`10.260 train`, `451 valid`, `431 test`) berformat poligon (`class_id x1 y1 x2 y2 ...`, 11–19+ token), bukan format deteksi objek 5-token (`class_id xc yc w h`).
- **Sebaran per kelas:**
  - `LeafFolder` (ID 3): 7.143 baris poligon
  - `RiceTungro` (ID 6): 4.567 baris poligon
  - `HealthyRiceLeaf` (ID 2): 3.471 baris poligon
  - `BacterialLeafBlight` (ID 0): 3.181 baris poligon
  - `SheathBlight` (ID 7): 2.930 baris poligon
  - `RiceBlast` (ID 5): 1.439 baris poligon
  - `NeckBlast` (ID 4): 3 baris poligon
  - `BrownSpot` (ID 1): 2 baris poligon
- **Contoh file:**
  - `train/20231006_163255_jpg.rf.0eb32a1c2261bb023181313db3a9b862.txt:L1 (tokens=19)`
  - `train/aug_0_9894_jpg.rf.16910bb447d50d8d18641ad55cb94a85.txt:L1 (tokens=13)`
- **Rekomendasi Perbaikan (pada *working copy*):** Konversi koordinat poligon `(x1, y1, ..., xn, yn)` menjadi *axis-aligned bounding box* `(xc, yc, w, h)` secara matematis.

### Issue #2: Potensi *Near-Duplicate Data Leakage* Lintas Split (18 Grup dHash)
- **Dampak:** Meskipun `exact MD5` dan `Roboflow base stem` lintas split bernilai `0`, terdapat **18 grup citra** dengan nilai *64-bit dHash* identik yang tersebar di antara `train`, `valid`, dan `test` (umumnya foto berurutan dengan nomor urut berdekatan).
- **Contoh grup lintas split:**
  - `train/BrownSpot-387-_jpg...` ↔ `valid/BrownSpot-388-_jpg...`
  - `train/RiceTungro-495-_jpg...` ↔ `test/RiceTungro-494-_jpg...`
  - `train/RiceTungro-516-_jpg...` ↔ `valid/RiceTungro-515-_jpg...`
  - `train/RiceTungro-521..524-_jpg...` ↔ `valid/RiceTungro-525-_jpg...`
  - `train/RiceTungro-568-_jpg...` ↔ `test/RiceTungro-567-_jpg...`
- **Rekomendasi Perbaikan (pada *working copy*):** Hapus entri `train` yang memiliki *dHash* identik dengan `valid` atau `test` (menyisakan data `valid` dan `test` tetap bersih untuk evaluasi).

---

## 2. Masalah Sedang / Ringan

### Issue #3: File Label Kosong (2 File di `train`)
- `train/BrownSpot-498-_jpg.rf.0aa5ae6a8d1c8f052f6ef34469ce5a2a.txt`
- `train/NeckBlast-292-_jpg.rf.981910bf5b943d4447ef0c87f363eb70.txt`
- **Rekomendasi Perbaikan:** Verifikasi apakah kedua gambar memang *background-only* atau kehilangan anotasi; keluarkan dari *working copy* jika bukan sampel negatif yang disengaja.

### Issue #4: Anotasi `NeckBlast` & Label Silang pada Sampel Visual
- Pada inspeksi visual [samples_NeckBlast.png](file:///c:/Users/radit/Utama%201/UNEJ/Semester%205/Visi%20Komputer/Tugas_Akhir_Visi/dataset_visualization/samples_NeckBlast.png), kotak anotasi `NeckBlast` sering menandai bercak kecil pada daun hijau, bukan pada leher malai.
- Pada [samples_RiceBlast.png](file:///c:/Users/radit/Utama%201/UNEJ/Semester%205/Visi%20Komputer/Tugas_Akhir_Visi/dataset_visualization/samples_RiceBlast.png), terdapat citra `LeafFolder-995-_jpg` yang memiliki kotak berlabel `RiceBlast`.
- **Rekomendasi:** Pertimbangkan untuk mengecualikan `NeckBlast` dari eksperimen awal dan fokus pada 3–4 kelas prioritas (`BrownSpot`, `RiceBlast`, `BacterialLeafBlight`, dan opsional `HealthyRiceLeaf`).

### Issue #5: Ketidakseimbangan Kelas (*Class Imbalance*)
- Pada baris BBox 5-token, `RiceBlast` memiliki `40.449` objek (51,96%), sedangkan `HealthyRiceLeaf` hanya `24` (0,03%) dan `RiceTungro` `44` (0,06%). Setelah konversi poligon-ke-bbox, distribusi akan lebih seimbang untuk kelas berpoligon, namun `RiceBlast` dan `BacterialLeafBlight` tetap jauh lebih padat per gambar.
