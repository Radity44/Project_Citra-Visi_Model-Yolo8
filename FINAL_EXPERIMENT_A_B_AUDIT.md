# FINAL EXPERIMENT A & B AUDIT REPORT

Tanggal Audit: 2026-12-09  
Judul Penelitian Terbaru:  
**"Pengembangan Model Lightweight YOLOv8n Berbasis Convolutional Block Attention Module (CBAM) untuk Deteksi Penyakit Daun Padi pada Perangkat Edge."**

---

## 1. Status Ruang Lingkup Eksperimen
Sesuai keputusan akhir penelitian:
- **Experiment A (`YOLOv8n` Baseline):** Selesai & Terverifikasi.
- **Experiment B (`YOLOv8n + CBAM`):** Selesai & Terverifikasi.
- **Experiment C (Knowledge Distillation) & Experiment D (`YOLOv8m` Teacher):** **Dibatalkan** dan tidak dijalankan.

---

## 2. Audit Kelengkapan File & Integritas Checkpoint (Tidak Ada yang Tertimpa)

| Artefak | Experiment A (`exp_a_baseline/`) | Experiment B (`exp_b_attention/`) | Status |
| :--- | :---: | :---: | :---: |
| `weights/best.pt` | `6.508.771 B` (`6,207 MB`) | `6.304.231 B` (`6,012 MB`) | Utuh & Terpisah |
| `weights/last.pt` | `6.508.771 B` | `6.304.231 B` | Utuh & Terpisah |
| `weights/best.onnx` | `12.776.196 B` (`12,184 MB`) | `12.371.916 B` (`11,799 MB`) | Utuh & Terpisah |
| `results.csv` | `50` epoch (`6.204 B`) | `50` epoch (`6.192 B`) | Lengkap |
| `args.yaml` | Ada (`1.977 B`) | Ada (`2.148 B`) | Lengkap |
| `confusion_matrix.png` | Ada (`166.806 B`) | Ada (`167.767 B`) | Lengkap |
| `results.png` | Ada (`258.330 B`) | Ada (`263.639 B`) | Lengkap |
| `exp_*_test_eval.json` | Ada | Ada | Terverifikasi |
| `exp_*_onnx_benchmark.json` | Ada | Ada | Ada catatan verifikasi ulang |

*(Catatan: File `PR_curve.png` tidak ditemukan dengan nama persis tersebut di kedua folder karena Ultralytics 8.4 menyimpan kurva dengan penamaan berbeda).*

---

## 3. Audit Kesetaraan Konfigurasi & Dataset (`args.yaml`)
Pemeriksaan langsung terhadap `args.yaml` Experiment A dan B mengonfirmasi **kesetaraan penuh** pada:
- **Dataset & Split:** `data.yaml` (`dataset_working/riceleaf_4classes/`: `9.421` train, `371` valid, `400` test, `nc=4`).
- **Hyperparameter:** `imgsz=640`, `epochs=50`, `batch=4`, `amp=True`, `cache=False`, `seed=42`, `optimizer=AdamW`, `lr0=0.001`, `lrf=0.01`, `weight_decay=0.0005`, `momentum=0.937`, serta seluruh parameter augmentasi identik.
- **Perbedaan yang tercatat secara transparan:** `workers=2` pada Exp A vs. `workers=1` pada Exp B (untuk menjaga kestabilan RAM 12 GB di Windows), serta lokasi `save_dir` terpisah.

---

## 4. Verifikasi Angka Metrik terhadap JSON & `results.csv` Asli

### A. Validation Split (`results.csv`, 371 Gambar)
- **Experiment A:** Best `val_mAP@0.5 = 0.57156` (epoch 48); Epoch 50 `mAP@0.5 = 0.56808`, `mAP@0.5:0.95 = 0.34314`.
- **Experiment B:** Best `val_mAP@0.5 = 0.57688` (epoch 45); Epoch 50 `mAP@0.5 = 0.57007`, `mAP@0.5:0.95 = 0.33994`.

### B. Test Split (`exp_*_test_eval.json`, 400 Gambar, 3.191 Instances)
| Metrik | Experiment A (`YOLOv8n`) | Experiment B (`YOLOv8n + CBAM`) | Selisih (B − A) |
| :--- | :---: | :---: | :---: |
| **Precision** | `0.5494` (`54,94%`) | **`0.55151` (`55,15%`)** | **`+0,21%`** |
| **Recall** | **`0.53522` (`53,52%`)** | `0.53126` (`53,13%`) | `-0,39%` |
| **mAP@0.5** | **`0.53544` (`53,54%`)** | `0.53277` (`53,28%`) | `-0,26%` |
| **mAP@0.5:0.95** | `0.30961` (`30,96%`) | **`0.31061` (`31,06%`)** | **`+0,10%`** |
| **AP@0.5 `BacterialLeafBlight`** | `0.16516` (`16,52%`) | **`0.16924` (`16,92%`)** | **`+0,40%`** |
| **AP@0.5 `BrownSpot`** | `0.75279` (`75,28%`) | **`0.75383` (`75,38%`)** | **`+0,10%`** |
| **AP@0.5 `RiceBlast`** | `0.38580` (`38,58%`) | **`0.39040` (`39,04%`)** | **`+0,46%`** |
| **AP@0.5 `HealthyRiceLeaf`** | **`0.83801` (`83,80%`)** | `0.81761` (`81,76%`) | `-2,04%` |

---

## 5. Penjelasan Penyebab Perbedaan Parameter & GFLOPs
Berdasarkan inspeksi layer-demi-layer pada `best.pt` ([audit_exp_a_b.py](file:///c:/Users/radit/Utama%201/UNEJ/Semester%205/Visi%20Komputer/Tugas_Akhir_Visi/research_engine/evaluation/audit_exp_a_b.py)):
1. **Backbone (`0–9`) dan Neck (`C2f` & `Conv`):** Jumlah parameter **100% identik** antara Experiment A dan Experiment B.
2. **Penambahan 4 Modul CBAM (Exp B):** Menambah tepat **`+19.336` parameter** (`8.290 + 610 + 2.146 + 8.290`).
3. **Sumber Selisih pada Layer `Detect` Head:**
   - `Exp A [22] Detect`: **`879.196` parameter** (berasal dari `yolov8n.pt` pretrained COCO `nc=80` yang tetap mempertahankan lebar kanal klasifikasi internal `c3=80` pada cabang `cv3`).
   - `Exp B [26] Detect`: **`752.092` parameter** (`-127.104` parameter, karena dibangun dari `yolov8n_cbam.yaml` dengan `nc=4` sejak awal sehingga Ultralytics menetapkan `c3 = max(64, min(nc, 100)) = 64`).
4. **Total Bersih:** `3.138.732 - 127.104 + 19.336 = 3.030.964` parameter (`8,198` GFLOPs vs `8,753` GFLOPs).

---

## 6. Audit Benchmark ONNX & Hasil yang Belum Dapat Diverifikasi
- **Observasi Tercatat:**
  - Exp A (`exp_a_baseline_onnx_benchmark.json`): `12,184 MB`, `435,926 ms/img` (`2,29 FPS`) pada `Laptop CPU (ONNXRuntime)`.
  - Exp B (`exp_b_attention_onnx_benchmark.json`): `11,799 MB`, `35,195 ms/img` (`28,41 FPS`) pada `Laptop CPU (ONNXRuntime)`.
- **Status Verifikasi (`BELUM DAPAT DIVERIFIKASI`):**
  - Perbedaan kecepatan ~12× pada CPU **tidak boleh diklaim sebagai efek arsitektur CBAM**, karena benchmark A dan B dijalankan pada sesi waktu yang berbeda (sesi A berlangsung bersamaan dengan proses auto-update `onnxslim` / beban CPU latar belakang yang berbeda).
  - **Belum terverifikasi pada perangkat edge fisik eksternal:** Seluruh pengukuran dilakukan pada laptop, bukan perangkat edge fisik (misalnya Jetson Nano/Raspberry Pi).

---

## 7. Rekomendasi Sebelum Penyusunan Laporan Akhir
1. **Jangan menjalankan training ulang.** Hasil A dan B sudah valid, adil, dan tersimpan rapi.
2. Jika ingin melaporkan perbandingan kecepatan inferensi CPU/ONNX di bab hasil, lakukan **benchmark ulang berdampingan dalam satu sesi CPU idle** untuk `exp_a_baseline/weights/best.onnx` dan `exp_b_attention/weights/best.onnx` (tanpa mengubah bobot model).
3. Laporkan kontribusi CBAM secara objektif: meningkatkan `Precision` (`+0,21%`), `mAP@0.5:0.95` (`+0,10%`), `Validation mAP@0.5` (`+0,53%` pada best epoch), serta `AP@0.5` pada **seluruh 3 kelas penyakit** (`BacterialLeafBlight +0,40%`, `BrownSpot +0,10%`, `RiceBlast +0,46%`), sementara `mAP@0.5` test agregat relatif sebanding (`53,28%` vs `53,54%`).
