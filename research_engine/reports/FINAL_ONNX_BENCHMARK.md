# FINAL ONNX BENCHMARK REPORT (SIDE-BY-SIDE: EXPERIMENT A vs B)

Tanggal Benchmark: 2026-12-09  
File Data Mentah: [final_onnx_benchmark.json](file:///c:/Users/radit/Utama%201/UNEJ/Semester%205/Visi%20Komputer/Tugas_Akhir_Visi/research_engine/reports/final_onnx_benchmark.json)  
Script Pengujian: [benchmark_onnx_ab.py](file:///c:/Users/radit/Utama%201/UNEJ/Semester%205/Visi%20Komputer/Tugas_Akhir_Visi/research_engine/evaluation/benchmark_onnx_ab.py)

---

## 1. Protokol Pengujian
- **Runtime:** `ONNXRuntime 1.23.2` (`CPUExecutionProvider`, `ORT_ENABLE_ALL`).
- **Input:** Tensor `float32` berukuran `(1, 3, 640, 640)` dari citra uji nyata yang di-*preprocess* **satu kali** di luar loop waktu (tidak mencakup I/O disk maupun visualisasi).
- **Warm-up & Iterasi:** `20` iterasi *warm-up* per model, dilanjutkan `100` iterasi pengukuran per model dengan jadwal seimbang **ABBA** (`50A → 50B → 50B → 50A`).
- **Lingkungan Uji:** Laptop CPU (`Intel Core i5-12450HX`) sebagai simulasi awal (bukan perangkat edge fisik eksternal).

---

## 2. Tabel Perbandingan Hasil Benchmark ONNX

| Metrik | Experiment A (`YOLOv8n` Baseline) | Experiment B (`YOLOv8n + CBAM`) | Catatan |
| :--- | :---: | :---: | :--- |
| **Ukuran File `.onnx`** | `12,184 MB` | `11,799 MB` | Selisih `-0,385 MB` |
| **Median Latency** | **`34,087 ms`** | **`32,565 ms`** | Metrik paling stabil terhadap *spike* |
| **Mean Latency** | `45,223 ms` | `36,686 ms` | Dipengaruhi varians/outlier CPU |
| **P95 Latency** | `96,718 ms` | `54,279 ms` | — |
| **Std Latency** | `60,798 ms` | `14,476 ms` | Varians tinggi pada Exp A |
| **FPS (berbasis Median)** | **`29,34 FPS`** | **`30,71 FPS`** | Relatif sebanding (~`30 FPS`) |
| **FPS (berbasis Mean)** | `22,11 FPS` | `27,26 FPS` | — |

---

## 3. Telemetri Sistem & Validitas Konsistensi
- **CPU Utilization:** `18,5%` (sebelum) → `62,9%` (sesudah).
- **RAM Tersedia:** `1,78 GB` (sebelum) → `1,61 GB` (sesudah) | **Process RSS:** `184,08 MB`.
- **Status Konsistensi (`benchmark_consistent`):** **`false`** — rasio `std / mean` melebihi ambang `0,35` pada kedua model (`1,34` pada Exp A dan `0,39` pada Exp B) akibat fluktuasi penjadwalan CPU latar belakang di Windows.

---

## 4. Kesimpulan Objektif
1. Pengukuran berdampingan membuktikan bahwa perbedaan ekstrem pada benchmark terpisah sebelumnya (`2,29 FPS` vs `28,41 FPS`) hanyalah artefak sesi yang berbeda.
2. Pada pengujian berdampingan, **median latency** kedua model hampir identik (`34,087 ms` / `29,34 FPS` untuk `YOLOv8n` vs. `32,565 ms` / `30,71 FPS` untuk `YOLOv8n + CBAM`).
3. Karena `benchmark_consistent = false` (varians `std` tinggi pada CPU Windows), **tidak ada klaim peningkatan kecepatan inferensi** antara Experiment A dan Experiment B; keduanya memiliki kecepatan inferensi CPU yang **setara (~30 FPS median)** pada simulasi laptop.
