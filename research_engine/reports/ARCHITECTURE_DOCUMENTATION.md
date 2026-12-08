# ARCHITECTURE DOCUMENTATION — RiceLeaf AI Research Engine

## 1. Ringkasan Eksperimen Final

| Eksperimen | Model | Peran | Konfigurasi Utama |
| :--- | :--- | :--- | :--- |
| **Experiment A** | `YOLOv8n` | Baseline Lightweight | `imgsz=640`, `batch=4`, `workers=2`, `amp=True`, `AdamW (lr0=0.001)` |
| **Experiment B** | `YOLOv8n + CBAM` | Attention Lightweight | Sama dengan Baseline (`workers=1`) + 4 modul `CBAM` terintegrasi |

*(Catatan: Experiment C Knowledge Distillation dan Experiment D Teacher YOLOv8m dibatalkan dan tidak termasuk dalam ruang lingkup akhir penelitian).*

## 2. Integrasi Attention Mechanism (`CBAM`) pada `YOLOv8n`
- **Lokasi Pemasangan CBAM:** Layer `10` (Backbone P5 setelah `SPPF`, `256 ch`) dan Layers `17, 21, 25` (Neck P3 `64 ch`, P4 `128 ch`, P5 `256 ch` sebelum `Detect` head).
- **Alasan Pemilihan:** Menggabungkan *Channel Attention* dan *Spatial Attention* untuk menonjolkan lesi penyakit kecil/memanjang pada daun padi dengan tambahan `19.336` parameter CBAM.
- **Transfer Bobot Struktural:** `319/367` tensor dari `yolov8n.pt` (Backbone + Neck + box/feature Detect Head) ditransfer melalui `transfer_yolov8n_to_cbam()`.
