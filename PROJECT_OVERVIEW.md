# PROJECT OVERVIEW — RiceLeaf AI

## 1. Judul Penelitian
**Pengembangan Model Lightweight YOLOv8n Berbasis Convolutional Block Attention Module (CBAM) untuk Deteksi Penyakit Daun Padi pada Perangkat Edge.**

## 2. Deskripsi Singkat
Proyek ini menggabungkan dua komponen utama dalam satu repository terstruktur:
1. **Research Engine (`research_engine/`)**: Pipeline eksperimen Computer Vision untuk melatih, memodifikasi arsitektur (`YOLOv8n + CBAM`), mengevaluasi metrik deteksi & efisiensi, serta mengekspor model ke format ringan (`ONNX`).
2. **RiceLeaf AI Web (`web_app/`)**: Aplikasi web lokal (*Smart Rice Leaf Disease Detection*) berbasis FastAPI + SQLite + React/TypeScript yang menyajikan antarmuka interaktif untuk deteksi penyakit daun padi secara lokal.

## 3. Dataset (Working Copy 4 Kelas Prioritas)
- **Dataset Asli (*Read-Only*):** `Dataset/RiceLeafDiseaseDetection.v4i.yolov8/` (`20.488` citra, `8` kelas).
- **Working Copy Bersih (`dataset_working/riceleaf_4classes/`):** `10.192` gambar (`train`: `9.421`, `valid`: `371`, `test`: `400`) & `77.212` *bounding box* pada **4 kelas prioritas**:
  0. `BacterialLeafBlight`
  1. `BrownSpot`
  2. `RiceBlast`
  3. `HealthyRiceLeaf`

## 4. Ruang Lingkup Eksperimen Final
1. **Experiment A:** `YOLOv8n` Baseline.
2. **Experiment B:** `YOLOv8n + CBAM` (*Channel Attention* + *Spatial Attention*).
*(Catatan: Skenario Knowledge Distillation dan Teacher YOLOv8m dibatalkan dari ruang lingkup akhir penelitian).*
