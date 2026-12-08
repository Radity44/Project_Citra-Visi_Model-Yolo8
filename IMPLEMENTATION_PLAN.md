# IMPLEMENTATION PLAN — RiceLeaf AI

Rencana pengerjaan disesuaikan dengan ruang lingkup akhir penelitian (**Experiment A: `YOLOv8n` Baseline** dan **Experiment B: `YOLOv8n + CBAM`**) serta batasan hardware laptop (RAM 12 GB, RTX 3050 6 GB VRAM).

## Fase 1: Audit & Preprocessing Dataset *(Selesai)*
- Audit dataset asli non-destruktif (`DATASET_AUDIT.md`, `CLASS_DISTRIBUTION.csv`).
- Pembuatan *working copy* 4 kelas (`dataset_working/riceleaf_4classes/`), konversi `8.093` poligon → *bounding box*, penanganan 2 label kosong, dan eliminasi *near-duplicate* lintas split (`notebooks/01_Dataset_Preprocessing.ipynb`).

## Fase 2: Experiment A — `YOLOv8n` Baseline *(Selesai)*
- Training `YOLOv8n` (`imgsz=640`, `batch=4`, `epochs=50`, `amp=True`, `AdamW`, `lr0=0.001`, `seed=42`).
- Evaluasi pada `test` split (`400` gambar) & ekspor ONNX.

## Fase 3: Experiment B — `YOLOv8n + CBAM` *(Selesai)*
- Integrasi modular `CBAM` (*Channel + Spatial Attention*) pada Backbone P5 (`SPPF`) dan Neck (`P3, P4, P5`) dengan transfer bobot struktural `319/367` tensor.
- Training dengan konfigurasi identik (`workers=1` untuk efisiensi RAM), evaluasi pada `test` split (`400` gambar), & ekspor ONNX.

## Fase 4: Audit Komparatif & Aplikasi Web Lokal `RiceLeaf AI` *(Selesai)*
- Audit menyeluruh Experiment A vs B (`FINAL_EXPERIMENT_A_B_AUDIT.md`).
- Aplikasi web lokal (`web_app/backend/` + `web_app/frontend/`) siap digunakan untuk inferensi dan visualisasi hasil.
*(Catatan: Tahap Knowledge Distillation dan Teacher YOLOv8m dibatalkan).*
