# Dataset Configuration Directory

Folder ini menyimpan konfigurasi dataset eksperimen yang terpisah dari dataset asli di `Dataset/RiceLeafDiseaseDetection.v4i.yolov8/`.

- `data_original_readonly.yaml`: Referensi skema 8 kelas asli (hanya untuk baca/audit).
- Konfigurasi *working copy* (konversi poligon → bounding box, pembersihan *near-duplicate*, dan seleksi kelas prioritas) **belum dibuat** dan menunggu persetujuan pengguna terhadap hasil audit di `DATASET_AUDIT.md`.
