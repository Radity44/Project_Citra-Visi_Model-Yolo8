# RESEARCH GAP ANALYSIS

Analisis kesenjangan penelitian (*research gap*) ini disusun secara ketat berdasarkan bukti dari kelima jurnal yang ditinjau. Sesuai kaidah ilmiah, analisis ini **tidak mengklaim** bahwa suatu metode belum pernah digunakan di seluruh literatur global, melainkan memetakan celah yang teridentifikasi dari kelima rujukan utama serta memisahkan secara tegas antara **fakta dari artikel** dan **interpretasi/peluang penelitian**.

---

## 1. Pemetaan Celah Penelitian pada 6 Aspek Kunci

### A. Efisiensi Model Deteksi Penyakit Daun Padi
- **Fakta yang didukung langsung oleh kelima jurnal:**
  - Dari lima jurnal, hanya **Yasid et al. (2026)** yang menerapkan model deteksi objek ringan (`YOLOv8n`) pada penyakit daun padi, namun artikel tersebut belum melaporkan ukuran parameter, FLOPs, ukuran file model, maupun perbandingan efisiensi antar varian/kompresi model *(hal. 4, 8–10 / hlm. 350, 354–356)*.
  - Tiga jurnal lain berfokus pada tugas **klasifikasi citra** (*Nurdiana et al., 2025; Tubuon et al., 2026; Soekarta et al., 2023*), yang tidak memberikan informasi lokasi (*bounding box*) lesi penyakit pada daun, sementara **Fadli et al. (2026)** menggunakan `YOLOv11s` untuk hama cabai (bukan penyakit daun padi).
- **Interpretasi & peluang penelitian:**
  - Diperlukan eksplorasi model deteksi objek ringan generasi terbaru untuk penyakit daun padi yang tidak hanya mengejar akurasi, tetapi juga mengoptimalkan efisiensi arsitektur secara terukur.

### B. Penggunaan Attention Mechanism
- **Fakta yang didukung langsung oleh kelima jurnal:**
  - Dari kelima jurnal, hanya **Nurdiana et al. (2025)** yang mengintegrasikan mekanisme atensi (*Multi-Head Attention* pada arsitektur CCT untuk klasifikasi daun padi) *(hal. 4–5 / hlm. 142–143)*.
  - Kedua penelitian deteksi objek berbasis YOLO (**Yasid et al., 2026** pada `YOLOv8n`; **Fadli et al., 2026** pada `YOLOv11s`) masih menggunakan arsitektur standar tanpa modifikasi *attention mechanism* tambahan. Selain itu, **Fadli et al. (2026)** secara eksplisit mencatat masih tingginya kesalahan pada objek kecil yang warnanya mirip daun (*background*) *(hal. 11)*.
- **Interpretasi & peluang penelitian:**
  - Penambahan *attention mechanism* ringan (misalnya *channel/spatial attention* seperti CBAM, ECA, atau *Coordinate Attention*) pada *backbone/neck* Lightweight YOLO berpotensi membantu model memfokuskan representasi fitur pada area lesi penyakit yang kecil dan berlatar kompleks.

### C. Penggunaan Knowledge Distillation
- **Fakta yang didukung langsung oleh kelima jurnal:**
  - **Tidak satu pun** dari kelima jurnal yang ditinjau menerapkan metode **Knowledge Distillation (KD)** (transfer pengetahuan dari model *Teacher* berkapasitas besar ke model *Student* ringan).
  - Upaya peningkatan performa pada kelima jurnal masih bertumpu pada: optimasi *hyperparameter* (*Fadli et al., 2026*), kombinasi skenario *batch/epoch* (*Yasid et al., 2026*), arsitektur hybrid CNN-Transformer (*Nurdiana et al., 2025*), serta augmentasi data sintetis GAN (*Tubuon et al., 2026*).
- **Interpretasi & peluang penelitian:**
  - Knowledge Distillation menjadi peluang strategis untuk mentransfer kemampuan representasi fitur dari model detektor *Teacher* yang lebih besar ke *Student* Lightweight YOLO tanpa menambah beban parameter maupun latensi saat inferensi di perangkat edge.

### D. Trade-off Akurasi dan Kompleksitas Model
- **Fakta yang didukung langsung oleh kelima jurnal:**
  - **Yasid et al. (2026)** mencatat adanya *trade-off* antara akurasi dan waktu komputasi pada konfigurasi terbaiknya (`mAP50 = 76,5%` membutuhkan waktu lebih lama dibanding skenario lain) *(hal. 10 / hlm. 356)*.
  - **Soekarta et al. (2023)** menggunakan arsitektur berat `VGG16` yang mengalami *overfitting* besar (98% train vs. 82–84% validasi) *(hal. 143, 148, 150)*.
  - **Tubuon et al. (2026)** membandingkan `EfficientNetB0` (lebih ringan) dan `ResNet50` (lebih berat) serta memperoleh akurasi uji yang sama (`98,20%`), namun tidak mengukur perbedaan kompleksitas/kecepatan inferensinya *(hal. 12–13 PDF)*.
- **Interpretasi & peluang penelitian:**
  - Belum ada studi di antara kelima rujukan yang menyajikan analisis *trade-off* kuantitatif yang lengkap antara akurasi deteksi (`mAP@0.5`, `mAP@0.5–0.95`) dengan kompleksitas model (`Params`, `GFLOPs`, ukuran bobot) pada deteksi penyakit daun padi.

### E. Kebutuhan Inferensi pada Perangkat dengan Resource Terbatas (Edge)
- **Fakta yang didukung langsung oleh kelima jurnal:**
  - **Yasid et al. (2026)** secara eksplisit menargetkan implementasi *mobile* sebagai *early warning system* *(hal. 3, 10 / hlm. 349, 356)*, dan **Soekarta et al. (2023)** menyarankan pengembangan ke Android/iOS *(hal. 150)*.
  - Namun, belum ada di antara kelima jurnal yang melakukan ekspor model ke format *edge-ready* (seperti ONNX/TFLite) maupun mengukur kecepatan inferensi nyata pada lingkungan komputasi terbatas.
- **Interpretasi & peluang penelitian:**
  - Pengujian ekspor model ringan (misalnya ONNX) dan pengukuran latensi/FPS lokal menjadi langkah krusial untuk membuktikan kesiapan model pada perangkat edge dan aplikasi web lokal (*RiceLeaf AI*).

### F. Evaluasi Performa Model Lightweight
- **Fakta yang didukung langsung oleh kelima jurnal:**
  - **Yasid et al. (2026)** dan **Fadli et al. (2026)** mengevaluasi YOLO dengan `Precision`, `Recall`, dan `mAP`, namun belum menyertakan pengukuran `Params`, `GFLOPs`, ukuran model, dan FPS secara konsisten.
  - **Nurdiana et al. (2025)** melaporkan ukuran parameter CCT (`767.619` / `2,93 MB`), tetapi tidak mengevaluasi *Precision*, *Recall*, *F1-Score*, *Confusion Matrix*, maupun *test set* terpisah *(hal. 5–7 / hlm. 143–145)*.
- **Interpretasi & peluang penelitian:**
  - Diperlukan kerangka evaluasi standar yang menggabungkan metrik akurasi deteksi (`mAP@0.5`, `mAP@0.5–0.95`, `Precision`, `Recall`, `F1-Score`), analisis *confusion matrix*, dan metrik efisiensi perangkat edge (`Params`, `GFLOPs`, ukuran `.pt`/`.onnx`, serta `Latency/FPS`).

---

## 2. Ringkasan Pemisahan Fakta vs. Peluang Penelitian

| Dimensi | Fakta dari Kelima Jurnal | Peluang Penelitian yang Diusulkan |
| :--- | :--- | :--- |
| **Tugas & Objek** | Deteksi penyakit daun padi baru dibahas oleh 1 jurnal (`YOLOv8n`, 3 kelas); 2 jurnal padi lain hanya klasifikasi. | Deteksi objek multi-kelas penyakit daun padi (8 kelas pada dataset proyek) menggunakan Lightweight YOLO. |
| **Attention** | Baru dipakai di klasifikasi (`CCT`, *Nurdiana et al., 2025*); belum ada pada YOLO di 5 rujukan. | Integrasi *Attention Mechanism* ringan ke dalam Lightweight YOLO untuk memperkuat fokus pada lesi penyakit kecil. |
| **Knowledge Distillation** | Belum digunakan pada satu pun dari 5 jurnal rujukan. | Penerapan *Knowledge Distillation* (Teacher → Student+Attention) untuk meningkatkan akurasi tanpa menambah beban inferensi edge. |
| **Evaluasi Edge** | Belum ada pelaporan lengkap `Params + GFLOPs + FPS/Latency + ONNX` secara bersamaan. | Evaluasi terpadu akurasi & efisiensi edge serta implementasi lokal pada aplikasi web **RiceLeaf AI**. |
