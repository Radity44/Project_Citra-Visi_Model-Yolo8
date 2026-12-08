# RESEARCH NOVELTY & RELEVANCE (KEBARUAN DAN KETERKAITAN PENELITIAN)

Dokumen ini menghubungkan temuan dari kelima jurnal rujukan dengan penelitian yang sedang dikembangkan:
**"Pengembangan Model Lightweight YOLOv8n Berbasis Convolutional Block Attention Module (CBAM) untuk Deteksi Penyakit Daun Padi pada Perangkat Edge."**

---

## 1. Relevansi Setiap Jurnal terhadap Penelitian Ini

1. **Baseline Paling Relevan — Yasid et al. (2026):**
   - Menjadi rujukan *baseline* paling langsung karena sama-sama membahas **deteksi objek penyakit daun padi** menggunakan varian ringan **YOLOv8n** dengan target implementasi *real-time* / *mobile* *(hal. 1, 3–4, 10 / hlm. 347, 349–350, 356)*.
   - Menunjukkan bahwa `YOLOv8n` standar masih memiliki ruang perbaikan akurasi (`mAP@0.5 = 76,5%` pada 3 kelas) serta mencatat pentingnya keseimbangan antara akurasi dan efisiensi waktu.

2. **Pendukung Metodologi Deteksi & Optimasi YOLO — Fadli et al. (2026):**
   - Relevan secara metodologis karena menggunakan **YOLOv11s** (generasi YOLO lebih baru), membandingkan konfigurasi *baseline* vs. optimasi *hyperparameter* secara terkontrol, serta menyoroti tantangan deteksi objek kecil yang warnanya mirip daun (*MP–background* pada *confusion matrix*) *(hal. 6–11)*.
   - Memberikan landasan bahwa optimasi *hyperparameter* saja belum tentu cukup menaikkan generalisasi pada data *test* (`83%` vs `81%`), sehingga modifikasi arsitektur (*Attention*) dan transfer pengetahuan (*Knowledge Distillation*) layak dieksplorasi.

3. **Pendukung Penggunaan Attention Mechanism — Nurdiana et al. (2025):**
   - Mendukung gagasan pemanfaatan mekanisme atensi (*Multi-Head Attention* pada CCT) untuk menangkap hubungan fitur global pada citra daun padi dengan jumlah parameter yang relatif ringkas (`767.619` parameter / `2,93 MB`) *(hal. 4–5 / hlm. 142–143)*.
   - Karena Nurdiana et al. (2025) masih sebatas klasifikasi citra utuh, penelitian ini mengadaptasi konsep atensi yang lebih ringan dan sesuai untuk tugas **deteksi objek (YOLO)**.

4. **Pendukung Perspektif Kompleksitas & Kelas Minoritas — Tubuon et al. (2026) & Soekarta et al. (2023):**
   - **Tubuon et al. (2026)** menunjukkan pentingnya memperhatikan performa per kelas (khususnya kelas minoritas) dan *trade-off* precision–recall, namun pendekatan GAN + klasifikasi `ResNet50`/`EfficientNetB0` tidak menghasilkan *bounding box* dan memerlukan komputasi tambahan saat pelatihan GAN *(hal. 10, 15–16 PDF)*.
   - **Soekarta et al. (2023)** menjadi contoh implementasi model deteksi/klasifikasi penyakit tanaman ke dalam aplikasi web lokal (Streamlit), sekaligus menunjukkan risiko *overfitting* pada arsitektur klasik berat (`VGG16`: 98% train vs 82–84% validasi) *(hal. 143, 148–150)*.

---

## 2. Pembeda (Novelty / Kontribusi) Penelitian Ini

Dibandingkan kelima jurnal rujukan, posisi dan pembeda penelitian ini adalah:

1. **Cakupan Tugas & Kelas Lebih Lengkap pada Padi:** Melakukan **deteksi objek** (lokalisasi *bounding box* + klasifikasi) pada **8 kelas** kondisi daun padi (7 penyakit + 1 daun sehat) dari dataset proyek (`20.488` citra), lebih luas dibanding Yasid et al. (2026) yang hanya mencakup 3 kelas penyakit tanpa kelas sehat.
2. **Modifikasi Arsitektur Lightweight YOLOv8n dengan CBAM:** Mengintegrasikan modul *Convolutional Block Attention Module (CBAM)* pada Backbone P5 dan Neck (`P3, P4, P5`) untuk memperkuat ekstraksi fitur lesi penyakit daun padi yang berukuran kecil atau memiliki kemiripan warna dengan daun.
3. **Evaluasi Terpadu Akurasi & Efisiensi Edge:** Mengukur secara bersamaan metrik akurasi (`mAP@0.5`, `mAP@0.5–0.95`, `Precision`, `Recall`, `AP per kelas`) dan metrik efisiensi (`Parameters`, `GFLOPs`, ukuran `.pt`/`.onnx`, serta simulasi `Latency/FPS` pada ekspor ONNX).
4. **Integrasi Aplikasi Web Lokal (`RiceLeaf AI`):** Menyajikan model `YOLOv8n` dan `YOLOv8n + CBAM` dalam aplikasi web lokal yang responsif dan siap pakai.

---

## 3. Mengapa Kombinasi Lightweight YOLOv8n + CBAM Layak Diuji?

- **Lightweight YOLOv8n** memberikan arsitektur deteksi satu tahap (*single-stage*) yang cepat dan hemat memori untuk perangkat edge.
- **CBAM (*Channel + Spatial Attention*)** membantu jaringan ringan memfokuskan bobot fitur pada saluran (*channel*) dan lokasi spasial (*spatial*) yang relevan dengan gejala penyakit daun, dengan tambahan parameter CBAM yang sangat minimal (`19.336` parameter).
- *(Catatan: Eksperimen Knowledge Distillation dan Teacher YOLOv8m dibatalkan dari ruang lingkup akhir sehingga penelitian difokuskan pada studi ablasi terukur `YOLOv8n` vs `YOLOv8n + CBAM`).*

> [!NOTE]
> Seluruh argumen di atas merupakan **hipotesis penelitian** yang didasarkan pada sintesis literatur. Klaim keberhasilan hanya akan ditetapkan setelah seluruh eksperimen (*Baseline Student*, *Student + Attention*, *Teacher*, dan *Student + Attention + KD*) dijalankan dan dievaluasi secara objektif pada dataset penelitian ini.
