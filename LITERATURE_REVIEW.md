# LITERATURE REVIEW (TINJAUAN PUSTAKA)

Tinjauan pustaka ini disusun berdasarkan lima artikel jurnal ilmiah yang tersedia pada folder `Jurnal/`. Seluruh informasi diekstrak langsung dari naskah sumber dengan menyertakan nomor halaman. Bagian yang tidak tercantum dalam artikel sumber dituliskan sebagai *"Tidak disebutkan dalam artikel"*.

---

## 1. Yasid et al. (2026) — Deteksi Penyakit Daun Padi Berbasis YOLOv8

| Aspek | Informasi dari Artikel |
| :--- | :--- |
| **1. Judul Penelitian** | Deteksi Penyakit pada Daun Tanaman Padi Berbasis YOLOv8 *(hal. 1 / hlm. 347)* |
| **2. Nama Penulis** | Achmad Yasid, Ana Tsalitsatun Ni’mah, Risma Ramadhaningtias, Rima Tri Wahyuningrum *(hal. 1 / hlm. 347)* |
| **3. Tahun Publikasi** | 2026 *(April 2026)* *(hal. 1 / hlm. 347)* |
| **4. Nama Jurnal** | Jurnal Teknologi Informasi dan Ilmu Komputer (JTIIK), Vol. 13, No. 2, hlm. 347–358 *(hal. 1 / hlm. 347)* |
| **5. Permasalahan Penelitian** | Penyakit daun padi (*Brown Spot*, *Hispa*, *Leaf Blast*) menurunkan produktivitas padi (termasuk penurunan produksi di Jawa Timur tahun 2020–2023). Identifikasi visual petani bersifat subjektif, sedangkan klasifikasi citra biasa tidak mampu melokalisasi posisi penyakit secara tepat pada citra *(hal. 1–2, 10 / hlm. 347–348, 356)*. |
| **6. Tujuan Penelitian** | Menerapkan dan menguji efektivitas serta efisiensi `YOLOv8n` untuk mendeteksi 3 penyakit daun padi melalui 8 skenario kombinasi *batch size* (16, 32), *epoch* (100, 300), dan augmentasi (dengan vs. tanpa) sebagai dasar *early warning system* pada perangkat *mobile* *(hal. 1, 6–7 / hlm. 347, 352–353)*. |
| **7. Dataset yang Digunakan** | Gabungan dataset publik Kaggle *Rice Leafs* (UCI-Rice Disease) dan dataset lokal Dinas Pertanian Kabupaten Bangkalan *(hal. 5–6 / hlm. 351–352)*. |
| **8. Jumlah Data** | Total awal **1.999 citra** (1.867 Kaggle + 132 Bangkalan); setelah augmentasi menjadi **3.077 citra**. Split: **70% train, 20% valid, 10% test**. Evaluasi pada Tabel 3–10: **308 citra / 863 instances** (dengan augmentasi) dan **200 citra / 595 instances** (tanpa augmentasi) *(hal. 1, 6, 8–10 / hlm. 347, 352, 354–356)*. |
| **9. Kelas Objek atau Penyakit** | 3 kelas: *Brown Spot*, *Leaf Blast*, dan *Hispa* *(hal. 5–6 / hlm. 351–352)*. |
| **10. Metode & Arsitektur** | Deteksi objek **YOLOv8n** (*nano*), terdiri dari *Backbone* (`Conv`+`BN`+`SiLU`, `C2f`, `SPPF`), *Neck* (`Concat`, `Upsample`, `C2f`), dan *Head* pada 3 skala (`80×80×64`, `40×40×128`, `20×20×256`) *(hal. 4, 7 / hlm. 350, 353)*. |
| **11. Preprocessing & Augmentasi** | Anotasi *bounding box* manual dan *resize* ke **640×640 piksel** di Roboflow. Augmentasi: **rotasi, shear, dan flip** (parameter detail tidak disebutkan dalam artikel) *(hal. 6 / hlm. 352)*. |
| **12. Konfigurasi Eksperimen** | `imgsz=640`, `batch=16` & `32`, `epochs=100` & `300`, dengan vs. tanpa augmentasi (8 skenario). **Optimizer, learning rate, hardware, dan versi framework/PyTorch:** Tidak disebutkan dalam artikel *(hal. 6–8 / hlm. 352–354)*. |
| **13. Metrik Evaluasi** | IoU, *Precision (P)*, *Recall (R)*, *AP*, *mAP@0.5* (`mAP50`), dan waktu deteksi/pelatihan *(hal. 4–5, 7, 10 / hlm. 350–351, 353, 356)*. |
| **14. Hasil Penelitian** | **Terbaik (Skenario 7: tanpa augmentasi, batch 32, epoch 100):** `All` P=`0.785`, R=`0.725`, mAP50=`0.765` (76,5%); *Brown Spot* mAP50=`0.73`, *Hispa* mAP50=`0.715`, *Leafblast* mAP50=`0.85` *(Tabel 9, hal. 8 / hlm. 354)*. **Terendah (Skenario 4: dengan augmentasi, batch 32, epoch 300):** mAP50=`0.579` *(Tabel 6, hal. 8 / hlm. 354)*. Pada kesimpulan tertulis angka waktu `6,2 ms` *(hal. 10 / hlm. 356)*. |
| **15. Kelebihan Penelitian** | Menggabungkan data publik dan data lapangan lokal Indonesia (divalidasi Dinas Pertanian Bangkalan); menggunakan varian ringan `YOLOv8n`; melakukan ablasi sistematis 8 skenario pelatihan *(hal. 6, 8–10 / hlm. 352, 354–356)*. |
| **16. Keterbatasan Penelitian** | *Eksplisit:* Konfigurasi terbaik membutuhkan waktu lebih lama (`6,2 ms` pada teks kesimpulan) dan kualitas pelabelan masih perlu ditingkatkan *(hal. 10 / hlm. 356)*. *Celah teknis:* Hanya 3 kelas penyakit (tanpa kelas *healthy*); ketidakseimbangan instance (*Hispa* 490 vs *Brown Spot* 47 pada non-augmentasi); hyperparameter (optimizer, lr) dan hardware tidak dilaporkan; augmentasi justru menurunkan mAP di semua skenario tanpa analisis mendalam; tidak ada metrik kompleksitas model (Params, FLOPs, ukuran file). |
| **17. Saran Penelitian Selanjutnya** | Menyesuaikan parameter pelatihan antara kebutuhan akurasi dan efisiensi waktu, meningkatkan kualitas pelabelan, serta mengintegrasikan model ke aplikasi *mobile* untuk pemindaian kamera dan pemetaan geografis penyakit (*early warning system*) *(hal. 10 / hlm. 356)*. |

---

## 2. Fadli et al. (2026) — YOLOv11 Baseline vs. Optimasi Hyperparameter untuk Deteksi Hama Cabai

| Aspek | Informasi dari Artikel |
| :--- | :--- |
| **1. Judul Penelitian** | Perbandingan Kinerja YOLOv11 pada Konfigurasi *Baseline* dan Optimasi *Hyperparameter* untuk Deteksi Hama Tanaman Cabai *(hal. 1)*. |
| **2. Nama Penulis** | Attiya Dianti Fadli, Ernawati, Desi Andreswari *(hal. 1)*. |
| **3. Tahun Publikasi** | 2026 *(tertera pada header halaman: Vol 13 2026, hal. 3, 5, 7, 9, 11, 13)*. |
| **4. Nama Jurnal** | Jurnal Ilmu Komputer Agri-Informatika (JIKA), Vol. 13, No. 1, hlm. 1–13 *(hal. 1–2)*. |
| **5. Permasalahan Penelitian** | Serangan hama tanaman cabai menurunkan hasil panen; pengamatan manual tidak konsisten terutama untuk hama berukuran kecil dan latar kompleks. Kinerja YOLO sangat bergantung pada *hyperparameter*, namun kajian optimasi *hyperparameter* pada YOLOv11 untuk deteksi hama cabai masih terbatas *(hal. 1–4)*. |
| **6. Tujuan Penelitian** | Membandingkan kinerja YOLOv11 pada konfigurasi *baseline* dan optimasi *hyperparameter*, serta menganalisis dampaknya terhadap stabilitas konvergensi dan generalisasi model *(hal. 1, 3–4, 7)*. |
| **7. Dataset yang Digunakan** | Dataset publik dari **Roboflow** berisi citra hama tanaman cabai dengan anotasi *bounding box* manual (nama spesifik repositori tidak disebutkan dalam artikel) *(hal. 1, 4–5)*. |
| **8. Jumlah Data** | **4.957 citra** dengan **10.561 objek** (*Thrips* 766 citra/2.740 objek, *Kutu Daun* 568/3.589, *Kutu Kebul* 1.465/1.727, *Ulat* 2.158/2.505). Split: **70% train (3.496), 20% valid (972), 10% test (489)** *(Tabel 1–2, hal. 5)*. |
| **9. Kelas Objek atau Penyakit** | 4 kelas hama: *Thrips* (`T`), *Kutu Daun* (`MP`), *Kutu Kebul* (`BT`), *Ulat* (`C`) *(Tabel 1, hal. 5)*. |
| **10. Metode & Arsitektur** | **YOLOv11s** (*backbone*, *neck*, *head*), dengan fungsi loss $\mathcal{L} = \mathcal{L}_{box} + \mathcal{L}_{cls} + \mathcal{L}_{obj}$ *(hal. 6–7)*. |
| **11. Preprocessing & Augmentasi** | Preprocessing: *Auto-Orient*, *Resize Stretch to 640×640*, *Auto-Adjust Contrast* (adaptive equalization). Augmentasi (train saja, 3 variasi/citra): *Horizontal Flip*, *Rotation* ($\pm 15^\circ$), *Saturation* ($\pm 25\%$), *Brightness* ($\pm 15\%$), *Noise* ($\le 0{,}1\%$) *(Tabel 3–4, hal. 6)*. |
| **12. Konfigurasi Eksperimen** | Google Colab GPU (spesifikasi GPU tidak disebutkan), Ultralytics, **300 epoch**. *Baseline:* `batch=4`, optimizer default (SGD). *Optimasi (manual tuning 3 percobaan):* `batch=32`, `AdamW`, `lr0=0.001`, `lrf=0.1`, `momentum=0.937`, `weight_decay=0.0005` *(hal. 6–9)*. |
| **13. Metrik Evaluasi** | *Precision*, *Recall*, `mAP@0.5`, `mAP@0.5–0.95`, kurva *loss*/metrik, visualisasi deteksi, dan *confusion matrix* *(hal. 7–11)*. |
| **14. Hasil Penelitian** | **Validasi (Tabel 5, hal. 8):** *Baseline* P=`86%`, R=`74%`, mAP@0.5=`78.0%`, mAP@0.5–0.95=`34%` (terbaik epoch 276) vs. *Optimasi* P=`85%`, R=`78%`, mAP@0.5=`80.2%`, mAP@0.5–0.95=`37%` (terbaik epoch 111). **Test (Tabel 6, hal. 9):** *Baseline* P=`89%`, R=`81%`, mAP@0.5=`83%`, mAP@0.5–0.95=`38%` vs. *Optimasi* P=`85%`, R=`82%`, mAP@0.5=`81%`, mAP@0.5–0.95=`38%`. |
| **15. Kelebihan Penelitian** | Eksperimen terkontrol pada arsitektur, dataset, dan augmentasi yang identik; evaluasi komprehensif pada data *valid* dan *test* beserta kurva konvergensi dan *confusion matrix*; membuktikan percepatan konvergensi (epoch 111 vs 276) *(hal. 6–11)*. |
| **16. Keterbatasan Penelitian** | *Eksplisit:* Optimasi tidak meningkatkan metrik *test* secara signifikan dibanding *baseline*; kesalahan `MP–background` masih tinggi pada objek kecil mirip daun; optimasi masih *manual tuning* karena keterbatasan komputasi; variasi lapangan perlu diperluas *(hal. 1, 7, 10–11)*. *Celah teknis:* Ketidakseimbangan kelas tidak ditangani; kecepatan inferensi (FPS/ms) dan ukuran/kompleksitas model tidak diukur; tidak ada tabel AP per kelas. |
| **17. Saran Penelitian Selanjutnya** | Memperluas variasi dataset kondisi lapangan, mengeksplorasi metode optimasi *hyperparameter* otomatis/adaptif, dan menguji implementasi nyata di lapangan *(hal. 11)*. |

---

## 3. Nurdiana et al. (2025) — Klasifikasi Penyakit Daun Padi Menggunakan Compact Convolutional Transformers

| Aspek | Informasi dari Artikel |
| :--- | :--- |
| **1. Judul Penelitian** | Klasifikasi Penyakit Tanaman Padi Berdasarkan Kondisi Daun Menggunakan *Compact Convolutional Transformers* *(hal. 1 / hlm. 139)*. |
| **2. Nama Penulis** | Hestin Nurdiana, Novi Lestari, Rusdiyanto, Ahmad Sobri *(hal. 1 / hlm. 139)*. |
| **3. Tahun Publikasi** | 2025 *(April 2025)* *(hal. 1 / hlm. 139)*. |
| **4. Nama Jurnal** | KOMPUTA : Jurnal Ilmiah Komputer dan Informatika, Vol. 14, No. 1, hlm. 139–146 *(hal. 1 / hlm. 139)*. |
| **5. Permasalahan Penelitian** | Penyakit daun padi menurunkan hasil panen; deteksi manual memerlukan keahlian khusus karena kemiripan gejala antar penyakit. Di sisi lain, *Vision Transformer* (ViT) konvensional bersifat *data-hungry* untuk pemrosesan gambar *(hal. 1–2, 4 / hlm. 139–140, 142)*. |
| **6. Tujuan Penelitian** | Membantu petani mengidentifikasi penyakit daun padi secara otomatis, cepat, dan akurat, serta berkontribusi pada klasifikasi citra daun padi menggunakan *Compact Convolutional Transformers* (CCT) *(hal. 1–2 / hlm. 139–140)*. |
| **7. Dataset yang Digunakan** | Dataset Kaggle `vbookshelf/rice-leaf-diseases` dan pengamatan langsung tanaman padi di lapangan *(hal. 2–3 / hlm. 140–141)*. |
| **8. Jumlah Data** | **4.664 gambar** total. Jumlah per kelas dan rasio split train/val/test: **Tidak disebutkan dalam artikel** *(hal. 3 / hlm. 141)*. |
| **9. Kelas Objek atau Penyakit** | Abstrak & Pendahuluan *(hal. 1–2 / hlm. 139–140)* menyebut **4 kelas** (*Normal*, *Leaf smut*, *Brown spot*, *Bacterial leaf blight*); Metodologi & output `dense_1 (None, 3)` *(hal. 3, 5 / hlm. 141, 143)* menunjukkan **3 kelas** (*Leaf smut*, *Brown spot*, *Bacterial leaf blight*). |
| **10. Metode & Arsitektur** | **Compact Convolutional Transformers (CCT)**: `Conv2D` (64, 128, 256) + `MaxPooling2D` + `GlobalAveragePooling2D` + `Reshape` + `MultiHeadAttention` + `LayerNormalization` + `Dense` (512) + `Dropout` + `Dense` output. Total parameter: **767.619 (2,93 MB)** *(hal. 5–6 / hlm. 143–144)*. |
| **11. Preprocessing & Augmentasi** | Preprocessing: Konversi citra ke *grayscale* *(hal. 4, 7 / hlm. 142, 145)* dan ukuran input `224×224` *(hal. 5 / hlm. 143)*. Augmentasi: **Tidak disebutkan dalam artikel**. |
| **12. Konfigurasi Eksperimen** | **30 epoch**, input `224×224×3` *(hal. 5–6 / hlm. 143–144)*. Optimizer, learning rate, batch size, loss function, hardware: **Tidak disebutkan dalam artikel**. Format model `.keras` (Keras/TensorFlow) *(hal. 5–6 / hlm. 143–144)*. |
| **13. Metrik Evaluasi** | *Training/Validation Accuracy* dan *Training/Validation Loss* *(hal. 1, 6–7 / hlm. 139, 144–145)*. |
| **14. Hasil Penelitian** | Teks Abstrak & Kesimpulan menyebut akurasi mencapai/mendekati **94%** *(hal. 1, 7 / hlm. 139, 145)*. Namun log pelatihan pada Gambar 5 *(hal. 6 / hlm. 144)* menunjukkan pada epoch ke-30: `accuracy = 0.8708`, `loss = 0.3151`, `val_accuracy = 0.9068` (`90,68%`), `val_loss = 0.2357`. |
| **15. Kelebihan Penelitian** | Menggabungkan ekstraksi fitur lokal CNN dan perhatian global *Multi-Head Attention*; jumlah parameter sangat ringkas (767.619 parameter / 2,93 MB); tren loss turun konsisten *(hal. 4–5, 7 / hlm. 142–143, 145)*. |
| **16. Keterbatasan Penelitian** | *Eksplisit:* Kenaikan kecil *validation loss* di akhir pelatihan (epoch 29) mengindikasikan potensi *overfitting* *(hal. 7 / hlm. 145)*. *Celah teknis:* Inkonsistensi jumlah kelas (4 vs 3 vs teks biner sigmoid), inkonsistensi akurasi (klaim 94% vs log 90,68%), inkonsistensi *grayscale* vs input 3-channel, `GlobalAveragePooling2D` sebelum `MultiHeadAttention` membuat panjang sekuens hanya 1 token, tidak ada *test set* terpisah maupun metrik *precision/recall/F1/confusion matrix*, dan hasil data uji lapangan tidak dilaporkan. |
| **17. Saran Penelitian Selanjutnya** | Pengamatan lebih lanjut terhadap fenomena *overfitting* di akhir pelatihan *(hal. 7 / hlm. 145)*. |

---

## 4. Tubuon et al. (2026) — Augmentasi Data Berbasis StyleGAN2-ADA untuk Penyakit Daun Padi

| Aspek | Informasi dari Artikel |
| :--- | :--- |
| **1. Judul Penelitian** | Peningkatan Akurasi Deteksi Penyakit Daun Padi Menggunakan Augmentasi Data Berbasis *Generative Adversarial Networks* (GAN) *(hal. 1 PDF / hlm. 210)*. |
| **2. Nama Penulis** | Nasya Sunia Tubuon, Nancy Jeane Tuturoong, Salaki Reynaldo Joshua *(hal. 1 PDF / hlm. 210)*. |
| **3. Tahun Publikasi** | 2026 *(10 Juli 2026)* *(hal. 1 PDF / hlm. 210)*. |
| **4. Nama Jurnal** | Riau Jurnal Teknik Informatika (RJTI), Vol. 5, No. 2, hlm. 210–226 *(hal. 1 PDF / hlm. 210)*. |
| **5. Permasalahan Penelitian** | Penyakit *Blast* dan *Blight* menurunkan produktivitas padi Indonesia secara luas. Pengamatan visual petani subjektif dan lambat, sedangkan augmentasi konvensional terbatas dan belum optimal menangani *class imbalance* *(hal. 1–2, 14 PDF / hlm. 210–211, 223)*. |
| **6. Tujuan Penelitian** | Mengimplementasikan *StyleGAN2-ADA* untuk menghasilkan citra sintetis realistis dan mengevaluasi peningkatan akurasi klasifikasi CNN setelah ditambah data sintetis *(hal. 1, 3 PDF / hlm. 210, 212)*. |
| **7. Dataset yang Digunakan** | Dataset publik Kaggle dan Mendeley Dataset (nama spesifik tidak disebutkan); bobot *pretrained* GAN `rice_leaf_disease.pkl` dari Mendeley Data *(hal. 5–6, 10 PDF / hlm. 214–215, 219)*. |
| **8. Jumlah Data** | **3.307 citra asli** (*Blast* 1.016, *Blight* 624, *Healthy* 1.667). Split 80:10:10 (*stratified*): **Train 2.644, Val 329, Test 334**. Skenario B menambah **1.355 citra sintetis** terseleksi (dari 5.000 generasi → 4.107 filter Laplacian → 1.355 seleksi manual) sehingga Train menjadi **3.999 citra** *(hal. 6–7, 11–12 PDF / hlm. 215–216, 220–221)*. |
| **9. Kelas Objek atau Penyakit** | 3 kelas: *Blast*, *Blight* (*Bacterial Blight*), dan *Healthy* *(hal. 4, 6–7 PDF / hlm. 213, 215–216)*. |
| **10. Metode & Arsitektur** | Komparasi paralel Baseline vs. Proposed (**StyleGAN2-ADA** untuk augmentasi + **EfficientNetB0** & **ResNet50** dengan *transfer learning* 2 tahap: *frozen* + *fine-tuning*) *(hal. 3, 5, 7 PDF / hlm. 212, 214, 216)*. |
| **11. Preprocessing & Augmentasi** | CNN: *resize* `224×224`, normalisasi standar arsitektur. StyleGAN2-ADA: *crop* 1:1, *resize* `256×256` LANCZOS, normalisasi `[-1, 1]`, *horizontal flip* 50%, ADA dinamis. Penyaringan sintetis: Filter Laplacian + seleksi visual manual *(hal. 4–5, 11 PDF / hlm. 213–214, 220)*. |
| **12. Konfigurasi Eksperimen** | Google Colab (Tesla T4 / T4×2), TensorFlow/Keras (CNN) & PyTorch/StyleGAN3 `--cfg=stylegan2` (GAN). CNN: `imgsz=224`, `batch=32`, `Adam`, *Categorical Cross-Entropy*, `dropout=0.3`, Tahap 1 maks 15 epoch (`lr=1e-4`), Tahap 2 maks 50 epoch (`lr=1e-5`), `EarlyStopping`, `ReduceLROnPlateau` *(hal. 5, 7–8, 10 PDF / hlm. 214, 216–217, 219)*. |
| **13. Metrik Evaluasi** | **FID** (kualitas citra GAN); **Confusion Matrix, Accuracy, Precision, Recall, F1-Score** (CNN) *(hal. 1, 3, 5–6, 11 PDF / hlm. 210, 212, 214–215, 220)*. |
| **14. Hasil Penelitian** | **FID:** *Blight* `79,08`, *Blast* `103,20`. **EfficientNetB0 (Test 334):** Baseline Acc/P/R `97,60%`, F1 `97,62%` → Proposed Acc/P/R/F1 **`98,20%`** (F1 *Blight* naik `+3,11%`). **ResNet50 (Test 334):** Baseline Acc/P/R/F1 `97,60%` → Proposed Acc/R/F1 **`98,20%`**, P `98,23%` (F1 *Blight* naik `+1,56%`) *(hal. 8–9, 11–13, 15 PDF / hlm. 217–218, 220–222, 224)*. |
| **15. Kelebihan Penelitian** | Bebas *data leakage* (split sebelum GAN); penyaringan sintetis 2 tahap; perbandingan adil antara Baseline dan Proposed; peningkatan konsisten pada kelas minoritas *Blight* *(hal. 4–5, 11–12, 15–16 PDF / hlm. 213–214, 220–221, 224–225)*. |
| **16. Keterbatasan Penelitian** | *Eksplisit:* FID *Blast* tinggi (`103,20`) dengan artefak visual; dampak pada *Blast* tidak konsisten; terjadi *diminishing return*; inkompatibilitas CUDA StyleGAN2-ADA *(hal. 1, 10–11, 15–16 PDF / hlm. 210, 219–220, 224–225)*. *Celah teknis:* Seleksi visual manual bersifat subjektif; tidak ada pembanding augmentasi konvensional pada CNN yang sama; terdapat beberapa inkonsistensi tabel/teks; tidak mengukur efisiensi/latensi inferensi. |
| **17. Saran Penelitian Selanjutnya** | Meningkatkan kualitas citra sintetis kelas *Blast*, melatih GAN lebih lama atau seleksi lebih ketat, dan memilih model berdasarkan performa per kelas serta *trade-off* precision–recall *(hal. 1–2, 16 PDF / hlm. 210–211, 225)*. |

---

## 5. Soekarta et al. (2023) — Klasifikasi Penyakit Tanaman Tomat Menggunakan CNN (VGG16)

| Aspek | Informasi dari Artikel |
| :--- | :--- |
| **1. Judul Penelitian** | Klasifikasi Penyakit Tanaman Tomat Menggunakan Metode *Convolutional Neural Network* (CNN) *(hal. 143)*. |
| **2. Nama Penulis** | Rendra Soekarta, Nirwana Nurdjan, Ardian Syah *(hal. 143)*. |
| **3. Tahun Publikasi** | 2023 *(hal. 143)*. |
| **4. Nama Jurnal** | INSECT, Vol. 8, No. 2, hlm. 143–151 *(hal. 143)*. |
| **5. Permasalahan Penelitian** | Penyakit tanaman tomat menurunkan produksi tomat secara drastis (contoh di Kabupaten Sorong: 134 ton pada 2017 menjadi 7,6 ton pada 2018), sementara petani sering melakukan kesalahan dalam menentukan dan menangani penyakit *(hal. 143)*. |
| **6. Tujuan Penelitian** | Membangun sistem klasifikasi penyakit daun tomat berbasis AI menggunakan CNN (VGG16) dan mengimplementasikannya ke dalam aplikasi website *(hal. 143, 145, 150)*. |
| **7. Dataset yang Digunakan** | Dataset *Tomato leaf disease detection* dari Kaggle (kontributor **KAUSTUBH B**) *(hal. 147)*. |
| **8. Jumlah Data** | **10.519 data train** dan **1.100 data validation** (10 kelas, masing-masing ~1.000–1.111 train dan ~102–115 validation) *(Tabel 1, hal. 147)*. Jumlah data uji terpisah: **Tidak disebutkan dalam artikel**. |
| **9. Kelas Objek atau Penyakit** | 10 kelas (*Bacterial_spot*, *Early_blight*, *Late_blight*, *Leaf_Mold*, *Septoria_leaf_spot*, *Spider_mites*, *Target_Spot*, *Yellow_Leaf_Curl_Virus*, *Tomato_mosaic_virus*, *healthy*) *(Tabel 1, hal. 147)*. |
| **10. Metode & Arsitektur** | CNN **VGG16** (filter konvolusi 3×3), model disimpan dalam `.h5`, pengembangan web menggunakan *Extreme Programming* (XP) *(hal. 143, 145–146, 148)*. |
| **11. Preprocessing & Augmentasi** | Preprocessing: *resize* `256×256` piksel, penentuan batch, pembenahan format via `tensorflow preprocessing` *(hal. 145, 147–148)*. Augmentasi: **Tidak disebutkan dalam artikel**. |
| **12. Konfigurasi Eksperimen** | Google Colab + Google Drive, Python, TensorFlow, `imgsz=256×256`, **20 epoch** (waktu pelatihan ~50 menit), web berbasis **Streamlit** *(hal. 145, 147–150)*. Optimizer, learning rate, batch size numerik, loss function, hardware GPU: **Tidak disebutkan dalam artikel**. |
| **13. Metrik Evaluasi** | *Train accuracy*, *validation accuracy*, dan *usability testing* (disebutkan secara umum tanpa angka) *(hal. 143, 148, 150)*. |
| **14. Hasil Penelitian** | *Train accuracy* mencapai **98%**; *validation accuracy* mencapai **82%** *(Abstrak hal. 143 & Kesimpulan hal. 150)* / **84%** *(Subbab 3.2 hal. 148)*. Aplikasi web berhasil diimplementasikan untuk unggah gambar dan menampilkan prediksi *(hal. 148–150)*. |
| **15. Kelebihan Penelitian** | Menangani 10 kelas sekaligus dan mengintegrasikan model terlatih (`.h5`) langsung ke antarmuka web lokal (Streamlit) sehingga dapat dioperasikan pengguna *(hal. 144, 147–150)*. |
| **16. Keterbatasan Penelitian** | *Eksplisit:* Dataset hanya mencakup bagian daun, variasi/jumlah kelas terbatas dari Kaggle, belum mendukung *multitarget*, dan baru berbasis website (belum Android/iOS) *(hal. 150)*. *Celah teknis:* Indikasi *overfitting* tinggi (98% train vs 82%–84% validation); inkonsistensi angka akurasi validasi (82% vs 84%) dan skala epoch grafik (0–100 vs 20); detail hyperparameter dan evaluasi *test set* terpisah/confusion matrix/precision/recall/F1 tidak dilaporkan; VGG16 merupakan arsitektur berat tanpa analisis efisiensi edge. |
| **17. Saran Penelitian Selanjutnya** | Menambah dataset bagian tanaman lain, memperbanyak variasi kelas dan sumber dataset selain Kaggle, mendukung klasifikasi *multitarget*, serta mengembangkan aplikasi ke Android dan iOS *(hal. 150)*. |
