# EXPERIMENT B PRE-TRAINING AUDIT REPORT (YOLOv8n + CBAM)

Tanggal Audit: 2026-12-08

## 1. Dokumentasi Transfer Pretrained Weight (`yolov8n.pt` → `YOLOv8n + CBAM`)

### A. Perilaku Default Ultralytics (Sebelum Pemetaan Struktural)
- Hanya **`162 / 367` tensor** berhasil ditransfer (Backbone layer `0–9`: `0:6, 1:6, 2:24, 3:6, 4:36, 5:6, 6:36, 7:6, 8:24, 9:12`).
- **205 tensor tidak tertansfer** pada layer `10, 13, 16, 17, 18, 20, 21, 22, 24, 25, 26` karena penyisipan 4 modul `CBAM` menggeser indeks layer Neck & Head.

### B. Pemetaan Struktural ([model_builder.py](file:///c:/Users/radit/Utama%201/UNEJ/Semester%205/Visi%20Komputer/Tugas_Akhir_Visi/research_engine/models/model_builder.py))
Dengan `transfer_yolov8n_to_cbam()` (`0..9→0..9`, `12→13`, `15→16`, `16→18`, `18→20`, `19→22`, `21→24`, `22→26`):
- **Berhasil ditransfer: `319 / 367` tensor (`86,9%`)**:
  - Backbone (`0–9`): `162` tensor (100%).
  - Neck (`13, 16, 18, 20, 22, 24`): `108` tensor (100%).
  - Detect Head (`26`): `49` tensor (*box regression* `cv2` & konvolusi fitur `cv3` yang cocok bentuknya).
- **Tidak ditransfer (`48 / 367` tensor):**
  - `12` tensor dari 4 modul `CBAM` baru (layer `10, 17, 21, 25` — memang baru ditambahkan).
  - `36` tensor akhir pada *Detect Head* (`nc=80` → `nc=4`, sama seperti pada Experiment A).

## 2. Dampak Inisialisasi Ulang Neck & Head terhadap Validitas Perbandingan
- Tanpa pemetaan struktural (`162/367`), Neck dan Detect Head akan terinisialisasi acak sehingga Experiment B memiliki kerugian awal (*disadvantage*) dibanding Experiment A (`yolov8n.pt` membawa bobot Backbone + Neck + Detect-box *pretrained*).
- Dengan pemetaan struktural (`319/367`), titik awal Backbone dan Neck menjadi **setara** dengan Experiment A sehingga perbandingan murni mengukur efek penambahan **CBAM**.
- *(Catatan teknis: model terinisialisasi harus disimpan ke file `.pt` init sebelum `model.train()`, agar Ultralytics tidak membangun ulang dari `.yaml` dan menghapus bobot hasil transfer).*

## 3. Pengukuran Kebutuhan RAM & VRAM Aktual (`11,71 GB` RAM Total)
- **Model `YOLOv8n + CBAM` ke CUDA:** Process RSS `545,3 MB`, VRAM `12,2 MB` (saat idle; saat training `batch=4` estimasi VRAM ~`0,8–1,2 GB`).
- **DataLoader (`batch=4`, `9.421` gambar `train`, `cache=False`):**
  - `workers=1` (`1` *child process*): **Total RSS = `977,8 MB`** | RAM bebas sistem: **`0,57 GB`**
  - `workers=2` (`2` *child processes*): **Total RSS = `1.421,3 MB`** | RAM bebas sistem: **`0,41 GB`**
- Setiap *worker* tambahan di Windows memakan ~`443,5 MB` RAM. Dengan RAM bebas ~`0,86 GB` saat aplikasi desktop lain terbuka, `workers=2` berisiko memicu *swapping* berat.

## 4. Konsistensi Konfigurasi Experiment A vs Experiment B
Seluruh parameter (`imgsz=640`, `epochs=50`, `batch=4`, `amp=True`, `cache=False`, `seed=42`, `optimizer=AdamW`, `lr0=0.001`, `lrf=0.01`, `weight_decay=0.0005`, `momentum=0.937`, serta seluruh parameter augmentasi) terverifikasi **identik** antara `exp_a_baseline/args.yaml` dan [exp_b_attention.yaml](file:///c:/Users/radit/Utama%201/UNEJ/Semester%205/Visi%20Komputer/Tugas_Akhir_Visi/research_engine/configs/exp_b_attention.yaml).

## 5. Rekomendasi Konfigurasi Final
1. Aktifkan penyimpanan init `.pt` pada `common.py` untuk menjaga **`319/367` tensor** hasil transfer struktural.
2. Gunakan **`workers=1`** (menghemat ~`443,5 MB` RAM dibanding `workers=2`) dan tutup aplikasi berat lain sebelum training agar RAM bebas memadai.
3. Pertahankan seluruh hyperparameter lain identik dengan Experiment A (`batch=4`, `imgsz=640`, `epochs=50`, `AdamW`, `lr0=0.001`, `amp=True`, `cache=False`, `seed=42`).
