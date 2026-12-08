# HARDWARE & ENVIRONMENT AUDIT REPORT

Tanggal Audit: 2026-12-06

## 1. Ringkasan Spesifikasi & Kondisi Sistem

| Komponen | Hasil Pemeriksaan | Status |
| :--- | :--- | :--- |
| **Sistem Operasi** | Microsoft Windows 11 Home Single Language 64-bit (Build 26200) | Siap |
| **Processor** | Intel Core i5-12450HX (12th Gen) | Siap |
| **RAM Total (Usable)** | 11,71 GB (12 GB terpasang) | Perlu perhatian |
| **RAM Tersedia saat Audit** | **0,41 GB** (410 MB) | **Kritis (terpakai aplikasi lain)** |
| **GPU Dedicated** | NVIDIA GeForce RTX 3050 Laptop GPU — **6144 MiB (6 GB) VRAM** | Siap (0 MiB terpakai saat audit) |
| **GPU Integrated** | Intel UHD Graphics | Siap (untuk tampilan OS) |
| **Driver NVIDIA** | `581.86` (Mendukung CUDA Driver Version `13.0`) | Siap |
| **Storage (`C:\`)** | Total `474,72 GB` \| Terpakai `352,15 GB` \| **Tersisa `122,57 GB`** | Cukup (wajib dijaga) |

## 2. Pemeriksaan Python & Library ML

| Item | Hasil Pemeriksaan | Keterangan |
| :--- | :--- | :--- |
| **Python** | `3.10.6` (`C:\laragon\bin\python\python-3.10\python.exe`) | Python global berasal dari Laragon |
| **pip** | `22.2.2` | Disarankan upgrade di dalam `.venv` |
| **Conda** | Tidak terpasang | Gunakan `python -m venv .venv` |
| **PyTorch (`torch`)** | **Belum terpasang** | Wajib instalasi versi CUDA |
| **TorchVision** | **Belum terpasang** | Wajib instalasi versi CUDA |
| **Ultralytics** | **Belum terpasang** | Wajib instalasi (`ultralytics`) |
| **OpenCV (`cv2`)** | **Belum terpasang** | Wajib instalasi (`opencv-python`) |
| **ONNX / ONNXRuntime** | **Belum terpasang** | Untuk export & inferensi web/edge |
| **FastAPI** | **Belum terpasang** | Untuk backend web lokal |
| **Uvicorn / Streamlit / NumPy** | Terpasang (`uvicorn 0.54.0`, `streamlit 1.65.0`, `numpy 2.2.6`) | Terpasang di Python global |

## 3. Status CUDA pada PyTorch & Langkah Perbaikan

- **Status saat ini**: `torch` **belum terpasang** di environment Python saat ini, sehingga `torch.cuda.is_available()` belum dapat dijalankan (CUDA **belum tersedia untuk PyTorch**).
- **Penyebab**: Driver NVIDIA (`581.86`, CUDA `13.0`) sudah terpasang di level sistem operasi, tetapi library `torch` + `torchvision` dengan dukungan CUDA belum diinstal pada environment Python proyek.
- **Langkah Perbaikan (Wajib sebelum training)**:
  1. Buat virtual environment terisolasi di root proyek agar tidak mencemari Python global Laragon:
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     python -m pip install --upgrade pip
     ```
  2. Instal PyTorch dengan dukungan CUDA (gunakan index resmi PyTorch untuk CUDA 12.4 atau 12.6 yang kompatibel mundur dengan Driver CUDA 13.0):
     ```powershell
     pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
     ```
  3. Instal dependensi proyek lainnya:
     ```powershell
     pip install -r requirements.txt
     ```
  4. Verifikasi GPU & CUDA dikenali oleh PyTorch:
     ```powershell
     python -c "import torch; print('CUDA:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"
     ```

## 4. Risiko Keterbatasan Hardware & Mitigasi

1. **RAM Bebas Sangat Rendah (`0,41 GB` saat audit)**
   - **Risiko**: Windows + browser/IDE memakan hampir seluruh 11,71 GB RAM. Dataset memiliki **18.888 gambar train**; jika `cache=ram` aktif atau `workers` terlalu banyak, sistem akan mengalami *Out-Of-Memory (OOM)* / *freeze*.
   - **Mitigasi**:
     - Tutup aplikasi berat (browser dengan banyak tab, Docker, dll.) sebelum memulai training.
     - Wajib set `cache=False` (jangan cache gambar ke RAM).
     - Batasi `workers=2` (maksimal `4`) pada DataLoader.
2. **VRAM Terbatas (`6 GB` pada RTX 3050 Laptop)**
   - **Risiko**: OOM CUDA saat melatih model Teacher besar atau saat Knowledge Distillation (Teacher + Student dimuat bersamaan di VRAM).
   - **Mitigasi**:
     - Gunakan Mixed Precision (`amp=True` / FP16).
     - Gunakan `imgsz=640` dengan `batch=8` atau `16` untuk Student, dan `batch=4` atau `8` (dengan `accumulate` jika perlu) untuk Teacher/KD.
     - Pada tahap Knowledge Distillation, jalankan model Teacher dalam mode `torch.no_grad()` + `.eval()` + FP16 (`half()`) untuk menghemat VRAM.
3. **Storage Tersisa (`122,57 GB` dari `474,72 GB`)**
   - **Risiko**: Dataset sudah ada, tetapi instalasi PyTorch CUDA (~3-4 GB), checkpoint eksperimen, dan cache disk dapat menumpuk cepat.
   - **Mitigasi**:
     - Jangan gunakan `cache=disk` untuk 18.888 gambar kecuali benar-benar diperlukan.
     - Simpan hanya checkpoint penting (`best.pt`, `last.pt`) dan hindari `save_period` yang terlalu rapat.

## 5. Konfigurasi Training yang Direkomendasikan

- **Device**: `0` (NVIDIA GeForce RTX 3050 Laptop GPU)
- **Image Size (`imgsz`)**: `640` (turunkan ke `512` jika KD mengalami OOM VRAM)
- **Batch Size**:
  - Student Lightweight (YOLOv8n / YOLO11n): `batch=16` (atau `8` jika VRAM >85%)
  - Teacher (YOLOv8m / YOLO11m atau `s`): `batch=8`
  - Knowledge Distillation (Teacher + Student): `batch=8` (dengan Teacher `eval()` + `no_grad()`)
- **Workers**: `2` (aman untuk RAM 12 GB di Windows)
- **Mixed Precision (`amp`)**: `True`
- **Cache (`cache`)**: `False`
- **Optimizer**: `AdamW` atau `SGD` (default Ultralytics `auto`)
