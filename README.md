# RiceLeaf AI — Smart Rice Leaf Disease Detection

**Judul Penelitian:**  
*"Pengembangan Model Lightweight YOLOv8n Berbasis Convolutional Block Attention Module (CBAM) untuk Deteksi Penyakit Daun Padi pada Perangkat Edge."*

## Ruang Lingkup Model Final
1. **Experiment A (`YOLOv8n` Baseline):** `research_engine/checkpoints/exp_a_baseline/weights/best.pt`
2. **Experiment B (`YOLOv8n + CBAM`):** `research_engine/checkpoints/exp_b_attention/weights/best.pt`

## Kelas yang Dideteksi (4 Kelas)
- `BacterialLeafBlight`
- `BrownSpot`
- `RiceBlast`
- `HealthyRiceLeaf`

---

## Instalasi

1. Buat dan aktifkan virtual environment Python 3.10:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. Instal PyTorch dengan dukungan CUDA (untuk RTX 3050):
   ```powershell
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
   ```
3. Instal seluruh dependensi proyek:
   ```powershell
   pip install -r requirements.txt
   ```

---

## Cara Menjalankan Aplikasi Lokal

### Opsi 1: Aplikasi Streamlit (Utama — Satu Perintah)
```powershell
.\.venv\Scripts\streamlit.exe run web_app/streamlit_app.py
```
Buka browser di `http://localhost:8501`.

### Opsi 2: Backend FastAPI + Frontend React
- **Backend:**
  ```powershell
  .\.venv\Scripts\uvicorn.exe web_app.backend.main:app --host 127.0.0.1 --port 8000 --reload
  ```
- **Frontend:**
  ```powershell
  cd web_app\frontend
  npm install
  npm run dev
  ```
  Buka `http://localhost:5173`.
