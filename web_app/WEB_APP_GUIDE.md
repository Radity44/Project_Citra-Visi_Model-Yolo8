# RiceLeaf AI — Panduan Instalasi & Menjalankan Aplikasi Web Lokal

## 1. Prasyarat
- Python 3.10+ dengan `.venv` aktif (PyTorch CUDA + `requirements.txt`)
- Node.js 18+ & npm (untuk frontend React + Vite + Tailwind CSS)

## 2. Menjalankan Backend (FastAPI + SQLite)
Dari root folder proyek (`Tugas_Akhir_Visi`):
```powershell
.\.venv\Scripts\uvicorn.exe web_app.backend.main:app --host 127.0.0.1 --port 8000 --reload
```
API tersedia di `http://127.0.0.1:8000` (Swagger UI di `http://127.0.0.1:8000/docs`).

## 3. Menjalankan Frontend (React + TypeScript + Tailwind + Recharts)
Buka terminal baru:
```powershell
cd web_app\frontend
npm install
npm run dev
```
Aplikasi web dapat diakses melalui browser di `http://localhost:5173`.
*(Vite sudah dikonfigurasi untuk mem-proxy `/api`, `/web_app`, dan `/research_engine` ke backend FastAPI di `127.0.0.1:8000`).*
