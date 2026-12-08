# EXPERIMENT RESULTS & COMPARISON (FINAL: EXPERIMENT A vs B)

> [!NOTE]
> Angka di bawah ini diverifikasi langsung dari `exp_a_baseline_test_eval.json`, `exp_b_attention_test_eval.json`, dan `results.csv` masing-masing eksperimen pada `test` split (400 gambar, 3.191 instances).

## 1. Perbandingan Performa Deteksi (Test Split — 400 Gambar)

| Eksperimen | Model | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Params | GFLOPs | Size (`.pt`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Exp A (Baseline)** | `YOLOv8n` | `54,94%` (`0.5494`) | **`53,52%`** (`0.53522`) | **`53,54%`** (`0.53544`) | `30,96%` (`0.30961`) | `3.138.732` | `8.753` | `6.207 MB` |
| **Exp B (Attention)** | `YOLOv8n + CBAM` | **`55,15%`** (`0.55151`) | `53,13%` (`0.53126`) | `53,28%` (`0.53277`) | **`31,06%`** (`0.31061`) | `3.030.964` | `8.198` | `6.012 MB` |

## 2. AP@0.5 per Kelas (Test Split)

| Eksperimen | `BacterialLeafBlight` | `BrownSpot` | `RiceBlast` | `HealthyRiceLeaf` |
| :--- | :---: | :---: | :---: | :---: |
| **Exp A (Baseline)** | `16,52%` (`0.16516`) | `75,28%` (`0.75279`) | `38,58%` (`0.38580`) | **`83,80%`** (`0.83801`) |
| **Exp B (Attention)** | **`16,92%`** (`0.16924`) | **`75,38%`** (`0.75383`) | **`39,04%`** (`0.39040`) | `81,76%` (`0.81761`) |

## 3. Edge Export & Inference Benchmark (Laptop CPU — ABBA 100 Iterasi)

| Eksperimen | Format | Lingkungan Uji | Size (MB) | Median (ms) | Mean (ms) | P95 (ms) | FPS (Median) | Status Konsistensi |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Exp A (Baseline)** | ONNX | Laptop CPU (ONNXRuntime) | `12.184` | `34.087` | `45.223` | `96.718` | `29.34` | `std/mean > 0.35` (varians CPU) |
| **Exp B (Attention)** | ONNX | Laptop CPU (ONNXRuntime) | `11.799` | `32.565` | `36.686` | `54.279` | `30.71` | `std/mean > 0.35` (varians CPU) |
