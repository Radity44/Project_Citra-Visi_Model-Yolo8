# ANNOTATION CONVERSION REPORT (POLYGON → BOUNDING BOX)

## 1. Rumus & Aturan Konversi
Setiap baris label poligon berformat YOLOv8 segmentation (`class_id x1 y1 x2 y2 ... xn yn`) pada 4 kelas prioritas dikonversi menjadi *axis-aligned bounding box* standar YOLOv8 (`class_id xc yc w h`) dengan *clamping* ke rentang $[0{,}0,\; 1{,}0]$:
- $x_{\min} = \min(x_i),\; x_{\max} = \max(x_i),\; y_{\min} = \min(y_i),\; y_{\max} = \max(y_i)$
- $w = x_{\max} - x_{\min},\; h = y_{\max} - y_{\min},\; x_c = \frac{x_{\min}+x_{\max}}{2},\; y_c = \frac{y_{\min}+y_{\max}}{2}$

## 2. Statistik Konversi
- Total BBox asli dipertahankan: **69.119**
- Total poligon dikonversi → BBox: **8.093** (`train`: 7.426, `valid`: 330, `test`: 337)
  - `BacterialLeafBlight`: 3.181 poligon (`train`: 2.910, `valid`: 123, `test`: 148)
  - `BrownSpot`: 2 poligon (`test`: 2)
  - `RiceBlast`: 1.439 poligon (`train`: 1.297, `valid`: 69, `test`: 73)
  - `HealthyRiceLeaf`: 3.471 poligon (`train`: 3.219, `valid`: 138, `test`: 114)
- Total BBox akhir: **77.212** (`0` degeneratif, `0` out-of-bounds).
