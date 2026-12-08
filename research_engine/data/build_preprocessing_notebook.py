"""Generate notebooks/01_Dataset_Preprocessing.ipynb cleanly using nbformat."""

from pathlib import Path
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(text: str):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))

def code(src: str):
    cells.append(nbf.v4.new_code_cell(src.strip()))

# Title
md("""
# 01 — Dataset Audit & Preprocessing Documentation (RiceLeaf AI)

Notebook ini mendokumentasikan seluruh tahapan audit dan *preprocessing* dataset **Rice Leaf Disease** untuk penelitian:
**"Pengembangan Model Lightweight YOLO Berbasis Attention Mechanism dan Knowledge Distillation untuk Meningkatkan Akurasi Deteksi Penyakit Daun Padi pada Perangkat Edge."**

### Prinsip & Mode Eksekusi
- **Non-Destruktif:** Dataset asli (`Dataset/RiceLeafDiseaseDetection.v4i.yolov8/`) tetap utuh 100%.
- **Mode Simulasi / Read-Only (`RUN_WRITE_MODE = False`):** Notebook ini memeriksa data aktual, mendemonstrasikan fungsi konversi & deteksi duplikasi dari `research_engine/data/prepare_working_dataset.py`, serta memvalidasi *working dataset* yang telah dibuat (`dataset_working/riceleaf_4classes/`) tanpa menimpa atau merusak file yang sudah ada.
""")

# 1. Import Library
md("## 1. Import Library & Setup Project Root\nMengimpor pustaka standar serta fungsi yang sudah diimplementasikan pada `research_engine` agar logika tidak ditulis ulang dari nol.")
code("""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yaml
from PIL import Image, ImageDraw

# Pastikan project root berada di sys.path baik saat dijalankan dari root maupun folder notebooks/
cwd = Path.cwd().resolve()
PROJECT_ROOT = cwd.parent if cwd.name == "notebooks" else cwd
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research_engine.data.prepare_working_dataset import (
    NEW_CLASS_NAMES,
    ORIG_TO_NEW_CLS,
    compute_dhash,
    compute_md5,
    polygon_to_bbox,
)
from research_engine.utils.preflight_check import check_dataset

print("Project Root:", PROJECT_ROOT)
print("Priority Classes (0-indexed):", NEW_CLASS_NAMES)
""")

# 2. Konfigurasi Path Dataset
md("## 2. Konfigurasi Path Dataset & Mode Simulasi\nMenetapkan lokasi dataset asli (*read-only*), lokasi *working copy* 4 kelas, dan flag pengaman `RUN_WRITE_MODE = False`.")
code("""
ORIG_ROOT = PROJECT_ROOT / "Dataset" / "RiceLeafDiseaseDetection.v4i.yolov8"
WORK_ROOT = PROJECT_ROOT / "dataset_working" / "riceleaf_4classes"
AUDIT_JSON = PROJECT_ROOT / "artifacts" / "logs" / "dataset_audit_summary.json"
CLEANED_JSON = PROJECT_ROOT / "artifacts" / "logs" / "cleaned_dataset_summary.json"

RUN_WRITE_MODE = False  # Read-only / verification mode; mencegah penimpaan working dataset

assert ORIG_ROOT.exists(), f"Dataset asli tidak ditemukan: {ORIG_ROOT}"
assert WORK_ROOT.exists(), f"Working dataset tidak ditemukan: {WORK_ROOT}"
print("ORIG_ROOT :", ORIG_ROOT)
print("WORK_ROOT :", WORK_ROOT)
print("RUN_WRITE_MODE:", RUN_WRITE_MODE)
""")

# 3. Pemeriksaan Struktur Dataset
md("## 3. Pemeriksaan Struktur Dataset Asli\nMemeriksa `data.yaml` asli serta jumlah file gambar dan label pada setiap split (`train`, `valid`, `test`).")
code("""
orig_yaml = yaml.safe_load((ORIG_ROOT / "data.yaml").read_text(encoding="utf-8"))
print("Original data.yaml -> nc:", orig_yaml["nc"], "| names:", orig_yaml["names"])

split_rows = []
for split in ["train", "valid", "test"]:
    n_imgs = len(list((ORIG_ROOT / split / "images").iterdir()))
    n_lbls = len(list((ORIG_ROOT / split / "labels").iterdir()))
    split_rows.append({"split": split, "images": n_imgs, "labels": n_lbls})

df_orig_splits = pd.DataFrame(split_rows)
print("\\nTotal images original:", df_orig_splits["images"].sum())
df_orig_splits
""")

# 4. Pemeriksaan Anotasi
md("## 4. Pemeriksaan Format & Integritas Anotasi\nMemuat hasil audit aktual pada dataset asli (`dataset_audit_summary.json`) untuk mengidentifikasi campuran format *bounding box* (5 token) dan *polygon segmentation* (>5 token), serta label kosong.")
code("""
audit_data = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
cleaned_data = json.loads(CLEANED_JSON.read_text(encoding="utf-8"))

print("Resolusi gambar terdeteksi:", audit_data["resolutions_top10"])
print("Issue counts pada dataset asli:")
for k, v in audit_data["issue_counts"].items():
    print(f"  - {k}: {v}")

# Hitung ringkasan baris poligon vs bbox dari cleaned_dataset_summary.json
conv_summary = []
for split in ["train", "valid", "test"]:
    c = cleaned_data["conversion"][split]
    conv_summary.append({
        "split": split,
        "bbox_kept_4cls": sum(c["bbox_kept_per_cls"].values()),
        "poly_converted_4cls": sum(c["poly_converted_per_cls"].values()),
        "dropped_non_priority_lines": c["dropped_non_priority_lines"],
        "degenerate_skipped": c["degenerate_skipped"],
    })
pd.DataFrame(conv_summary)
""")

# 5. Konversi Polygon ke Bounding Box YOLO
md("""
## 5. Simulasi Konversi Polygon ke Bounding Box YOLO
Pada dataset asli, **22.736 baris** (termasuk mayoritas anotasi `HealthyRiceLeaf` dan sebagian `BacterialLeafBlight`/`RiceBlast`) berformat poligon (`class_id x1 y1 ... xn yn`).
Sel berikut mendemonstrasikan fungsi `polygon_to_bbox()` secara *in-memory* pada salah satu file label poligon aktual dari `ORIG_ROOT` tanpa mengubah file apa pun.
""")
code("""
# Ambil 1 contoh file poligon HealthyRiceLeaf aktual di dataset asli
sample_poly_lbl = None
for p in sorted((ORIG_ROOT / "train" / "labels").glob("*.txt")):
    txt = p.read_text(encoding="utf-8").strip()
    if txt:
        first = txt.splitlines()[0].split()
        if len(first) > 5 and int(first[0]) == 2:  # class 2 = HealthyRiceLeaf
            sample_poly_lbl = p
            break

assert sample_poly_lbl is not None
raw_line = sample_poly_lbl.read_text(encoding="utf-8").splitlines()[0].split()
orig_cid = int(raw_line[0])
coords = [float(x) for x in raw_line[1:]]
xc, yc, w, h = polygon_to_bbox(coords)

print("Contoh file poligon:", sample_poly_lbl.name)
print(f"Jumlah token asli  : {len(raw_line)} (class_id={orig_cid} -> new_id={ORIG_TO_NEW_CLS[orig_cid]})")
print(f"Hasil polygon_to_bbox: xc={xc:.6f}, yc={yc:.6f}, w={w:.6f}, h={h:.6f}")
assert 0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0
""")

# 6. Penanganan Label Kosong
md("## 6. Penanganan Label Kosong\nDua file di split `train` memiliki `.txt` kosong (`0` baris). Pemeriksaan visual sebelumnya menunjukkan `BrownSpot-498-` memiliki lesi yang kehilangan anotasi, sedangkan `NeckBlast-292-` termasuk kelas non-prioritas, sehingga keduanya dikeluarkan dari *working copy*.")
code("""
empty_files = cleaned_data["excluded_empty_labels"]
print(f"Jumlah label kosong yang ditangani: {len(empty_files)}")
for ef in empty_files:
    lbl_rel = Path(ef).with_suffix(".txt")
    lbl_path = ORIG_ROOT / lbl_rel.parts[0] / "labels" / lbl_rel.name
    size_bytes = lbl_path.stat().st_size if lbl_path.exists() else -1
    print(f"  - {ef} (ukuran file label asli: {size_bytes} bytes)")
""")

# 7. Pemeriksaan Duplikasi & Data Leakage
md("""
## 7. Pemeriksaan Duplikasi & Data Leakage Lintas Split
Pemeriksaan menggunakan `compute_md5()` dan `compute_dhash()` menemukan **0** duplikat MD5 lintas split, namun terdapat **18 grup *near-duplicate* dHash lintas split** (1 grup pada `BrownSpot` dan 17 grup pada `RiceTungro`).
Sel di bawah memverifikasi secara langsung kesamaan *dHash* pada grup `BrownSpot` yang dikeluarkan dari `train` (`BrownSpot-387` vs `BrownSpot-388` di `valid`).
""")
code("""
img_train_dup = ORIG_ROOT / "train" / "images" / "BrownSpot-387-_jpg.rf.7b975cc05b7c64d6d83d995e8f5156e6.jpg"
img_valid_ref = ORIG_ROOT / "valid" / "images" / "BrownSpot-388-_jpg.rf.d6cd26cb12a1dc5d0df8e747f8dc3d60.jpg"

with Image.open(img_train_dup) as im1, Image.open(img_valid_ref) as im2:
    dh1, dh2 = compute_dhash(im1), compute_dhash(im2)

print("dHash train (BrownSpot-387):", hex(dh1))
print("dHash valid (BrownSpot-388):", hex(dh2))
print("dHash identik?", dh1 == dh2)
print("MD5 train vs valid identik?", compute_md5(img_train_dup) == compute_md5(img_valid_ref))
print("Status di working copy (BrownSpot-387 ada di train?):", (WORK_ROOT / "train" / "images" / img_train_dup.name).exists())
print("Total grup leakage pada dataset 8 kelas:", len(cleaned_data["leakage_groups_all_18"]))
""")

# 8. Analisis Distribusi Kelas
md("## 8. Analisis Distribusi Kelas (Sebelum vs. Sesudah Preprocessing)\nMembandingkan `CLASS_DISTRIBUTION.csv` (sebelum konversi poligon) dan `CLEANED_CLASS_DISTRIBUTION.csv` (4 kelas prioritas setelah konversi poligon & deduplikasi).")
code("""
df_before = pd.read_csv(PROJECT_ROOT / "CLASS_DISTRIBUTION.csv")
df_after = pd.read_csv(PROJECT_ROOT / "CLEANED_CLASS_DISTRIBUTION.csv")

print("=== SEBELUM PREPROCESSING (8 Kelas, BBox 5-token saja) ===")
display(df_before[["class_id", "class_name", "total_objects", "total_images"]])

print("\\n=== SESUDAH PREPROCESSING (4 Kelas Prioritas + Konversi Poligon) ===")
display(df_after[["class_id", "class_name", "train_objects", "valid_objects", "test_objects", "total_objects", "total_images", "image_pct"]])

fig, ax = plt.subplots(figsize=(8, 4))
x = range(len(df_after))
ax.bar([i - 0.18 for i in x], df_after["total_images"], width=0.36, label="Total Images", color="#7B9669")
ax.bar([i + 0.18 for i in x], df_after["total_objects"], width=0.36, label="Total Objects (BBoxes)", color="#404E3B")
ax.set_xticks(list(x))
ax.set_xticklabels(df_after["class_name"], rotation=15)
ax.set_ylabel("Count")
ax.set_title("Distribusi Kelas Working Dataset (4 Kelas Bersih)")
ax.legend()
ax.grid(axis="y", linestyle="--", alpha=0.4)
plt.tight_layout()
plt.show()
""")

# 9. Visualisasi Bounding Box
md("## 9. Visualisasi Bounding Box Hasil Preprocessing\nMenampilkan 1 contoh gambar aktual dari masing-masing 4 kelas pada `dataset_working/riceleaf_4classes/train/` beserta *bounding box* hasil konversi dan pemetaan indeks kelas.")
code("""
palette = ["#404E3B", "#7B9669", "#6C8480", "#BAC8B1"]
samples = {}
for lbl_path in sorted((WORK_ROOT / "train" / "labels").glob("*.txt")):
    lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        continue
    cids = {int(ln.split()[0]) for ln in lines}
    for cid in cids:
        if cid not in samples:
            img_path = WORK_ROOT / "train" / "images" / f"{lbl_path.stem}.jpg"
            if img_path.exists():
                samples[cid] = (img_path, lines)
    if len(samples) == 4:
        break

fig, axes = plt.subplots(2, 2, figsize=(10, 10))
for ax, cid in zip(axes.flatten(), sorted(samples.keys())):
    img_path, lines = samples[cid]
    im = Image.open(img_path).convert("RGB")
    draw = ImageDraw.Draw(im)
    iw, ih = im.size
    for ln in lines:
        b_cid, xc, yc, bw, bh = map(float, ln.split())
        b_cid = int(b_cid)
        x1, y1 = (xc - bw / 2.0) * iw, (yc - bh / 2.0) * ih
        x2, y2 = (xc + bw / 2.0) * iw, (yc + bh / 2.0) * ih
        c = palette[b_cid % len(palette)]
        draw.rectangle([x1, y1, x2, y2], outline=c, width=3)
        draw.text((max(0, x1 + 4), max(0, y1 + 4)), NEW_CLASS_NAMES[b_cid], fill=c)
    ax.imshow(im)
    ax.set_title(f"Class {cid}: {NEW_CLASS_NAMES[cid]}\\n{img_path.name[:34]}", fontsize=9)
    ax.axis("off")

plt.tight_layout()
plt.show()
""")

# 10. Validasi Dataset Hasil Preprocessing
md("## 10. Validasi Dataset Hasil Preprocessing\nMenjalankan fungsi `check_dataset(WORK_ROOT)` secara langsung pada *working dataset* untuk memastikan tidak ada pasangan gambar–label yang hilang, label kosong, kotak di luar batas `[0, 1]`, maupun kebocoran data lintas split.")
code("""
work_yaml = yaml.safe_load((WORK_ROOT / "data.yaml").read_text(encoding="utf-8"))
print("Working data.yaml -> nc:", work_yaml["nc"], "| names:", work_yaml["names"])

live_check = check_dataset(WORK_ROOT)
print("Live check_dataset(WORK_ROOT) OK:", live_check["ok"])
print("Errors:", live_check["errors"])
print("Splits:", json.dumps(live_check["splits"], indent=2))
print("Post-cleaning verification log:", json.dumps(cleaned_data["post_cleaning_verification"], indent=2))
""")

# 11. Ringkasan Hasil Preprocessing
md("""
## 11. Ringkasan Hasil Preprocessing
- **Dataset Asli:** `20.488` gambar (`8` kelas), mengandung campuran `22.736` baris label poligon, `2` label kosong, dan `18` grup *near-duplicate* lintas split.
- **Working Dataset (`dataset_working/riceleaf_4classes/`):**
  - `train`: **9.421** gambar (`71.335` *bounding box*)
  - `valid`: **371** gambar (`2.686` *bounding box*)
  - `test`: **400** gambar (`3.191` *bounding box*)
  - **Total:** **10.192** gambar & **77.212** *bounding box* pada **4 kelas prioritas** (`BacterialLeafBlight`, `BrownSpot`, `RiceBlast`, `HealthyRiceLeaf`) dengan keseimbangan jumlah gambar ~23,9%–25,6% per kelas.
- **Integritas Terverifikasi:** `0` label kosong, `0` non-5-token, `0` *out-of-bounds*, `0` MD5/*dHash* lintas split.
""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3 (.venv)", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.10.6"},
}

out_path = Path("notebooks/01_Dataset_Preprocessing.ipynb")
out_path.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, str(out_path))
print("Notebook written to:", out_path)
