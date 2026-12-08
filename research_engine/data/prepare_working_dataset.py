"""Build a clean, 4-class YOLOv8 working copy from the original read-only dataset.

Priority classes (0-indexed):
  0: BacterialLeafBlight (orig 0)
  1: BrownSpot           (orig 1)
  2: RiceBlast           (orig 5)
  3: HealthyRiceLeaf     (orig 2)
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

ORIG_ROOT = Path("Dataset/RiceLeafDiseaseDetection.v4i.yolov8")
WORK_ROOT = Path("dataset_working/riceleaf_4classes")
VIS_DIR = Path("dataset_visualization")
SPLITS = ["train", "valid", "test"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

ORIG_TO_NEW_CLS = {
    0: 0,  # BacterialLeafBlight
    1: 1,  # BrownSpot
    5: 2,  # RiceBlast
    2: 3,  # HealthyRiceLeaf
}
NEW_CLASS_NAMES = [
    "BacterialLeafBlight",
    "BrownSpot",
    "RiceBlast",
    "HealthyRiceLeaf",
]


def compute_dhash(img: Image.Image, hash_size: int = 8) -> int:
    resized = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    pixels = np.asarray(resized, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    val = 0
    for b in diff.flatten():
        val = (val << 1) | int(b)
    return val


def compute_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def polygon_to_bbox(coords: list[float]) -> tuple[float, float, float, float] | None:
    if len(coords) < 6 or len(coords) % 2 != 0:
        return None
    xs = [min(1.0, max(0.0, coords[i])) for i in range(0, len(coords), 2)]
    ys = [min(1.0, max(0.0, coords[i + 1])) for i in range(0, len(coords), 2)]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    w = x_max - x_min
    h = y_max - y_min
    if w <= 1e-6 or h <= 1e-6:
        return None
    xc = min(1.0, max(0.0, (x_min + x_max) / 2.0))
    yc = min(1.0, max(0.0, (y_min + y_max) / 2.0))
    return xc, yc, min(1.0, w), min(1.0, h)


def main() -> None:
    if WORK_ROOT.exists():
        shutil.rmtree(WORK_ROOT)
    for split in SPLITS:
        (WORK_ROOT / split / "images").mkdir(parents=True, exist_ok=True)
        (WORK_ROOT / split / "labels").mkdir(parents=True, exist_ok=True)
    VIS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Scan dHash across all splits to identify cross-split near-duplicates
    dhash_map: dict[int, list[tuple[str, Path]]] = defaultdict(list)
    for split in SPLITS:
        for img_path in sorted((ORIG_ROOT / split / "images").iterdir()):
            if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS:
                with Image.open(img_path) as im:
                    dh = compute_dhash(im)
                dhash_map[dh].append((split, img_path))

    # Decide exclusions: preserve test > valid > train
    excluded_for_leakage: dict[tuple[str, str], dict] = {}
    leakage_groups_log = []
    for dh, items in dhash_map.items():
        splits_present = {s for s, _ in items}
        if len(splits_present) <= 1:
            continue
        group_info = {
            "dhash": hex(dh),
            "splits": sorted(splits_present),
            "members": [{"split": s, "file": p.name} for s, p in items],
            "removed": [],
        }
        # If test or valid is present, remove from train; if test and valid both present, also remove from valid
        if "test" in splits_present and "valid" in splits_present:
            for s, p in items:
                if s in {"train", "valid"}:
                    reason = f"Cross-split dHash near-duplicate with test ({hex(dh)})"
                    excluded_for_leakage[(s, p.name)] = {"split": s, "file": p.name, "reason": reason, "dhash": hex(dh)}
                    group_info["removed"].append({"split": s, "file": p.name, "reason": reason})
        else:
            target_eval = "test" if "test" in splits_present else "valid"
            for s, p in items:
                if s == "train":
                    reason = f"Cross-split dHash near-duplicate with {target_eval} ({hex(dh)})"
                    excluded_for_leakage[(s, p.name)] = {"split": s, "file": p.name, "reason": reason, "dhash": hex(dh)}
                    group_info["removed"].append({"split": s, "file": p.name, "reason": reason})
        leakage_groups_log.append(group_info)

    # 2. Process splits, filter 4 classes, convert polygons -> bboxes
    stats = {
        "before": {s: {"images": 0, "empty_labels": 0, "other_class_only": 0} for s in SPLITS},
        "after": {s: {"images": 0, "total_boxes": 0} for s in SPLITS},
        "conversion": {
            s: {
                "bbox_kept_per_cls": Counter(),
                "poly_converted_per_cls": Counter(),
                "dropped_non_priority_lines": 0,
                "degenerate_skipped": 0,
            }
            for s in SPLITS
        },
        "excluded_empty_labels": [],
        "excluded_leakage_in_4cls": [],
    }

    cleaned_cls_objs = {s: Counter() for s in SPLITS}
    cleaned_cls_imgs = {s: Counter() for s in SPLITS}
    converted_samples: dict[int, list[tuple[Path, list[tuple[int, float, float, float, float]]]]] = defaultdict(list)

    for split in SPLITS:
        img_dir = ORIG_ROOT / split / "images"
        lbl_dir = ORIG_ROOT / split / "labels"
        for img_path in sorted(img_dir.iterdir()):
            if not (img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS):
                continue
            stats["before"][split]["images"] += 1
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]

            if not lines:
                stats["before"][split]["empty_labels"] += 1
                stats["excluded_empty_labels"].append(f"{split}/{img_path.name}")
                continue

            new_lines = []
            parsed_boxes = []
            classes_in_img = set()
            had_poly_cls = set()

            for line in lines:
                parts = line.split()
                orig_cid = int(parts[0])
                if orig_cid not in ORIG_TO_NEW_CLS:
                    stats["conversion"][split]["dropped_non_priority_lines"] += 1
                    continue

                new_cid = ORIG_TO_NEW_CLS[orig_cid]
                if len(parts) == 5:
                    xc, yc, w, h = map(float, parts[1:])
                    xc = min(1.0, max(0.0, xc))
                    yc = min(1.0, max(0.0, yc))
                    w = min(1.0, max(0.0, w))
                    h = min(1.0, max(0.0, h))
                    if w <= 1e-6 or h <= 1e-6:
                        stats["conversion"][split]["degenerate_skipped"] += 1
                        continue
                    stats["conversion"][split]["bbox_kept_per_cls"][new_cid] += 1
                else:
                    coords = [float(x) for x in parts[1:]]
                    bbox = polygon_to_bbox(coords)
                    if bbox is None:
                        stats["conversion"][split]["degenerate_skipped"] += 1
                        continue
                    xc, yc, w, h = bbox
                    stats["conversion"][split]["poly_converted_per_cls"][new_cid] += 1
                    had_poly_cls.add(new_cid)

                new_lines.append(f"{new_cid} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
                parsed_boxes.append((new_cid, xc, yc, w, h))
                classes_in_img.add(new_cid)

            if not new_lines:
                stats["before"][split]["other_class_only"] += 1
                continue

            if (split, img_path.name) in excluded_for_leakage:
                stats["excluded_leakage_in_4cls"].append(excluded_for_leakage[(split, img_path.name)])
                continue

            # Write to working copy
            dst_img = WORK_ROOT / split / "images" / img_path.name
            dst_lbl = WORK_ROOT / split / "labels" / f"{img_path.stem}.txt"
            shutil.copy2(img_path, dst_img)
            dst_lbl.write_text("\n".join(new_lines) + "\n", encoding="utf-8")

            stats["after"][split]["images"] += 1
            stats["after"][split]["total_boxes"] += len(new_lines)
            for cid, _, _, _, _ in parsed_boxes:
                cleaned_cls_objs[split][cid] += 1
            for cid in classes_in_img:
                cleaned_cls_imgs[split][cid] += 1
                if split == "train" and len(converted_samples[cid]) < 4:
                    # Prioritize showing converted-polygon samples where available
                    if cid in had_poly_cls or len(converted_samples[cid]) < 2:
                        converted_samples[cid].append((dst_img, parsed_boxes))

    # 3. Post-cleaning verification on working copy
    verify = {
        "missing_pairs": 0,
        "empty_labels": 0,
        "non_5_token_lines": 0,
        "out_of_bounds_boxes": 0,
        "cross_split_md5": 0,
        "cross_split_dhash": 0,
    }
    md5_check: dict[str, set[str]] = defaultdict(set)
    dhash_check: dict[int, set[str]] = defaultdict(set)
    for split in SPLITS:
        imgs = {p.stem: p for p in (WORK_ROOT / split / "images").iterdir() if p.is_file()}
        lbls = {p.stem: p for p in (WORK_ROOT / split / "labels").iterdir() if p.is_file()}
        if set(imgs.keys()) != set(lbls.keys()):
            verify["missing_pairs"] += len(set(imgs.keys()) ^ set(lbls.keys()))
        for stem, ip in imgs.items():
            md5_check[compute_md5(ip)].add(split)
            with Image.open(ip) as im:
                dhash_check[compute_dhash(im)].add(split)
            lines = [ln.strip() for ln in lbls[stem].read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                verify["empty_labels"] += 1
            for ln in lines:
                parts = ln.split()
                if len(parts) != 5:
                    verify["non_5_token_lines"] += 1
                    continue
                cid = int(parts[0])
                xc, yc, w, h = map(float, parts[1:])
                x1, y1, x2, y2 = xc - w / 2.0, yc - h / 2.0, xc + w / 2.0, yc + h / 2.0
                if not (0 <= cid < 4 and 0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0
                        and x1 >= -1e-5 and y1 >= -1e-5 and x2 <= 1.0 + 1e-5 and y2 <= 1.0 + 1e-5):
                    verify["out_of_bounds_boxes"] += 1

    verify["cross_split_md5"] = sum(1 for s in md5_check.values() if len(s) > 1)
    verify["cross_split_dhash"] = sum(1 for s in dhash_check.values() if len(s) > 1)

    # 4. Save CLEANED_CLASS_DISTRIBUTION.csv
    total_objs = sum(sum(cleaned_cls_objs[s].values()) for s in SPLITS)
    total_imgs = sum(stats["after"][s]["images"] for s in SPLITS)
    csv_rows = []
    for cid, cname in enumerate(NEW_CLASS_NAMES):
        tr_o, va_o, te_o = cleaned_cls_objs["train"][cid], cleaned_cls_objs["valid"][cid], cleaned_cls_objs["test"][cid]
        tot_o = tr_o + va_o + te_o
        tr_i, va_i, te_i = cleaned_cls_imgs["train"][cid], cleaned_cls_imgs["valid"][cid], cleaned_cls_imgs["test"][cid]
        tot_i = tr_i + va_i + te_i
        csv_rows.append({
            "class_id": cid,
            "class_name": cname,
            "train_objects": tr_o,
            "valid_objects": va_o,
            "test_objects": te_o,
            "total_objects": tot_o,
            "object_pct": round(100.0 * tot_o / total_objs, 2) if total_objs else 0.0,
            "train_images": tr_i,
            "valid_images": va_i,
            "test_images": te_i,
            "total_images": tot_i,
            "image_pct": round(100.0 * tot_i / total_imgs, 2) if total_imgs else 0.0,
        })

    with Path("CLEANED_CLASS_DISTRIBUTION.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    # 5. Visualizations
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(NEW_CLASS_NAMES))
    w_bar = 0.36
    ax.bar(x - w_bar / 2, [r["total_objects"] for r in csv_rows], w_bar, label="Total Objects (BBoxes)", color="#2b6cb0")
    ax.bar(x + w_bar / 2, [r["total_images"] for r in csv_rows], w_bar, label="Total Images", color="#38a169")
    ax.set_xticks(x)
    ax.set_xticklabels(NEW_CLASS_NAMES, rotation=15, ha="right")
    ax.set_ylabel("Count")
    ax.set_title("Cleaned 4-Class Dataset Distribution (After Polygon->BBox & Dedup)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "cleaned_class_distribution.png", dpi=150)
    plt.close(fig)

    palette = ["#e53e3e", "#dd6b20", "#805ad5", "#38a169"]
    for cid, cname in enumerate(NEW_CLASS_NAMES):
        samples = converted_samples.get(cid, [])[:4]
        fig, axes = plt.subplots(2, 2, figsize=(10, 10))
        for ax, (img_p, boxes) in zip(axes.flatten(), samples):
            im = Image.open(img_p).convert("RGB")
            draw = ImageDraw.Draw(im)
            iw, ih = im.size
            for b_cid, xc, yc, bw, bh in boxes:
                x1, y1 = (xc - bw / 2.0) * iw, (yc - bh / 2.0) * ih
                x2, y2 = (xc + bw / 2.0) * iw, (yc + bh / 2.0) * ih
                c = palette[b_cid % len(palette)]
                draw.rectangle([x1, y1, x2, y2], outline=c, width=3)
                draw.text((max(0, x1 + 4), max(0, y1 + 4)), NEW_CLASS_NAMES[b_cid], fill=c)
            ax.imshow(im)
            ax.set_title(img_p.name[:34], fontsize=9)
            ax.axis("off")
        for ax in axes.flatten()[len(samples):]:
            ax.axis("off")
        fig.suptitle(f"Cleaned Class {cid}: {cname} (Converted & Verified BBoxes)", fontsize=13, fontweight="bold")
        fig.tight_layout()
        fig.savefig(VIS_DIR / f"cleaned_samples_{cname}.png", dpi=130)
        plt.close(fig)

    # 6. Write JSON summary
    out = {
        "before": stats["before"],
        "after": stats["after"],
        "conversion": {
            s: {
                "bbox_kept_per_cls": dict(stats["conversion"][s]["bbox_kept_per_cls"]),
                "poly_converted_per_cls": dict(stats["conversion"][s]["poly_converted_per_cls"]),
                "dropped_non_priority_lines": stats["conversion"][s]["dropped_non_priority_lines"],
                "degenerate_skipped": stats["conversion"][s]["degenerate_skipped"],
            }
            for s in SPLITS
        },
        "excluded_empty_labels": stats["excluded_empty_labels"],
        "leakage_groups_all_18": leakage_groups_log,
        "excluded_leakage_in_4cls": stats["excluded_leakage_in_4cls"],
        "post_cleaning_verification": verify,
        "class_distribution": csv_rows,
    }
    Path("artifacts/logs/cleaned_dataset_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Working copy created successfully.")
    print("After splits:", stats["after"])
    print("Post-cleaning verification:", verify)


if __name__ == "__main__":
    main()
