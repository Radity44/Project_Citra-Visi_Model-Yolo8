"""Non-destructive YOLOv8 dataset audit script for RiceLeaf AI."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

DATASET_ROOT = Path("Dataset/RiceLeafDiseaseDetection.v4i.yolov8")
VIS_DIR = Path("dataset_visualization")
SPLITS = ["train", "valid", "test"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_data_yaml(yaml_path: Path) -> tuple[int, list[str]]:
    text = yaml_path.read_text(encoding="utf-8")
    nc_match = re.search(r"^nc:\s*(\d+)", text, re.MULTILINE)
    names_match = re.search(r"^names:\s*\[(.*?)\]", text, re.MULTILINE | re.DOTALL)
    if not nc_match or not names_match:
        raise ValueError(f"Could not parse nc/names from {yaml_path}")
    nc = int(nc_match.group(1))
    raw_names = names_match.group(1)
    names = [n.strip().strip("'\"") for n in raw_names.split(",") if n.strip()]
    return nc, names


def compute_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash(img: Image.Image, hash_size: int = 8) -> int:
    resized = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    pixels = np.asarray(resized, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = diff.flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def extract_roboflow_stem(filename: str) -> str:
    if ".rf." in filename:
        return filename.split(".rf.")[0]
    return Path(filename).stem


def audit() -> dict:
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    nc, class_names = parse_data_yaml(DATASET_ROOT / "data.yaml")

    summary = {
        "dataset_root": str(DATASET_ROOT),
        "nc": nc,
        "class_names": class_names,
        "splits": {},
        "issues": {
            "images_without_labels": [],
            "labels_without_images": [],
            "corrupted_images": [],
            "empty_labels": [],
            "malformed_label_lines": [],
            "unknown_class_ids": [],
            "out_of_bounds_boxes": [],
            "non_positive_boxes": [],
        },
        "resolutions": Counter(),
        "class_objects": {s: Counter() for s in SPLITS},
        "class_images": {s: Counter() for s in SPLITS},
        "duplicates": {},
    }

    md5_map: dict[str, list[tuple[str, str]]] = defaultdict(list)
    dhash_map: dict[int, list[tuple[str, str]]] = defaultdict(list)
    rf_stem_map: dict[str, list[tuple[str, str]]] = defaultdict(list)
    samples_by_class: dict[int, list[tuple[Path, list[tuple[int, float, float, float, float]]]]] = defaultdict(list)

    for split in SPLITS:
        img_dir = DATASET_ROOT / split / "images"
        lbl_dir = DATASET_ROOT / split / "labels"

        img_files = {p.stem: p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS}
        lbl_files = {p.stem: p for p in lbl_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt"}

        imgs_no_lbl = sorted(set(img_files.keys()) - set(lbl_files.keys()))
        lbls_no_img = sorted(set(lbl_files.keys()) - set(img_files.keys()))
        for stem in imgs_no_lbl:
            summary["issues"]["images_without_labels"].append(f"{split}/{img_files[stem].name}")
        for stem in lbls_no_img:
            summary["issues"]["labels_without_images"].append(f"{split}/{lbl_files[stem].name}")

        split_total_boxes = 0
        for stem, img_path in img_files.items():
            # Hash & image verification
            md5 = compute_md5(img_path)
            md5_map[md5].append((split, img_path.name))
            rf_stem_map[extract_roboflow_stem(img_path.name)].append((split, img_path.name))

            try:
                with Image.open(img_path) as im:
                    im.load()
                    summary["resolutions"][f"{im.width}x{im.height}"] += 1
                    dh = compute_dhash(im)
                    dhash_map[dh].append((split, img_path.name))
            except Exception as exc:
                summary["issues"]["corrupted_images"].append(f"{split}/{img_path.name}: {exc}")
                continue

            lbl_path = lbl_files.get(stem)
            if lbl_path is None:
                continue

            lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
            if not lines:
                summary["issues"]["empty_labels"].append(f"{split}/{lbl_path.name}")
                continue

            classes_in_img = set()
            valid_boxes_for_sample = []
            for idx, line in enumerate(lines, start=1):
                parts = line.split()
                if len(parts) != 5:
                    summary["issues"]["malformed_label_lines"].append(
                        f"{split}/{lbl_path.name}:L{idx} (tokens={len(parts)})"
                    )
                    continue
                try:
                    cid = int(parts[0])
                    xc, yc, w, h = map(float, parts[1:])
                except ValueError:
                    summary["issues"]["malformed_label_lines"].append(
                        f"{split}/{lbl_path.name}:L{idx} (non-numeric)"
                    )
                    continue

                if cid < 0 or cid >= nc:
                    summary["issues"]["unknown_class_ids"].append(f"{split}/{lbl_path.name}:L{idx} (cid={cid})")
                    continue

                if w <= 0 or h <= 0:
                    summary["issues"]["non_positive_boxes"].append(
                        f"{split}/{lbl_path.name}:L{idx} (w={w}, h={h})"
                    )

                x1, y1 = xc - w / 2.0, yc - h / 2.0
                x2, y2 = xc + w / 2.0, yc + h / 2.0
                tol = 1e-4
                if x1 < -tol or y1 < -tol or x2 > 1.0 + tol or y2 > 1.0 + tol or xc < 0 or xc > 1 or yc < 0 or yc > 1:
                    summary["issues"]["out_of_bounds_boxes"].append(
                        f"{split}/{lbl_path.name}:L{idx} ({xc:.4f},{yc:.4f},{w:.4f},{h:.4f})"
                    )

                summary["class_objects"][split][cid] += 1
                classes_in_img.add(cid)
                split_total_boxes += 1
                valid_boxes_for_sample.append((cid, xc, yc, w, h))

            for cid in classes_in_img:
                summary["class_images"][split][cid] += 1
                if split == "train" and len(samples_by_class[cid]) < 4 and valid_boxes_for_sample:
                    samples_by_class[cid].append((img_path, valid_boxes_for_sample))

        summary["splits"][split] = {
            "images": len(img_files),
            "labels": len(lbl_files),
            "total_boxes": split_total_boxes,
        }

    # Duplicate & Leakage Analysis
    md5_within = sum(1 for v in md5_map.values() if len(v) > 1 and len({s for s, _ in v}) == 1)
    md5_cross = [v for v in md5_map.values() if len({s for s, _ in v}) > 1]

    dhash_within = sum(1 for v in dhash_map.values() if len(v) > 1 and len({s for s, _ in v}) == 1)
    dhash_cross = [v for v in dhash_map.values() if len({s for s, _ in v}) > 1]

    rf_cross = [v for v in rf_stem_map.values() if len({s for s, _ in v}) > 1]
    rf_within_multi = sum(1 for v in rf_stem_map.values() if len(v) > 1 and len({s for s, _ in v}) == 1)

    summary["duplicates"] = {
        "exact_md5_within_split_groups": md5_within,
        "exact_md5_cross_split_groups": len(md5_cross),
        "exact_md5_cross_split_examples": md5_cross[:10],
        "exact_dhash_within_split_groups": dhash_within,
        "exact_dhash_cross_split_groups": len(dhash_cross),
        "exact_dhash_cross_split_examples": dhash_cross[:10],
        "roboflow_stem_within_split_multi_groups": rf_within_multi,
        "roboflow_stem_cross_split_groups": len(rf_cross),
        "roboflow_stem_cross_split_examples": rf_cross[:10],
    }

    # Save CLASS_DISTRIBUTION.csv
    total_objs_all = sum(sum(summary["class_objects"][s].values()) for s in SPLITS)
    total_imgs_all = sum(summary["splits"][s]["images"] for s in SPLITS)
    csv_rows = []
    for cid, cname in enumerate(class_names):
        tr_obj = summary["class_objects"]["train"][cid]
        va_obj = summary["class_objects"]["valid"][cid]
        te_obj = summary["class_objects"]["test"][cid]
        tot_obj = tr_obj + va_obj + te_obj

        tr_img = summary["class_images"]["train"][cid]
        va_img = summary["class_images"]["valid"][cid]
        te_img = summary["class_images"]["test"][cid]
        tot_img = tr_img + va_img + te_img

        csv_rows.append({
            "class_id": cid,
            "class_name": cname,
            "train_objects": tr_obj,
            "valid_objects": va_obj,
            "test_objects": te_obj,
            "total_objects": tot_obj,
            "object_pct": round(100.0 * tot_obj / total_objs_all, 2) if total_objs_all else 0.0,
            "train_images": tr_img,
            "valid_images": va_img,
            "test_images": te_img,
            "total_images": tot_img,
            "image_pct": round(100.0 * tot_img / total_imgs_all, 2) if total_imgs_all else 0.0,
        })

    with Path("CLASS_DISTRIBUTION.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    # Plot Class Distribution
    fig, ax = plt.subplots(figsize=(11, 5.5))
    names_plot = [r["class_name"] for r in csv_rows]
    objs_plot = [r["total_objects"] for r in csv_rows]
    imgs_plot = [r["total_images"] for r in csv_rows]
    x = np.arange(len(names_plot))
    width = 0.38
    ax.bar(x - width / 2, objs_plot, width, label="Total Objects (BBoxes)", color="#2b6cb0")
    ax.bar(x + width / 2, imgs_plot, width, label="Total Images", color="#38a169")
    ax.set_xticks(x)
    ax.set_xticklabels(names_plot, rotation=25, ha="right")
    ax.set_ylabel("Count")
    ax.set_title("Rice Leaf Disease Dataset — Class Distribution (All Splits)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "class_distribution.png", dpi=150)
    plt.close(fig)

    # Generate 2x2 sample grids per class with bounding boxes
    palette = [
        "#e53e3e", "#dd6b20", "#38a169", "#3182ce",
        "#805ad5", "#d53f8c", "#00b5d8", "#d69e2e",
    ]
    for cid, cname in enumerate(class_names):
        samples = samples_by_class.get(cid, [])
        if not samples:
            continue
        fig, axes = plt.subplots(2, 2, figsize=(10, 10))
        axes_flat = axes.flatten()
        for ax, (img_path, boxes) in zip(axes_flat, samples):
            im = Image.open(img_path).convert("RGB")
            draw = ImageDraw.Draw(im)
            w_img, h_img = im.size
            for b_cid, xc, yc, bw, bh in boxes:
                x1 = (xc - bw / 2.0) * w_img
                y1 = (yc - bh / 2.0) * h_img
                x2 = (xc + bw / 2.0) * w_img
                y2 = (yc + bh / 2.0) * h_img
                color = palette[b_cid % len(palette)]
                draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
                draw.text((max(0, x1 + 3), max(0, y1 + 3)), class_names[b_cid], fill=color)
            ax.imshow(im)
            ax.set_title(img_path.name[:32], fontsize=9)
            ax.axis("off")
        for ax in axes_flat[len(samples):]:
            ax.axis("off")
        fig.suptitle(f"Class {cid}: {cname} (Train Samples)", fontsize=13, fontweight="bold")
        fig.tight_layout()
        fig.savefig(VIS_DIR / f"samples_{cname}.png", dpi=130)
        plt.close(fig)

    # Save JSON summary for accurate reporting
    json_out = {
        "nc": nc,
        "class_names": class_names,
        "splits": summary["splits"],
        "resolutions_top10": summary["resolutions"].most_common(10),
        "issue_counts": {k: len(v) for k, v in summary["issues"].items()},
        "issue_examples": {k: v[:15] for k, v in summary["issues"].items()},
        "duplicates": summary["duplicates"],
        "class_distribution": csv_rows,
    }
    Path("artifacts/logs/dataset_audit_summary.json").write_text(
        json.dumps(json_out, indent=2), encoding="utf-8"
    )
    print("Audit complete. Summary saved to artifacts/logs/dataset_audit_summary.json")
    print("Issue counts:", json_out["issue_counts"])
    print("Duplicates:", {k: v for k, v in json_out["duplicates"].items() if "examples" not in k})


if __name__ == "__main__":
    audit()
