"""Automated pre-flight check for dataset working copy and hardware/CUDA readiness."""

from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path


def check_dataset(work_root: Path) -> dict:
    results = {"ok": True, "errors": [], "splits": {}, "class_objects": {}}
    yaml_path = work_root / "data.yaml"
    if not yaml_path.exists():
        results["ok"] = False
        results["errors"].append(f"Missing {yaml_path}")
        return results

    cls_counts = Counter()
    for split in ["train", "valid", "test"]:
        img_dir = work_root / split / "images"
        lbl_dir = work_root / split / "labels"
        if not img_dir.exists() or not lbl_dir.exists():
            results["ok"] = False
            results["errors"].append(f"Missing split directories for {split}")
            continue

        imgs = {p.stem: p for p in img_dir.iterdir() if p.is_file()}
        lbls = {p.stem: p for p in lbl_dir.iterdir() if p.is_file() and p.suffix == ".txt"}

        if set(imgs.keys()) != set(lbls.keys()):
            results["ok"] = False
            results["errors"].append(f"{split}: image/label stem mismatch ({len(imgs)} vs {len(lbls)})")

        empty_cnt = 0
        invalid_cnt = 0
        box_cnt = 0
        for stem, lp in lbls.items():
            lines = [ln.strip() for ln in lp.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                empty_cnt += 1
                continue
            for ln in lines:
                parts = ln.split()
                if len(parts) != 5:
                    invalid_cnt += 1
                    continue
                cid = int(parts[0])
                xc, yc, w, h = map(float, parts[1:])
                if not (0 <= cid < 4 and 0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
                    invalid_cnt += 1
                    continue
                cls_counts[cid] += 1
                box_cnt += 1

        if empty_cnt or invalid_cnt:
            results["ok"] = False
            results["errors"].append(f"{split}: empty={empty_cnt}, invalid_boxes={invalid_cnt}")

        results["splits"][split] = {"images": len(imgs), "labels": len(lbls), "boxes": box_cnt}

    results["class_objects"] = dict(sorted(cls_counts.items()))
    return results


def check_environment() -> dict:
    total, used, free = shutil.disk_usage("C:/")
    env = {
        "disk_c_free_gb": round(free / (1024 ** 3), 2),
        "disk_c_total_gb": round(total / (1024 ** 3), 2),
        "venv_exists": Path(".venv").exists(),
        "packages": {},
        "cuda_available": False,
        "gpu_name": None,
        "vram_gb": None,
    }
    for pkg in ["torch", "torchvision", "ultralytics", "cv2", "yaml", "onnx", "onnxruntime", "psutil"]:
        try:
            m = __import__(pkg)
            env["packages"][pkg] = getattr(m, "__version__", "installed")
            if pkg == "torch":
                env["cuda_available"] = bool(m.cuda.is_available())
                if m.cuda.is_available():
                    env["gpu_name"] = m.cuda.get_device_name(0)
                    env["vram_gb"] = round(m.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
        except ImportError:
            env["packages"][pkg] = "NOT INSTALLED"
    return env


def main() -> None:
    work_root = Path("dataset_working/riceleaf_4classes")
    ds = check_dataset(work_root)
    env = check_environment()
    docs = {
        "data_yaml_root": Path("data.yaml").exists(),
        "CLEANED_DATASET_REPORT.md": Path("CLEANED_DATASET_REPORT.md").exists(),
        "ANNOTATION_CONVERSION_REPORT.md": Path("ANNOTATION_CONVERSION_REPORT.md").exists(),
        "DUPLICATE_HANDLING_REPORT.md": Path("DUPLICATE_HANDLING_REPORT.md").exists(),
        "HealthyRiceLeaf_vis": Path("dataset_visualization/cleaned_samples_HealthyRiceLeaf.png").exists(),
    }
    report = {"dataset": ds, "environment": env, "required_docs": docs}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
