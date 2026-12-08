"""Backend business logic for RiceLeaf AI (dataset stats, models, inference, experiments)."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageDraw

from research_engine.utils.resource_monitor import get_resource_snapshot

HISTORY_DIR = Path("web_app/assets/history")
EXPERIMENTS_META = {
    "exp_a_baseline": {
        "label": "YOLOv8n Baseline",
        "architecture": "YOLOv8n",
        "config": "research_engine/configs/exp_a_baseline.yaml",
        "script": "research_engine/training/train_baseline.py",
    },
    "exp_b_attention": {
        "label": "YOLOv8n + CBAM Attention",
        "architecture": "YOLOv8n + CBAM",
        "config": "research_engine/configs/exp_b_attention.yaml",
        "script": "research_engine/training/train_exp_b_cbam.py",
    },
    "exp_c_distillation": {
        "label": "YOLOv8n + CBAM + Knowledge Distillation",
        "architecture": "YOLOv8n + CBAM (Student) <- YOLOv8m (Teacher)",
        "config": "research_engine/configs/exp_c_distillation.yaml",
        "script": "research_engine/training/train_distillation.py",
    },
    "exp_d_teacher": {
        "label": "YOLOv8m Teacher",
        "architecture": "YOLOv8m",
        "config": "research_engine/configs/exp_d_teacher.yaml",
        "script": "research_engine/training/train_teacher.py",
    },
}

ACTIVE_PROCESSES: dict[str, subprocess.Popen] = {}
MODEL_CACHE: dict[str, object] = {}


def get_dataset_info() -> dict:
    dist_csv = Path("CLEANED_CLASS_DISTRIBUTION.csv")
    summary_json = Path("artifacts/logs/cleaned_dataset_summary.json")
    classes = []
    if dist_csv.exists():
        with dist_csv.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                classes.append({
                    "class_id": int(row["class_id"]),
                    "class_name": row["class_name"],
                    "train_objects": int(row["train_objects"]),
                    "valid_objects": int(row["valid_objects"]),
                    "test_objects": int(row["test_objects"]),
                    "total_objects": int(row["total_objects"]),
                    "train_images": int(row["train_images"]),
                    "valid_images": int(row["valid_images"]),
                    "test_images": int(row["test_images"]),
                    "total_images": int(row["total_images"]),
                })

    splits = {}
    if summary_json.exists():
        data = json.loads(summary_json.read_text(encoding="utf-8"))
        splits = data.get("after", {})

    total_images = sum(v.get("images", 0) for v in splits.values()) if splits else 0
    return {
        "dataset_path": "dataset_working/riceleaf_4classes",
        "total_images": total_images,
        "total_classes": len(classes),
        "splits": splits,
        "classes": classes,
    }


def list_available_models() -> list[dict]:
    models = []
    ckpt_root = Path("research_engine/checkpoints")
    for exp_key, meta in EXPERIMENTS_META.items():
        pt_path = ckpt_root / exp_key / "weights" / "best.pt"
        onnx_path = ckpt_root / exp_key / "weights" / "best.onnx"
        if pt_path.exists():
            models.append({
                "id": exp_key,
                "name": meta["label"],
                "format": "PyTorch (.pt)",
                "path": str(pt_path).replace("\\", "/"),
                "size_mb": round(pt_path.stat().st_size / (1024 ** 2), 2),
            })
        if onnx_path.exists():
            models.append({
                "id": f"{exp_key}_onnx",
                "name": f"{meta['label']} (ONNX)",
                "format": "ONNX (.onnx)",
                "path": str(onnx_path).replace("\\", "/"),
                "size_mb": round(onnx_path.stat().st_size / (1024 ** 2), 2),
            })
    return models


def run_detection_inference(image_bytes: bytes, original_filename: str, model_path: str, conf: float = 0.25) -> dict:
    ckpt = Path(model_path)
    if not ckpt.exists():
        raise FileNotFoundError(f"Model belum tersedia di {model_path}")

    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    uid = uuid.uuid4().hex[:10]
    ext = Path(original_filename).suffix.lower() or ".jpg"
    in_path = HISTORY_DIR / f"{uid}_input{ext}"
    out_path = HISTORY_DIR / f"{uid}_output.jpg"
    in_path.write_bytes(image_bytes)

    from research_engine.models.model_builder import build_yolo_model
    key = str(ckpt.resolve())
    if key not in MODEL_CACHE:
        MODEL_CACHE[key] = build_yolo_model(str(ckpt))
    model = MODEL_CACHE[key]

    t0 = time.perf_counter()
    results = model.predict(source=str(in_path), imgsz=640, conf=conf, verbose=False)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    r = results[0]
    im = Image.open(in_path).convert("RGB")
    draw = ImageDraw.Draw(im)
    palette = ["#404E3B", "#7B9669", "#6C8480", "#BAC8B1"]

    detections = []
    classes_set = []
    max_conf = 0.0
    for box in r.boxes:
        cid = int(box.cls[0])
        cname = r.names[cid]
        cscore = round(float(box.conf[0]), 4)
        xyxy = [round(float(v), 2) for v in box.xyxy[0].tolist()]
        detections.append({"class_id": cid, "class_name": cname, "confidence": cscore, "xyxy": xyxy})
        if cname not in classes_set:
            classes_set.append(cname)
        if cscore > max_conf:
            max_conf = cscore

        color = palette[cid % len(palette)]
        draw.rectangle(xyxy, outline=color, width=3)
        draw.text((max(0, xyxy[0] + 4), max(0, xyxy[1] + 4)), f"{cname} {cscore:.2f}", fill=color)

    im.save(out_path, quality=92)

    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model_name": ckpt.parent.parent.name if ckpt.parent.name == "weights" else ckpt.name,
        "input_image_path": str(in_path).replace("\\", "/"),
        "output_image_path": str(out_path).replace("\\", "/"),
        "predicted_classes": classes_set,
        "detections": detections,
        "num_objects": len(detections),
        "max_confidence": round(max_conf, 4),
        "inference_time_ms": elapsed_ms,
    }


def _read_yaml_simple(path: Path) -> dict:
    try:
        import yaml
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}


def get_experiments_overview() -> list[dict]:
    items = []
    for key, meta in EXPERIMENTS_META.items():
        cfg_path = Path(meta["config"])
        cfg = _read_yaml_simple(cfg_path) if cfg_path.exists() else {}
        ckpt = Path("research_engine/checkpoints") / key / "weights" / "best.pt"
        results_csv = Path("research_engine/checkpoints") / key / "results.csv"
        kd_csv = Path("research_engine/logs") / key / "kd_training_log.csv"

        proc = ACTIVE_PROCESSES.get(key)
        if proc is not None and proc.poll() is None:
            status = "Running"
        elif ckpt.exists():
            status = "Completed"
        else:
            status = "Not started"

        latest_metrics = None
        progress_epoch = 0
        total_epochs = int(cfg.get("epochs", 50))
        if results_csv.exists():
            with results_csv.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            if rows:
                last = {k.strip(): v.strip() for k, v in rows[-1].items()}
                progress_epoch = int(float(last.get("epoch", len(rows))))
                latest_metrics = {
                    "precision": float(last.get("metrics/precision(B)", 0)),
                    "recall": float(last.get("metrics/recall(B)", 0)),
                    "mAP50": float(last.get("metrics/mAP50(B)", 0)),
                    "mAP50_95": float(last.get("metrics/mAP50-95(B)", 0)),
                }
        elif kd_csv.exists():
            with kd_csv.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            if rows:
                last = rows[-1]
                progress_epoch = int(float(last.get("epoch", len(rows))))
                latest_metrics = {
                    "mAP50": float(last.get("val_mAP50", 0)),
                    "mAP50_95": float(last.get("val_mAP50_95", 0)),
                }

        items.append({
            "name": key,
            "label": meta["label"],
            "architecture": meta["architecture"],
            "status": status,
            "epochs": total_epochs,
            "progress_epoch": progress_epoch,
            "batch": cfg.get("batch", 4),
            "imgsz": cfg.get("imgsz", 640),
            "lr0": cfg.get("lr0", 0.001),
            "checkpoint_path": str(ckpt).replace("\\", "/") if ckpt.exists() else None,
            "latest_metrics": latest_metrics,
        })
    return items


def start_experiment_job(exp_name: str, confirmed: bool) -> dict:
    if exp_name not in EXPERIMENTS_META:
        raise ValueError(f"Unknown experiment: {exp_name}")
    if not confirmed:
        raise ValueError("User confirmation is required before starting GPU training.")

    # Ensure only 1 GPU training job runs at a time
    for k, p in list(ACTIVE_PROCESSES.items()):
        if p.poll() is None:
            raise RuntimeError(f"Experiment {k} is already running. Stop or wait before starting another.")

    res = get_resource_snapshot()
    if res["disk_free_gb"] < 10.0:
        raise RuntimeError(f"Insufficient disk space: {res['disk_free_gb']} GB free.")

    log_dir = Path("research_engine/logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"{exp_name}_stdout.log"

    py_exe = str(Path(".venv/Scripts/python.exe")) if Path(".venv/Scripts/python.exe").exists() else sys.executable
    script = EXPERIMENTS_META[exp_name]["script"]
    fh = log_file.open("w", encoding="utf-8")
    proc = subprocess.Popen([py_exe, "-m", script.replace("/", ".").removesuffix(".py")], stdout=fh, stderr=subprocess.STDOUT)
    ACTIVE_PROCESSES[exp_name] = proc
    return {"experiment_name": exp_name, "status": "Running", "pid": proc.pid, "log_path": str(log_file)}


def stop_experiment_job(exp_name: str) -> dict:
    proc = ACTIVE_PROCESSES.get(exp_name)
    if proc is None or proc.poll() is not None:
        return {"experiment_name": exp_name, "status": "Not running"}
    proc.terminate()
    return {"experiment_name": exp_name, "status": "Stopped"}


def get_experiment_logs(exp_name: str, tail: int = 100) -> str:
    log_file = Path("research_engine/logs") / f"{exp_name}_stdout.log"
    if not log_file.exists():
        return "Belum ada log training untuk eksperimen ini."
    lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-tail:])


def get_evaluation_details(exp_name: str) -> dict:
    eval_json = Path("research_engine/reports") / f"{exp_name}_test_eval.json"
    ckpt_dir = Path("research_engine/checkpoints") / exp_name
    results_csv = ckpt_dir / "results.csv"

    metrics = None
    if eval_json.exists():
        metrics = json.loads(eval_json.read_text(encoding="utf-8"))

    curves = []
    if results_csv.exists():
        with results_csv.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                r = {k.strip(): v.strip() for k, v in row.items()}
                curves.append({
                    "epoch": int(float(r.get("epoch", 0))),
                    "train_box_loss": float(r.get("train/box_loss", 0)),
                    "val_box_loss": float(r.get("val/box_loss", 0)),
                    "train_cls_loss": float(r.get("train/cls_loss", 0)),
                    "val_cls_loss": float(r.get("val/cls_loss", 0)),
                    "mAP50": float(r.get("metrics/mAP50(B)", 0)),
                    "mAP50_95": float(r.get("metrics/mAP50-95(B)", 0)),
                    "precision": float(r.get("metrics/precision(B)", 0)),
                    "recall": float(r.get("metrics/recall(B)", 0)),
                })

    artifacts = {}
    for fname in ["confusion_matrix.png", "confusion_matrix_normalized.png", "PR_curve.png", "F1_curve.png", "results.png"]:
        p = ckpt_dir / fname
        if p.exists():
            artifacts[fname] = "/" + str(p).replace("\\", "/")

    return {
        "experiment_name": exp_name,
        "status": "Evaluated" if metrics else "Not evaluated",
        "test_evaluation": metrics,
        "training_curves": curves,
        "plot_urls": artifacts,
    }


def get_comparison_table() -> list[dict]:
    rows = []
    for key, meta in EXPERIMENTS_META.items():
        eval_json = Path("research_engine/reports") / f"{key}_test_eval.json"
        if eval_json.exists():
            d = json.loads(eval_json.read_text(encoding="utf-8"))
            m = d.get("metrics", {})
            b = d.get("laptop_inference_benchmark", {})
            rows.append({
                "experiment": key,
                "label": meta["label"],
                "status": "Evaluated",
                "precision": m.get("precision"),
                "recall": m.get("recall"),
                "mAP50": m.get("mAP50"),
                "mAP50_95": m.get("mAP50_95"),
                "parameters": d.get("parameters"),
                "gflops": d.get("gflops"),
                "model_size_mb": d.get("model_size_mb"),
                "latency_ms": b.get("latency_ms_per_img"),
                "fps": b.get("fps"),
            })
        else:
            rows.append({
                "experiment": key,
                "label": meta["label"],
                "status": "Not evaluated",
                "precision": None,
                "recall": None,
                "mAP50": None,
                "mAP50_95": None,
                "parameters": None,
                "gflops": None,
                "model_size_mb": None,
                "latency_ms": None,
                "fps": None,
            })
    return rows


def get_edge_testing_info() -> list[dict]:
    items = []
    for key, meta in EXPERIMENTS_META.items():
        edge_json = Path("research_engine/reports") / f"{key}_onnx_benchmark.json"
        onnx_path = Path("research_engine/checkpoints") / key / "weights" / "best.onnx"
        if edge_json.exists():
            d = json.loads(edge_json.read_text(encoding="utf-8"))
            items.append({
                "experiment": key,
                "label": meta["label"],
                "onnx_exported": onnx_path.exists(),
                "data": d,
            })
        else:
            items.append({
                "experiment": key,
                "label": meta["label"],
                "onnx_exported": onnx_path.exists(),
                "data": None,
            })
    return items
