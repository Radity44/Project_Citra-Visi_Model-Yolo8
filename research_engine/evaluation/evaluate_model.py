"""Comprehensive model evaluation script (accuracy, per-class AP, params, FLOPs, latency, FPS)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from research_engine.models.model_builder import build_yolo_model


def benchmark_pytorch_latency(model, imgsz: int = 640, runs: int = 50, warmup: int = 10) -> dict:
    device = next(model.model.parameters()).device
    dummy = torch.randn(1, 3, imgsz, imgsz, device=device)
    model.model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            _ = model.model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(runs):
            _ = model.model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
    avg_ms = (elapsed / runs) * 1000.0
    fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0
    return {
        "environment": f"Laptop ({device.type.upper()})",
        "latency_ms_per_img": round(avg_ms, 3),
        "fps": round(fps, 2),
    }


def evaluate(weights_path: str, data_yaml: str = "data.yaml", split: str = "test", imgsz: int = 640, batch: int = 4) -> dict:
    ckpt = Path(weights_path)
    if not ckpt.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")

    model = build_yolo_model(str(ckpt))
    val_res = model.val(data=data_yaml, split=split, imgsz=imgsz, batch=batch, workers=2, plots=True)

    n_params = sum(p.numel() for p in model.model.parameters())
    gflops = None
    try:
        from ultralytics.utils.torch_utils import get_flops
        gflops = round(float(get_flops(model.model, imgsz=imgsz)), 3)
    except Exception:
        pass

    speed = benchmark_pytorch_latency(model, imgsz=imgsz)
    names = val_res.names
    ap50_per_class = {names[i]: round(float(val_res.box.ap50[i]), 5) for i in range(len(names))}
    ap_per_class = {names[i]: round(float(val_res.box.ap[i]), 5) for i in range(len(names))}

    report = {
        "checkpoint": str(ckpt),
        "split": split,
        "model_size_mb": round(ckpt.stat().st_size / (1024 ** 2), 3),
        "parameters": int(n_params),
        "gflops": gflops,
        "metrics": {
            "precision": round(float(val_res.box.mp), 5),
            "recall": round(float(val_res.box.mr), 5),
            "mAP50": round(float(val_res.box.map50), 5),
            "mAP50_95": round(float(val_res.box.map), 5),
            "ap50_per_class": ap50_per_class,
            "ap50_95_per_class": ap_per_class,
        },
        "laptop_inference_benchmark": speed,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate YOLO checkpoint")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", default="data.yaml")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    rep = evaluate(args.weights, args.data, args.split, args.imgsz, args.batch)
    print(json.dumps(rep, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(rep, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
