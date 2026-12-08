"""ONNX export and laptop edge-simulation benchmark (ONNXRuntime CPU/GPU)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from research_engine.models.model_builder import build_yolo_model


def benchmark_onnx(onnx_path: Path, imgsz: int = 640, runs: int = 50, warmup: int = 10) -> dict:
    import onnxruntime as ort

    providers = ort.get_available_providers()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    dummy = np.random.randn(1, 3, imgsz, imgsz).astype(np.float32)

    for _ in range(warmup):
        _ = sess.run(None, {input_name: dummy})

    t0 = time.perf_counter()
    for _ in range(runs):
        _ = sess.run(None, {input_name: dummy})
    elapsed = time.perf_counter() - t0
    avg_ms = (elapsed / runs) * 1000.0
    fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0

    return {
        "benchmark_environment": "Laptop CPU (ONNXRuntime CPUExecutionProvider — simulasi edge)",
        "available_providers": providers,
        "onnx_size_mb": round(onnx_path.stat().st_size / (1024 ** 2), 3),
        "latency_ms_per_img": round(avg_ms, 3),
        "fps": round(fps, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export YOLO/CBAM model to ONNX & benchmark")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--simplify", action="store_true", default=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    model = build_yolo_model(args.weights)
    exported_path = Path(model.export(format="onnx", imgsz=args.imgsz, simplify=args.simplify))
    bench = benchmark_onnx(exported_path, imgsz=args.imgsz)
    out = {"weights": args.weights, "onnx_path": str(exported_path), "benchmark": bench}
    print(json.dumps(out, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
