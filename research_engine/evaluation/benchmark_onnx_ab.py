"""Side-by-side balanced (ABBA) ONNXRuntime CPU benchmark for Experiment A and Experiment B."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import psutil
from PIL import Image


ONNX_A = Path("research_engine/checkpoints/exp_a_baseline/weights/best.onnx")
ONNX_B = Path("research_engine/checkpoints/exp_b_attention/weights/best.onnx")
SAMPLE_IMG_DIR = Path("dataset_working/riceleaf_4classes/test/images")


def prepare_input_tensor(img_path: Path, imgsz: int = 640) -> np.ndarray:
    """Preprocess a real test image into (1, 3, 640, 640) float32 NCHW once outside timing."""
    with Image.open(img_path) as im:
        im_rgb = im.convert("RGB").resize((imgsz, imgsz), Image.Resampling.BILINEAR)
        arr = np.asarray(im_rgb, dtype=np.float32) / 255.0
    chw = np.transpose(arr, (2, 0, 1))
    return np.expand_dims(chw, axis=0).copy()


def create_session(onnx_path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


def run_iters(sess: ort.InferenceSession, input_name: str, tensor: np.ndarray, n: int) -> list[float]:
    latencies_ms = []
    for _ in range(n):
        t0 = time.perf_counter()
        _ = sess.run(None, {input_name: tensor})
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    return latencies_ms


def summarize(lats: list[float], onnx_path: Path) -> dict:
    arr = np.asarray(lats, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    median_ms = float(np.median(arr))
    p95_ms = float(np.percentile(arr, 95))
    std_ms = float(np.std(arr))
    return {
        "onnx_path": str(onnx_path).replace("\\", "/"),
        "onnx_size_mb": round(onnx_path.stat().st_size / (1024 ** 2), 3),
        "iterations": len(lats),
        "mean_latency_ms": round(mean_ms, 3),
        "median_latency_ms": round(median_ms, 3),
        "p95_latency_ms": round(p95_ms, 3),
        "std_latency_ms": round(std_ms, 3),
        "fps_from_mean": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
        "fps_from_median": round(1000.0 / median_ms, 2) if median_ms > 0 else 0.0,
    }


def main() -> None:
    assert ONNX_A.exists(), f"Missing {ONNX_A}"
    assert ONNX_B.exists(), f"Missing {ONNX_B}"

    sample_img = next(SAMPLE_IMG_DIR.glob("*.jpg"))
    input_tensor = prepare_input_tensor(sample_img, imgsz=640)

    proc = psutil.Process(os.getpid())
    cpu_before = psutil.cpu_percent(interval=0.5)
    ram_before_gb = round(psutil.virtual_memory().available / (1024 ** 3), 2)

    sess_a = create_session(ONNX_A)
    sess_b = create_session(ONNX_B)
    in_a = sess_a.get_inputs()[0].name
    in_b = sess_b.get_inputs()[0].name

    # Warm-up 20 iterations per model
    _ = run_iters(sess_a, in_a, input_tensor, 20)
    _ = run_iters(sess_b, in_b, input_tensor, 20)

    # Balanced ABBA schedule: 50 A -> 50 B -> 50 B -> 50 A (100 total per model)
    lats_a = run_iters(sess_a, in_a, input_tensor, 50)
    lats_b = run_iters(sess_b, in_b, input_tensor, 50)
    lats_b.extend(run_iters(sess_b, in_b, input_tensor, 50))
    lats_a.extend(run_iters(sess_a, in_a, input_tensor, 50))

    cpu_after = psutil.cpu_percent(interval=0.2)
    ram_after_gb = round(psutil.virtual_memory().available / (1024 ** 3), 2)
    proc_rss_mb = round(proc.memory_info().rss / (1024 ** 2), 2)

    sum_a = summarize(lats_a, ONNX_A)
    sum_b = summarize(lats_b, ONNX_B)

    # Consistency check: if std/mean > 0.35 or system CPU was heavily loaded before start (>80%)
    consistent = (cpu_before < 80.0) and (sum_a["std_latency_ms"] / sum_a["mean_latency_ms"] < 0.35) and (sum_b["std_latency_ms"] / sum_b["mean_latency_ms"] < 0.35)

    out = {
        "environment": "Laptop CPU (ONNXRuntime CPUExecutionProvider)",
        "onnxruntime_version": ort.__version__,
        "input_shape": list(input_tensor.shape),
        "sample_image_preprocessed_once": sample_img.name,
        "warmup_iterations": 20,
        "measured_iterations_per_model": 100,
        "schedule": "ABBA (50A -> 50B -> 50B -> 50A)",
        "system_telemetry": {
            "cpu_percent_before": cpu_before,
            "cpu_percent_after": cpu_after,
            "ram_available_before_gb": ram_before_gb,
            "ram_available_after_gb": ram_after_gb,
            "process_rss_mb": proc_rss_mb,
            "benchmark_consistent": consistent,
        },
        "experiment_a": sum_a,
        "experiment_b": sum_b,
    }

    out_json = Path("research_engine/reports/final_onnx_benchmark.json")
    out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
