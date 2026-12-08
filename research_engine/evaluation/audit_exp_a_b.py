"""Read-only audit comparing Experiment A and Experiment B artifacts, configs, and layer parameters."""

from __future__ import annotations

import csv
import json
import yaml
from pathlib import Path

from research_engine.models.model_builder import build_yolo_model


def main() -> None:
    for exp in ["exp_a_baseline", "exp_b_attention"]:
        base = Path("research_engine/checkpoints") / exp
        print(f"=== {exp} ===")
        for f in [
            "weights/best.pt",
            "weights/last.pt",
            "weights/best.onnx",
            "results.csv",
            "args.yaml",
            "confusion_matrix.png",
            "PR_curve.png",
            "results.png",
        ]:
            p = base / f
            print(f"  {f}: exists={p.exists()}" + (f" ({p.stat().st_size} B)" if p.exists() else ""))
        with (base / "results.csv").open("r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        last = {k.strip(): v.strip() for k, v in rows[-1].items()}
        best_row = max(rows, key=lambda r: float(r.get("metrics/mAP50(B)", r.get("   metrics/mAP50(B)", 0))))
        best_r = {k.strip(): v.strip() for k, v in best_row.items()}
        print(f"  results.csv epochs: {len(rows)} | best epoch={best_r.get('epoch')} val_mAP50={best_r.get('metrics/mAP50(B)')} val_mAP50-95={best_r.get('metrics/mAP50-95(B)')}")
        print(f"  last epoch={last.get('epoch')} val_mAP50={last.get('metrics/mAP50(B)')} val_mAP50-95={last.get('metrics/mAP50-95(B)')}")

    a_args = yaml.safe_load(Path("research_engine/checkpoints/exp_a_baseline/args.yaml").read_text(encoding="utf-8"))
    b_args = yaml.safe_load(Path("research_engine/checkpoints/exp_b_attention/args.yaml").read_text(encoding="utf-8"))
    diffs = {k: (a_args.get(k), b_args.get(k)) for k in set(a_args) | set(b_args) if a_args.get(k) != b_args.get(k)}
    print("\n=== args.yaml differences ===")
    for k, v in sorted(diffs.items()):
        print(f"  {k}: A={v[0]} | B={v[1]}")

    print("\n=== Layer-by-layer parameter comparison ===")
    ma = build_yolo_model("research_engine/checkpoints/exp_a_baseline/weights/best.pt")
    mb = build_yolo_model("research_engine/checkpoints/exp_b_attention/weights/best.pt")
    print("Exp A layers:", len(ma.model.model), "| total params:", sum(p.numel() for p in ma.model.parameters()))
    print("Exp B layers:", len(mb.model.model), "| total params:", sum(p.numel() for p in mb.model.parameters()))
    for i, m in enumerate(ma.model.model):
        print(f"  A[{i:2d}] {m.__class__.__name__:12s} params={sum(p.numel() for p in m.parameters())}")
    for i, m in enumerate(mb.model.model):
        print(f"  B[{i:2d}] {m.__class__.__name__:12s} params={sum(p.numel() for p in m.parameters())}")


if __name__ == "__main__":
    main()
