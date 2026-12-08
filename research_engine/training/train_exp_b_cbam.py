"""Experiment B: Lightweight YOLOv8n + CBAM Attention training script."""

from __future__ import annotations

import argparse
from research_engine.training.common import run_standard_yolo_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment B: YOLOv8n + CBAM Attention")
    parser.add_argument("--config", default="research_engine/configs/exp_b_attention.yaml")
    args = parser.parse_args()
    summary = run_standard_yolo_experiment(args.config)
    print("Experiment B (YOLOv8n + CBAM) completed:", summary)


if __name__ == "__main__":
    main()
