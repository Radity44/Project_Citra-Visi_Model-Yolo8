"""Experiment A: Baseline YOLOv8n training script."""

from __future__ import annotations

import argparse
from research_engine.training.common import run_standard_yolo_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment A: Baseline YOLOv8n")
    parser.add_argument("--config", default="research_engine/configs/exp_a_baseline.yaml")
    args = parser.parse_args()
    summary = run_standard_yolo_experiment(args.config)
    print("Experiment A completed:", summary)


if __name__ == "__main__":
    main()
