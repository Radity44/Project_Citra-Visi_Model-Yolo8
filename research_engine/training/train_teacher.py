"""Experiment D: Teacher Model YOLOv8m training script (6 GB VRAM safe config)."""

from __future__ import annotations

import argparse
from research_engine.training.common import run_standard_yolo_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment D: Teacher YOLOv8m")
    parser.add_argument("--config", default="research_engine/configs/exp_d_teacher.yaml")
    args = parser.parse_args()
    summary = run_standard_yolo_experiment(args.config)
    print("Experiment D completed:", summary)


if __name__ == "__main__":
    main()
