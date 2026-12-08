"""Experiment C: YOLOv8n + CBAM + Knowledge Distillation (Teacher: YOLOv8m)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from research_engine.datasets.dataset_validator import validate_working_dataset
from research_engine.distillation.kd_trainer import run_kd_training
from research_engine.training.common import load_config
from research_engine.utils.resource_monitor import assert_minimum_storage, get_resource_snapshot


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment C: Attention + Knowledge Distillation")
    parser.add_argument("--config", default="research_engine/configs/exp_c_distillation.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    assert_minimum_storage(10.0)
    cfg["data"] = str(validate_working_dataset(cfg["data"]))
    res_before = get_resource_snapshot()
    summary = run_kd_training(cfg)
    res_after = get_resource_snapshot()

    out = {"experiment_name": cfg["experiment_name"], "kd_summary": summary, "resource_before": res_before, "resource_after": res_after}
    Path("research_engine/logs/exp_c_distillation_run_log.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Experiment C completed:", out)


if __name__ == "__main__":
    main()
