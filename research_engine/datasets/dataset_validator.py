"""Dataset validation helper ensuring working copy integrity before any training."""

from __future__ import annotations

from pathlib import Path
from research_engine.utils.preflight_check import check_dataset


def validate_working_dataset(data_yaml_path: str | Path) -> Path:
    """Validate that data.yaml and cleaned 4-class working copy exist and pass all checks."""
    yaml_path = Path(data_yaml_path)
    if not yaml_path.exists():
        raise FileNotFoundError(f"Dataset config not found: {yaml_path}")

    work_root = Path("dataset_working/riceleaf_4classes")
    report = check_dataset(work_root)
    if not report["ok"]:
        raise RuntimeError(f"Dataset validation failed: {report['errors']}")
    return yaml_path.resolve()
