"""Shared Ultralytics YOLO training runner with optional init-checkpoint preservation and resource logging."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from research_engine.datasets.dataset_validator import validate_working_dataset
from research_engine.models.model_builder import build_yolo_model
from research_engine.utils.resource_monitor import assert_minimum_storage, get_resource_snapshot


def load_config(config_path: str | Path) -> dict:
    with Path(config_path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_standard_yolo_experiment(config_path: str | Path) -> dict:
    """Run an Ultralytics YOLO training experiment with resource logging."""
    cfg = load_config(config_path)
    exp_name = cfg["experiment_name"]
    assert_minimum_storage(10.0)
    data_yaml = str(validate_working_dataset(cfg["data"]))

    log_dir = Path("research_engine/logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    res_before = get_resource_snapshot()

    initial_batch = int(cfg.get("batch", 4))
    allow_fallback = bool(cfg.get("allow_oom_fallback", True))
    if allow_fallback:
        batch_candidates = list(dict.fromkeys([b for b in [initial_batch, 2, 1] if b <= initial_batch]))
    else:
        batch_candidates = [initial_batch]

    model_spec = cfg["model"]
    pretrained = cfg.get("pretrained_weights")
    project_abs = str(Path(cfg.get("project", "research_engine/checkpoints")).resolve())

    # If building from custom YAML + pretrained weights, save an init .pt checkpoint
    # so Ultralytics Trainer loads the structurally transferred weights directly.
    if str(model_spec).endswith(".yaml") and pretrained:
        init_dir = Path(project_abs)
        init_dir.mkdir(parents=True, exist_ok=True)
        init_ckpt = init_dir / f"{exp_name}_init.pt"
        init_model = build_yolo_model(model_spec, pretrained)
        init_model.save(str(init_ckpt))
        model_to_train = str(init_ckpt)
        pretrained_to_pass = None
    else:
        model_to_train = model_spec
        pretrained_to_pass = pretrained

    last_err: Exception | None = None
    used_batch = initial_batch
    train_results = None

    for b in batch_candidates:
        try:
            used_batch = b
            model = build_yolo_model(model_to_train, pretrained_to_pass)
            train_results = model.train(
                data=data_yaml,
                imgsz=int(cfg.get("imgsz", 640)),
                epochs=int(cfg.get("epochs", 50)),
                batch=b,
                workers=int(cfg.get("workers", 2)),
                device=cfg.get("device", 0),
                amp=bool(cfg.get("amp", True)),
                cache=bool(cfg.get("cache", False)),
                seed=int(cfg.get("seed", 42)),
                optimizer=cfg.get("optimizer", "AdamW"),
                lr0=float(cfg.get("lr0", 0.001)),
                lrf=float(cfg.get("lrf", 0.01)),
                weight_decay=float(cfg.get("weight_decay", 0.0005)),
                project=project_abs,
                name=cfg.get("name", exp_name),
                exist_ok=bool(cfg.get("exist_ok", True)),
                save=bool(cfg.get("save", True)),
                plots=bool(cfg.get("plots", True)),
            )
            break
        except RuntimeError as exc:
            if allow_fallback and "out of memory" in str(exc).lower():
                last_err = exc
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                print(f"[OOM] Batch size {b} failed with CUDA OOM. Trying smaller batch...")
                continue
            raise

    if train_results is None and last_err is not None:
        raise last_err

    res_after = get_resource_snapshot()
    summary = {
        "experiment_name": exp_name,
        "config_path": str(config_path),
        "used_batch_size": used_batch,
        "used_workers": int(cfg.get("workers", 2)),
        "resource_before": res_before,
        "resource_after": res_after,
    }
    (log_dir / f"{exp_name}_run_log.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
