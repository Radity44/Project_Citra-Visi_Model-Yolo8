"""Memory-efficient Knowledge Distillation trainer for 6 GB VRAM (Teacher YOLOv8m -> Student YOLOv8n+CBAM)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import torch
from torch.cuda.amp import GradScaler, autocast

from research_engine.distillation.losses import DetectionKDLoss
from research_engine.models.model_builder import build_yolo_model


def _attach_detect_input_hook(detect_module, storage: list):
    """Capture the multi-scale P3/P4/P5 feature maps fed into the Detect head."""
    def hook(_module, inputs):
        storage.clear()
        feats = inputs[0] if isinstance(inputs[0], (list, tuple)) else list(inputs)
        storage.extend(feats)
    return detect_module.register_forward_pre_hook(hook)


def run_kd_training(cfg: dict) -> dict:
    """Execute Knowledge Distillation training using a trained Teacher and Student+CBAM."""
    teacher_ckpt = Path(cfg["teacher_checkpoint"])
    if not teacher_ckpt.exists():
        raise FileNotFoundError(
            f"Teacher checkpoint not found at {teacher_ckpt}. "
            "Run Experiment D (train_teacher.py) first before Experiment C."
        )

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg.get("amp", True) and device.type == "cuda")

    # Build Teacher (frozen, eval, no_grad) and Student (trainable)
    teacher_yolo = build_yolo_model(str(teacher_ckpt))
    teacher_model = teacher_yolo.model.to(device).eval()
    for p in teacher_model.parameters():
        p.requires_grad = False

    student_yolo = build_yolo_model(cfg["student_model"], cfg.get("student_pretrained"))
    student_model = student_yolo.model.to(device).train()

    # Determine P3/P4/P5 channel widths dynamically via a dummy forward pass
    s_feats, t_feats = [], []
    s_hook = _attach_detect_input_hook(student_model.model[-1], s_feats)
    t_hook = _attach_detect_input_hook(teacher_model.model[-1], t_feats)

    imgsz = int(cfg.get("imgsz", 640))
    dummy = torch.zeros(1, 3, imgsz, imgsz, device=device)
    with torch.no_grad():
        _ = teacher_model(dummy)
        _ = student_model(dummy)

    student_channels = [f.shape[1] for f in s_feats]
    teacher_channels = [f.shape[1] for f in t_feats]

    kd_loss_fn = DetectionKDLoss(
        student_channels=student_channels,
        teacher_channels=teacher_channels,
        nc=int(cfg.get("nc", 4)),
        temperature=float(cfg.get("temperature", 2.0)),
        beta_feat=float(cfg.get("beta_feat", 0.5)),
        gamma_logit=float(cfg.get("gamma_logit", 0.5)),
    ).to(device)

    # Ultralytics dataloader & detection loss
    from ultralytics.data.utils import check_det_dataset
    from ultralytics.data import build_dataloader, build_yolo_dataset
    from ultralytics.utils.loss import v8DetectionLoss
    from types import SimpleNamespace

    data_dict = check_det_dataset(cfg["data"])
    hyp = SimpleNamespace(
        box=7.5, cls=0.5, dfl=1.5,
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        degrees=0.0, translate=0.1, scale=0.5, shear=0.0,
        perspective=0.0, flipud=0.0, fliplr=0.5, bgr=0.0,
        mosaic=1.0, mixup=0.0, copy_paste=0.0, copy_paste_mode="flip",
        auto_augment="randaugment", erasing=0.4, crop_fraction=1.0,
        mask_ratio=4, overlap_mask=True,
    )
    student_model.args = hyp
    det_loss_fn = v8DetectionLoss(student_model)

    train_dataset = build_yolo_dataset(
        cfg=hyp,
        img_path=data_dict["train"],
        batch=int(cfg.get("batch", 4)),
        data=data_dict,
        mode="train",
        rect=False,
        stride=32,
    )
    train_loader = build_dataloader(
        train_dataset,
        batch=int(cfg.get("batch", 4)),
        workers=int(cfg.get("workers", 2)),
        shuffle=True,
        rank=-1,
    )

    params = list(student_model.parameters()) + list(kd_loss_fn.parameters())
    optimizer = torch.optim.AdamW(
        params,
        lr=float(cfg.get("lr0", 0.001)),
        weight_decay=float(cfg.get("weight_decay", 0.0005)),
    )
    epochs = int(cfg.get("epochs", 50))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    scaler = GradScaler(enabled=use_amp)

    ckpt_dir = Path(cfg.get("checkpoint_dir", "research_engine/checkpoints/exp_c_distillation/weights"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path(cfg.get("log_dir", "research_engine/logs/exp_c_distillation"))
    log_dir.mkdir(parents=True, exist_ok=True)

    best_map50 = -1.0
    history = []

    for epoch in range(1, epochs + 1):
        student_model.train()
        kd_loss_fn.train()
        epoch_stats = {"det_loss": 0.0, "feat_loss": 0.0, "logit_loss": 0.0, "total_loss": 0.0}
        n_batches = 0

        for batch in train_loader:
            imgs = batch["img"].to(device, non_blocking=True).float() / 255.0
            optimizer.zero_grad(set_to_none=True)

            with torch.no_grad(), autocast(enabled=use_amp):
                teacher_out = teacher_model(imgs)
                t_preds = teacher_out[1] if isinstance(teacher_out, tuple) else teacher_out

            with autocast(enabled=use_amp):
                student_out = student_model(imgs)
                s_preds = student_out[1] if isinstance(student_out, tuple) else student_out
                det_loss_vec, _ = det_loss_fn(s_preds, batch)
                det_loss = det_loss_vec.sum() / max(1, imgs.shape[0])
                total_loss, brk = kd_loss_fn(
                    det_loss=det_loss,
                    student_feats=s_feats,
                    teacher_feats=t_feats,
                    student_preds=s_preds,
                    teacher_preds=t_preds,
                    alpha_det=float(cfg.get("alpha_det", 1.0)),
                )

            scaler.scale(total_loss).backward()
            scaler.step(optimizer)
            scaler.update()

            for k in epoch_stats:
                epoch_stats[k] += brk[k]
            n_batches += 1

        scheduler.step()
        for k in epoch_stats:
            epoch_stats[k] = round(epoch_stats[k] / max(1, n_batches), 5)

        # Evaluate on valid split using Ultralytics validator
        student_yolo.model = student_model.eval()
        val_res = student_yolo.val(data=cfg["data"], imgsz=imgsz, batch=int(cfg.get("batch", 4)), workers=int(cfg.get("workers", 2)), verbose=False)
        map50 = float(val_res.box.map50)
        map50_95 = float(val_res.box.map)

        row = {"epoch": epoch, **epoch_stats, "val_mAP50": round(map50, 5), "val_mAP50_95": round(map50_95, 5)}
        history.append(row)
        print(f"[KD Epoch {epoch}/{epochs}] {row}")

        # Save last and best checkpoints
        student_yolo.save(str(ckpt_dir / "last.pt"))
        if map50 > best_map50:
            best_map50 = map50
            student_yolo.save(str(ckpt_dir / "best.pt"))

    s_hook.remove()
    t_hook.remove()

    # Save training log
    csv_path = log_dir / "kd_training_log.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    summary = {
        "best_val_mAP50": best_map50,
        "student_channels": student_channels,
        "teacher_channels": teacher_channels,
        "epochs": epochs,
        "best_checkpoint": str(ckpt_dir / "best.pt"),
    }
    (log_dir / "kd_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
