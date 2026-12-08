"""Model builder & custom attention registration for Ultralytics YOLOv8."""

from __future__ import annotations

from pathlib import Path
from research_engine.attention.cbam import CBAM, SEAttention

# Structural layer-index mapping from standard YOLOv8n (23 layers: 0..22)
# to YOLOv8n-CBAM (27 layers: 0..26, with CBAM inserted at 10, 17, 21, 25).
YOLOV8N_TO_CBAM_LAYER_MAP = {
    **{str(i): str(i) for i in range(10)},  # Backbone 0..9
    "12": "13",  # Neck P4 C2f
    "15": "16",  # Neck P3 C2f
    "16": "18",  # Neck downsample Conv
    "18": "20",  # Neck P4 C2f
    "19": "22",  # Neck downsample Conv
    "21": "24",  # Neck P5 C2f
    "22": "26",  # Detect head (shape-matched tensors)
}


def register_custom_modules() -> None:
    """Register CBAM and SEAttention into Ultralytics module/task namespaces."""
    import ultralytics.nn.modules as u_modules
    import ultralytics.nn.tasks as u_tasks

    for cls in (CBAM, SEAttention):
        setattr(u_modules, cls.__name__, cls)
        setattr(u_tasks, cls.__name__, cls)
        if hasattr(u_tasks, "parse_model"):
            u_tasks.__dict__[cls.__name__] = cls


def transfer_yolov8n_to_cbam(cbam_model, pretrained_path: str) -> tuple[int, int]:
    """Structurally transfer matching weights from yolov8n.pt into YOLOv8n+CBAM."""
    from ultralytics import YOLO

    src_yolo = YOLO(pretrained_path)
    src_sd = src_yolo.model.state_dict()
    dst_sd = cbam_model.model.state_dict()

    transferred = 0
    new_sd = {}
    for k, v in dst_sd.items():
        parts = k.split(".")
        if len(parts) > 2 and parts[0] == "model":
            dst_lid = parts[1]
            # Reverse lookup source layer id
            src_lids = [s for s, d in YOLOV8N_TO_CBAM_LAYER_MAP.items() if d == dst_lid]
            if src_lids:
                src_k = ".".join(["model", src_lids[0], *parts[2:]])
                if src_k in src_sd and src_sd[src_k].shape == v.shape:
                    new_sd[k] = src_sd[src_k].clone()
                    transferred += 1
                    continue
        new_sd[k] = v

    cbam_model.model.load_state_dict(new_sd, strict=True)
    return transferred, len(dst_sd)


def build_yolo_model(model_spec: str, pretrained_weights: str | None = None):
    """Build an Ultralytics YOLO model (standard or custom CBAM YAML) with optional weight transfer."""
    register_custom_modules()
    from ultralytics import YOLO

    model = YOLO(model_spec)
    if pretrained_weights and Path(pretrained_weights).exists():
        if "cbam" in str(model_spec).lower() and "yolov8n" in str(pretrained_weights).lower():
            transferred, total = transfer_yolov8n_to_cbam(model, pretrained_weights)
            print(f"[ModelBuilder] Structurally transferred {transferred}/{total} tensors from {pretrained_weights} to YOLOv8n+CBAM.")
        else:
            model.load(pretrained_weights)
    return model
