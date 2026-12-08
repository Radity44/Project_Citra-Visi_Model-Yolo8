"""Inference script for single images or directories using trained YOLO/CBAM checkpoints."""

from __future__ import annotations

import argparse
import json

from research_engine.models.model_builder import build_yolo_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Run inference on image(s)")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()

    model = build_yolo_model(args.weights)
    results = model.predict(
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        save=args.save,
        project="research_engine/experiments",
        name="inference_preview",
        exist_ok=True,
    )

    outputs = []
    for r in results:
        dets = []
        for box in r.boxes:
            cls_id = int(box.cls[0])
            dets.append({
                "class_id": cls_id,
                "class_name": r.names[cls_id],
                "confidence": round(float(box.conf[0]), 4),
                "xyxy": [round(float(v), 2) for v in box.xyxy[0].tolist()],
            })
        outputs.append({"image": str(r.path), "detections": dets})

    print(json.dumps(outputs, indent=2))


if __name__ == "__main__":
    main()
