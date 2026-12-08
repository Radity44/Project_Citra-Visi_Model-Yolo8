"""SQLite local database management for RiceLeaf AI."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

DB_PATH = Path("web_app/riceleaf.db")


def get_connection() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS detection_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                model_name TEXT NOT NULL,
                input_image_path TEXT NOT NULL,
                output_image_path TEXT NOT NULL,
                predicted_classes_json TEXT NOT NULL,
                detections_json TEXT NOT NULL,
                num_objects INTEGER NOT NULL,
                max_confidence REAL NOT NULL,
                inference_time_ms REAL NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS experiment_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                experiment_name TEXT NOT NULL,
                status TEXT NOT NULL,
                config_json TEXT NOT NULL,
                started_at TEXT NOT NULL,
                finished_at TEXT,
                log_path TEXT,
                checkpoint_path TEXT,
                pid INTEGER
            )
            """
        )
        conn.commit()


def insert_detection(record: dict) -> int:
    with get_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO detection_history (
                timestamp, model_name, input_image_path, output_image_path,
                predicted_classes_json, detections_json, num_objects,
                max_confidence, inference_time_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["timestamp"],
                record["model_name"],
                record["input_image_path"],
                record["output_image_path"],
                json.dumps(record["predicted_classes"]),
                json.dumps(record["detections"]),
                record["num_objects"],
                record["max_confidence"],
                record["inference_time_ms"],
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def query_history(search: str = "", class_filter: str = "", limit: int = 50) -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM detection_history ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    items = []
    for r in rows:
        classes = json.loads(r["predicted_classes_json"])
        detections = json.loads(r["detections_json"])
        if search:
            q = search.lower()
            if q not in r["model_name"].lower() and not any(q in c.lower() for c in classes):
                continue
        if class_filter and class_filter != "All":
            if class_filter not in classes:
                continue
        items.append({
            "id": r["id"],
            "timestamp": r["timestamp"],
            "model_name": r["model_name"],
            "input_image_url": "/" + r["input_image_path"].replace("\\", "/"),
            "output_image_url": "/" + r["output_image_path"].replace("\\", "/"),
            "predicted_classes": classes,
            "detections": detections,
            "num_objects": r["num_objects"],
            "max_confidence": r["max_confidence"],
            "inference_time_ms": r["inference_time_ms"],
        })
    return items
