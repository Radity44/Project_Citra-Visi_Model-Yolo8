"""FastAPI backend entrypoint for RiceLeaf AI — Smart Rice Leaf Disease Detection."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from research_engine.utils.resource_monitor import get_resource_snapshot
from web_app.backend.database import init_db, insert_detection, query_history
from web_app.backend.services import (
    get_comparison_table,
    get_dataset_info,
    get_edge_testing_info,
    get_evaluation_details,
    get_experiment_logs,
    get_experiments_overview,
    list_available_models,
    run_detection_inference,
    start_experiment_job,
    stop_experiment_job,
)

APP_VERSION = "1.0.0"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB limit safe for 12 GB RAM
ALLOWED_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

app = FastAPI(title="RiceLeaf AI API", version=APP_VERSION)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

Path("web_app/assets/history").mkdir(parents=True, exist_ok=True)
Path("research_engine/checkpoints").mkdir(parents=True, exist_ok=True)
app.mount("/web_app/assets", StaticFiles(directory="web_app/assets"), name="assets")
app.mount("/research_engine/checkpoints", StaticFiles(directory="research_engine/checkpoints"), name="checkpoints")


@app.on_event("startup")
def on_startup() -> None:
    init_db()


@app.get("/api/health")
def health_check() -> dict:
    res = get_resource_snapshot()
    models = list_available_models()
    return {
        "status": "online",
        "app_version": APP_VERSION,
        "models_available": len(models),
        "device": res,
    }


@app.get("/api/dataset")
def dataset_info() -> dict:
    return get_dataset_info()


@app.get("/api/models")
def available_models() -> dict:
    return {"models": list_available_models()}


@app.post("/api/inference")
async def run_inference(
    file: UploadFile = File(...),
    model_path: str = Form(...),
    conf: float = Form(0.25),
) -> dict:
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXTS:
        raise HTTPException(status_code=400, detail=f"Format file tidak didukung ({ext}). Gunakan JPG/PNG/WEBP.")
    content = await file.read()
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Ukuran file melebihi batas maksimum 10 MB.")

    try:
        res = run_detection_inference(content, file.filename or "upload.jpg", model_path, conf=conf)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inferensi gagal: {exc}")

    record_id = insert_detection(res)
    return {
        "id": record_id,
        **res,
        "input_image_url": "/" + res["input_image_path"],
        "output_image_url": "/" + res["output_image_path"],
    }


@app.get("/api/experiments")
def experiments_list() -> dict:
    return {"experiments": get_experiments_overview(), "resource": get_resource_snapshot()}


@app.post("/api/experiments/{name}/start")
def start_experiment(name: str, confirmed: bool = False) -> dict:
    try:
        return start_experiment_job(name, confirmed=confirmed)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/experiments/{name}/stop")
def stop_experiment(name: str) -> dict:
    return stop_experiment_job(name)


@app.get("/api/experiments/{name}/status")
def experiment_status(name: str) -> dict:
    exps = {e["name"]: e for e in get_experiments_overview()}
    if name not in exps:
        raise HTTPException(status_code=404, detail="Experiment not found")
    return exps[name]


@app.get("/api/experiments/{name}/logs")
def experiment_logs(name: str, tail: int = 100) -> dict:
    return {"experiment_name": name, "logs": get_experiment_logs(name, tail=tail)}


@app.get("/api/evaluation/{name}")
def evaluation_metrics(name: str) -> dict:
    return get_evaluation_details(name)


@app.get("/api/comparison")
def model_comparison() -> dict:
    return {"comparison": get_comparison_table()}


@app.get("/api/edge-testing")
def edge_testing() -> dict:
    return {"edge_results": get_edge_testing_info(), "device": get_resource_snapshot()}


@app.get("/api/history")
def detection_history(search: str = "", class_filter: str = "All", limit: int = 50) -> dict:
    return {"history": query_history(search=search, class_filter=class_filter, limit=limit)}


@app.get("/api/export-report")
def export_report() -> dict:
    return {
        "generated_at": Path("web_app/riceleaf.db").exists(),
        "dataset": get_dataset_info(),
        "comparison": get_comparison_table(),
        "experiments": get_experiments_overview(),
    }


@app.get("/api/settings")
def settings_info() -> dict:
    res = get_resource_snapshot()
    return {
        "dataset_path": "dataset_working/riceleaf_4classes",
        "model_path": "research_engine/checkpoints",
        "backend_status": "Online",
        "gpu_name": res.get("gpu_name") or "Tidak terdeteksi",
        "vram_total_gb": res.get("vram_total_gb"),
        "cuda_available": res.get("cuda_available"),
        "ram_total_gb": res.get("ram_total_gb"),
        "ram_available_gb": res.get("ram_available_gb"),
        "disk_free_gb": res.get("disk_free_gb"),
        "disk_total_gb": res.get("disk_total_gb"),
        "app_version": APP_VERSION,
    }
