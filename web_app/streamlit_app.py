"""RiceLeaf AI — Smart Rice Leaf Disease Detection (Streamlit Local App)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from web_app.backend.database import init_db, insert_detection, query_history
from web_app.backend.services import get_dataset_info, run_detection_inference

st.set_page_config(
    page_title="RiceLeaf AI — Smart Rice Leaf Disease Detection",
    page_icon="🌾",
    layout="wide",
)

# Solid-color styling using approved palette (no gradients, no neon)
st.markdown(
    """
    <style>
    .stApp { background-color: #F9FAF8; color: #404E3B; }
    section[data-testid="stSidebar"] { background-color: #404E3B; color: #FFFFFF; }
    section[data-testid="stSidebar"] * { color: #FFFFFF; }
    .rice-card {
        background-color: #FFFFFF;
        border: 1px solid #E6E6E6;
        border-radius: 10px;
        padding: 16px;
        margin-bottom: 12px;
    }
    .rice-badge {
        display: inline-block;
        background-color: #BAC8B1;
        color: #404E3B;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 600;
    }
    .stButton > button {
        background-color: #7B9669;
        color: #FFFFFF;
        border: none;
        border-radius: 8px;
        font-weight: 600;
    }
    .stButton > button:hover {
        background-color: #404E3B;
        color: #FFFFFF;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

init_db()

MODELS = {
    "Experiment A — YOLOv8n Baseline (.pt)": {
        "path": "research_engine/checkpoints/exp_a_baseline/weights/best.pt",
        "eval_json": "research_engine/reports/exp_a_baseline_test_eval.json",
        "desc": "Model baseline lightweight YOLOv8n standar (3.138.732 parameter, 8,753 GFLOPs).",
    },
    "Experiment B — YOLOv8n + CBAM (.pt)": {
        "path": "research_engine/checkpoints/exp_b_attention/weights/best.pt",
        "eval_json": "research_engine/reports/exp_b_attention_test_eval.json",
        "desc": "Model YOLOv8n dengan modul Convolutional Block Attention Module (CBAM) pada Backbone P5 dan Neck P3/P4/P5 (3.030.964 parameter, 8,198 GFLOPs).",
    },
}

CLASSES_INFO = [
    ("BacterialLeafBlight", "Hawar daun bakteri — bercak/garis kekuningan hingga mengering di sepanjang tepi atau helai daun."),
    ("BrownSpot", "Bercak cokelat — lesi oval/bulat berwarna cokelat dengan tepi kekuningan pada helai daun."),
    ("RiceBlast", "Blas daun — lesi berbentuk belah ketupat/oval dengan pusat abu-abu keputihan dan tepi cokelat."),
    ("HealthyRiceLeaf", "Daun padi sehat — helai daun hijau normal tanpa gejala lesi penyakit."),
]


def load_eval(path_str: str) -> dict | None:
    p = Path(path_str)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return None


# Sidebar
with st.sidebar:
    st.title("RiceLeaf AI")
    st.caption("Smart Rice Leaf Disease Detection")
    st.markdown("---")
    selected_model_label = st.selectbox("Pilih Model Deteksi", list(MODELS.keys()))
    conf_thresh = st.slider("Confidence Threshold", min_value=0.10, max_value=0.90, value=0.25, step=0.05)
    st.markdown("---")
    page = st.radio("Navigasi", ["Deteksi Penyakit", "Informasi Model & Kelas", "Riwayat Deteksi"])

model_meta = MODELS[selected_model_label]
model_path = model_meta["path"]
model_exists = Path(model_path).exists()

st.markdown(
    f"""
    <div class="rice-card">
        <h2 style="margin:0; color:#404E3B;">RiceLeaf AI — Smart Rice Leaf Disease Detection</h2>
        <p style="margin:4px 0 0 0; color:#6C8480; font-size:14px;">
            Pengembangan Model Lightweight YOLOv8n Berbasis Convolutional Block Attention Module (CBAM) untuk Deteksi Penyakit Daun Padi pada Perangkat Edge
        </p>
        <div style="margin-top:8px;">
            <span class="rice-badge">Model Aktif: {selected_model_label}</span>
            <span class="rice-badge" style="margin-left:6px;">Status Checkpoint: {"Tersedia" if model_exists else "Belum Tersedia"}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if page == "Deteksi Penyakit":
    if not model_exists:
        st.error(f"Checkpoint model tidak ditemukan di `{model_path}`.")
    else:
        uploaded = st.file_uploader("Unggah Citra Daun Padi (JPG, JPEG, PNG, WEBP — maks. 10 MB)", type=["jpg", "jpeg", "png", "webp"])
        if uploaded is not None:
            raw_bytes = uploaded.getvalue()
            if len(raw_bytes) > 10 * 1024 * 1024:
                st.error("Ukuran file melebihi batas maksimum 10 MB.")
            else:
                col_in, col_out = st.columns(2)
                with col_in:
                    st.subheader("Citra Input")
                    st.image(Image.open(uploaded), use_container_width=True)

                if st.button("Run Detection", use_container_width=True):
                    with st.spinner("Menjalankan inferensi model..."):
                        res = run_detection_inference(raw_bytes, uploaded.name, model_path, conf=conf_thresh)
                        rec_id = insert_detection(res)
                        st.session_state["last_result"] = res
                        st.session_state["last_id"] = rec_id

                res = st.session_state.get("last_result")
                if res:
                    with col_out:
                        st.subheader("Hasil Deteksi (Bounding Box)")
                        out_img = Path(res["output_image_path"])
                        if out_img.exists():
                            st.image(str(out_img), use_container_width=True)
                            st.download_button(
                                "Download Gambar Hasil",
                                data=out_img.read_bytes(),
                                file_name=f"riceleaf_det_{st.session_state.get('last_id', 0)}.jpg",
                                mime="image/jpeg",
                            )

                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Waktu Inferensi", f"{res['inference_time_ms']} ms")
                    m2.metric("Jumlah Objek", str(res["num_objects"]))
                    m3.metric("Max Confidence", f"{res['max_confidence'] * 100:.1f}%")
                    m4.metric("Kelas Terdeteksi", ", ".join(res["predicted_classes"]) or "Tidak ada")

                    if res["detections"]:
                        df_det = pd.DataFrame([
                            {
                                "Kelas": d["class_name"],
                                "Confidence": f"{d['confidence'] * 100:.2f}%",
                                "Bounding Box (xyxy)": str(d["xyxy"]),
                            }
                            for d in res["detections"]
                        ])
                        st.dataframe(df_det, use_container_width=True, hide_index=True)
                    else:
                        st.info("Tidak ada objek terdeteksi di atas confidence threshold saat ini.")

elif page == "Informasi Model & Kelas":
    st.subheader("4 Kelas Deteksi Daun Padi")
    cols = st.columns(2)
    for idx, (cname, cdesc) in enumerate(CLASSES_INFO):
        with cols[idx % 2]:
            st.markdown(f'<div class="rice-card"><strong>{idx}. {cname}</strong><br/><span style="color:#6C8480;font-size:13px;">{cdesc}</span></div>', unsafe_allow_html=True)

    st.subheader("Perbandingan Terverifikasi Model A vs Model B (Test Split — 400 Gambar)")
    comp_rows = []
    for label, meta in MODELS.items():
        ev = load_eval(meta["eval_json"])
        if ev:
            m = ev["metrics"]
            comp_rows.append({
                "Model": label,
                "Precision": f"{m['precision']*100:.2f}%",
                "Recall": f"{m['recall']*100:.2f}%",
                "mAP@0.5": f"{m['mAP50']*100:.2f}%",
                "mAP@0.5:0.95": f"{m['mAP50_95']*100:.2f}%",
                "Params": f"{ev['parameters']:,}",
                "GFLOPs": ev["gflops"],
                "Size (.pt)": f"{ev['model_size_mb']} MB",
            })
    if comp_rows:
        st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

    st.subheader("Informasi & Keterbatasan Model")
    st.warning(
        "**Keterbatasan Hasil Prediksi:**\n"
        "1. Performa pada kelas `BacterialLeafBlight` masih rendah (`AP@0.5` `16,52%` pada Exp A dan `16,92%` pada Exp B) karena variasi lesi memanjang dan anotasi kotak kecil berantai.\n"
        "2. Model dilatih pada dataset 4 kelas prioritas (`dataset_working/riceleaf_4classes`); penyakit padi lain di luar 4 kelas tersebut tidak dapat dikenali secara spesifik.\n"
        "3. Pengukuran latensi ONNX dilakukan pada **Laptop CPU** sebagai simulasi awal (`~32,6–34,1 ms` median, dengan varians CPU Windows tinggi), **belum diuji pada perangkat edge fisik eksternal** (seperti Jetson Nano atau Raspberry Pi).\n"
        "4. Hasil prediksi bersifat alat bantu penelitian dan tidak menggantikan verifikasi pakar agronomi di lapangan."
    )

    ds = get_dataset_info()
    st.caption(f"Dataset aktif: `{ds['dataset_path']}` | Total citra bersih: `{ds['total_images']}` | Kelas: `{ds['total_classes']}`")

elif page == "Riwayat Deteksi":
    st.subheader("Riwayat Deteksi Lokal (SQLite)")
    items = query_history(limit=30)
    if not items:
        st.info("Belum ada riwayat deteksi tersimpan.")
    else:
        for it in items:
            with st.expander(f"#{it['id']} | {', '.join(it['predicted_classes']) or 'No object'} | {it['model_name']} | {it['inference_time_ms']} ms | {it['timestamp']}"):
                c1, c2 = st.columns(2)
                in_p = Path(it["input_image_url"].lstrip("/"))
                out_p = Path(it["output_image_url"].lstrip("/"))
                if in_p.exists():
                    c1.image(str(in_p), caption="Input", use_container_width=True)
                if out_p.exists():
                    c2.image(str(out_p), caption="Output", use_container_width=True)
