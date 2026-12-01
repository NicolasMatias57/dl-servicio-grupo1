"""API REST de Inferencia Clínica de Rayos X (Neumonía vs Normal).

Asignatura: Machine Learning (TIEL26) - INACAP La Serena
Equipo: Grupo 1 (José Muñoz y Nicolás Rivera)
Caso A (Visión): Servicio de apoyo al triaje radiológico para centros de salud
de la Región de Coquimbo (requisito de cliente: latencia < 300 ms en CPU <= 4 GB RAM).
"""

import io
import logging
import os
import time
from typing import Annotated, Any

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("dl-servicio-grupo1")

MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024  # Límite de seguridad: 5 MB por imagen
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/jpg", "image/webp"}
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]
IMG_SIZE = (160, 160)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL_PATH = os.path.join(REPO_ROOT, "model", "mobilenetv2_opt_fp32.onnx")
MODEL_PATH = os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH)

app = FastAPI(
    title="API Servicio de Inferencia Rayos X - Región de Coquimbo (Grupo 1)",
    description=(
        "Servicio REST de inferencia Deep Learning basado en MobileNetV2 (Transfer Learning) "
        "optimizado con ONNX Runtime para detección rápida de neumonía (< 300 ms en CPU)."
    ),
    version="1.0.0",
)

_session: ort.InferenceSession | None = None


def get_session() -> ort.InferenceSession:
    """Inicializa o retorna la sesión de ONNX Runtime optimizada para CPU."""
    global _session
    if _session is None:
        if not os.path.exists(MODEL_PATH):
            raise RuntimeError(f"No se encontró el artefacto del modelo en: {MODEL_PATH}")
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = int(os.environ.get("ORT_THREADS", "4"))
        _session = ort.InferenceSession(
            MODEL_PATH,
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        logger.info("Modelo ONNX cargado exitosamente desde %s", MODEL_PATH)
    return _session


def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """Convierte bytes de imagen a tensor float32 (1, 160, 160, 3) en rango [0, 255]."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            img_rgb = img.convert("RGB").resize(IMG_SIZE, Image.Resampling.BILINEAR)
            arr = np.asarray(img_rgb, dtype=np.float32)
            return np.expand_dims(arr, axis=0)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("El archivo enviado no es una imagen válida.") from exc


@app.get("/")
def root() -> dict[str, Any]:
    """Información básica y enlaces de documentación del servicio."""
    return {
        "service": "API Inferencia Rayos X - Grupo 1 (TIEL26)",
        "docs": "/docs",
        "health": "/health",
        "predict": "/predict",
    }


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Endpoint de salud del servicio y verificación del motor ONNX Runtime."""
    t0 = time.perf_counter()
    sess = get_session()
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    return {
        "status": "ok",
        "service": "dl-servicio-grupo1-coquimbo",
        "model_artifact": os.path.basename(MODEL_PATH),
        "engine": "ONNXRuntime-CPU",
        "input_shape": sess.get_inputs()[0].shape,
        "sla_target_ms": 300.0,
        "health_check_ms": elapsed_ms,
    }


@app.post("/predict")
async def predict(file: Annotated[UploadFile, File(...)]) -> dict[str, Any]:
    """Recibe una radiografía de tórax (JPEG/PNG) y retorna la predicción con su latencia."""
    t_start = time.perf_counter()

    if file.content_type and file.content_type.lower() not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Tipo de archivo no permitido ({file.content_type}). Use JPEG o PNG.",
        )

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="El archivo enviado está vacío.")
    if len(content) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail="El archivo excede el tamaño máximo permitido de 5 MB.",
        )

    try:
        input_tensor = preprocess_image(content)
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err)) from err

    sess = get_session()
    probs = sess.run(None, {"input": input_tensor})[0][0]
    pred_idx = int(np.argmax(probs))
    pred_class = CLASS_NAMES[pred_idx]
    confidence = float(probs[pred_idx])

    latency_ms = round((time.perf_counter() - t_start) * 1000, 2)
    logger.info(
        "PREDICT | file=%s | class=%s | confidence=%.4f | latency_ms=%.2f",
        file.filename,
        pred_class,
        confidence,
        latency_ms,
    )

    return {
        "filename": file.filename,
        "prediction": pred_class,
        "confidence": round(confidence, 4),
        "probabilities": {
            "NORMAL": round(float(probs[0]), 4),
            "PNEUMONIA": round(float(probs[1]), 4),
        },
        "latency_ms": latency_ms,
        "meets_sla_under_300ms": latency_ms < 300.0,
        "model_version": os.path.basename(MODEL_PATH),
    }
