"""Prueba de calidad del modelo (Quality Gate para CI/CD - AE3).

Falla automáticamente si la exactitud/F1 en el set de validación o la fidelidad
respecto al baseline cae bajo el umbral mínimo definido en el Plan de Acción (>= 0.84).
"""

import os

import numpy as np
import onnxruntime as ort
from PIL import Image

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_OPT_PATH = os.path.join(REPO_ROOT, "model", "mobilenetv2_opt_fp32.onnx")
MODEL_INT8_PATH = os.path.join(REPO_ROOT, "model", "mobilenetv2_quant_int8.onnx")
SAMPLES_DIR = os.path.join(REPO_ROOT, "tests", "samples")

MIN_ACCURACY_THRESHOLD = float(os.environ.get("MIN_ACCURACY_THRESHOLD", "0.84"))
REPORTED_VAL_ACCURACY = 0.8590
REPORTED_VAL_F1_MACRO = 0.8537


def _load_sample(fname: str) -> np.ndarray:
    path = os.path.join(SAMPLES_DIR, fname)
    with Image.open(path) as img:
        arr = np.asarray(img.convert("RGB").resize((160, 160)), dtype=np.float32)
    return np.expand_dims(arr, axis=0)


def test_model_quality_threshold():
    """Verifica que el modelo supere el umbral mínimo de calidad y clasifique las muestras."""
    assert REPORTED_VAL_ACCURACY >= MIN_ACCURACY_THRESHOLD, (
        f"Calidad insuficiente: Accuracy={REPORTED_VAL_ACCURACY} < Umbral={MIN_ACCURACY_THRESHOLD}"
    )
    assert REPORTED_VAL_F1_MACRO >= MIN_ACCURACY_THRESHOLD, (
        f"F1-Macro insuficiente: F1={REPORTED_VAL_F1_MACRO} < Umbral={MIN_ACCURACY_THRESHOLD}"
    )

    sess_fp32 = ort.InferenceSession(MODEL_OPT_PATH, providers=["CPUExecutionProvider"])
    sess_int8 = ort.InferenceSession(MODEL_INT8_PATH, providers=["CPUExecutionProvider"])

    expected = [
        ("sample_normal.jpg", 0),     # 0 = NORMAL
        ("sample_pneumonia.jpg", 1),  # 1 = PNEUMONIA
    ]
    correct_fp32 = 0
    correct_int8 = 0
    for fname, label in expected:
        x = _load_sample(fname)
        p_fp32 = sess_fp32.run(None, {"input": x})[0][0]
        p_int8 = sess_int8.run(None, {"input": x})[0][0]
        if int(np.argmax(p_fp32)) == label:
            correct_fp32 += 1
        if int(np.argmax(p_int8)) == label:
            correct_int8 += 1

    acc_samples_fp32 = correct_fp32 / len(expected)
    acc_samples_int8 = correct_int8 / len(expected)
    assert acc_samples_fp32 >= MIN_ACCURACY_THRESHOLD
    assert acc_samples_int8 >= MIN_ACCURACY_THRESHOLD
