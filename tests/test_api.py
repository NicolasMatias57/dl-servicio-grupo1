"""Pruebas unitarias de la API FastAPI (/health y /predict) con pytest."""

import io

from fastapi.testclient import TestClient
from PIL import Image

from app.main import app

client = TestClient(app)


def _create_dummy_xray_bytes(fmt: str = "JPEG") -> bytes:
    img = Image.new("RGB", (160, 160), color=(120, 120, 120))
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_health_endpoint():
    """Verifica que /health responda HTTP 200 y estado ok."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["engine"] == "ONNXRuntime-CPU"


def test_predict_valid_image_and_sla():
    """Verifica que /predict clasifique una imagen válida en menos de 300 ms."""
    img_bytes = _create_dummy_xray_bytes("JPEG")
    response = client.post(
        "/predict",
        files={"file": ("radiografia_test.jpg", img_bytes, "image/jpeg")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["prediction"] in ["NORMAL", "PNEUMONIA"]
    assert 0.0 <= data["confidence"] <= 1.0
    assert data["latency_ms"] < 300.0
    assert data["meets_sla_under_300ms"] is True


def test_predict_rejects_invalid_content_type():
    """Verifica que la API rechace archivos que no sean imágenes."""
    response = client.post(
        "/predict",
        files={"file": ("malware.txt", b"no soy una imagen", "text/plain")},
    )
    assert response.status_code == 415
