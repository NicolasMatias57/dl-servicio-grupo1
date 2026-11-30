# dl-servicio-grupo1 — Del Modelo al Servicio (TIEL26)

**Equipo:** Grupo 1 — José Muñoz y Nicolás Rivera
**Asignatura:** Machine Learning (TIEL26) — INACAP Sede La Serena
**Caso elegido:** Caso A – Visión. Servicio de inferencia de radiografías de tórax (`NORMAL` vs `PNEUMONIA`) con MobileNetV2 (Transfer Learning) para centros de salud de la Región de Coquimbo.

**Notebook baseline (Google Colab, acceso de lectura):**
https://colab.research.google.com/drive/10eYCL5ATHcvMs5qbvy6ZRK5X0ofrLv1f?usp=sharing
(copia en `notebooks/01_baseline.ipynb`)

> Estado: **Hito 1 – Avance preliminar (30%)**. La API, Docker y CI ya están en versión inicial; la evaluación completa de los modelos optimizados y el despliegue en AWS se completan en el Hito 2.

---

## 1. Requisitos del cliente
- Latencia `< 300 ms` por petición en CPU con `<= 4 GB RAM` (sin GPU).
- Estrategia de despliegue justificada (local y AWS Academy Learner Lab EC2).
- Pruebas automáticas (CI) antes de publicar cambios.

## 2. Modelo baseline y métricas (conjunto de test oficial, 624 imágenes)

| Modelo | Entrada | Parámetros | Accuracy | F1-Macro | Recall PNEUMONIA | Recall NORMAL |
|---|---|---|---|---|---|---|
| CNN propia | 150×150×1 | 4.828.034 | 82,69% | 0,7957 | 97,44% | 58,12% |
| **MobileNetV2 (baseline del servicio)** | 160×160×3 | 2.260.546 (2.562 entrenables) | **85,90%** | **0,8537** | 83,85% | 89,32% |

## 3. Mediciones iniciales de inferencia (`scripts/benchmark.py`, 100 peticiones, batch=1)

Hardware: CPU Intel x86-64 (12 hilos), Windows 11, sin GPU, ONNX Runtime 1.31. Solo tiempo de modelo (sin HTTP).

| Artefacto | Tamaño | p50 | p95 | Throughput | RAM proceso |
|---|---|---|---|---|---|
| `.keras` original | 9,22 MB | — | — | — | — |
| ONNX FP32 baseline (sin optimizar grafo, 1 hilo) | 8,73 MB | 10,53 ms | 11,81 ms | 93,0 req/s | 79,1 MB |
| ONNX FP32 + fusión Conv-BN (4 hilos) | 8,45 MB | 2,04 ms | 2,70 ms | 469,6 req/s | 81,3 MB |
| ONNX INT8 híbrido (depthwise en FP32) | 2,41 MB | 3,82 ms | 4,57 ms | 254,4 req/s | 76,7 MB |

Resultados en `model/benchmark_results.json`. La exactitud del modelo INT8 sobre las 624 imágenes de test queda pendiente para el Hito 2.

## 4. Estructura

```text
dl-servicio-grupo1/
├── .github/workflows/ci.yml      # CI: ruff + pytest API + quality gate + docker build
├── app/main.py                   # API FastAPI: GET /health, POST /predict
├── model/                        # Artefactos ONNX + benchmark_results.json
├── notebooks/01_baseline.ipynb   # Notebook baseline (entrenamiento y métricas)
├── scripts/benchmark.py          # Benchmark p50/p95, throughput, RAM
├── tests/                        # test_api.py, test_model_quality.py, samples/
├── Dockerfile
├── requirements.txt
└── README.md
```

## 5. Ejecución local

```bash
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
# o con Docker
docker build -t dl-servicio-grupo1 .
docker run -d -p 8000:8000 dl-servicio-grupo1
```

Probar:
```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict -F "file=@tests/samples/sample_pneumonia.jpg;type=image/jpeg"
```

Pruebas y benchmark:
```bash
pytest -v
python scripts/benchmark.py
```

## 6. Despliegue planificado en AWS Academy Learner Lab (EC2) — Hito 2
```bash
sudo apt-get update && sudo apt-get install -y docker.io git
git clone https://github.com/NicolasMatias57/dl-servicio-grupo1.git
cd dl-servicio-grupo1
sudo docker build -t dl-servicio-grupo1 .
sudo docker run -d --restart unless-stopped -p 8000:8000 dl-servicio-grupo1
```
Abrir el puerto 8000 en el Security Group y consultar `http://<IP_PUBLICA>:8000/docs`.

---
*Herramienta académica de apoyo; no reemplaza el diagnóstico médico.*
