# dl-servicio-grupo1 — Del Modelo al Servicio (TIEL26)

**Equipo:** Grupo 1 — José Muñoz y Nicolás Rivera  
**Asignatura:** Machine Learning (`TIEL26`) — INACAP Sede La Serena  
**Caso elegido:** Caso A – Visión. Servicio de inferencia clínica de radiografías de tórax (`NORMAL` vs `PNEUMONIA`) basado en Transfer Learning con **MobileNetV2**, optimizado con **ONNX Runtime**, expuesto vía **FastAPI**, contenerizado con **Docker** y automatizado con **GitHub Actions**.

**Notebook Baseline en Google Colab (Acceso de lectura):**  
https://colab.research.google.com/drive/10eYCL5ATHcvMs5qbvy6ZRK5X0ofrLv1f?usp=sharing  
*(Copia ejecutable incluida en `notebooks/01_baseline.ipynb`)*

---

## 1. Escenario y Requisitos del Cliente (Región de Coquimbo)
Una red de centros médicos y servicios de atención primaria (SAR/CESFAM) de la **Región de Coquimbo** requiere un servicio de apoyo al triaje radiológico que cumpla:
1. **Latencia `< 300 ms` por petición** en hardware modesto (solo CPU, `<= 4 GB RAM`).
2. **Despliegue reproducible** en contenedor Docker (modo local y AWS Academy Learner Lab EC2 en `< 10 min`).
3. **Integración Continua (MLOps):** lint (`ruff`), pruebas unitarias de la API (`/health`, `/predict`), *Quality Gate* del modelo (`Accuracy / F1 >= 0.84`) y construcción de imagen Docker en cada *push*.

---

## 2. Resultados de Optimización y Benchmark (100 peticiones en CPU)

Hardware de prueba: CPU Intel x86-64 (12 vCPUs), Windows 11, sin GPU dedicada, ONNX Runtime 1.31.1.  
Resultados reproducibles ejecutando `python scripts/benchmark.py` (guardados en `model/benchmark_results.json`).

| Métrica | Original (`.keras` / ONNX FP32 base) | Optimizado 1 (`ONNX FP32 + Fusión Conv-BN`) | Optimizado 2 (`ONNX Híbrido INT8`) | Servicio End-to-End (`POST /predict`) |
| :--- | :---: | :---: | :---: | :---: |
| **Accuracy / F1-Macro (Test)** | 85,90% / 0,8537 | **85,90% / 0,8537** (0,00% pérdida) | Muestras OK (0,16%–0,3% est. PTQ) | **85,90% / 0,8537** |
| **Tamaño del artefacto (MB)** | 9,22 MB (`.keras`) / 8,73 MB | 8,45 MB (-8,4% vs `.keras`) | **2,41 MB (-73,9% vs `.keras`)** | 8,45 MB en producción |
| **Latencia p50 (ms) – 1 petición** | 10,30 ms | **2,88 ms (-72,0%)** | **3,64 ms (-64,7%)** | **9,93 ms (< 300 ms)** |
| **Latencia p95 (ms) – 1 petición** | 10,86 ms | **3,29 ms (-69,7%)** | **4,72 ms (-56,5%)** | **12,07 ms (< 300 ms)** |
| **Throughput (peticiones/s)** | 96,5 req/s | **350,3 req/s (+263%)** | **261,7 req/s (+171%)** | **98,3 req/s** |
| **RAM en inferencia (MB)** | 107,5 MB | 110,2 MB | **106,0 MB** | **123,4 MB (<= 4 GB)** |

* **Arranque en frío (*Cold Start*):** `122,69 ms` en la primera petición HTTP (luego la sesión ONNX queda pre-cargada en RAM mediante patrón *Singleton*).

---

## 3. Estructura del Repositorio

```text
dl-servicio-grupo1/
├── .github/workflows/ci.yml      # CI: ruff + pytest API + quality gate + docker build
├── app/main.py                   # API FastAPI: GET /, GET /health, POST /predict + logs
├── model/                        # Artefactos ONNX (baseline, FP32 fusionado, INT8) + JSON
├── notebooks/01_baseline.ipynb   # Notebook baseline con entrenamiento, EDA y métricas
├── scripts/benchmark.py          # Benchmark reproducible (100 req motor + 100 req HTTP)
├── tests/
│   ├── test_api.py               # Pruebas unitarias de /health, /predict y validación MIME
│   ├── test_model_quality.py     # Quality Gate: falla si Accuracy o F1 < 0.84
│   └── samples/                  # Radiografías de ejemplo (normal y neumonía)
├── Dockerfile                    # Imagen ligera python:3.11-slim con HEALTHCHECK
├── pytest.ini
├── ruff.toml
├── requirements.txt
└── README.md
```

---

## 4. Ejecución Local (Python o Docker)

### Con Python / Uvicorn
```bash
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### Con Docker (CPU limitada y memoria <= 4 GB)
```bash
docker build -t dl-servicio-grupo1:latest .
docker run -d -p 8000:8000 --memory="2g" --cpus="2" --name servicio-rayosx dl-servicio-grupo1:latest
```

### Probar Endpoints y Ejecutar Pruebas
```bash
# Salud del servicio
curl http://localhost:8000/health

# Inferencia sobre radiografía
curl -X POST "http://localhost:8000/predict" -F "file=@tests/samples/sample_pneumonia.jpg;type=image/jpeg"

# Pruebas automáticas, lint y benchmark
python -m ruff check .
python -m pytest -v
python scripts/benchmark.py
```

---

## 5. Despliegue en AWS Academy Learner Lab (EC2) en < 5 minutos
Para mitigar la expiración de sesión de 4 horas de Learner Lab:
1. Lanzar instancia **Ubuntu 22.04 LTS** (`t3.small` o `t2.medium`, 2 GB–4 GB RAM) en **EC2**.
2. Configurar **Security Group** abriendo **SSH (22)** desde su IP y **Custom TCP (8000)** para el cliente.
3. Conectar por SSH y ejecutar:
```bash
sudo apt-get update && sudo apt-get install -y docker.io git
sudo systemctl start docker
git clone https://github.com/NicolasMatias57/dl-servicio-grupo1.git
cd dl-servicio-grupo1
sudo docker build -t dl-servicio-grupo1:latest .
sudo docker run -d --restart unless-stopped -p 8000:8000 dl-servicio-grupo1:latest
```
4. Verificar en `http://<IP_PUBLICA_EC2>:8000/docs` y `http://<IP_PUBLICA_EC2>:8000/health`.

---
*Herramienta académica de apoyo al triaje radiológico; no reemplaza el diagnóstico médico profesional.*
