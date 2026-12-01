"""Cliente interactivo para la Demostración en Vivo (Defensa Hito 2).

Uso:
    python scripts/demo_client.py tests/samples/sample_pneumonia.jpg
    python scripts/demo_client.py C:/ruta/a/imagen_del_profesor.jpg --url http://localhost:8000
"""

import argparse
import json
import os
import sys
import time

import httpx


def run_demo(image_path: str, base_url: str) -> None:
    if not os.path.exists(image_path):
        print(f"[ERROR] No existe el archivo: {image_path}")
        sys.exit(1)

    print("=" * 68)
    print(" DEMO EN VIVO — SERVICIO DE INFERENCIA RAYOS X (GRUPO 1 - TIEL26)")
    print("=" * 68)

    with httpx.Client(timeout=15.0) as client:
        t0 = time.perf_counter()
        r_health = client.get(f"{base_url.rstrip('/')}/health")
        dt_health = (time.perf_counter() - t0) * 1000.0
        print(f"\n1) GET /health -> HTTP {r_health.status_code} ({dt_health:.2f} ms)")
        print(json.dumps(r_health.json(), indent=2, ensure_ascii=False))

        mime = "image/png" if image_path.lower().endswith(".png") else "image/jpeg"
        with open(image_path, "rb") as f:
            t1 = time.perf_counter()
            r_pred = client.post(
                f"{base_url.rstrip('/')}/predict",
                files={"file": (os.path.basename(image_path), f.read(), mime)},
            )
            dt_roundtrip = (time.perf_counter() - t1) * 1000.0

        print(f"\n2) POST /predict -> HTTP {r_pred.status_code} (Round-trip cliente: {dt_roundtrip:.2f} ms)")
        data = r_pred.json()
        print(json.dumps(data, indent=2, ensure_ascii=False))

        if r_pred.status_code == 200:
            sla_ok = "CUMPLE" if data["meets_sla_under_300ms"] else "NO CUMPLE"
            conf_pct = data["confidence"] * 100
            print("\n" + "-" * 68)
            print(f" RESULTADO CLÍNICO : {data['prediction']} (Confianza: {conf_pct:.2f}%)")
            print(f" LATENCIA SERVIDOR : {data['latency_ms']} ms  |  SLA < 300 ms: {sla_ok}")
            print("-" * 68)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cliente de prueba para /health y /predict.")
    parser.add_argument(
        "image",
        nargs="?",
        default=os.path.join("tests", "samples", "sample_pneumonia.jpg"),
        help="Ruta a la radiografía JPEG/PNG a consultar.",
    )
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="URL base del servicio.")
    args = parser.parse_args()
    run_demo(args.image, args.url)


if __name__ == "__main__":
    main()
