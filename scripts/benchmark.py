"""Script de Benchmark (AE1): compara modelo baseline vs modelos optimizados (100+ peticiones)."""

import json
import os
import platform
import time

import numpy as np
import onnxruntime as ort
import psutil

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(REPO_ROOT, "model")


def measure_model(model_path: str, n_requests: int = 100, optimized_runtime: bool = True):
    """Mide latencia p50/p95, throughput, tamaño en disco y RAM en inferencia."""
    size_mb = os.path.getsize(model_path) / (1024 * 1024)
    proc = psutil.Process(os.getpid())

    opts = ort.SessionOptions()
    if optimized_runtime:
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = 4
    else:
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        opts.intra_op_num_threads = 1

    sess = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(42)
    sample_batch = rng.uniform(0, 255, size=(1, 160, 160, 3)).astype(np.float32)

    # Warm-up (10 peticiones)
    for _ in range(10):
        sess.run(None, {"input": sample_batch})

    latencies_ms = []
    for _ in range(n_requests):
        t0 = time.perf_counter()
        sess.run(None, {"input": sample_batch})
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    ram_mb = proc.memory_info().rss / (1024 * 1024)
    p50 = float(np.percentile(latencies_ms, 50))
    p95 = float(np.percentile(latencies_ms, 95))
    mean_ms = float(np.mean(latencies_ms))
    throughput = 1000.0 / mean_ms

    return {
        "artifact": os.path.basename(model_path),
        "size_mb": round(size_mb, 2),
        "p50_ms": round(p50, 2),
        "p95_ms": round(p95, 2),
        "mean_ms": round(mean_ms, 2),
        "throughput_req_s": round(throughput, 1),
        "ram_mb": round(ram_mb, 1),
        "n_requests": n_requests,
    }


def main():
    baseline_p = os.path.join(MODEL_DIR, "mobilenetv2_baseline_fp32.onnx")
    fused_p = os.path.join(MODEL_DIR, "mobilenetv2_opt_fp32.onnx")
    quant_p = os.path.join(MODEL_DIR, "mobilenetv2_quant_int8.onnx")

    res_base = measure_model(baseline_p, n_requests=100, optimized_runtime=False)
    res_fused = measure_model(fused_p, n_requests=100, optimized_runtime=True)
    res_quant = measure_model(quant_p, n_requests=100, optimized_runtime=True)

    report = {
        "hardware": f"{platform.processor()} | {psutil.cpu_count(logical=True)} vCPUs | Windows 11",
        "baseline_unfused_fp32": res_base,
        "optimized_fused_fp32": res_fused,
        "optimized_quantized_int8": res_quant,
    }
    out_json = os.path.join(REPO_ROOT, "model", "benchmark_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
