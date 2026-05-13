"""Latency benchmark — PyTorch vs ONNX vs TensorRT vs ONNX FP16."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import click
import numpy as np
import torch

log = logging.getLogger(__name__)


@click.command()
@click.option("--tile", default="tests/fixtures/sample_tile.tif", help="Sample tile path")
@click.option("--checkpoint", default="checkpoints/seg/best.ckpt")
@click.option("--onnx-path", default="checkpoints/onnx/seg_model.onnx")
@click.option("--onnx-fp16-path", default="checkpoints/onnx/seg_model_fp16.onnx")
@click.option("--trt-path", default="checkpoints/onnx/seg_model.engine")
@click.option("--n-iters", default=50)
def main(tile: str, checkpoint: str, onnx_path: str, onnx_fp16_path: str, trt_path: str, n_iters: int) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = {}

    dummy = np.random.randn(1, 8, 12, 224, 224).astype(np.float32)

    # PyTorch FP32
    try:
        from ml.train.seg_module import SegFinetuneModule
        module = SegFinetuneModule.load_from_checkpoint(checkpoint, map_location=device)
        model = module.model.eval().to(device)
        t = torch.from_numpy(dummy).to(device)
        for _ in range(5):
            model(t)
        times = []
        for _ in range(n_iters):
            t0 = time.perf_counter()
            with torch.inference_mode():
                model(t)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)
        results["pytorch_fp32"] = _stats(times)
        _print("PyTorch FP32", results["pytorch_fp32"])
    except Exception as e:
        log.warning("PyTorch bench skipped: %s", e)

    # PyTorch FP16
    try:
        model_fp16 = module.model.eval().half().to(device)
        th = torch.from_numpy(dummy).half().to(device)
        times = []
        for _ in range(n_iters):
            t0 = time.perf_counter()
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
                model_fp16(th)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)
        results["pytorch_fp16"] = _stats(times)
        _print("PyTorch FP16", results["pytorch_fp16"])
    except Exception as e:
        log.warning("PyTorch FP16 bench skipped: %s", e)

    # ONNX FP32
    results.update(_bench_onnx(onnx_path, dummy, n_iters, "onnx_fp32", device))

    # ONNX FP16
    results.update(_bench_onnx(onnx_fp16_path, dummy.astype(np.float16), n_iters, "onnx_fp16", device))

    # TensorRT
    results.update(_bench_trt(trt_path, dummy, n_iters))

    out_path = Path("reports/metrics/latency_bench.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nResults saved → {out_path}")


def _bench_onnx(path: str, dummy: np.ndarray, n: int, label: str, device: torch.device) -> dict:
    try:
        import onnxruntime as ort
        providers = [("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"] \
            if device.type == "cuda" else ["CPUExecutionProvider"]
        sess = ort.InferenceSession(path, providers=providers)
        mask = np.zeros((1, 8), dtype=np.bool_)
        for _ in range(5):
            sess.run(None, {"imgs": dummy, "dates_mask": mask})
        times = []
        for _ in range(n):
            t0 = time.perf_counter()
            sess.run(None, {"imgs": dummy, "dates_mask": mask})
            times.append((time.perf_counter() - t0) * 1000)
        stats = _stats(times)
        _print(label, stats)
        return {label: stats}
    except Exception as e:
        log.warning("%s bench skipped: %s", label, e)
        return {}


def _bench_trt(path: str, dummy: np.ndarray, n: int) -> dict:
    try:
        import tensorrt as trt
        import pycuda.driver as cuda
        import pycuda.autoinit  # noqa: F401
        with open(path, "rb") as f:
            engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(f.read())
        ctx = engine.create_execution_context()
        d_input = cuda.mem_alloc(dummy.nbytes)
        output_shape = (1, 7, 224, 224)
        d_output = cuda.mem_alloc(int(np.prod(output_shape)) * 4)
        times = []
        for _ in range(n):
            cuda.memcpy_htod(d_input, dummy)
            t0 = time.perf_counter()
            ctx.execute_v2([int(d_input), int(d_output)])
            times.append((time.perf_counter() - t0) * 1000)
        stats = _stats(times)
        _print("tensorrt_fp16", stats)
        return {"tensorrt_fp16": stats}
    except Exception as e:
        log.warning("TRT bench skipped: %s", e)
        return {}


def _stats(times: list[float]) -> dict:
    arr = np.array(times)
    return {"p50_ms": float(np.percentile(arr, 50)), "p95_ms": float(np.percentile(arr, 95)),
            "mean_ms": float(arr.mean()), "min_ms": float(arr.min())}


def _print(label: str, stats: dict) -> None:
    print(f"  {label:<20}  p50={stats['p50_ms']:6.1f} ms  p95={stats['p95_ms']:6.1f} ms  mean={stats['mean_ms']:6.1f} ms")


if __name__ == "__main__":
    main()
