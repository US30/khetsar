"""
Export U-TAE segmentation model to ONNX + TensorRT (optional).

Usage:
  python -m ml.export.export_onnx --checkpoint checkpoints/seg/best.ckpt --out-dir checkpoints/onnx/
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import click
import numpy as np
import onnx
import torch

log = logging.getLogger(__name__)

DUMMY_BATCH = 1
DUMMY_T = 8
DUMMY_C = 12
DUMMY_H = 224
DUMMY_W = 224


@click.command()
@click.option("--checkpoint", required=True, help="Path to .ckpt Lightning checkpoint")
@click.option("--out-dir", default="checkpoints/onnx", help="Output directory")
@click.option("--opset", default=17, help="ONNX opset version")
@click.option("--fp16", is_flag=True, default=True, help="Export FP16 ONNX")
@click.option("--trt", is_flag=True, default=False, help="Also build TensorRT engine")
def main(checkpoint: str, out_dir: str, opset: int, fp16: bool, trt: bool) -> None:
    from ml.train.seg_module import SegFinetuneModule

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    log.info("Loading checkpoint: %s", checkpoint)
    module = SegFinetuneModule.load_from_checkpoint(checkpoint, map_location=device)
    model = module.model.eval().to(device)

    dummy_imgs = torch.randn(DUMMY_BATCH, DUMMY_T, DUMMY_C, DUMMY_H, DUMMY_W, device=device)
    dummy_mask = torch.zeros(DUMMY_BATCH, DUMMY_T, dtype=torch.bool, device=device)

    onnx_path = out / "seg_model.onnx"
    log.info("Exporting ONNX → %s", onnx_path)
    with torch.inference_mode():
        torch.onnx.export(
            model,
            (dummy_imgs, dummy_mask),
            str(onnx_path),
            opset_version=opset,
            input_names=["imgs", "dates_mask"],
            output_names=["logits"],
            dynamic_axes={
                "imgs": {0: "batch", 1: "T"},
                "dates_mask": {0: "batch", 1: "T"},
                "logits": {0: "batch"},
            },
        )

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    log.info("ONNX model validated")

    _benchmark(str(onnx_path), device, fp16=False, label="ONNX FP32", out=out)

    if fp16:
        onnx_fp16_path = out / "seg_model_fp16.onnx"
        _export_fp16(str(onnx_path), str(onnx_fp16_path))
        _benchmark(str(onnx_fp16_path), device, fp16=True, label="ONNX FP16", out=out)

    if trt and torch.cuda.is_available():
        _build_trt(str(onnx_path if not fp16 else onnx_fp16_path), out)


def _export_fp16(onnx_path: str, out_path: str) -> None:
    from onnxmltools.utils.float16_converter import convert_float_to_float16
    import onnxmltools
    model = onnx.load(onnx_path)
    fp16_model = convert_float_to_float16(model, keep_io_types=True)
    onnx.save(fp16_model, out_path)
    log.info("Saved FP16 ONNX → %s", out_path)


def _benchmark(onnx_path: str, device: torch.device, fp16: bool, label: str, out: Path) -> None:
    import onnxruntime as ort

    dtype = np.float16 if fp16 else np.float32
    providers = [("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"] \
        if device.type == "cuda" else ["CPUExecutionProvider"]
    sess = ort.InferenceSession(onnx_path, providers=providers)

    dummy = np.random.randn(DUMMY_BATCH, DUMMY_T, DUMMY_C, DUMMY_H, DUMMY_W).astype(dtype)
    mask = np.zeros((DUMMY_BATCH, DUMMY_T), dtype=np.bool_)

    # Warmup
    for _ in range(3):
        sess.run(None, {"imgs": dummy, "dates_mask": mask})

    times = []
    for _ in range(20):
        t0 = time.perf_counter()
        sess.run(None, {"imgs": dummy, "dates_mask": mask})
        times.append((time.perf_counter() - t0) * 1000)

    p50 = float(np.percentile(times, 50))
    p95 = float(np.percentile(times, 95))
    log.info("%s  p50=%.1f ms  p95=%.1f ms", label, p50, p95)

    metrics_path = out.parent / "reports" / "metrics" / "latency.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    existing: dict = {}
    if metrics_path.exists():
        existing = json.loads(metrics_path.read_text())
    existing[label] = {"p50_ms": p50, "p95_ms": p95}
    metrics_path.write_text(json.dumps(existing, indent=2))


def _build_trt(onnx_path: str, out: Path) -> None:
    try:
        import tensorrt as trt
        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        parser = trt.OnnxParser(network, logger)

        with open(onnx_path, "rb") as f:
            if not parser.parse(f.read()):
                for error in range(parser.num_errors):
                    log.error("TRT parse error: %s", parser.get_error(error))
                return

        config = builder.create_builder_config()
        config.set_flag(trt.BuilderFlag.FP16)
        engine = builder.build_serialized_network(network, config)

        trt_path = out / "seg_model.engine"
        with open(trt_path, "wb") as f:
            f.write(engine)
        log.info("TensorRT engine saved → %s", trt_path)
    except ImportError:
        log.warning("TensorRT not available, skipping engine build")


if __name__ == "__main__":
    main()
