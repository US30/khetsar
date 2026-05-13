"""
Ray Serve deployment for KhetSAR segmentation + yield inference.

Runs as a separate process on the GPU node.
Auto-batching enabled (max_batch_size=4, batch_wait_timeout_s=0.1).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
import ray
import torch
from ray import serve

log = logging.getLogger(__name__)

MODEL_CHECKPOINT = os.environ.get("SEG_CHECKPOINT", "checkpoints/seg/best.ckpt")
ONNX_PATH = os.environ.get("ONNX_PATH", "checkpoints/onnx/seg_model.onnx")


@serve.deployment(
    num_replicas=1,
    ray_actor_options={"num_gpus": 1},
    max_ongoing_requests=10,
)
class SegmentationDeployment:
    """
    Ray Serve handle wrapping the ONNX/TRT inference model.

    Uses ONNX Runtime with CUDA EP for 35-50 ms/tile FP16 inference.
    Falls back to PyTorch if ONNX not found.
    """

    def __init__(self) -> None:
        self._load_model()

    def _load_model(self) -> None:
        onnx_path = Path(ONNX_PATH)
        if onnx_path.exists():
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            providers = [
                ("CUDAExecutionProvider", {"device_id": 0}),
                "CPUExecutionProvider",
            ]
            self.session = ort.InferenceSession(str(onnx_path), opts, providers=providers)
            self.use_onnx = True
            log.info("Loaded ONNX model from %s", onnx_path)
        else:
            self._load_pytorch()

    def _load_pytorch(self) -> None:
        from ml.models.mae import build_vit_small
        from ml.models.utae import UTAE
        from ml.train.seg_module import SegFinetuneModule

        log.warning("ONNX not found, falling back to PyTorch for inference")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        module = SegFinetuneModule.load_from_checkpoint(MODEL_CHECKPOINT, map_location=self.device)
        self.model = module.model.eval().to(self.device)
        self.use_onnx = False

    @serve.batch(max_batch_size=4, batch_wait_timeout_s=0.1)
    async def __call__(self, requests: list[dict]) -> list[dict]:
        results = []
        for req in requests:
            try:
                result = self._run_single(req)
                results.append(result)
            except Exception as e:
                log.error("Inference error: %s", e)
                results.append({"error": str(e)})
        return results

    def _run_single(self, req: dict) -> dict:
        tiles = np.array(req["tiles"], dtype=np.float32)  # (T, 12, H, W)
        tiles = tiles[None]  # add batch dim

        if self.use_onnx:
            outputs = self.session.run(None, {"imgs": tiles})
            logits = outputs[0]  # (1, num_classes, H, W)
        else:
            t = torch.from_numpy(tiles).to(self.device)
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = self.model(t).cpu().numpy()

        crop_map = logits.argmax(axis=1)[0]  # (H, W)
        confidences = logits.max(axis=1)[0]  # (H, W)
        return {"crop_map": crop_map.tolist(), "confidences": confidences.tolist()}


app = SegmentationDeployment.bind()


def start_serve() -> None:
    ray.init(ignore_reinit_error=True)
    serve.start(http_options={"host": "0.0.0.0", "port": int(os.environ.get("RAY_SERVE_PORT", 8001))})
    serve.run(app, route_prefix="/")
    log.info("Ray Serve started on port %s", os.environ.get("RAY_SERVE_PORT", 8001))
