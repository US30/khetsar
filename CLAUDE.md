# KhetSAR

End-to-end satellite Earth-observation platform for Indian agriculture (crop segmentation, yield forecasting, change detection).

## Owner
Utkarsh Sinha (sinha.utkarshsinha30@gmail.com) — MTech Data Science student building resume portfolio.

## Purpose
Resume diversity — fills CV, geospatial, MLOps-headline gaps. Target: agritech/climatetech/govt-ML Indian recruiters.

## Tech Stack
- **ML**: PyTorch 2.x, Lightning, ViT-S/16 MAE pretraining, U-TAE temporal segmentation, deep ensemble yield head, Siamese change detection
- **Data**: Sentinel-1/2 free via Planetary Computer/AWS Open Data, Zarr+MinIO, DVC
- **Serving**: FastAPI + Celery/Redis + Ray Serve + ONNX/TensorRT
- **MLOps**: MLflow + W&B + DVC + Evidently drift + Prometheus + Grafana + k3s/Helm + GitHub Actions CI
- **Frontend (Week 11)**: Next.js 15 + shadcn + MapLibre GL

## Hardware
Ryzen 7 3700X, RTX 2070 Super 8GB VRAM, 16GB RAM (Windows)
- MAE pretraining ViT-S/16: ~6.5 GB VRAM, ~4-5 days (200 epochs)
- Use AMP FP16 + gradient checkpointing throughout

## 12-Week Roadmap
| Week | Milestone |
|------|-----------|
| 1 | Scaffold done (initial commit 2026-05-13) |
| 2 | Ingestion pipeline + MinIO + DVC tile download |
| 3-4 | MAE pretraining |
| 5 | Crop labels prep |
| 6-7 | U-TAE fine-tune + ablations |
| 8 | Yield head + calibration |
| 9 | ONNX/TRT export + benchmark |
| 10 | FastAPI + Ray Serve + k3s |
| 11 | Next.js frontend + PDF report + Evidently |
| 12 | Writeup + HF Space + blog + resume polish |

## Portfolio Context
This is project 1 of 4. Others: DocuMind (multimodal doc RAG), PulsePredict (time-series forecasting), GraphPulse (streaming fraud detection). All share similar infra patterns (FastAPI + Celery + Docker Compose + MLflow + DVC + Helm).
