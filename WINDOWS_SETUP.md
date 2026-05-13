# Running KhetSAR on Windows (RTX 2070 Super)

Your hardware (Ryzen 7 3700X · RTX 2070 Super 8 GB · 16 GB RAM) is sufficient.
Follow these steps exactly.

---

## 1. Prerequisites

### 1a. WSL2 + Ubuntu (required for Docker GPU)
```powershell
# Run in PowerShell as Administrator
wsl --install -d Ubuntu-24.04
wsl --set-default-version 2
```
Reboot. Open Ubuntu terminal and set a username/password.

### 1b. NVIDIA drivers + CUDA (Windows-side)
Install latest **NVIDIA Game Ready** or **Studio driver** from nvidia.com.
CUDA toolkit inside WSL2 is provided automatically — do NOT install CUDA separately in WSL.

### 1c. Docker Desktop
Download from docker.com. During install:
- Enable WSL2 backend
- Enable "Use GPU with Docker" (Settings → Resources → GPU)

### 1d. NVIDIA Container Toolkit (inside WSL2)
```bash
# Inside Ubuntu terminal
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt update && sudo apt install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
# Verify
docker run --rm --gpus all nvidia/cuda:12.1.0-base-ubuntu22.04 nvidia-smi
```

### 1e. Python 3.11 (inside WSL2)
```bash
sudo apt install -y python3.11 python3.11-venv python3.11-dev pip
python3.11 -m venv ~/.venvs/khetsar
source ~/.venvs/khetsar/bin/activate
```

### 1f. Node.js 20 (for the web frontend)
```bash
curl -fsSL https://deb.nodesource.com/setup_20.x | sudo -E bash -
sudo apt install -y nodejs
```

### 1g. System GDAL (required for rasterio)
```bash
sudo apt install -y gdal-bin libgdal-dev libpq-dev build-essential
export CPLUS_INCLUDE_PATH=/usr/include/gdal
export C_INCLUDE_PATH=/usr/include/gdal
```

---

## 2. Clone and configure

```bash
# Inside WSL2
cd ~
git clone https://github.com/yourusername/khetsar.git
cd khetsar

cp .env.example .env
# Edit .env — fill in:
#   SENTINELHUB_CLIENT_ID and SENTINELHUB_CLIENT_SECRET (free tier at sentinelhub.com)
#   WANDB_API_KEY (free at wandb.ai)
#   Change passwords from defaults
nano .env
```

---

## 3. Install Python dependencies

```bash
source ~/.venvs/khetsar/bin/activate

# Install PyTorch with CUDA 12.1 first
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install rest of deps
pip install -e ".[dev]"
```

---

## 4. Start Docker services

```bash
# Start Postgres, Redis, MinIO, MLflow, Grafana, Prometheus
make up

# Wait ~30s then verify
curl http://localhost:8000/api/v1/health   # should return {"status":"ok"}
```

Open in browser:
- MLflow: http://localhost:5000
- MinIO Console: http://localhost:9001 (user: khetsar_admin / pass from .env)
- Grafana: http://localhost:3001 (user: admin / pass from .env)

---

## 5. Run database migrations

```bash
make db-migrate
```

---

## 6. Start the web frontend (separate terminal)

```bash
cd apps/web
npm install
npm run dev
# Open http://localhost:3000
```

---

## 7. Fetch satellite data (Week 2)

```bash
# Dry-run first to check credentials
python -m services.ingestion.cli fetch --config configs/data/aoi_india.yaml --dry-run

# Real fetch — will take several hours for Punjab subset
python -m services.ingestion.cli fetch \
  --config configs/data/aoi_india.yaml \
  --sensor both \
  --max-tiles 50000
```

---

## 8. Train MAE (Week 3-4) — runs 4-5 days

```bash
# Set up DVC to track data
dvc init
dvc remote add -d minio s3://model-checkpoints/dvc-cache
dvc remote modify minio endpointurl http://localhost:9000
dvc remote modify minio access_key_id khetsar_admin
dvc remote modify minio secret_access_key khetsar_secret_change_me

# Start pretraining
make train-mae
# Monitor at http://localhost:5000 (MLflow) and your W&B dashboard
```

---

## 9. Fine-tune segmentation (Week 6, after MAE done)

```bash
make train-seg
```

---

## 10. Export to ONNX + benchmark

```bash
make export-onnx RUN_ID=$(mlflow runs list --experiment-name khetsar_seg --output-format json | python3 -c "import sys,json; print(json.load(sys.stdin)[0]['run_id'])")
make bench
# Expect: ONNX FP16 ≈ 38 ms/tile on RTX 2070 Super
```

---

## 11. End-to-end test

```bash
# With services running (make up):
curl -X POST http://localhost:8000/api/v1/jobs/infer \
  -H "Content-Type: application/json" \
  -d '{"bbox":{"min_lon":75.5,"min_lat":30.5,"max_lon":75.8,"max_lat":30.8},"season":"rabi","year":2024,"include_yield":true,"include_change":false}'
# Returns job_id

# Poll status
curl http://localhost:8000/api/v1/jobs/<job_id>
```
Open http://localhost:3000, draw an AOI over Punjab, click "Run Analysis".

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `docker: Error response from daemon: could not select device driver "nvidia"` | Run `sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker` |
| `CUDA out of memory` | Reduce `batch_size` in `configs/train/mae_pretrain.yaml` to 8, add `--trainer.accumulate_grad_batches=8` |
| `rasterio` GDAL errors | `pip install --upgrade rasterio` or ensure `GDAL_DATA` env var is set |
| MinIO connection refused | Run `make up`, wait 30s, check `docker compose ps` |
| Port 3000 already in use | `npx kill-port 3000` or change `--port` in `apps/web/package.json` |
| WSL2 GPU not visible | Ensure Docker Desktop WSL integration is enabled for Ubuntu-24.04 |

---

## Hardware expectations

| Stage | Time (RTX 2070 Super) | VRAM |
|-------|----------------------|------|
| MAE pretrain 200 epochs | 4–5 days | 6.5 GB |
| U-TAE fine-tune 60 epochs | 12–18 hours | 7 GB |
| Yield head 30 epochs | ~2 hours | <1 GB |
| ONNX FP16 inference | 35–50 ms/tile | 2 GB |

Tips:
- Keep other GPU processes closed during training
- Use `nvidia-smi dmon -s u` to monitor GPU utilisation live
- If VRAM spikes: set `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256` in `.env`
