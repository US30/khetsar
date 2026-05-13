.PHONY: help install dev-install lint typecheck test smoke-train ingest \
        train-mae train-seg export-onnx bench up down logs db-migrate \
        mlflow-ui k3s-apply

PYTHON  := python
PYTEST  := pytest
RUFF    := ruff
MYPY    := mypy
DVC     := dvc
DOCKER  := docker
COMPOSE := docker compose -f docker-compose.yml

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-22s\033[0m %s\n", $$1, $$2}'

# ── Environment ──────────────────────────────────────────────────────────────
install: ## Install production deps
	pip install -e .

dev-install: ## Install dev deps + pre-commit hooks
	pip install -e ".[dev]"
	pre-commit install

# ── Code quality ─────────────────────────────────────────────────────────────
lint: ## Run ruff linter + formatter check
	$(RUFF) check ml/ services/ apps/ tests/
	$(RUFF) format --check ml/ services/ apps/ tests/

lint-fix: ## Auto-fix lint issues
	$(RUFF) check --fix ml/ services/ apps/ tests/
	$(RUFF) format ml/ services/ apps/ tests/

typecheck: ## Run mypy
	$(MYPY) ml/ services/ apps/

# ── Tests ─────────────────────────────────────────────────────────────────────
test: ## Run full test suite
	$(PYTEST) tests/ -v

smoke: ## Run CI smoke-test (100-tile fixture, 1 epoch each)
	$(PYTEST) tests/integration/test_smoke_train.py -v -s

# ── Data ──────────────────────────────────────────────────────────────────────
ingest: ## Fetch Sentinel-1/2 tiles for configured AOIs
	$(PYTHON) -m services.ingestion.cli fetch --config configs/data/aoi_india.yaml

dvc-repro: ## Reproduce full DVC pipeline
	$(DVC) repro

# ── Training ──────────────────────────────────────────────────────────────────
train-mae: ## Pretrain MAE on unlabeled tiles
	$(PYTHON) -m ml.train.cli fit \
		--config configs/train/mae_pretrain.yaml \
		--trainer.devices=1

train-seg: ## Fine-tune U-TAE segmentation
	$(PYTHON) -m ml.train.cli fit \
		--config configs/train/seg_finetune.yaml \
		--trainer.devices=1

train-yield: ## Train yield regression ensemble
	$(PYTHON) -m ml.train.cli fit \
		--config configs/train/yield_head.yaml

ablate: ## Run all ablation experiments
	$(PYTHON) scripts/run_ablations.py

# ── Export & benchmark ────────────────────────────────────────────────────────
export-onnx: ## Export best seg model to ONNX + TensorRT
	$(PYTHON) -m ml.export.export_onnx --run-id $(RUN_ID)

bench: ## Latency benchmark across pytorch/onnx/trt
	$(PYTHON) -m ml.export.bench --tile tests/fixtures/sample_tile.tif

# ── Services ──────────────────────────────────────────────────────────────────
up: ## Start full dev stack
	$(COMPOSE) up -d
	@echo "MinIO:    http://localhost:9001"
	@echo "MLflow:   http://localhost:5000"
	@echo "Grafana:  http://localhost:3001"
	@echo "API:      http://localhost:8000/docs"

down: ## Stop dev stack
	$(COMPOSE) down

logs: ## Follow all service logs
	$(COMPOSE) logs -f

db-migrate: ## Run Alembic migrations
	alembic upgrade head

mlflow-ui: ## Open MLflow UI
	open http://localhost:5000

# ── K8s ───────────────────────────────────────────────────────────────────────
k3s-apply: ## Apply Helm chart to k3s
	helm upgrade --install khetsar ./infra/helm \
		--namespace khetsar --create-namespace \
		--values infra/helm/values.yaml
