# Environments and locks (which file is used where)

| Where | File | Notes |
|---|---|---|
| Laptop (training, extraction, all analyses) | `env/laptop.lock` (+ `env/setup_laptop_env.sh`) | venv `~/venvs/gatv`, Python 3.11, torch 2.5.1+cu124; every run records the env hash |
| Colab workers | `env/colab-requirements.txt` | installed by `colab/bootstrap.py` into `/content/venv` (uv) |
| Colab VLM jobs | `env/colab-vlm-requirements.txt` | pinned transformers/accelerate/tokenizers, installed `--no-deps` into `/content/vlmenv` (D-044) |
| GitHub CI | `env/ci-requirements.txt` | lint + ledger verification + unit tests (data-dependent tests skip) |
| Reviewer image (CPU) / reviewer Colab | `env/release-requirements.txt` + `docker/Dockerfile` | fully pinned; torch 2.5.1 / torchvision 0.20.1 from the PyTorch CPU index, torch-geometric 2.6.1; base `python:3.11-slim` pinned by digest |
| Retrain image (GPU) | `env/release-requirements.txt` + `docker/Dockerfile.gpu` | same pins, CUDA 12.4 torch wheels; base `nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04` pinned by digest |

Images are built by `.github/workflows/docker.yml` (manual dispatch or `v*` tags) and pushed to GHCR as private packages
(`ghcr.io/<owner>/gat-violence-cpu|gpu:<git sha>`); the build context excludes data/caches/runs/sealed/scratch/release
(`.dockerignore`) — the release bundle is mounted at run time.
