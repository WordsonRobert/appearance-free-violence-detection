#!/usr/bin/env bash
set -euo pipefail
export UV_HTTP_TIMEOUT=600 UV_CONCURRENT_DOWNLOADS=2
rm -rf ~/venvs/gatv; uv venv ~/venvs/gatv --python 3.11 --seed
source ~/venvs/gatv/bin/activate
uv pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.5.1 torchvision==0.20.1
uv pip install torch_geometric==2.6.1 numpy==1.26.4 pandas pyarrow scipy scikit-learn statsmodels \
  lightgbm pingouin baycomp autorank crepes hydra-core omegaconf pytest ruff pyyaml tqdm \
  opencv-python-headless imagehash pillow matplotlib pyrage
echo ENV_DONE
