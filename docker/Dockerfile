# Reviewer image (CPU): rebuild every table/figure from the released predictions (`make results`) and run the tests.
# Base pinned by digest (looked up 2026-12-27 via the Docker Hub registry API for library/python:3.11-slim).
FROM python:3.11-slim@sha256:460ebf263e489b10d56154d7e3f4380623a3dbbb28c1c71d49a0a9766864801d

ENV PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONPATH=/work/src \
    MPLBACKEND=Agg OMP_NUM_THREADS=2

RUN apt-get update && apt-get install -y --no-install-recommends make git libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY env/release-requirements.txt /tmp/release-requirements.txt
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1 torchvision==0.20.1 \
    && pip install -r /tmp/release-requirements.txt \
    && pip install torch-geometric==2.6.1

WORKDIR /work
COPY . /work
# default: verify the ledger and rebuild results (needs the release bundle unpacked into /work, see README)
CMD ["make", "results"]
