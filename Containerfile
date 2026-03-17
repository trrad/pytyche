FROM python:3.12-slim

LABEL description="Pytyche analytics runtime (PyMC/Marimo)"

ENV PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

# Native deps for scientific Python stack + postgres connectivity.
RUN apt-get update -qq && \
    apt-get install -y -qq --no-install-recommends \
      gcc g++ python3-dev libpq-dev libopenblas-dev && \
    rm -rf /var/lib/apt/lists/*

# GPU_EXTRAS: empty for CPU-only, "gpu" for jax[cuda12], "gpu13" for jax[cuda13].
ARG GPU_EXTRAS=""

WORKDIR /tmp/pytyche-build
COPY pyproject.toml ./
COPY src ./src
RUN pip install --upgrade pip && \
    pip install ".[dev]" && \
    if [ -n "${GPU_EXTRAS}" ]; then pip install ".[${GPU_EXTRAS}]"; fi

WORKDIR /workspace/pytyche

# Compose overrides this, but keep a sensible default for direct runs.
CMD ["bash", "-lc", "pytyche-db-init && exec marimo edit notebooks/ --host 0.0.0.0 --port 2718 --no-token"]
