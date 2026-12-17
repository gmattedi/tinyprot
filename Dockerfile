# Lean GPU training & evaluation image for linux/amd64 workers (~3.5-4 GB).
# Avoids 15+ GB CUDA-devel base images by installing jax[cuda12] wheels via uv.
FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.11.24 /uv /uvx /usr/local/bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    LD_LIBRARY_PATH="/usr/local/nvidia/lib:/usr/local/nvidia/lib64" \
    XLA_PYTHON_CLIENT_MEM_FRACTION=0.90 \
    JAX_COMPILATION_CACHE_DIR=/tmp/jax_cache \
    PATH="/app/.venv/bin:/usr/local/nvidia/bin:$PATH"

WORKDIR /app

# Layer 1 (cached dependencies): resolve & install CUDA 12 JAX + eval extras.
COPY pyproject.toml README.md LICENSE ./
RUN uv sync --no-cache --no-dev --extra cuda12 --extra eval --no-install-project

# Layer 2 (project source & container entrypoint).
COPY src/ ./src/
COPY deploy/entrypoint.py /usr/local/bin/tinyprot-entrypoint
RUN chmod +x /usr/local/bin/tinyprot-entrypoint \
    && uv sync --no-cache --no-dev --extra cuda12 --extra eval

ENTRYPOINT ["/usr/local/bin/tinyprot-entrypoint"]
CMD ["tinyprot-train", "--help"]
