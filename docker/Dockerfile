FROM python:3.12-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1

# Minimal system utilities + R runtime for bioinformatics capsules
RUN apt-get update && apt-get install -y --no-install-recommends \
    bash \
    build-essential \
    ca-certificates \
    curl \
    file \
    git \
    jq \
    r-base-core \
    ripgrep \
    unzip \
    && rm -rf /var/lib/apt/lists/*

# Install uv for fast Python dependency management inside the container
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# Core scientific Python packages commonly needed across BixBench capsules
RUN uv pip install --system --no-cache \
    biopython \
    numpy \
    openpyxl \
    pandas \
    scikit-learn \
    scipy \
    statsmodels

WORKDIR /workspace
