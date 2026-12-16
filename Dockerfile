# syntax=docker/dockerfile:1.7
#
# Build arguments have immutable defaults. Release automation may override them
# only with a separately reviewed digest; see docs/CONTAINER.md.
ARG CUDA_RUNTIME_IMAGE=nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04@sha256:ac55d124da4882b497f732d8dfd9a702d5447a5f29d08d56da6f64f0a1eb34bc
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.11.29@sha256:eb2843a1e56fd9e30c7276ce1a52cba86e64c7b385f5e3279a0e08e02dd058fc
ARG PYTHON_VERSION=3.12.13

FROM ${UV_IMAGE} AS uv

FROM ${CUDA_RUNTIME_IMAGE} AS dependencies

ARG PYTHON_VERSION

ENV DEBIAN_FRONTEND=noninteractive \
    UV_CACHE_DIR=/opt/uv-cache \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_PROGRESS=1 \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    UV_PYTHON_INSTALL_DIR=/opt/uv/python \
    UV_PYTHON_PREFERENCE=only-managed

# The final image never contains uv. It is copied only into the builder so the
# environment is reproduced from the committed uv.lock instead of the host venv.
COPY --from=uv /uv /uvx /usr/local/bin/

RUN apt-get update \
    && apt-get install --no-install-recommends -y ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Keep dependency resolution cacheable until application source changes.
COPY pyproject.toml uv.lock .python-version ./
RUN uv python install "${PYTHON_VERSION}" \
    && uv sync --locked --no-dev --no-install-project --python "${PYTHON_VERSION}"

FROM dependencies AS builder

COPY README.md ./
COPY src ./src
RUN uv sync --locked --no-dev --no-editable --python "${PYTHON_VERSION}" \
    && uv pip check --python /app/.venv/bin/python

# This stage copies only the manifest allowlist and performs the full SHA-256
# validation before the assets cross into the final runtime image. `doctor`
# does not load checkpoint tensors and does not require a CUDA device here.
FROM builder AS asset-verifier

RUN install -d -m 0755 /opt/sam3-assets/model
COPY --chmod=0444 models.lock.json /opt/sam3-assets/models.lock.json
COPY --chmod=0444 huggingface_facebook_sam3/sam3.1_multiplex.pt /opt/sam3-assets/model/sam3.1_multiplex.pt
COPY --chmod=0444 huggingface_facebook_sam3/merges.txt /opt/sam3-assets/model/merges.txt
COPY --chmod=0444 huggingface_facebook_sam3/vocab.json /opt/sam3-assets/model/vocab.json
COPY --chmod=0444 huggingface_facebook_sam3/LICENSE /opt/sam3-assets/model/LICENSE
RUN /app/.venv/bin/python -m sam3_api.cli doctor \
    --asset-lock /opt/sam3-assets/models.lock.json \
    --model-directory /opt/sam3-assets/model > /dev/null

FROM ${CUDA_RUNTIME_IMAGE} AS runtime

ARG APP_GID=10001
ARG APP_UID=10001

LABEL org.opencontainers.image.title="sam3-api" \
      org.opencontainers.image.description="Offline native SAM 3.1 GPU API service" \
      org.opencontainers.image.source="https://github.com/facebookresearch/sam3" \
      org.opencontainers.image.revision="a922b94a49a24e442a452361d1cc661bd969d2f4" \
      org.opencontainers.image.licenses="SAM License" \
      io.sam3.model.repository="https://huggingface.co/facebook/sam3.1" \
      io.sam3.model.checkpoint.sha256="0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6"

ENV DEBIAN_FRONTEND=noninteractive \
    HOME=/tmp/sam3-api \
    PATH=/app/.venv/bin:${PATH} \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SAM3_CHECKPOINT_FILENAME=sam3.1_multiplex.pt \
    SAM3_MODEL_DIRECTORY=/app/models \
    SAM3_SERVICE_MODE=image \
    TMPDIR=/tmp/sam3-api \
    XDG_CACHE_HOME=/tmp/sam3-api/cache

# ffmpeg supplies both `ffmpeg` and `ffprobe`, the sole video decoder contract.
RUN install -d --mode=1777 /tmp/sam3-api \
    && apt-get update \
    && apt-get install --no-install-recommends -y ca-certificates ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid "${APP_GID}" sam3 \
    && useradd \
        --uid "${APP_UID}" \
        --gid sam3 \
        --home-dir /tmp/sam3-api \
        --no-create-home \
        --shell /usr/sbin/nologin \
        sam3 \
    && chown sam3:sam3 /tmp/sam3-api \
    && chmod 0700 /tmp/sam3-api

WORKDIR /app

# Keep the managed CPython location stable: the venv's interpreter points here.
COPY --from=builder --chown=0:0 /opt/uv/python /opt/uv/python
COPY --from=builder --chown=0:0 /app/.venv /app/.venv
COPY --from=asset-verifier --chown=0:0 /opt/sam3-assets/models.lock.json /app/models.lock.json
COPY --from=asset-verifier --chown=0:0 /opt/sam3-assets/model/ /app/models/

# COPY preserves the verifier's 0444 file modes. Changing the checkpoint's
# metadata in a later layer can cause a second copy of all 3.5 GB.
RUN python -m sam3_api.cli doctor \
    --asset-lock /app/models.lock.json \
    --model-directory /app/models > /dev/null \
    && chmod 0555 /app/models \
    && chmod 1777 /tmp/sam3-api \
    && python -c "import sam3_api.main; import sam3_api.labeling.server"

# Bind the host dataset here. A host UID may run the worker for write access.
ENV SAM3_WORKSPACE=/data PYTORCH_KERNEL_CACHE_PATH=/tmp/sam3-api

USER sam3:sam3

EXPOSE 8000
STOPSIGNAL SIGTERM

# Docker health is deliberately liveness-only. Deployment readiness must use
# /health/ready so a process that has not loaded/warmed its model is never routed.
HEALTHCHECK --interval=30s --timeout=3s --start-period=10m --retries=3 \
    CMD ["python", "-c", "from urllib.request import urlopen; response = urlopen('http://127.0.0.1:8000/health/live', timeout=2); raise SystemExit(0 if response.status == 200 else 1)"]

# One Uvicorn worker owns one CUDA context and one resident SAM 3 graph.
CMD ["uvicorn", "sam3_api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--proxy-headers"]
