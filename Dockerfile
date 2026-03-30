FROM m.daocloud.io/docker.io/library/python:3.10-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md /build/
COPY src /build/src

RUN python -m pip install --upgrade pip build hatchling \
    && python -m build --wheel --no-isolation \
    && mkdir -p /wheels \
    && cp dist/*.whl /wheels/

FROM m.daocloud.io/docker.io/library/python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

ARG TORCH_VERSION=2.6.0
ARG TORCH_CPU_INDEX_URL=https://download.pytorch.org/whl/cpu

WORKDIR /app

RUN groupadd --gid 10001 appgroup \
    && useradd --uid 10001 --gid appgroup --create-home --shell /usr/sbin/nologin appuser

COPY --from=builder /wheels /wheels
RUN python -m pip install --upgrade pip \
    && pip install --no-cache-dir --index-url ${TORCH_CPU_INDEX_URL} "torch==${TORCH_VERSION}+cpu" \
    && pip install --no-cache-dir /wheels/*.whl \
    && rm -rf /wheels

COPY app /app/app
COPY src /app/src
COPY pyproject.toml README.md /app/

RUN mkdir -p /app/logs /app/.chroma \
    && chown -R appuser:appgroup /app

USER 10001:10001

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD ["python", "-c", "import sys, urllib.request; status=urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=3).getcode(); sys.exit(0 if status == 200 else 1)"]

CMD ["python", "-m", "app.simple_server"]
