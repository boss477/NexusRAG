# NexusRAG API image. Optional model extras stay out by default; add them with
#   docker build --build-arg EXTRAS="qdrant,langsmith" .
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
ARG EXTRAS=qdrant

WORKDIR /app
RUN useradd --create-home --uid 10001 nexus

COPY pyproject.toml README.md LICENSE ./
COPY app ./app
RUN pip install ".[${EXTRAS}]"

USER nexus
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status == 200 else 1)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
