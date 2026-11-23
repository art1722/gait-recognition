FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app

WORKDIR /app

COPY requirements.txt requirements-api.txt ./
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.6" \
    && pip install -r requirements.txt -r requirements-api.txt

COPY pyproject.toml ./
COPY gaitrec ./gaitrec
COPY apps ./apps
COPY configs ./configs

EXPOSE 8000 8501

CMD ["python", "-m", "gaitrec.api", "--config", "configs/api/docker.yaml", "--host", "0.0.0.0", "--port", "8000"]
