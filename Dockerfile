# FarmPulse cow simulator: FastAPI + the notebook's RL agents, CPU only.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FARMPULSE_MODEL_DIR=/app/models \
    FARMPULSE_DATA_DIR=/app/data

WORKDIR /app

# CPU-only PyTorch keeps the image small (~1 GB instead of ~5 GB with CUDA).
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY farmpulse ./farmpulse
COPY app ./app

# Train the agents at build time so the container starts instantly.
# Override with: docker build --build-arg TRAIN_STEPS=150000 --build-arg TRAIN_SEEDS=3 .
# To train on the real INRAE data, put the four CSVs in data/inrae_main/ and build with
# --build-arg DATA_SOURCE=inrae (see README).
ARG TRAIN_STEPS=40000
ARG TRAIN_SEEDS=1
ARG DATA_SOURCE=auto
COPY data ./data
RUN FARMPULSE_DATA=${DATA_SOURCE} python -m farmpulse.train --steps ${TRAIN_STEPS} --seeds ${TRAIN_SEEDS}

RUN useradd --create-home farmpulse && chown -R farmpulse /app
USER farmpulse

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health')" || exit 1
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
