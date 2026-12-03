# FarmPulse AI: deciding which sick cows to check first, with reinforcement learning.
# CPU only. The image ships the code, the trained weights, the test data and the README;
# running it loads the saved agents and evaluates them on the held-out farm. No training.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    FARMPULSE_MODEL_DIR=/app/models \
    FARMPULSE_DATA_DIR=/app/data

WORKDIR /app

# Pinned versions. CPU-only PyTorch wheel (no CUDA, ~200 MB instead of several GB).
RUN pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY farmpulse ./farmpulse
COPY app ./app
COPY models ./models
COPY tests ./tests
COPY notebooks ./notebooks
COPY data ./data
COPY README.md SUBMISSION.md pytest.ini requirements.in docker-entrypoint.sh ./

RUN chmod +x docker-entrypoint.sh \
    && useradd --create-home farmpulse \
    && mkdir -p /app/results \
    && chown -R farmpulse /app
USER farmpulse

EXPOSE 8000
ENTRYPOINT ["./docker-entrypoint.sh"]
# Default: evaluate the saved agents on held-out farm 4 and print the numbers, then serve the
# cow simulator on port 8000. Other commands: evaluate | serve | test | train | bash
CMD ["demo"]
