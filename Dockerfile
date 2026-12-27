# Build an x86_64 Linux image for the tested Prophet wheel and both batch platforms.
FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 MPLCONFIGDIR=/tmp/matplotlib HOME=/home/batch \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    BATCH_OUTPUT_DIR=/tmp/walmart-reports

WORKDIR /app
RUN apt-get update && apt-get install --no-install-recommends -y libgomp1 libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt requirements-cloud.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt -r requirements-cloud.txt
COPY src/ ./src/
# Only the public historical dataset and its metadata; no generated results or secrets.
COPY data/train.csv data/stores.csv data/features.csv ./data/
RUN groupadd --gid 10001 batch && useradd --uid 10001 --gid 10001 --create-home batch \
    && mkdir -p /tmp/walmart-reports && chown batch:batch /tmp/walmart-reports
USER 10001:10001

ENTRYPOINT ["python", "-m", "src.batch"]
