FROM python:3.12-slim

# OpenMP runtime for LightGBM
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-serve.txt ./
RUN pip install --no-cache-dir -r requirements-serve.txt

COPY pyproject.toml README.md ./
COPY src ./src
COPY scripts ./scripts
RUN pip install --no-cache-dir --no-deps .

# data/ and models/ are mounted at run time
RUN useradd --create-home app && mkdir -p /app/data /app/models && chown app /app/models
USER app
ENV HOST=0.0.0.0 MODEL_PATH=/app/models/stop_loss.joblib MPLCONFIGDIR=/tmp/matplotlib
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=15s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["python", "scripts/serve.py"]
