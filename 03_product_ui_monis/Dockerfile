# Build from repository root: docker build -f 03_product_ui_monis/Dockerfile .
FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=7860 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt && useradd --uid 1000 --create-home appuser
COPY --chown=appuser:appuser src/ /app/src/
COPY --chown=appuser:appuser models/ /app/models/
COPY --chown=appuser:appuser data/taxi_zones.geojson /app/data/taxi_zones.geojson
COPY --chown=appuser:appuser data/zones.csv /app/data/zones.csv
COPY --chown=appuser:appuser 03_product_ui_monis/ /app/03_product_ui_monis/
USER appuser
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/_dash-layout', timeout=4)"
CMD ["gunicorn", "--chdir", "03_product_ui_monis", "--bind", "0.0.0.0:7860", "--workers", "1", "--threads", "4", "--timeout", "120", "app:server"]
