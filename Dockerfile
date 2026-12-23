# Image d'exécution de DamWatch : API FastAPI et dashboard Streamlit (le code est monté, pas copié, en dev).
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/opt/project/src
COPY docker/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt && useradd --create-home damwatch
# libexpat : requise par les roues rasterio/GDAL, absente des images slim récentes
RUN apt-get update && apt-get install -y --no-install-recommends libexpat1 && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/project
COPY --chown=damwatch configs ./configs
COPY --chown=damwatch src ./src
COPY --chown=damwatch dashboard ./dashboard
COPY --chown=damwatch .streamlit ./.streamlit
USER damwatch

EXPOSE 8000 8501
CMD ["uvicorn", "damwatch.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
