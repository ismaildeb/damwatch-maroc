# Airflow + un environnement Python séparé pour le code DamWatch (pandas 3, SQLAlchemy 2...),
# appelé par les tâches @task.external_python : pas de conflit avec les contraintes d'Airflow.
FROM apache/airflow:2.10.5-python3.11

USER root
COPY docker/requirements.txt /tmp/requirements.txt
RUN python -m venv /opt/damwatch-venv \
 && PIP_USER=false /opt/damwatch-venv/bin/pip install --no-cache-dir -r /tmp/requirements.txt \
 && chown -R airflow: /opt/damwatch-venv
USER airflow
ENV DAMWATCH_PYTHON=/opt/damwatch-venv/bin/python
