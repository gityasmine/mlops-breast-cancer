# Image d'entraînement : python -m bc.train / bc.optimize (sans ZenML ni DVC, données montées en volume).
FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir scikit-learn==1.9.1 pandas==2.3.3 numpy matplotlib pyyaml mlflow==2.22.4 optuna==4.9.0
COPY pyproject.toml params.yaml ./
COPY src ./src
RUN pip install --no-cache-dir --no-deps -e .
ENTRYPOINT ["python", "-m"]
CMD ["bc.train", "--run-name", "docker_train"]
