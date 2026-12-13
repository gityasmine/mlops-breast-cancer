# Backend de serving : "mlflow models serve" sur la version du Model Registry désignée par MODEL_URI
# (alias @production). Changer de version = déplacer l'alias puis redémarrer ce conteneur.
FROM python:3.11-slim
# fastapi 0.115 : le scoring server de MLflow 2.22 utilise app.route(), retiré des versions récentes
RUN pip install --no-cache-dir mlflow==2.22.4 scikit-learn==1.9.1 pandas numpy "fastapi==0.115.6" \
 && useradd --create-home serve
USER serve
WORKDIR /home/serve
ENV MODEL_URI=models:/breast-cancer-classifier@production
EXPOSE 8080
# --env-manager local : dépendances déjà dans l'image (mêmes versions qu'à l'entraînement)
CMD ["sh", "-c", "mlflow models serve -m \"$MODEL_URI\" --env-manager local -h 0.0.0.0 -p 8080 --workers 2"]
