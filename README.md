# Mini-projet MLOps : aide au diagnostic du cancer du sein

**Yasmine JAOU** - FIA5 - année universitaire 2026-2027 - MLOps (Ing. Mohamed Hedi DJEMAA)

Ce projet met en place un workflow MLOps de bout en bout sur un cas simple de classification binaire : à partir de 30 mesures de noyaux cellulaires, la tumeur est-elle **bénigne ou maligne** ? La chaîne couvre tout le cahier des charges :
- **Git** : branches `main`/`dev`, tags `v1`/`v2` ;
- **Docker Compose** ;
- **DVC**, avec un remote MinIO ;
- **MLflow** : tracking et Model Registry ;
- **ZenML** : pipeline data → train → eval → export ;
- **Optuna** ;
- **GitHub Actions** : CI et CT ;
- **API d'inférence**, avec mise à jour v1 → v2 et rollback ;
- en bonus : **monitoring Prometheus** et retrain planifié.

> Projet pédagogique : le modèle n'a aucune valeur médicale.

| | |
|---|---|
| Données | [UCI Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) : 569 patientes, 30 variables, 212 tumeurs malignes. Copie embarquée dans scikit-learn. |
| Métrique principale | **Rappel de la classe « maligne »**. Un cancer non détecté (faux négatif) est l'erreur la plus grave. |
| Garde-fou | **Précision ≥ 0,95**, sinon « tout est malin » obtiendrait un rappel parfait. Un modèle qui ne respecte pas ce seuil n'est pas enregistré. |
| Protocole | Split stratifié 80/20 (seed 42). Les modèles sont **choisis en validation croisée 5 folds sur le train**. Le **test** (114 patientes, dont 42 malignes) ne sert qu'à la confirmation finale. |

## Résultats

| Run (pipeline ZenML) | Modèle | Seuil | Rappel CV | Précision CV | **Rappel test** | Précision test | Malignes manquées (test) |
|---|---|---|---|---|---|---|---|
| **baseline → v1** | régression logistique C=1 | 0,50 | 0,953 | 0,976 | **0,929** | 0,975 | 3 / 42 |
| logreg_C0.1 | logreg C=0,1 | 0,50 | 0,935 | 0,968 | 0,952 | 1,000 | 2 |
| logreg_C10 | logreg C=10 | 0,50 | 0,941 | 0,970 | 0,952 | 0,976 | 2 |
| logreg_balanced | logreg, classes pondérées | 0,50 | 0,959 | 0,964 | 0,952 | 0,976 | 2 |
| logreg_seuil_precision | logreg, seuil ajusté | 0,30 | 0,976 | 0,954 | 0,976 | 0,976 | 1 |
| rf_default | random forest 200 arbres | 0,50 | 0,935 | 0,958 | 0,905 | 1,000 | 4 |
| **optuna_best → v2** | logreg pondérée, C=0,63 | 0,40 | **0,976** | 0,954 | **0,976** | 0,976 | **1 / 42** |

![Tumeurs malignes manquées par run](docs/figures/faux_negatifs_par_run.png)

**À retenir :**
- **Le levier principal est le seuil de décision, pas l'algorithme.** Abaisser le seuil, en respectant le garde-fou de précision, fait passer le rappel en validation croisée de 0,953 à 0,976.
- **La forêt aléatoire n'apporte rien ici.** Sur 20 trials, Optuna en a exploré 6 (meilleur rappel CV : 0,959), puis s'est concentré sur la régression logistique.
- **La v2 est le meilleur trial Optuna**, choisi en validation croisée. Sur le test, elle ne manque plus qu'**une tumeur maligne sur 42, contre 3 pour la v1**, avec toujours un seul faux positif.
- **Limite :** avec 42 cas malins, un faux négatif représente 2,4 points de rappel. Les écarts entre variations restent donc fragiles.

## Architecture

```
                    Git (main/dev, tags v1 v2)  ──►  GitHub Actions : lint + tests ─► build ─► ghcr.io (3 images)
                                                                   CT hebdo : entraînement "smoke"
 sklearn ─► dvc repro (get_data ─► split) ─► dvc push ─► MinIO s3://dvc-breast-cancer
                     │
                     ▼
   ZenML pipeline  load_data ─► train_model ─► evaluate_model ─► export_model
   (stack bc_stack)   │ dvc pull     │ run MLflow     │ métriques test     │ Model Registry MLflow
                      │              │ (params, CV,   │ + figures          │ breast-cancer-classifier v1, v2
                      ▼              ▼  modèle pyfunc)▼                    ▼
              artefacts ZenML ─► MinIO s3://zenml-artifacts      alias @production ─► version servie
                                                                         │
 client ──► gateway :8000 (FastAPI, contrat stable) ──► model-backend (mlflow models serve @production)
                │ /metrics
                ▼
           Prometheus :9090
```

| Service (docker compose) | Port | Rôle |
|---|---|---|
| `minio` (+ `minio-init`) | 9000 / 9001 | Stockage S3 : remote DVC, artefacts MLflow, artefacts ZenML |
| `mlflow` | 5001 | Tracking et Model Registry (SQLite, artefacts dans MinIO) |
| `zenml-server` + `zenml-db` | 8081 | Métadonnées des pipelines (MySQL) |
| `model-backend` | interne | `mlflow models serve models:/breast-cancer-classifier@production` |
| `gateway` | 8000 | API publique, voir le contrat ci-dessous |
| `prometheus` | 9090 | Collecte les métriques de la gateway |
| `trainer` (profil `train`) | - | Image d'entraînement : `docker compose run --rm trainer` |

## Exécution pas à pas

Pré-requis :
- Docker (testé avec OrbStack) ;
- Python 3.11 ;
- `uv`, ou `pip`.

```bash
# 0) Environnement
cp .env.example .env                       # puis choisir ZENML_ADMIN_PASSWORD
uv venv -p 3.11 .venv && source .venv/bin/activate
uv pip install -r requirements-dev.txt && uv pip install -e .
zenml integration install s3 mlflow -y --uv

# 1) Infrastructure
docker compose up -d minio minio-init mlflow zenml-db zenml-server
bash scripts/setup_zenml.sh                # activation du serveur, clé d'API, stack bc_stack

# 2) Données versionnées (DVC)
# identifiants MinIO de développement, ceux de docker-compose.yml
dvc remote modify --local minio access_key_id minio
dvc remote modify --local minio secret_access_key minio12345
dvc pull                                   # ou : dvc repro && dvc push

# 3) Entraînement : pipelines ZenML suivis dans MLflow
export MLFLOW_TRACKING_URI=http://localhost:5001
python -m bc.pipelines.run baseline        # v1 -> Model Registry version 1
python -m bc.pipelines.run grid            # 5 variations
python -m bc.optimize --n-trials 20        # étude Optuna -> reports/optuna/best_params.json
python -m bc.pipelines.run optuna_best     # v2 -> Model Registry version 2

# 4) Serving
python -c "from mlflow import MlflowClient; MlflowClient().set_registered_model_alias('breast-cancer-classifier','production','1')"
docker compose up -d                       # backend + gateway + prometheus
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d @samples/patients.json

# 5) Mise à jour et rollback
bash scripts/deploy.sh 2                   # v1 -> v2
bash scripts/deploy.sh 1                   # rollback

# Qualité
ruff check . && pytest -q
```

**Interfaces :**
- MLflow : http://localhost:5001
- ZenML : http://localhost:8081
- MinIO : http://localhost:9001
- Swagger de l'API : http://localhost:8000/docs
- Prometheus : http://localhost:9090

## Contrat de l'API (stable, indépendant du backend)

| Route | Description |
|---|---|
| `POST /predict` | `{"patients": [{<30 mesures>}, …]}`, de 1 à 100 patientes, mesures nommées et finies (sinon 422). Réponse : `{"model": {family, run_id, decision_threshold}, "predictions": [{diagnosis, probability_malignant, malignant}], latency_ms}` |
| `GET /health` | État de la gateway **et** du backend (503 si le backend est indisponible) |
| `GET /model` | Modèle servi : famille, run MLflow, seuil |
| `GET /schema` | Les 30 variables attendues, avec un exemple |
| `GET /metrics` | Métriques Prometheus |

- **Le client ne connaît que la gateway.** Seule la classe `MlflowBackend` (`serving/gateway/app/main.py`) connaît le backend : passer à BentoML, KServe ou TorchServe ne change pas le contrat.
- **Erreurs du backend :**
  - 503 s'il est injoignable, 502 s'il renvoie une erreur ;
  - **aucun détail interne** n'est renvoyé au client ;
  - les détails sont écrits dans les logs.

## Mise à jour v1 → v2 et rollback

- **Déployer, c'est déplacer l'alias `@production` du Model Registry.** `scripts/deploy.sh <version>` :
  1. déplace l'alias ;
  2. redémarre le backend, qui recharge `models:/…@production` ;
  3. **vérifie que la gateway sert bien le run MLflow de cette version**.
- **Le rollback utilise la même commande**, avec la version précédente. Le Registry garde l'historique de toutes les versions.
- **Démonstration sur 4 patientes du test** (`docs/captures/05_deploiement_v1_v2_rollback.txt`). Les patientes #87 et #112 ont une tumeur maligne :
  - **v1** les déclare bénignes, avec P(malin) = 0,315 et 0,492 pour un seuil de 0,50 ;
  - **v2** les détecte, avec 0,539 et 0,553 pour un seuil de 0,40 ;
  - **après le rollback**, les deux erreurs réapparaissent.
- **Limite mesurée :** le redémarrage du backend coûte environ 20 s, avec des **503 visibles côté client** (voir aussi le graphe Prometheus). L'amélioration naturelle serait un déploiement blue/green : deux backends, et la gateway qui bascule une fois le nouveau backend sain. Le TP7 a montré la variante « à chaud » avec TorchServe.

## Traçabilité

Chaque modèle enregistré relie quatre éléments :
- **version Git** : tag `git_commit`, suffixé `-dirty` si le code n'était pas commité ;
- **version des données** : md5 de `dvc.lock`, vérifié par le step `load_data` ;
- **run MLflow** : paramètres, métriques CV et test, figures, modèle pyfunc avec signature ;
- **run ZenML** : tag `zenml_run`, artefacts dans MinIO.

| Version du Registry | Run ZenML | Commit | Données (`train.csv` md5) | Tag Git du dépôt |
|---|---|---|---|---|
| 1 | `baseline_20261213_164349` | `499986b` | `857b185b…` | `v1` |
| 2 | `optuna_best_trial11_20261213_164833` | `6647a32` | `857b185b…` | `v2` |

## CI/CD/CT (GitHub Actions)

Le cahier des charges cite GitLab CI. Le projet étant sur GitHub, j'utilise **GitHub Actions** pour les mêmes fonctions.

- **`ci.yml`** (push sur `main`/`dev`, tags `v*`, pull requests) :
  - `ruff` et `pytest` : 14 tests sur les données, le modèle et le contrat de l'API (avec backend simulé) ;
  - puis **build et push** des images `bc-gateway`, `bc-model-backend` et `bc-trainer` sur **ghcr.io**, taguées par branche, par tag Git (`v1`, `v2`) et par sha.
- **`ct.yml`** (chaque lundi, ou à la main) : **run « smoke »** d'entraînement sur 30 % du train, avec contrôle qualité (AUC ≥ 0,95 et rappel ≥ 0,85) et modèle archivé.

## Captures (`docs/captures/`)

| Livrable | Fichiers |
|---|---|
| DVC push/pull | `01_dvc_push_pull.txt` : suppression des données et du cache, `dvc pull`, mêmes md5 que `dvc.lock` |
| MLflow, liste et comparaison | `mlflow_liste_runs.jpg`, `mlflow_comparaison_parallel.jpg`, `mlflow_comparaison_metriques.png`, `mlflow_model_registry.jpg`, `02_mlflow_runs.txt` |
| ZenML, pipeline et runs | `zenml_dag_v2.jpg`, `zenml_liste_runs.jpg`, `03_zenml_runs.txt` |
| Optuna | `04_optuna.txt`, `reports/optuna/*.png` |
| Déploiement v1 → v2 → rollback | `05_deploiement_v1_v2_rollback.txt` |
| Monitoring (bonus) | `06_monitoring.txt`, `prometheus_requetes_predict.jpg` |

## Structure

```
src/bc/
  data.py            get_data / split (étapes de dvc.yaml)
  model.py           familles de modèles, probabilités hors-fold, seuil sous garde-fou, métriques
  serving_model.py   modèle MLflow pyfunc servi (estimateur + seuil + métadonnées)
  train.py           entraînement et log MLflow (CLI, utilisé par ZenML et la CT)
  optimize.py        étude Optuna
  pipelines/         steps, pipeline et lanceur ZenML
serving/gateway/     API FastAPI (contrat stable, métriques Prometheus)
serving/backend/     image mlflow models serve
docker/mlflow/       image du serveur MLflow
monitoring/          configuration Prometheus
scripts/             setup_zenml.sh, deploy.sh
tests/               pytest
samples/             patientes de démonstration (jeu de test)
models/exports/      fiche JSON de chaque exécution du pipeline
reports/optuna/      essais, meilleur trial, graphiques
params.yaml dvc.yaml dvc.lock docker-compose.yml Dockerfile .github/workflows/
```
