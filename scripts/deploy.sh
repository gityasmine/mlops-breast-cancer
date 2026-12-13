#!/usr/bin/env bash
# Déploie une version du Model Registry MLflow (ou fait un rollback) :
#   bash scripts/deploy.sh 2     # v1 -> v2
#   bash scripts/deploy.sh 1     # rollback
# 1) l'alias @production passe sur la version demandée (le Registry garde l'historique)
# 2) le backend redémarre et recharge models:/breast-cancer-classifier@production
# 3) contrôle : la gateway répond avec le run MLflow de cette version.
set -euo pipefail
cd "$(dirname "$0")/.."
VERSION="${1:?usage: deploy.sh <version du registry>}"
export MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-http://localhost:5001}"
PY="${PYTHON:-.venv/bin/python}"

EXPECTED_RUN=$("$PY" - "$VERSION" <<'PY'
import sys
from mlflow import MlflowClient
c = MlflowClient(); name = "breast-cancer-classifier"; v = sys.argv[1]
try:
    prev = c.get_model_version_by_alias(name, "production").version
except Exception:
    prev = "aucune"
c.set_registered_model_alias(name, "production", v)
mv = c.get_model_version(name, v)
print(f"alias @production : version {prev} -> {v}", file=sys.stderr)
print(mv.run_id)
PY
)
T0=$(date +%s)
docker compose restart model-backend >/dev/null
for i in $(seq 1 60); do
  [ "$(docker inspect -f '{{.State.Health.Status}}' bc-model-backend)" = "healthy" ] && break
  sleep 2
done
SERVED=$(curl -sf http://localhost:8000/model | "$PY" -c "import sys,json;print(json.load(sys.stdin)['run_id'])")
echo "backend prêt en $(( $(date +%s) - T0 )) s ; run servi : $SERVED"
[ "$SERVED" = "$EXPECTED_RUN" ] || { echo "ÉCHEC : run attendu $EXPECTED_RUN" >&2; exit 1; }
echo "OK : version $VERSION en production"
