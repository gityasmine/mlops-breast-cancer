#!/usr/bin/env bash
# Configuration initiale (une fois) du ZenML Server du docker-compose :
#  0) activation du serveur (compte admin)
#  1) compte de service + clé d'API (stockée dans .env, jamais affichée)
#  2) connexion du client, puis stack : orchestrateur local + artifact store MinIO + tracker MLflow
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; source .env; set +a
URL="http://localhost:${ZENML_PORT:-8081}"

if ! grep -q '^BC_ZENML_API_KEY=' .env; then
  KEY=$(URL="$URL" python - <<'PY'
import json, os, urllib.parse, urllib.request
url = os.environ["URL"]
info = json.load(urllib.request.urlopen(f"{url}/api/v1/info"))
if not info["active"]:  # 1er lancement : activation du serveur = création du compte admin
    body = json.dumps({"server_name": "bc-zenml", "enable_analytics": False, "display_announcements": False,
                       "display_updates": False, "admin_username": "admin",
                       "admin_password": os.environ["ZENML_ADMIN_PASSWORD"]}).encode()
    urllib.request.urlopen(urllib.request.Request(f"{url}/api/v1/activate", body, method="PUT",
                                                  headers={"Content-Type": "application/json"}))
data = urllib.parse.urlencode({"username": "admin", "password": os.environ["ZENML_ADMIN_PASSWORD"]}).encode()
token = json.load(urllib.request.urlopen(f"{url}/api/v1/login", data))["access_token"]
def call(path, body):
    req = urllib.request.Request(f"{url}/api/v1{path}", json.dumps(body).encode(), method="POST",
                                 headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req))
sa = call("/service_accounts", {"name": "bc-cli", "active": True})
print(call(f"/service_accounts/{sa['id']}/api_keys", {"name": "bc-cli-key"})["body"]["key"])
PY
)
  echo "BC_ZENML_API_KEY=$KEY" >> .env
  echo "Clé d'API créée et enregistrée dans .env"
fi
set -a; source .env; set +a
printf '%s\n' "$BC_ZENML_API_KEY" | zenml login "$URL" --api-key >/dev/null
zenml analytics opt-out >/dev/null 2>&1 || true
[ -d .zen ] || zenml init >/dev/null

zenml experiment-tracker register mlflow_tracker --flavor=mlflow \
  --tracking_uri="http://localhost:${MLFLOW_PORT:-5001}" --tracking_token=dummy 2>/dev/null || true
zenml secret create minio_secret --aws_access_key_id=minio --aws_secret_access_key=minio12345 >/dev/null 2>&1 || true
# bc-minio.orb.local (DNS OrbStack = nom du conteneur) : le serveur ZenML (conteneur) réécrit "localhost" en host.docker.internal (cf. TP5)
zenml artifact-store register minio_store --flavor=s3 --path=s3://zenml-artifacts \
  --authentication_secret=minio_secret \
  --client_kwargs='{"endpoint_url": "http://bc-minio.orb.local:9000", "region_name": "us-east-1"}' 2>/dev/null || true
zenml orchestrator register local_orch --flavor=local 2>/dev/null || true
zenml stack register bc_stack -o local_orch -a minio_store -e mlflow_tracker 2>/dev/null || true
zenml stack set bc_stack
zenml stack describe bc_stack
