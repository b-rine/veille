#!/usr/bin/env bash
set +x
set -euo pipefail

if ! credentials=$(docker compose config --format json 2>/dev/null | python3 -I -c '
import json
import re
import sys

try:
    services = json.load(sys.stdin)["services"]
except (ValueError, KeyError):
    sys.exit(1)
admin = services.get("grafana-tabular", {}).get("environment", {})
gateway = services.get("gateway", {}).get("environment", {})
password = admin.get("GF_SECURITY_ADMIN_PASSWORD")
token = gateway.get("GRAFANA_PUBLIC_TOKEN")
if not password or not token or not re.fullmatch(r"[0-9a-fA-F]{32}", token):
    sys.exit(1)
# Escape the password for a double-quoted curl config value.
print(password.replace("\\", "\\\\").replace("\"", "\\\"").replace("\r", "\\r").replace("\n", "\\n"))
print(token)
'); then
  echo "Compose must resolve a Grafana admin password and a 32-character hex GRAFANA_PUBLIC_TOKEN." >&2
  exit 1
fi
admin_password=${credentials%$'\n'*}
token=${credentials##*$'\n'}

grafana=$(docker compose ps -q grafana-tabular)
project=$(docker inspect --format '{{index .Config.Labels "com.docker.compose.project"}}' "$grafana")
curl_container=(
  docker run --rm -i --cpus 0.025 --memory 64m --network "${project}_default"
  curlimages/curl:8.22.0 --silent --show-error --fail
)
base=http://grafana-tabular:3000

# A fresh grafana_data volume runs disk-bound migrations: about 4 minutes at 0.1 CPU here.
deadline=$((SECONDS + 1200))
while :; do
  if status=$("${curl_container[@]}" --max-time 5 --output /dev/null \
    --write-out '%{http_code}' "$base/api/health" 2>/dev/null) && [[ $status == 200 ]]; then
    break
  fi
  if (( SECONDS >= deadline )); then
    echo "Grafana did not become healthy within 20 minutes" >&2
    exit 1
  fi
  sleep 2
done

api() {
  local data=${1:-}
  shift
  # Only plain GETs are retried, so a write is never applied twice.
  local retry=(--retry 4 --retry-all-errors --retry-delay 5)
  [[ -z $data && ${1:-} != --request ]] || retry=()
  {
    printf 'user = "admin:%s"\n' "$admin_password"
    if [[ -n $data ]]; then
      printf 'header = "Content-Type: application/json"\n'
      printf 'data = "%s"\n' "${data//\"/\\\"}"
    fi
  } | "${curl_container[@]}" --max-time 60 "${retry[@]}" --config - "$@"
}

endpoint=$base/api/dashboards/uid/veille-main/public-dashboards
page=1
while :; do
  response=$(api "" "$base/api/dashboards/public-dashboards?page=$page&perpage=100")
  uid=$(python3 -I -c '
import json
import sys

data = json.load(sys.stdin)
items = data.get("publicDashboards") or []
for dashboard in items:
    if dashboard["dashboardUid"] == "veille-main":
        print(dashboard["uid"])
        break
else:
    if items and data["page"] * data["perPage"] < data["totalCount"]:
        print("next")
' <<< "$response")
  [[ $uid == next ]] || break
  ((page += 1))
done

payload=$(printf '{"isEnabled":true,"annotationsEnabled":true,"timeSelectionEnabled":false,"share":"public","accessToken":"%s"}' "$token")
matches_settings() {
  python3 -I -c '
import json
import sys

actual = json.load(sys.stdin)
with open(3) as desired_input:
    desired = json.load(desired_input)
sys.exit(not all(actual.get(key) == value for key, value in desired.items()))
' 3<<< "$payload"
}

if [[ -z $uid ]]; then
  response=$(api "$payload" --request POST "$endpoint")
else
  response=$(api "" "$endpoint")
  current_token=$(python3 -I -c 'import json, sys; print(json.load(sys.stdin)["accessToken"])' <<< "$response")
  if [[ $current_token != "$token" ]]; then
    # Grafana's update API keeps the original access token.
    api "" --request DELETE "$endpoint/$uid" >/dev/null
    response=$(api "$payload" --request POST "$endpoint")
  elif ! matches_settings <<< "$response"; then
    response=$(api "$payload" --request PATCH "$endpoint/$uid")
  fi
fi

if ! matches_settings <<< "$response"; then
  echo "Grafana did not apply the expected shared dashboard settings" >&2
  exit 1
fi
echo "Shared dashboard is enabled."
