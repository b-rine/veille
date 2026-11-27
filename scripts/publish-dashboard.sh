#!/usr/bin/env bash
set -euo pipefail

admin_password=$(sed -n 's/^GF_ADMIN_PASSWORD=//p' .env | tail -n 1)
token=$(sed -n 's/^GRAFANA_PUBLIC_TOKEN=//p' .env | tail -n 1)
if [[ -z $admin_password || ! $token =~ ^[[:xdigit:]]{32}$ ]]; then
  echo "Set GF_ADMIN_PASSWORD and a 32-character hex GRAFANA_PUBLIC_TOKEN in .env" >&2
  exit 1
fi

grafana=$(docker compose ps -q grafana-tabular)
project=$(docker inspect --format '{{index .Config.Labels "com.docker.compose.project"}}' "$grafana")
curl_container=(
  docker run --rm -i --cpus 0.05 --memory 64m --network "${project}_default"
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

# curl's config file uses double-quoted strings with backslash escaping.
admin_password=${admin_password//\\/\\\\}
admin_password=${admin_password//\"/\\\"}
admin_password=${admin_password//$'\r'/\\r}
admin_password=${admin_password//$'\n'/\\n}
api() {
  printf 'user = "admin:%s"\n' "$admin_password" |
    "${curl_container[@]}" --max-time 30 --config - "$@"
}

endpoint=$base/api/dashboards/uid/veille-main/public-dashboards
page=1
while :; do
  response=$(api "$base/api/dashboards/public-dashboards?page=$page&perpage=100")
  uid=$(python3 -c '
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
  python3 -c '
import json
import sys

actual = json.load(sys.stdin)
desired = json.loads(sys.argv[1])
sys.exit(not all(actual.get(key) == value for key, value in desired.items()))
' "$payload"
}

if [[ -z $uid ]]; then
  response=$(api --request POST --json "$payload" "$endpoint")
else
  response=$(api "$endpoint")
  current_token=$(python3 -c 'import json, sys; print(json.load(sys.stdin)["accessToken"])' <<< "$response")
  if [[ $current_token != "$token" ]]; then
    # Grafana's update API keeps the original access token.
    api --request DELETE "$endpoint/$uid" >/dev/null
    response=$(api --request POST --json "$payload" "$endpoint")
  elif ! matches_settings <<< "$response"; then
    response=$(api --request PATCH --json "$payload" "$endpoint/$uid")
  fi
fi

if ! matches_settings <<< "$response"; then
  echo "Grafana did not apply the expected shared dashboard settings" >&2
  exit 1
fi
printf 'Shared dashboard: https://veille.nguyenbrian.dev/public-dashboards/%s\n' "$token"
