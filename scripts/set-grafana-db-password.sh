#!/usr/bin/env bash
set +x
set -euo pipefail

if ! password_sql=$(docker compose config --format json 2>/dev/null | python3 -I -c '
import json
import sys

try:
    services = json.load(sys.stdin)["services"]
except (ValueError, KeyError):
    sys.exit(1)
env = services.get("grafana-tabular", {}).get("environment", {})
password = env.get("GRAFANA_DB_PASSWORD")
if env.get("GRAFANA_DB_USER") != "veille_grafana" or not password:
    sys.exit(0)
if "\n" in password or "\r" in password:
    sys.exit("GRAFANA_DB_PASSWORD must be a single line")
password = password.replace("\\", "\\\\").replace("\x27", "\\" + "\x27")
print("\\set pw " + "\x27" + password + "\x27")
'); then
  echo "Could not read Grafana database credentials from Compose." >&2
  exit 1
fi

if [[ -z $password_sql ]]; then
  if [[ ${1:-} == --required ]]; then
    echo "Grafana role setup requires GRAFANA_DB_USER=veille_grafana and GRAFANA_DB_PASSWORD." >&2
    exit 1
  fi
  echo "Grafana role credentials are unset or use a different user; skipping login setup."
  exit 0
fi

{
  printf '%s\n' "$password_sql"
  printf "ALTER ROLE veille_grafana LOGIN PASSWORD :'pw';\n"
} | docker compose exec -T postgres sh -c \
  'psql -X -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB"'
