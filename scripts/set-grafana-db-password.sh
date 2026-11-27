#!/usr/bin/env bash
set -euo pipefail

if [[ ! -v GRAFANA_DB_PASSWORD && -f .env ]]; then
  GRAFANA_DB_PASSWORD=$(sed -n 's/^GRAFANA_DB_PASSWORD=//p' .env | tail -n 1)
fi

if [[ -z ${GRAFANA_DB_PASSWORD:-} ]]; then
  if [[ ${1:-} == --required ]]; then
    echo "GRAFANA_DB_PASSWORD is required" >&2
    exit 1
  fi
  echo "GRAFANA_DB_PASSWORD is unset; skipping Grafana role login setup."
  exit 0
fi

if [[ $GRAFANA_DB_PASSWORD == *$'\n'* || $GRAFANA_DB_PASSWORD == *$'\r'* ]]; then
  echo "GRAFANA_DB_PASSWORD must be a single line" >&2
  exit 1
fi

password=${GRAFANA_DB_PASSWORD//\\/\\\\}
password=${password//\'/\\\'}
{
  printf "\\\\set pw '%s'\n" "$password"
  printf "ALTER ROLE veille_grafana LOGIN PASSWORD :'pw';\n"
} | docker compose exec -T postgres sh -c \
  'psql -X -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB"'
