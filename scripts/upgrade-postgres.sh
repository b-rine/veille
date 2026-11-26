#!/usr/bin/env bash
# One-time migration of veille's database from the Postgres 15 volume to the
# Postgres 19 volume. Run from the repo root on the host that runs the stack,
# after the Postgres 19 change is in place. The 15 volume is only read from.
#
#   scripts/upgrade-postgres.sh [compose args...]          migrate
#   scripts/upgrade-postgres.sh --check [compose args...]  exit 0 = deploy may start, 3 = migrate first
#
# Backups and the completion marker live in $VEILLE_BACKUP_DIR (default
# ~/veille-backups), outside the deploy sync root.
set -euo pipefail

cd "$(dirname "$0")/.."
mode=migrate
if [ "${1:-}" = --check ]; then mode=check; shift; fi
compose=(docker compose "$@")
backup_dir=${VEILLE_BACKUP_DIR:-$HOME/veille-backups}

fail() { echo "upgrade-postgres: $*" >&2; exit 1; }

# The marker must survive deploys: deploy.sh syncs this tree with rsync --delete.
repo_root=$(pwd -P)
backup_lexical=$(realpath -s -m -- "$backup_dir") || fail "cannot resolve ${backup_dir}"
backup_abs=$(realpath -m -- "$backup_dir") || fail "cannot resolve ${backup_dir}"
for path in "$backup_lexical" "$backup_abs"; do
  case "$path/" in
    "$repo_root"/*|"$(pwd -L)"/*) fail "VEILLE_BACKUP_DIR (${backup_dir}) is inside the repository, which deploy.sh syncs with --delete; choose a directory outside it" ;;
  esac
done
backup_dir=$backup_abs

# Resolve the project, both volumes and the target's credentials from Compose's model.
cfg=$("${compose[@]}" config --format json) || fail "docker compose config failed"
resolved=$(python3 -c '
import json, sys
c = json.load(sys.stdin)
v = c.get("volumes", {})
pg = c["services"]["postgres"]
env = pg.get("environment", {})
def name(key, required=True):
    if key not in v:
        if required:
            sys.exit(f"volume {key!r} is not declared")
        return c["name"] + "_" + key  # unmounted volumes are dropped from the model; the old one used the default name
    return v[key].get("name") or c["name"] + "_" + key
mounts = [(m.get("source"), m.get("target")) for m in pg.get("volumes", []) if m.get("type") == "volume"]
if mounts != [("postgres19_data", "/var/lib/postgresql")]:
    sys.exit(f"postgres must mount only postgres19_data at /var/lib/postgresql, found {mounts}")
if env.get("PGDATA") or any(m.get("target", "").startswith("/var/lib/postgresql/") for m in pg.get("volumes", [])):
    sys.exit("postgres must use the image default PGDATA with no mounts under /var/lib/postgresql")
pw = env.get("POSTGRES_PASSWORD")
if not pw:
    sys.exit("POSTGRES_PASSWORD is not set for the postgres service")
for value in (c["name"], name("postgres_data", required=False), name("postgres19_data"), env.get("POSTGRES_USER", "veille"), env.get("POSTGRES_DB", "veille"), pw):
    if "\n" in value:
        sys.exit("a resolved value contains a newline")
    print(value)
' <<<"$cfg") || fail "could not resolve the Compose model"
{ read -r project; read -r old_volume; read -r new_volume; read -r db_user; read -r db_name; IFS= read -r db_password; } <<<"$resolved"
[ "$old_volume" != "$new_volume" ] || fail "old and new volume resolve to the same name"
marker="${backup_dir}/postgres19-migrated-${project}"

volume_exists() {  # 0 = exists, 1 = absent; any Docker error aborts
  local out
  out=$(docker volume ls -q --filter "name=^${1}\$") || fail "docker volume ls failed"
  [ -n "$out" ]
}

old_present=0; new_present=0
if volume_exists "$old_volume"; then old_present=1; fi
if volume_exists "$new_volume"; then new_present=1; fi

volume_created() { docker volume inspect -f '{{.CreatedAt}}' "$1"; }
id_file=.veille-migration-id
volume_migration_id() {  # read the ID the migration wrote into the Postgres 19 volume
  docker run --rm --entrypoint cat -v "${1}:/v:ro" postgres:19-alpine "/v/${id_file}"
}

if [ "$mode" = check ]; then
  if [ -f "$marker" ]; then
    # A migration was recorded: only that exact Postgres 19 volume may be used.
    want_created=$(sed -n 's/^target_created=//p' "$marker")
    want_id=$(sed -n 's/^migration_id=//p' "$marker")
    if [ "$new_present" = 1 ] && grep -qx "source=${old_volume} target=${new_volume}" "$marker" \
       && [ -n "$want_created" ] && [ -n "$want_id" ]; then
      have_created=$(volume_created "$new_volume") || fail "could not inspect ${new_volume}"
      have_id=$(volume_migration_id "$new_volume" 2>/dev/null) || have_id=""
      if [ "$have_created" = "$want_created" ] && [ "$have_id" = "$want_id" ]; then exit 0; fi
    fi
    echo "upgrade-postgres: ${marker} records a migration, but ${new_volume} is missing or is not the volume it recorded." >&2
    exit 3
  fi
  [ "$old_present" = 0 ] && exit 0   # fresh host: no Postgres 15 data to carry over
  echo "upgrade-postgres: ${old_volume} holds the Postgres 15 data and no completed migration is recorded." >&2
  exit 3
fi

[ "$old_present" = 1 ] || { echo "No ${old_volume} volume: nothing to migrate."; exit 0; }
[ ! -f "$marker" ] || fail "migration already recorded in ${marker}"
[ "$new_present" = 0 ] || fail "${new_volume} exists without a completed migration. Inspect it, then remove it ('docker volume rm ${new_volume}') to retry."

mkdir -p "$backup_dir"; chmod 700 "$backup_dir"
stamp=$(date -u +%Y%m%dT%H%M%SZ)
dump="${backup_dir}/veille-${project}-pg15-${stamp}.sql"
src=""; dst=""
cleanup() {
  set +e
  local id
  for id in "$src" "$dst"; do
    [ -n "$id" ] || continue
    docker stop -t 30 "$id" >/dev/null 2>&1 || echo "upgrade-postgres: could not stop container ${id}" >&2
    docker rm "$id" >/dev/null 2>&1 || echo "upgrade-postgres: could not remove container ${id}" >&2
  done
  rm -f "${dump}.partial" || echo "upgrade-postgres: could not remove ${dump}.partial" >&2
}
trap cleanup EXIT

wait_sql() {  # <container> [tcp]: bounded probe that the intended database answers queries
  local probe=(docker exec "$1" psql -X -U "$db_user" -d "$db_name" -Atc 'SELECT 1')
  if [ "${2:-}" = tcp ]; then
    probe=(docker exec -e PGPASSWORD="$db_password" "$1" psql -X -h 127.0.0.1 -U "$db_user" -d "$db_name" -Atc 'SELECT 1')
  fi
  for _ in $(seq 1 90); do
    if "${probe[@]}" >/dev/null 2>&1; then return 0; fi
    sleep 1
  done
  fail "database ${db_name} in $1 did not answer"
}
fingerprint() {  # <container>: per-table row count + content digest, and sequence state
  docker exec -i "$1" psql -X -U "$db_user" -d "$db_name" -At -v ON_ERROR_STOP=1 <<'SQL'
SELECT format('SELECT %L || count(*) || %L || coalesce(md5(string_agg(t::text, %L ORDER BY t::text)), %L) FROM %I.%I t',
              'table ' || schemaname || '.' || tablename || ' rows=', ' md5=', '|', '-', schemaname, tablename)
FROM pg_tables WHERE schemaname = 'public' ORDER BY tablename \gexec
SELECT format('SELECT %L || last_value || %L || is_called FROM %I.%I', 'sequence ' || sequencename || ' last=', ' called=', schemaname, sequencename)
FROM pg_sequences WHERE schemaname = 'public' ORDER BY sequencename \gexec
SQL
}

echo "Stopping ${project}'s containers (volumes are kept)..."
running=$(docker ps -q --filter "label=com.docker.compose.project=${project}") || fail "docker ps failed"
if [ -n "$running" ]; then
  # shellcheck disable=SC2086 # one container ID per word
  docker stop -t 30 $running >/dev/null
fi

pg_version=$(docker run --rm --entrypoint cat -v "${old_volume}:/v:ro" postgres:15-alpine /v/PG_VERSION 2>/dev/null) || pg_version=""
[ "$pg_version" = 15 ] || fail "${old_volume} does not hold an initialized Postgres 15 cluster (PG_VERSION='${pg_version}'); nothing safe to migrate"

echo "Exporting from ${old_volume} with a temporary Postgres 15 container..."
src=$(docker run -d -e POSTGRES_PASSWORD=unused -v "${old_volume}:/var/lib/postgresql/data" postgres:15-alpine)
wait_sql "$src"
docker exec "$src" psql -X -U "$db_user" -d "$db_name" -Atc "SELECT to_regclass('public.predictions') IS NOT NULL" | grep -qx t \
  || fail "database ${db_name} in ${old_volume} has no predictions table; is this veille's data?"
fingerprint "$src" > "${dump%.sql}.fingerprint-15"
(umask 077; docker exec "$src" pg_dump -U "$db_user" -d "$db_name" --no-owner --no-privileges > "${dump}.partial")
mv "${dump}.partial" "$dump"
docker stop -t 30 "$src" >/dev/null; docker rm "$src" >/dev/null; src=""
echo "Dump written to ${dump} ($(wc -c < "$dump") bytes)."

echo "Restoring into a new Postgres 19 cluster on ${new_volume}..."
dst=$(docker run -d -e POSTGRES_PASSWORD="$db_password" -e POSTGRES_USER="$db_user" -e POSTGRES_DB="$db_name" \
  -v "${new_volume}:/var/lib/postgresql" postgres:19-alpine)
wait_sql "$dst" tcp
docker exec -i "$dst" psql -X -q -U "$db_user" -d "$db_name" -v ON_ERROR_STOP=1 --single-transaction < "$dump" >/dev/null
fingerprint "$dst" > "${dump%.sql}.fingerprint-19"
if ! diff -u "${dump%.sql}.fingerprint-15" "${dump%.sql}.fingerprint-19"; then
  fail "data differs between Postgres 15 and 19 (see diff above). ${old_volume} is unchanged; remove ${new_volume} before retrying."
fi
echo "Verified $(grep -c '^table ' "${dump%.sql}.fingerprint-19") tables and $(grep -c '^sequence ' "${dump%.sql}.fingerprint-19") sequences match."

echo "Applying sql/init.sql for any tables the old database lacked..."
docker exec -i -e PGOPTIONS='-c client_min_messages=warning' "$dst" psql -X -q -U "$db_user" -d "$db_name" -v ON_ERROR_STOP=1 < sql/init.sql >/dev/null
docker stop -t 30 "$dst" >/dev/null; docker rm "$dst" >/dev/null; dst=""

created=$(volume_created "$new_volume") || fail "could not inspect ${new_volume}; migration not recorded"
[ -n "$created" ] || fail "${new_volume} has no creation time; migration not recorded"
migration_id=$(cat /proc/sys/kernel/random/uuid)
docker run --rm --entrypoint sh -v "${new_volume}:/v" postgres:19-alpine -c "printf '%s\n' '${migration_id}' > /v/${id_file}" \
  || fail "could not write the migration ID into ${new_volume}; migration not recorded"
[ "$(volume_migration_id "$new_volume")" = "$migration_id" ] || fail "migration ID in ${new_volume} did not read back; migration not recorded"
printf 'source=%s target=%s\ntarget_created=%s\nmigration_id=%s\nmigrated_at=%s\ndump=%s\n' \
  "$old_volume" "$new_volume" "$created" "$migration_id" "$stamp" "$dump" > "${marker}.tmp"
mv "${marker}.tmp" "$marker"
echo "Done. Recorded in ${marker}; deploys and 'docker compose up' may now start the stack on Postgres 19."
echo "${old_volume} is kept as a rollback copy; remove it once you're satisfied."
