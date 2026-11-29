#!/usr/bin/env bash
set +x
# Usage: ./deploy.sh [--prebuilt-arm64] <user@host> [remote-path]
set -euo pipefail

prod=false
prefix=
if [[ ${1:-} == --prebuilt-arm64 ]]; then
  TAG=$(git rev-parse --short HEAD)
  if [[ -n $(git status --porcelain) ]]; then
    echo "Deploy from a clean checkout in --prebuilt-arm64 mode." >&2
    exit 1
  fi
  prod=true
  budget=${VEILLE_CPU_BUDGET:-0.5}
  [[ $budget =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "VEILLE_CPU_BUDGET must be a number" >&2; exit 1; }
  prefix="VEILLE_IMAGE_TAG=$TAG "
  shift
fi

if [ $# -lt 1 ]; then
  echo "Usage: $0 [--prebuilt-arm64] <user@host> [remote-path]" >&2
  exit 1
fi

REMOTE="$1"
REMOTE_PATH="${2:-~/veille}"
case $REMOTE_PATH in
  \~/*) printf -v remote_dir '%q' "${REMOTE_PATH:2}"; remote_dir=\~/$remote_dir ;;
  *) printf -v remote_dir '%q' "$REMOTE_PATH" ;;
esac

remote() {
  local command="cd $remote_dir && $1"
  # The remote checkout path and image tag are resolved before sending the command.
  # shellcheck disable=SC2029
  ssh "$REMOTE" "$command"
}

if [ ! -f models/iris/model.pkl ]; then
  echo "models/iris/model.pkl not found — run 'make setup' first (trains the model)." >&2
  exit 1
fi

echo "==> Syncing repo to $REMOTE:$REMOTE_PATH"
rsync -az --delete \
  --exclude '.git' --exclude '.venv' --exclude '.env' --exclude 'secrets/' \
  --exclude '__pycache__' --exclude '*.pyc' \
  ./ "$REMOTE:$REMOTE_PATH/"

echo "==> Ensuring .env exists on remote"
if $prod; then
  if ! remote 'test -f .env'; then
    echo "Production deploy requires an existing remote .env." >&2
    exit 1
  fi
  echo "==> Checking production Compose configuration"
  remote "set -o pipefail && ${prefix}docker compose config --format json 2>/dev/null | python3 -I scripts/check-production-model.py $budget"
else
  remote '([ -f .env ] || cp .env.example .env)'
fi

echo "==> Checking for a pending Postgres 19 migration"
status=0
remote "${prefix}bash scripts/upgrade-postgres.sh --check" || status=$?
case $status in
  0) ;;
  3) echo "Postgres 19 check failed (see the reason above); stack NOT started." >&2
     echo "If it reports a pending migration, run: ssh $REMOTE \"cd $remote_dir && ${prefix}./scripts/upgrade-postgres.sh\" then re-run $0" >&2
     echo "If it reports a missing or mismatched Postgres 19 volume, see \"Upgrading an existing host to Postgres 19\" in CLAUDE.md." >&2
     exit 1 ;;
  *) echo "Postgres 19 migration check failed (status $status); stack NOT started." >&2
     exit 1 ;;
esac

if $prod; then
  echo "==> Building and loading arm64 images"
  app_image=veille-local/app:$TAG
  drift_image=veille-local/drift:$TAG
  simulator_image=veille-local/simulator:$TAG
  docker buildx build --platform linux/arm64 --load --label org.veille.project=veille \
    -f docker/app.Dockerfile -t "$app_image" -t "$simulator_image" .
  docker buildx build --platform linux/arm64 --load --label org.veille.project=veille \
    -f docker/drift.Dockerfile -t "$drift_image" .
  archive=$(mktemp)
  trap 'rm -f "$archive"' EXIT
  docker save "$app_image" "$drift_image" "$simulator_image" > "$archive"
  size=$(wc -c < "$archive")
  free=$(remote "root=\$(docker info --format '{{.DockerRootDir}}') && df -Pk -- \"\$root\" | awk 'NR == 2 {print \$4}'") || free=
  if [[ ! $free =~ ^[0-9]+$ ]] || ((free * 1024 < 2 * size + 5 * 1024 ** 3)); then
    echo "Remote needs twice the image tarball size plus 5 GiB of free space." >&2
    exit 1
  fi
  ssh "$REMOTE" docker load < "$archive"
fi

echo "==> Waiting for Postgres"
remote "${prefix}docker compose up -d --wait postgres"

echo "==> Applying schema"
remote "${prefix}docker compose exec -T postgres sh -c 'psql -v ON_ERROR_STOP=1 -U \"\$POSTGRES_USER\" -d \"\$POSTGRES_DB\"' < sql/init.sql"

required=
if $prod; then
  required=" --required"
fi
remote "${prefix}bash scripts/set-grafana-db-password.sh$required"

echo "==> Starting stack"
if $prod; then
  remote "${prefix}docker compose up -d --no-build"
  # nginx renders its bind-mounted template only at startup.
  remote "${prefix}docker compose up -d --no-build --force-recreate gateway"
  remote "bash scripts/set-image-tag.sh $TAG"
  remote "${prefix}bash scripts/publish-dashboard.sh"
  remote "bash -s -- $TAG" <<'REMOTE_SCRIPT'
set -euo pipefail
images=$(docker image ls --filter label=org.veille.project=veille --format '{{.Repository}}:{{.Tag}}')
while IFS= read -r image; do
  [[ $image == veille-local/* && $image != *":$1" && $image != *':<none>' ]] || continue
  running=$(docker ps -q --filter "ancestor=$image")
  if [[ -z $running ]]; then
    docker image rm -f "$image"
  fi
done <<< "$images"
REMOTE_SCRIPT
else
  remote "docker compose up --build -d"
fi

echo "==> Done."
