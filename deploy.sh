#!/usr/bin/env bash
# Sync this repo to a remote host and (re)start the docker compose stack.
# Usage: ./deploy.sh <user@host> [remote-path]
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "Usage: $0 <user@host> [remote-path]" >&2
  exit 1
fi

REMOTE="$1"
REMOTE_PATH="${2:-~/veille}"

if [ ! -f models/iris/model.pkl ]; then
  echo "models/iris/model.pkl not found — run 'make setup' first (trains the model)." >&2
  exit 1
fi

echo "==> Syncing repo to $REMOTE:$REMOTE_PATH"
rsync -az --delete \
  --exclude '.git' --exclude '.venv' --exclude '.env' \
  --exclude '__pycache__' --exclude '*.pyc' \
  ./ "$REMOTE:$REMOTE_PATH/"

echo "==> Ensuring .env exists on remote (won't overwrite an existing one)"
ssh "$REMOTE" "cd $REMOTE_PATH && [ -f .env ] || cp .env.example .env"

echo "==> Starting stack"
ssh "$REMOTE" "cd $REMOTE_PATH && docker compose up --build -d"

echo "==> Applying schema (idempotent — safe to re-run)"
ssh "$REMOTE" "cd $REMOTE_PATH && docker compose exec -T postgres sh -c 'psql -U \"\$POSTGRES_USER\" -d \"\$POSTGRES_DB\"' < sql/init.sql"

echo "==> Done."
