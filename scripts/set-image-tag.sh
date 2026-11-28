#!/usr/bin/env bash
# Usage: scripts/set-image-tag.sh <tag>  (run from the checkout that holds .env)
set +x
set -euo pipefail

if [[ ! ${1:-} =~ ^[0-9a-f]{7,40}$ ]]; then
  echo "Usage: $0 <git short sha>" >&2
  exit 1
fi

umask 077
temp=$(mktemp .env.XXXXXX)
trap 'rm -f "$temp"' EXIT
# awk ends every line with a newline, even a final line that had none.
awk '!/^VEILLE_IMAGE_TAG=/' .env > "$temp"
printf 'VEILLE_IMAGE_TAG=%s\n' "$1" >> "$temp"
mv "$temp" .env
