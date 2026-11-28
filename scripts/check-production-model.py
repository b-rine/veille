"""Validate a resolved production Compose model read from stdin.

usage: docker compose config --format json | python3 -I check-production-model.py [cpu-budget]
Prints only a short reason on failure, never the model, which contains secrets.
"""

import json
import re
import sys

REQUIRED = {
    "postgres",
    "app",
    "drift",
    "simulator",
    "grafana-tabular",
    "cloudflared",
    "gateway",
}
# DSNs interpolate passwords into URIs, and Grafana re-expands `$` in provisioned secrets.
# publish-dashboard.sh runs a one-off curl container beside the stack.
PUBLISH_HELPER_CPUS = 0.025
SAFE_SECRET = re.compile(r"[A-Za-z0-9._~-]+")


def check(model: dict, budget: float) -> str | None:
    services = model.get("services")
    if not isinstance(services, dict):
        return "Could not resolve production Compose configuration"
    missing = sorted(REQUIRED - services.keys())
    if missing:
        return f"Production Compose configuration requires {', '.join(missing)}"
    total = 0.0
    for name, service in services.items():
        if service.get("ports"):
            return f"{name} has published ports"
        for limit in ("mem_limit", "cpus"):
            if not service.get(limit):
                return f"{name} requires {limit}"
        total += float(service["cpus"])
    if total + PUBLISH_HELPER_CPUS > budget + 1e-9:
        return (
            f"Services request {total:g} CPUs plus {PUBLISH_HELPER_CPUS:g} for the "
            f"publish helper, over the {budget:g} CPU budget"
        )
    grafana = services["grafana-tabular"].get("environment") or {}
    if grafana.get("GF_AUTH_ANONYMOUS_ENABLED") != "false":
        return "grafana-tabular requires GF_AUTH_ANONYMOUS_ENABLED=false"
    secrets = {
        "POSTGRES_PASSWORD": (services["postgres"].get("environment") or {}).get(
            "POSTGRES_PASSWORD"
        ),
        "GRAFANA_DB_PASSWORD": grafana.get("GRAFANA_DB_PASSWORD"),
        "GF_SECURITY_ADMIN_PASSWORD": grafana.get("GF_SECURITY_ADMIN_PASSWORD"),
    }
    for key, value in secrets.items():
        if not value or not SAFE_SECRET.fullmatch(value):
            return f"{key} must be set and use only letters, digits and . _ ~ -"
    return None


def main() -> int:
    budget = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
    try:
        model = json.load(sys.stdin)
    except ValueError:
        model = {}
    reason = check(model, budget)
    if reason:
        print(reason, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
