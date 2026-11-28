import json
import os
import subprocess
from pathlib import Path

import pytest

PASSWORD = r"""a "$b" \c'd"""
DOTENV_PASSWORD = r"""'a "$b" \c\'d'"""
PSQL_PASSWORD = r"""a "$b" \\c\'d"""

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "deploy.sh"
SAFE = "0123456789abcdef0123456789abcdef"


@pytest.fixture
def deploy_environment(tmp_path):
    models = tmp_path / "models/iris"
    models.mkdir(parents=True)
    (models / "model.pkl").touch()
    (tmp_path / ".env").touch()
    (tmp_path / "scripts").symlink_to(ROOT / "scripts")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    scripts = {
        "git": 'case "$1" in rev-parse) echo a1b2c3d;; status) echo -n "${DIRTY:-}";; esac',
        "rsync": 'echo "rsync $*" >> "$LOG"',
        "docker": """echo "docker $*" >> "$LOG"
case "$*" in
  save*) echo tarball ;;
  "info --format {{.DockerRootDir}}") echo "/var/lib/docker storage" ;;
  'compose config --format json') printf '%s' "$COMPOSE_MODEL" ;;
  'compose exec '*) cat > "$LOG.stdin" ;;
esac""",
        "df": """[[ $# == 3 && $1 == -Pk && $2 == -- && $3 == "/var/lib/docker storage" ]] || exit 1
printf 'Filesystem 1024-blocks Used Available Capacity Mounted on\n/dev/stub 20000000 10000000 10000000 50%% /\n'""",
        "ssh": """echo "ssh $*" >> "$LOG"
case "$*" in
  *'test -f .env'*|*'config --format json'*|*'df -Pk'*) bash -c "$2" ;;
  *'--check'*) exit "${GUARD_STATUS:-0}" ;;
  *'docker load'*) cat >/dev/null ;;
  *'bash -s --'*) cat >> "$LOG" ;;
esac""",
    }
    for name, script in scripts.items():
        path = bin_dir / name
        path.write_text(f"#!/usr/bin/env bash\n{script}\n")
        path.chmod(0o755)
    log = tmp_path / "commands"
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "LOG": str(log)}
    limits = {"mem_limit": "64m", "cpus": 0.05}
    services = {
        name: dict(limits)
        for name in ("app", "drift", "simulator", "cloudflared", "gateway")
    }
    services["postgres"] = {**limits, "environment": {"POSTGRES_PASSWORD": SAFE}}
    services["grafana-tabular"] = {
        **limits,
        "environment": {
            "GF_AUTH_ANONYMOUS_ENABLED": "false",
            "GRAFANA_DB_PASSWORD": SAFE,
            "GF_SECURITY_ADMIN_PASSWORD": SAFE,
        },
    }
    env["COMPOSE_MODEL"] = json.dumps({"services": services})
    return tmp_path, log, env


@pytest.mark.parametrize("prod", [False, True])
def test_deploy_command_order(deploy_environment, prod):
    cwd, log, env = deploy_environment
    args = ["--prebuilt-arm64"] if prod else []
    result = subprocess.run(
        ["bash", DEPLOY, *args, "ubuntu@example", str(cwd)],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    commands = log.read_text().splitlines()
    ordered = ["rsync "]
    if prod:
        ordered += [
            "test -f .env",
            "docker compose config --format json 2>/dev/null | python3 -I",
        ]
        assert "cp .env.example" not in log.read_text()
    else:
        ordered.append("cp .env.example .env")
    ordered.append("upgrade-postgres.sh --check")
    if prod:
        ordered += [
            "buildx build --platform linux/arm64",
            "docker save",
            "docker info --format '{{.DockerRootDir}}'",
            "docker load",
        ]
    ordered += [
        "compose up -d --wait postgres",
        "ON_ERROR_STOP=1",
        "set-grafana-db-password.sh",
        "up -d --no-build" if prod else "up --build -d",
    ]
    if prod:
        ordered += [
            "publish-dashboard.sh",
            "image ls --filter label=org.veille.project=veille",
        ]
    else:
        assert not any(
            "buildx" in line or "publish-dashboard" in line for line in commands
        )
    remaining = iter(commands)
    for fragment in ordered:
        assert any(fragment in line for line in remaining), (fragment, commands)
    assert "--exclude secrets/" in commands[0]
    if prod:
        for line in commands:
            if line.startswith("ssh ") and any(
                s in line
                for s in (
                    "docker compose",
                    "upgrade-postgres.sh",
                    "grafana-db-password",
                    "publish-dashboard",
                )
            ):
                assert "VEILLE_IMAGE_TAG=a1b2c3d" in line
        stack = next(i for i, line in enumerate(commands) if "up -d --no-build" in line)
        recreate = next(
            i for i, line in enumerate(commands) if "--force-recreate gateway" in line
        )
        assert stack < recreate
        persist = next(
            i for i, line in enumerate(commands) if "set-image-tag.sh a1b2c3d" in line
        )
        publish = next(
            i for i, line in enumerate(commands) if "publish-dashboard" in line
        )
        assert stack < persist < publish


def test_guard_failure_stops_deploy(deploy_environment):
    cwd, log, env = deploy_environment
    result = subprocess.run(
        ["bash", DEPLOY, "ubuntu@example", str(cwd)],
        cwd=cwd,
        env={**env, "GUARD_STATUS": "3"},
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert log.read_text().splitlines()[-1].endswith("upgrade-postgres.sh --check")


def test_dirty_prod_checkout_stops_before_sync(deploy_environment):
    cwd, log, env = deploy_environment
    result = subprocess.run(
        ["bash", DEPLOY, "--prebuilt-arm64", "ubuntu@example", str(cwd)],
        cwd=cwd,
        env={**env, "DIRTY": " M deploy.sh"},
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert not log.exists()


@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        ("missing-env", "remote .env"),
        ("missing-gateway", "gateway"),
        ("missing-cloudflared", "cloudflared"),
        ("published-port", "published ports"),
        ("missing-memory", "mem_limit"),
        ("missing-cpu", "cpus"),
        ("anonymous-grafana", "GF_AUTH_ANONYMOUS_ENABLED"),
        ("missing-simulator", "simulator"),
        ("over-budget", "CPU budget"),
        ("unsafe-password", "GRAFANA_DB_PASSWORD"),
    ],
)
def test_prod_preflight_failure_stops_deploy(deploy_environment, failure, reason):
    cwd, log, env = deploy_environment
    model = json.loads(env["COMPOSE_MODEL"])
    services = model["services"]
    services["gateway"]["environment"] = {"SECRET": "do-not-print-this"}
    if failure == "missing-env":
        (cwd / ".env").unlink()
    elif failure.startswith("missing-") and failure[8:] in services:
        del services[failure[8:]]
    elif failure == "published-port":
        services["gateway"]["ports"] = [{"published": "8080"}]
    elif failure == "missing-memory":
        del services["gateway"]["mem_limit"]
    elif failure == "missing-cpu":
        del services["gateway"]["cpus"]
    elif failure == "over-budget":
        services["app"]["cpus"] = 1
    elif failure == "unsafe-password":
        services["grafana-tabular"]["environment"]["GRAFANA_DB_PASSWORD"] = "a$b"
    else:
        services["grafana-tabular"]["environment"]["GF_AUTH_ANONYMOUS_ENABLED"] = "true"
    env["COMPOSE_MODEL"] = json.dumps(model)
    result = subprocess.run(
        ["bash", DEPLOY, "--prebuilt-arm64", "ubuntu@example", str(cwd)],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert reason in result.stderr
    assert "do-not-print-this" not in result.stdout + result.stderr
    commands = log.read_text()
    assert "compose up" not in commands
    assert "upgrade-postgres.sh" not in commands
    if failure == "missing-env":
        assert "compose config" not in commands


def test_password_helper_passes_literal_value_on_stdin(deploy_environment):
    cwd, log, env = deploy_environment
    script = DEPLOY.parent / "scripts/set-grafana-db-password.sh"
    (cwd / ".env").write_text(f"GRAFANA_DB_PASSWORD={DOTENV_PASSWORD}\n")
    model = json.loads(env["COMPOSE_MODEL"])
    grafana = model["services"]["grafana-tabular"]["environment"]
    grafana.update(GRAFANA_DB_USER="veille_grafana", GRAFANA_DB_PASSWORD=PASSWORD)
    env["COMPOSE_MODEL"] = json.dumps(model)
    result = subprocess.run(
        ["bash", "-x", script], cwd=cwd, env=env, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert PASSWORD not in log.read_text() + result.stdout + result.stderr
    assert "set -euo" not in result.stderr
    assert log.with_suffix(".stdin").read_text() == (
        f"\\set pw '{PSQL_PASSWORD}'\nALTER ROLE veille_grafana LOGIN PASSWORD :'pw';\n"
    )
    grafana["GRAFANA_DB_USER"] = "veille"
    env["COMPOSE_MODEL"] = json.dumps(model)
    log.write_text("")
    result = subprocess.run(
        ["bash", script, "--required"],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    skipped = subprocess.run(
        ["bash", script], cwd=cwd, env=env, capture_output=True, text=True
    )
    assert skipped.returncode == 0
    assert "skipping" in skipped.stdout
    assert "compose exec" not in log.read_text()


@pytest.mark.parametrize("state", ["missing", "current", "disabled", "wrong-token"])
def test_publish_dashboard(deploy_environment, state):
    cwd, log, env = deploy_environment
    token = "1234" * 8
    (cwd / ".env").write_text(
        f"GF_ADMIN_PASSWORD={DOTENV_PASSWORD}\nGRAFANA_PUBLIC_TOKEN=ignored\n"
    )
    model = json.loads(env["COMPOSE_MODEL"])
    services = model["services"]
    services["grafana-tabular"]["environment"]["GF_SECURITY_ADMIN_PASSWORD"] = PASSWORD
    services["gateway"]["environment"] = {"GRAFANA_PUBLIC_TOKEN": token}
    env["COMPOSE_MODEL"] = json.dumps(model)
    docker = cwd / "bin/docker"
    docker.write_text(r"""#!/usr/bin/env python3
import json
import os
import sys

args = sys.argv[1:]
if args == ["compose", "config", "--format", "json"]:
    print(os.environ["COMPOSE_MODEL"])
elif args[:2] == ["compose", "ps"]:
    print("grafana-id")
elif args[0] == "inspect":
    print("veille")
else:
    url = args[-1]
    if url.endswith("/api/health"):
        print("200", end="")
        sys.exit(0)
    assert os.environ["PASSWORD"] not in " ".join(args)
    assert os.environ["TOKEN"] not in " ".join(args)
    auth, *body = sys.stdin.read().splitlines()
    assert auth == os.environ["AUTH"]
    payload = None
    if body:
        header, data = body
        assert header == 'header = "Content-Type: application/json"'
        payload = json.loads(json.loads(data.removeprefix("data = ")))
    method = args[args.index("--request") + 1] if "--request" in args else "GET"
    with open(os.environ["LOG"], "a") as log:
        print(method, file=log)
    state = os.environ["STATE"]
    token = os.environ["TOKEN"]
    settings = {
        "isEnabled": state != "disabled",
        "annotationsEnabled": True,
        "timeSelectionEnabled": False,
        "share": "public",
        "accessToken": "5678" * 8 if state == "wrong-token" else token,
    }
    if "perpage" in url:
        print(json.dumps({"publicDashboards": [] if state == "missing" else [
            {"dashboardUid": "veille-main", "uid": "share-uid"}
        ]}))
    elif method == "POST":
        print(json.dumps(payload))
    elif method == "PATCH":
        print(json.dumps(payload))
    elif method == "GET":
        print(json.dumps(settings))
""")
    result = subprocess.run(
        ["bash", "-x", DEPLOY.parent / "scripts/publish-dashboard.sh"],
        cwd=cwd,
        env={
            **env,
            "STATE": state,
            "TOKEN": token,
            "PASSWORD": PASSWORD,
            "AUTH": r'''user = "admin:a \"$b\" \\c'd"''',
        },
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert token not in result.stdout + result.stderr
    assert "set -euo" not in result.stderr
    assert (
        log.read_text().splitlines()
        == {
            "missing": ["GET", "POST"],
            "current": ["GET", "GET"],
            "disabled": ["GET", "GET", "PATCH"],
            "wrong-token": ["GET", "GET", "DELETE", "POST"],
        }[state]
    )


def test_set_image_tag_handles_env_without_final_newline(tmp_path):
    (tmp_path / ".env").write_text(
        f"VEILLE_IMAGE_TAG=0000000\nGRAFANA_PUBLIC_TOKEN={SAFE}"
    )
    subprocess.run(
        ["bash", ROOT / "scripts/set-image-tag.sh", "a1b2c3d"], cwd=tmp_path, check=True
    )
    lines = (tmp_path / ".env").read_text().splitlines()
    assert lines == [f"GRAFANA_PUBLIC_TOKEN={SAFE}", "VEILLE_IMAGE_TAG=a1b2c3d"]
    assert oct((tmp_path / ".env").stat().st_mode & 0o777) == "0o600"


def test_set_image_tag_rejects_bad_tag(tmp_path):
    (tmp_path / ".env").write_text("A=1\n")
    result = subprocess.run(
        ["bash", ROOT / "scripts/set-image-tag.sh", "x; rm -rf ~"], cwd=tmp_path
    )
    assert result.returncode != 0
    assert (tmp_path / ".env").read_text() == "A=1\n"


def test_production_model_check_accepts_budgeted_model(deploy_environment):
    _, _, env = deploy_environment
    result = subprocess.run(
        ["python3", "-I", ROOT / "scripts/check-production-model.py"],
        input=env["COMPOSE_MODEL"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
