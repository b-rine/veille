import os
import subprocess
from pathlib import Path

import pytest

DEPLOY = Path(__file__).resolve().parents[1] / "deploy.sh"


@pytest.fixture
def deploy_environment(tmp_path):
    models = tmp_path / "models/iris"
    models.mkdir(parents=True)
    (models / "model.pkl").touch()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    scripts = {
        "git": 'case "$1" in rev-parse) echo a1b2c3d;; status) echo -n "${DIRTY:-}";; esac',
        "rsync": 'echo "rsync $*" >> "$LOG"',
        "docker": 'echo "docker $*" >> "$LOG"; if [[ "$1" == save ]]; then echo tarball; fi',
        "ssh": """echo "ssh $*" >> "$LOG"
case "$*" in
  *'--check'*) exit "${GUARD_STATUS:-0}" ;;
  *'df -Pk'*) echo 10000000 ;;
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
    return tmp_path, log, env


@pytest.mark.parametrize("prod", [False, True])
def test_deploy_command_order(deploy_environment, prod):
    cwd, log, env = deploy_environment
    args = ["--prebuilt-arm64"] if prod else []
    result = subprocess.run(
        ["bash", DEPLOY, *args, "ubuntu@example"],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    commands = log.read_text().splitlines()
    ordered = ["rsync ", "cp .env.example .env", "upgrade-postgres.sh --check"]
    if prod:
        ordered += [
            "buildx build --platform linux/arm64",
            "docker save",
            "df -Pk",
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
        persist = next(
            i for i, line in enumerate(commands) if "mv " in line and ".env" in line
        )
        publish = next(
            i for i, line in enumerate(commands) if "publish-dashboard" in line
        )
        assert stack < persist < publish


def test_guard_failure_stops_deploy(deploy_environment):
    cwd, log, env = deploy_environment
    result = subprocess.run(
        ["bash", DEPLOY, "ubuntu@example"],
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
        ["bash", DEPLOY, "--prebuilt-arm64", "ubuntu@example"],
        cwd=cwd,
        env={**env, "DIRTY": " M deploy.sh"},
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert not log.exists()


def test_password_helper_passes_literal_value_on_stdin(deploy_environment):
    cwd, log, env = deploy_environment
    script = DEPLOY.parent / "scripts/set-grafana-db-password.sh"
    (cwd / ".env").write_text(
        " GRAFANA_DB_PASSWORD=ignored\nGRAFANA_DB_PASSWORD=a'b\\c\n"
    )
    docker = cwd / "bin/docker"
    docker.write_text(docker.read_text() + 'cat > "$LOG.stdin"\n')
    env.pop("GRAFANA_DB_PASSWORD", None)
    result = subprocess.run(
        ["bash", script], cwd=cwd, env=env, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert "a'b" not in log.read_text()
    assert log.with_suffix(".stdin").read_text() == (
        "\\set pw 'a\\'b\\\\c'\nALTER ROLE veille_grafana LOGIN PASSWORD :'pw';\n"
    )
    result = subprocess.run(
        ["bash", script, "--required"],
        cwd=cwd,
        env={**env, "GRAFANA_DB_PASSWORD": ""},
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0


@pytest.mark.parametrize("state", ["missing", "current", "disabled", "wrong-token"])
def test_publish_dashboard(deploy_environment, state):
    cwd, log, env = deploy_environment
    token = "1234" * 8
    (cwd / ".env").write_text(
        f"GF_ADMIN_PASSWORD=test-password\nGRAFANA_PUBLIC_TOKEN={token}\n"
    )
    docker = cwd / "bin/docker"
    docker.write_text("""#!/usr/bin/env python3
import json
import os
import sys

args = sys.argv[1:]
if args[:2] == ["compose", "ps"]:
    print("grafana-id")
elif args[0] == "inspect":
    print("veille")
else:
    url = args[-1]
    if url.endswith("/api/health"):
        print("200", end="")
        sys.exit(0)
    assert "test-password" not in " ".join(args)
    assert sys.stdin.read() == 'user = "admin:test-password"\\n'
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
        print(args[args.index("--json") + 1])
    elif method == "PATCH":
        print(json.dumps({**settings, "isEnabled": True}))
    elif method == "GET":
        print(json.dumps(settings))
""")
    result = subprocess.run(
        ["bash", DEPLOY.parent / "scripts/publish-dashboard.sh"],
        cwd=cwd,
        env={**env, "STATE": state, "TOKEN": token},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().endswith(token)
    assert (
        log.read_text().splitlines()
        == {
            "missing": ["GET", "POST"],
            "current": ["GET", "GET"],
            "disabled": ["GET", "GET", "PATCH"],
            "wrong-token": ["GET", "GET", "DELETE", "POST"],
        }[state]
    )
