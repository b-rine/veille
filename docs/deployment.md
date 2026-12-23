# Deployment

## Any Docker host

Deploy manually after running `make setup`. The script requires SSH and rsync access to a host running Docker Compose.

```bash
./deploy.sh user@host
```

The optional second argument sets the remote checkout path. The script syncs the repo, creates a remote `.env` from `.env.example` when needed, checks the Postgres version, waits for Postgres, reapplies the idempotent schema, and then builds and starts the remote Compose stack. Set the profile and credentials in the remote `.env`.

## Production live demo

The public demo runs the `tabular,demo` profiles on an arm64 VM with a production Compose override (`docker-compose.prod.yml`). It publishes no host ports: a Cloudflare Tunnel reaches an nginx gateway that serves only a Grafana shared dashboard, and Grafana reads through a dedicated read-only database role. The whole stack is capped at 0.5 CPU.

Follow the [VM runbook](../CLAUDE.md#production-live-demo-on-the-oracle-vm) to prepare the remote environment and the tunnel, then deploy from a clean checkout of `main` with trained models.

After a scikit-learn upgrade, run `make setup` before deploying: models saved by the old version may not load.

```bash
./deploy.sh --prebuilt-arm64 user@host
```

The script builds arm64 images on the deployment machine and loads them over SSH, so the VM never builds. It validates the resolved production model before starting anything.

These variables configure production; set them in the VM's `.env`.

| Variable               | Purpose                                      |
| ---------------------- | -------------------------------------------- |
| `COMPOSE_FILE`         | Selects the production Compose file set      |
| `VEILLE_IMAGE_TAG`     | Tags the prebuilt images (written by deploy) |
| `GF_ADMIN_PASSWORD`    | Grafana administrator password               |
| `GRAFANA_DB_USER`      | Grafana datasource login (base profiles)     |
| `GRAFANA_DB_PASSWORD`  | Grafana datasource password                  |
| `GRAFANA_PUBLIC_TOKEN` | Shared dashboard link token                  |

## Upgrading from Postgres 15

If you are upgrading an installation from before Postgres 19, keep your existing `.env`, Compose project name and `VEILLE_BACKUP_DIR`. Before your first `docker compose up` with the new configuration, run `./scripts/upgrade-postgres.sh --check` and proceed only if it passes. If it reports a pending migration, run `./scripts/upgrade-postgres.sh` first. See [the upgrade and recovery steps](../CLAUDE.md#upgrading-an-existing-host-to-postgres-19).

## CI

CI runs Trunk linting and pytest (against Postgres 19), builds and smoke-tests the Docker images, and publishes images to GHCR on pushes to `main`.
