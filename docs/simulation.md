# Traffic simulation and drift

## Triggering drift by hand

Run the two phases one after the other against the tabular API. The delay keeps the simulator below the API's per-client rate limit (30 requests per minute).

```bash
# Normal traffic, drawn from the real Iris distribution
.venv/bin/python scripts/simulate_traffic.py --phase normal --delay 2500

# Shifted traffic: petal features scaled ×3
.venv/bin/python scripts/simulate_traffic.py --phase shifted --delay 2500
```

After the shifted phase, allow one drift job interval (60 seconds for the tabular profile in Compose). Check **Feature Drift Scores** and **Recent Alerts** in Grafana. Widen the time range to **Last 24h** if the panels show "No data".

Use `--continuous` and `--rate` to send traffic indefinitely at a configurable rate. Stop it with Ctrl+C.

```bash
.venv/bin/python scripts/simulate_traffic.py --phase normal --continuous --rate 0.4
```

## Cycling demo traffic

Set `COMPOSE_PROFILES=tabular,demo` in `.env` to run the simulator as a service alongside the Iris app. It repeats 20 minutes of normal traffic and 10 minutes of shifted traffic at 0.4 requests per second. For an existing stack, apply the current schema before enabling the simulator.

```bash
docker compose up --build -d
```

To run the cycle from the repository root against a local API, use the module invocation. Stop the Compose simulator first, so only one traffic generator is active.

```bash
.venv/bin/python -m scripts.simulate_traffic --cycle normal=20m,shifted=10m --rate 0.4
```

With `POSTGRES_DSN` set, cycle mode records phases for the **Current traffic** tile and the **Traffic phase** timeline, which marks each shifted period. The tabular detector waits for a full window before scoring, scores only predictions inside the retention window, and independently deletes expired predictions and phase records. The default retention is 24 hours.

## Drift settings

The drift workers read these variables from their process environment. Set `PREDICTIONS_RETENTION_HOURS` in `.env` for the tabular profile; change the others in the relevant service's environment in `docker-compose.yml`.

| Variable                      | Purpose                                                                                  |
| ----------------------------- | ---------------------------------------------------------------------------------------- |
| `DRIFT_WINDOW`                | Recent sample window for drift checks                                                    |
| `DRIFT_INTERVAL_SECONDS`      | Interval between drift checks                                                            |
| `DRIFT_KS_THRESHOLD`          | Kolmogorov–Smirnov statistic threshold                                                   |
| `DRIFT_CHI_PVALUE`            | Chi-squared p-value threshold where applicable                                           |
| `ALERT_COOLDOWN_SECONDS`      | Minimum time between repeat alerts for the same breach                                   |
| `PREDICTIONS_RETENTION_HOURS` | Retention and maximum scoring age for tabular predictions, also applied to phase records |
| `DRIFT_SCORES_RETENTION_DAYS` | Retention period for drift scores                                                        |
