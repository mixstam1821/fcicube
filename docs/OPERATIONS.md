# Operations

## Credentials

| what | how |
|---|---|
| EUMETSAT Data Store | `EUMETSAT_CONSUMER_KEY`, `EUMETSAT_CONSUMER_SECRET` (from <https://api.eumetsat.int/api-key/>) |
| S3 / MinIO | the usual `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` / IAM role, or `key`/`secret`/`endpoint_url` in `[storage_options]` |
| GCS | `GOOGLE_APPLICATION_CREDENTIALS` or workload identity (`pip install fcicube[gcs]`) |

Put secrets in environment variables and reference them in config files as `${NAME}`.
Never commit `.env`; it is in `.gitignore`.

## Three ways to run the watcher

**docker compose** (one machine, MinIO included):

```bash
cp .env.example .env && $EDITOR .env
docker compose up -d
docker compose logs -f watcher
docker compose run --rm cli info -c /config/europe.toml
```

The watcher makes one pass every `interval_minutes` and stops cleanly on SIGTERM, after the current
pass. Downloads go to the `cache` volume and are deleted after each product.

**Kubernetes CronJob** ([`deploy/k8s/cronjob.yaml`](../deploy/k8s/cronjob.yaml)): `watch --once`
every 10 minutes, with `concurrencyPolicy: Forbid`. Size the `emptyDir` for the chunk
files of one product (check `mean_bytes_downloaded` in `fcicube info` after a first run). The image is published to `ghcr.io/<owner>/fcicube` by the release
workflow.

**cron or systemd** on a plain server: [`deploy/fcicube.cron`](../deploy/fcicube.cron) and
[`deploy/fcicube.service`](../deploy/fcicube.service).

## What a pass does

```
window = [max(cube start, now − backfill_hours),  now − latency_minutes]
search the source in the window → drop slots already available → newest first → at most max_per_run → ingest
write _fcicube/status.json
```

`latency_minutes` (default 20) is how long after its start a cycle is expected in the Data Store.
Newest-first means a watcher that has fallen behind catches up on "now" first and then fills the
backlog. Gaps older than `backfill_hours` are left alone; fill them on purpose with
`fcicube ingest --start ... --end ...`, which can run with `--parallel`.

## Monitoring

`_fcicube/status.json` is rewritten after every pass:

```json
{"time": "2026-12-19T10:40:02+00:00", "host": "watcher-1", "window": ["...", "..."],
 "ingested": [{"slot": 2659, "time": "...", "seconds": 41.3, ...}], "failed": [], "skipped": 35,
 "latest_slot": 2659, "latest_time": "2026-12-19T10:10:00+00:00",
 "lag_minutes": 30.0, "missing_in_window": 0}
```

Alert on:

- `lag_minutes` > 60. Normal is 20–40: latency plus the pass interval.
- `missing_in_window` > 0 for several passes. These are cycles that the source has and the cube doesn't.
- a non-empty `failed`. The message says why; failed slots are retried in the next pass.
- `time` older than 30 minutes, which means the watcher is not running at all.

A minimal check for any scheduler:

```bash
fcicube info -c cube.toml --json | jq -e '.watch_status.lag_minutes < 60'
```

`fcicube info` also gives completeness, the largest gaps, stored bytes, the compression ratio and
mean ingest times.

## Locking

`_fcicube/lock.json` holds `{owner, expires}`. A watcher takes it at start, renews it every pass
and releases it on exit. A second watcher on the same cube refuses to start while the lease is valid
(about 3 × interval + 10 min). After a crash, the lease expires by itself. To take it over at once,
use `--force-lock`, but only when you are sure the other writer is gone.

`fcicube ingest` does not take the lease. Don't run a large manual backfill against a cube with a
live watcher in the same time range; stop the watcher, or backfill a range outside its window.

## Recovery

| symptom | action |
|---|---|
| a pass crashed mid-product | nothing to do: the slot was not committed and is redone next pass |
| `validate` reports "record but not available" | interrupted ingest; `validate --repair`, or just let the next pass redo it |
| `validate --deep` reports an empty slot | `validate --deep --repair` clears its flag; the next pass or `ingest` re-ingests it |
| wrong data in a slot | `fcicube ingest --start T --end T --overwrite` |
| the area or channels must change | create a new cube; a cube's grid is fixed at its first ingest |

## Performance and cost

- The download dominates the ingest time. `workers` (default 8) sets the number of parallel chunk
  downloads per product; `ingest --parallel N` runs N products at once for backfills.
- Run the watcher in or near the storage region: reading a cube from another cloud region usually
  costs egress.
- Object counts stay low with sharding: about (number of shards) × channels objects per slot.
- For long archives, consider `rechunk` into a time-optimized copy once per month, and lifecycle
  rules on the 10-minute cube.

## Upgrading

The cube records the fcicube version that created it (root attribute `fcicube.version`) and in each
manifest record. 0.x releases keep the layout readable. A breaking layout change will be announced
in the changelog, together with a migration command.
