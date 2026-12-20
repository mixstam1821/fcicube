# Changelog

## 0.1.0 (2026-12)

First release.

- `fcicube init / ingest / watch`: MTG FCI L1c FDHSI from the EUMETSAT Data Store (or local files) into a
  sharded Zarr v3 datacube on local disk, S3 / MinIO or GCS.
- Partial downloads: only the body-chunk files that cover the area are fetched; the planner corrects
  itself from the row positions in the files it got.
- Regular 10-minute time axis: idempotent, out-of-order safe ingests; missing slots cost nothing.
- Commit protocol (data, then manifest record, then the `available` flag); writer lease; `validate --repair`.
- Scheduled ingest (`watch`), with `status.json` for monitoring; Docker image, docker compose stack
  (MinIO + watcher + demo), Kubernetes CronJob example.
- Calibration helpers (reflectance, brightness temperature, solar zenith, lon/lat), COG export
  (native or reprojected), STAC collection/items, time-series rechunking.
- `fcicube report`: measured results (download savings, ingest time, storage, read benchmarks of
  the cube vs a rechunked copy) as Markdown for the README, or JSON.
- `notebooks/showcase.ipynb`: a full tour, on any cube or on a synthetic demo cube.
- `fcicube demo-data`: realistic synthetic FCI files (real names, FCIDECOMP compression) to try it all
  without an account.
