# The first real run: from zero to published results

This is the checklist for turning fcicube from "tested on synthetic files" into a project with real,
measured results. It takes about an hour of work, then a day or more of the watcher running.

## 0. Setup (5 min)

```bash
unzip fcicube.zip && cd fcicube
python -m venv .venv && source .venv/bin/activate
pip install -e ".[all,test,notebook]"
pytest -q                                     # 29 passed, offline
```

Get a free EUMETSAT API key and secret at <https://api.eumetsat.int/api-key/>, then:

```bash
export EUMETSAT_CONSUMER_KEY=...  EUMETSAT_CONSUMER_SECRET=...
fcicube search --start now-1h                 # should list ~6 products
```

If `search` fails, the problem is the credentials or the network, not the cube. Send the error.

## 1. A first small cube (15 min)

Start small: Greece, the last 2 hours.

```bash
fcicube init   -s data/greece.zarr --bbox=19,34,30,42 --start 2026-12-01T00:00Z --channels all
fcicube ingest -s data/greece.zarr --start now-2h -v 2>&1 | tee ingest_greece.log
fcicube validate -s data/greece.zarr --deep
fcicube info -s data/greece.zarr
```

Check:

- every line says `ingested`, and the chunk count is about 5 of 40;
- `python examples/analysis.py data/greece.zarr` makes a map in which Greece looks like Greece: the
  coastlines in VIS 0.6 µm reflectance, and land warmer than sea in IR 10.5 µm by day;
- `fcicube export-cog -s data/greece.zarr --channel vis_06 --time now-1h --out vis.tif --reproject EPSG:4326`
  opens in QGIS on top of OpenStreetMap, with the coastlines matching.

**If something looks wrong** (mirrored image, upside down, shifted, NaN stripes), stop here and send:
`ingest_greece.log`, the output of `fcicube info --json`, and the PNG.

## 2. The Europe cube and the watcher (10 min, then let it run)

```bash
fcicube init   -s data/europe.zarr --bbox=-12,34,32,60 --start 2026-12-01T00:00Z
fcicube ingest -s data/europe.zarr --start now-6h --parallel 2
fcicube watch  -s data/europe.zarr            # leave it running (tmux / nohup), or use docker compose
```

Or use the full stack with MinIO:

```bash
cp .env.example .env && nano .env             # keys + MinIO password
docker compose up -d && docker compose logs -f watcher
```

Let it run for **at least 24 hours**: 144 slots, a full day/night cycle, weather moving through.

## 3. Pick a weather event (optional, but makes the notebook memorable)

A storm or a heatwave over the Mediterranean makes the best story. Backfill its days:

```bash
fcicube ingest -s data/europe.zarr --start 2026-12-10T00:00Z --end 2026-12-11T23:50Z --parallel 3
```

The Data Store keeps the FCI L1c archive, so any date since the data became operational works.

## 4. Measure (5 min)

```bash
fcicube rechunk -s data/europe.zarr --target data/europe_ts.zarr --time-chunk 144
fcicube report  -s data/europe.zarr --rechunked data/europe_ts.zarr --out RESULTS.md
cat RESULTS.md
```

Paste `RESULTS.md` over the **Results** section of the README. These are the numbers that matter:
MB downloaded vs the full product, seconds per slot, MB stored per slot, and read times.

## 5. Run the notebook on the real cube (5 min)

```bash
FCICUBE_STORE=data/europe.zarr jupyter nbconvert --to notebook --execute notebooks/showcase.ipynb \
    --output showcase.ipynb --ExecutePreprocessor.timeout=1800
```

Commit the notebook **with its outputs**, because GitHub renders them. Copy one or two figures
(the natural-colour RGB and the benchmark chart) to `docs/img/` and show them at the top of the README.

## 6. Publish

```bash
git init && git add . && git commit -m "fcicube 0.1.0"
git branch -M main
git remote add origin https://github.com/mixstam1821/fcicube.git
git push -u origin main
```

- Check that GitHub Actions turns green. The CI tests on Linux, macOS and Windows, builds the Docker
  image and runs the notebook.
- Add topics to the repo: `eumetsat`, `mtg`, `zarr`, `datacube`, `earth-observation`, `stac`,
  `cloud-native`, `data-engineering`.
- Optional: a release (`v0.1.0`) publishes to PyPI and GHCR (see `.github/workflows/publish.yml`; set up
  trusted publishing on pypi.org first, as you did for fcirgb).

Do **not** commit `data/`, `.env` or cubes. All three are in `.gitignore`.
