<p align="center">
  <img src="fcicube.png" >
</p>

**MTG FCI Level-1c satellite data → analysis-ready, cloud-optimized Zarr v3 datacubes.**

`fcicube` turns the EUMETSAT Meteosat Third Generation (MTG) Flexible Combined Imager (FCI) Level-1c
product, which arrives as about 40 NetCDF chunk files every 10 minutes, into **one datacube per area**.
The cube lives on local disk, S3 / MinIO or Google Cloud Storage, and grows as new data arrives. Any
Zarr reader can open it, for example `xarray.open_zarr`, so ten days of 10-minute imagery over Europe
open as one lazy array instead of 1440 zip files.

```
EUMETSAT Data Store ──(only the chunk files over your area)──▶ fcicube ──▶ s3://bucket/europe.zarr
   FCI L1c FDHSI, 10 min                                     init · ingest · watch      │
                                                                                         ├─▶ xarray / dask analysis
                                                                                         ├─▶ Cloud-Optimized GeoTIFF
                                                                                         ├─▶ STAC collection + items
                                                                                         └─▶ time-series rechunked copy
```

## Why

Working with FCI files directly is painful at scale. Every repeat cycle is a large zip of
full-disc chunk files, compressed with a special codec (FCIDECOMP). The radiances are packed integers
that need calibration, and getting a time series for one point means opening hundreds of files.
`fcicube` does the data engineering once:

| | |
|---|---|
| **Downloads only what you need** | FCI scans the Earth in ~40 horizontal strips (chunk files). fcicube downloads only the strips that cross your area: for Europe, about 9 of 40. It checks the downloaded files' row positions, so it corrects itself if a strip guess was wrong. |
| **Sharded Zarr v3** | Small chunks (256²) for fast reads, packed into one large object per slot and shard (2048²), so object stores aren't flooded with tiny files. zstd compression; radiances are kept as the original 12-bit counts (uint16 with CF `scale_factor`/`add_offset`), losslessly. |
| **Regular time axis** | One slot per 10-minute repeat cycle, counted from the cube start. Ingest is **idempotent** and **order-free**: re-running, backfilling or filling gaps all work. Missing slots read as NaN and cost no storage. |
| **Safe commits** | Data first, then a manifest record, then the `available` flag. A crash never leaves a half slot visible; the next run redoes it. A writer lease prevents two writers at once; `validate --repair` finds and fixes inconsistencies. |
| **Runs by itself** | `fcicube watch` keeps the cube current and backfills recent gaps. It writes `status.json` (lag, missing slots) for monitoring. Ships as a Docker image, a docker compose stack (MinIO + watcher), a Kubernetes CronJob, cron and systemd examples. |
| **Standard outputs** | CF conventions (the geostationary `grid_mapping` works in xarray/GDAL/cartopy), COG export (native grid or reprojected), STAC 1.1 metadata, and a time-series-optimized copy (`rechunk`). |

## Install

```bash
pip install "fcicube[all]"        # + s3fs, gcsfs, rasterio
# or from a clone
pip install -e ".[all,test]"
```

Python ≥ 3.11. All dependencies ship as wheels, including h5py, hdf5plugin for the FCIDECOMP filter,
and rasterio.

## Quick start without an account (synthetic data)

`fcicube demo-data` writes realistic synthetic FCI L1c products. They have real file names, real
structure, FCIDECOMP compression, 40 chunks, a moving scene and a day/night terminator, so the whole
pipeline can be tried offline:

```bash
fcicube demo-data demo/raw --slots 6
fcicube init   -s demo/europe.zarr --bbox=-12,34,32,60 --start 2026-06-20T10:00Z
fcicube ingest -s demo/europe.zarr --local demo/raw --start 2026-06-20T10:00Z --end 2026-06-20T10:50Z
fcicube info   -s demo/europe.zarr
python examples/analysis.py demo/europe.zarr        # time series, area statistics, a map
```

(Write `--bbox=` with the `=` sign: a value starting with `-` would otherwise look like an option.)

## With real data (EUMETSAT Data Store)

1. Create a free EUMETSAT account at <https://eoportal.eumetsat.int> and copy your API key and
   secret from <https://api.eumetsat.int/api-key/>.
2. Then:

```bash
export EUMETSAT_CONSUMER_KEY=...   EUMETSAT_CONSUMER_SECRET=...

fcicube search --start now-1h                             # what is there (collection EO:EUM:DAT:0662)
fcicube init   -s data/europe.zarr --bbox=-12,34,32,60 --start 2026-12-01T00:00Z
fcicube ingest -s data/europe.zarr --start now-3h         # the last three hours
fcicube watch  -s data/europe.zarr                        # and keep it current (Ctrl-C to stop)
```

On S3 / MinIO, use `-s s3://bucket/europe.zarr -o endpoint_url=http://localhost:9000`, or the
`[storage_options]` table of a config file (see [`examples/europe.toml`](examples/europe.toml)).

## Read it

```python
import fcicube
from fcicube import brightness_temperature, reflectance, sel_lonlat

cube = fcicube.open_cube("s3://bucket/europe.zarr", storage_options={...})   # {"1km": ds, "2km": ds}
ir = cube["2km"]                       # vars: ir_38 wv_63 ir_105 ...  dims: time, y, x
bt = brightness_temperature(ir, "ir_105")                       # K, lazy
athens = sel_lonlat(bt, 23.73, 37.98)                           # one pixel, all times
cold = (bt < 240).mean(["y", "x"])                              # cold-cloud fraction over time
refl = reflectance(cube["1km"], "vis_06")                       # %, with Earth-Sun distance per slot
```

Plain xarray works too: `xr.open_zarr(url, group="2km")`. The variables are radiances (mW m⁻² sr⁻¹ (cm⁻¹)⁻¹),
decoded from the packed counts. `available == 1` marks complete slots.

## Showcase

[`notebooks/showcase.ipynb`](notebooks/showcase.ipynb) is a full tour. It covers the cube's layout,
maps in physical units, a natural-colour RGB, day/night, time series at cities, area statistics, a
Hovmöller diagram, an animation and a split-window cloud analysis. It also covers the
data-engineering numbers (download savings, storage, read benchmarks for two chunk layouts) and the
COG, STAC and validation outputs. It runs on any cube; without one, it builds a synthetic demo cube first.

```bash
pip install -e ".[notebook]"
FCICUBE_STORE=data/europe.zarr jupyter lab notebooks/showcase.ipynb
```

## Results

<!-- replace this section with the output of:  fcicube report -s data/europe.zarr --rechunked data/europe_ts.zarr --out RESULTS.md -->
`fcicube report` measures a cube and writes this section as Markdown: download savings, ingest
time, storage and compression, and read times for the 10-minute layout vs a rechunked copy.
See [docs/REAL_DATA_RUN.md](docs/REAL_DATA_RUN.md) for how to produce it on real data.

On the synthetic demo (24 slots, Europe, reduced resolution), the read benchmark shows the layout
trade-off that the design is built around:

| read (`2km/ir_105`, 24 slots) | cube: chunks (1, y, x) | rechunked: chunks (144, 64, 64) |
|---|---|---|
| one map | 2.2 ms | 5.3 ms |
| one pixel, all times | 23.4 ms | 1.5 ms |
| 32×32 box, all times | 20.2 ms | 2.5 ms |

Partial download on the demo: 9 of 40 chunk files per slot, **78 % less downloaded**.

## Design decisions

| decision | why | trade-off |
|---|---|---|
| **Regular time axis** (slot = start + i × 10 min) | Idempotent, order-free ingest; gaps cost nothing; any slot is located without an index | The cycle length is fixed per cube; a time that is not on a slot is rejected |
| **One shard per slot and channel** | Writers never touch another slot's objects, so parallel and out-of-order ingest are safe; few large objects on S3 | Long time series need one read per slot, so `rechunk` offers a time-optimized copy |
| **Packed uint16 counts + CF scale/offset** | Lossless (the source is 12-bit), 2× smaller than float32, decoded by any CF reader | Calibration happens at read time (cheap, lazy) |
| **Native geostationary grid** | No resampling, so no information lost and no interpolation artefacts; COG export can reproject | Users need the CRS (shipped as a CF grid mapping, which GDAL, cartopy and pyproj understand) |
| **Download only the strips over the area** | ≈ 4× less traffic for Europe; the planner checks file row positions and corrects itself | A small first-product overhead for the extra margin |
| **Commit flag + manifest + lease** | Readers never see half a slot; crashes are self-healing; a single writer without a database | Not a full transactional store (see the roadmap) |
| **fsspec everywhere** | One code path for disk, S3/MinIO, GCS, tested on all three kinds | — |

## Commands

| command | what it does |
|---|---|
| `init` | create an empty cube: area (`--bbox` W,S,E,N), channels, start, chunk/shard sizes |
| `ingest` | ingest a time range (`--start now-6h`), from the Data Store or `--local` files; `--parallel N` products at once |
| `watch` | the scheduler: every 10 min, ingest what is new and backfill gaps; `--once` for cron/CronJob |
| `info` | slots, completeness, gaps, storage and compression, ingest statistics, watcher status |
| `validate` | flags vs manifest vs data (`--deep` reads every slot, `--repair` marks bad slots for re-ingest) |
| `show` | the xarray view of the cube |
| `search` | list products of the source |
| `export-cog` | one channel, one time → Cloud-Optimized GeoTIFF (native grid, or `--reproject EPSG:4326`) |
| `stac` | STAC collection (datacube extension) for the cube, plus items for COGs |
| `rechunk` | a copy with long time chunks (e.g. a day per chunk), for fast per-pixel time series |
| `report` | measured results as Markdown/JSON: download savings, ingest time, storage, read benchmarks |
| `demo-data` | synthetic FCI L1c products to try everything offline |

Every command takes `-c config.toml`. Config values are the defaults, command-line flags win, and
`${ENV}` placeholders are expanded, which is how secrets are passed.

## Sizing

The area is a rectangle in the satellite's own view (scan angles) that encloses your bbox, so it is
a little larger than the bbox at the corners. For the default 7 channels (3 at 1 km, 4 at 2 km),
uncompressed:

| area | 1 km grid | 2 km grid | per slot | per day (144 slots) | chunk files fetched |
|---|---|---|---|---|---|
| Greece (19..30E, 34..42N) | 1055 × 660 | 531 × 333 | ≈ 5.6 MB | ≈ 0.8 GB | ≈ 5 of 40 |
| Europe (12W..32E, 34..60N) | 3729 × 1674 | 1867 × 841 | ≈ 50 MB | ≈ 7 GB | ≈ 9 of 40 |
| Europe + Africa | 6837 × 8940 | 3422 × 4473 | ≈ 490 MB | ≈ 70 GB | ≈ 34 of 40 |

zstd shrinks this further; how much depends on the scene (the synthetic demo gets about 1.5–1.9×).
`fcicube info` reports the actual ratio of your cube. Choose fewer channels or a smaller box for long archives, or rechunk and
keep only what you need.

## Deploy

```bash
cp .env.example .env               # EUMETSAT keys + a MinIO password
docker compose up -d               # MinIO, bucket, watcher (examples/europe.toml)
docker compose logs -f watcher
docker compose --profile demo up demo   # no account: synthetic data into MinIO
```

Kubernetes ([`deploy/k8s/cronjob.yaml`](deploy/k8s/cronjob.yaml)), cron and systemd examples are in
[`deploy/`](deploy). Monitoring, locking, recovery and costs are covered in
[`docs/OPERATIONS.md`](docs/OPERATIONS.md); the data model and the design choices are in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Development

```bash
pip install -e ".[all,test]"
pytest -q            # ~30 s, offline: synthetic products, a fake Data Store, a moto S3 server
```

The tests compare every ingested pixel with an independent reading of the chunk files, and check
calibration, partial downloads (including a planner that has to correct itself), idempotency, gaps,
out-of-order and parallel ingest, the S3 path, COG georeferencing against pyproj, STAC, rechunking,
the watcher with a fake clock, the lease lock, crash consistency and `validate --repair`.

## Roadmap

- **Icechunk** as an optional store: transactional commits, snapshots and time travel, and several
  concurrent writers.
- **HRFI** (0.5 km / 1 km high-resolution product, `EO:EUM:DAT:0665`) and rapid-scan products.
- Derived variables at ingest (e.g. a cloud mask), and Level-2 products.
- Dask-distributed backfill for long archives.

## Data licence

FCI data is © EUMETSAT and distributed under the
[EUMETSAT data policy](https://www.eumetsat.int/eumetsat-data-licensing). fcicube does not
redistribute data. If you publish a cube, check the licence terms that apply to your users.

## Related

- [fcirgb](https://github.com/mixstam1821/fcirgb): fast FCI RGB composites (Rust + Python)
- [eumdac](https://gitlab.eumetsat.int/eumetlab/data-services/eumdac): EUMETSAT's Data Store client, used here
- [satpy](https://github.com/pytroll/satpy): the general-purpose reader/compositor for many satellites

MIT © Michael Stamatis
