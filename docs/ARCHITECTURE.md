# Architecture

## The input: FCI L1c FDHSI

One *repeat cycle* (10 minutes) of the Full Disc High Spectral resolution Imagery product is one
Data Store product (collection `EO:EUM:DAT:0662`). It contains:

- about 40 `BODY` chunk files, `..._<cycle>_<chunk>.nc`. Each holds a horizontal strip of the full disc,
  for all 16 channels. FCI scans from south to north, so chunk 1 is the southernmost strip;
- one `TRAIL` file with summary data, which fcicube doesn't need.

Per channel, a chunk file holds the following under `data/<ch>/measured/`:

| variable | |
|---|---|
| `effective_radiance` | uint16 counts (12-bit), `scale_factor`/`add_offset`, `_FillValue` 65535, FCIDECOMP-compressed |
| `x`, `y` | int16 packed scan angles (rad) |
| `start_position_row`, `end_position_row` | 1-based rows of the strip in the full disc |
| calibration | solar channels: `channel_effective_solar_irradiance`; IR channels: `radiance_to_bt_conversion_*` |

The grids are 11136² pixels at 1 km (vis_04 … nir_22) and 5568² at 2 km (ir_38 … ir_133).

## Ingest, per product

```
search ─▶ plan ─▶ fetch strips (parallel) ─▶ check rows, fetch more if needed ─▶ assemble ─▶ write ─▶ record ─▶ commit
```

1. **Plan.** The bbox is turned into a scan-angle window with the satellite's geostationary
   projection, then into the strips that window crosses, assuming south-first numbering.
2. **Fetch.** Only those entries of the product are downloaded, with `eumdac` and parallel threads.
   Each download is streamed to a `.part` file and then renamed. Errors are retried with
   exponential backoff.
3. **Self-correction.** Every downloaded file states its exact `start_position_row`. If rows of the
   window are still missing (a different chunk count, or north-first numbering), fcicube fits the row
   offset against the chunk number and fetches what is missing, for up to 4 rounds.
4. **First product only:** the group's grid is initialised from the file coordinates. That covers
   the window, the x/y coordinate arrays, the CF grid mapping, and the packing and calibration
   coefficients as attributes.
5. **Assemble.** For each channel, the window rows are copied from the strips. Fill and invalid
   counts are masked. If a product packs radiances differently from the cube, its counts are
   re-packed and a warning is added to the record. The block is oriented north-up and west-to-east,
   so the file x axis is mirrored into the CGMS convention.
6. **Write, record, commit.** See below.

## The cube

```
europe.zarr/
├── zarr.json                      root: attrs["fcicube"] = {version, created, config}
├── 1km/                           group per grid
│   ├── vis_06  vis_08  nir_16     uint16 (time, y, x)  chunks (1,256,256)  shards (1,2048,2048)  zstd
│   ├── time                       int64 minutes since start (CF units "minutes since ...")
│   ├── available                  uint8 commit flag
│   ├── earth_sun_distance         float64 AU
│   ├── scan_start  scan_end       int64 s since start
│   ├── x  y                       float64 scan angle, rad (west→east, north→south)
│   └── crs                        CF grid_mapping "geostationary" (+ crs_wkt)
├── 2km/  …
└── _fcicube/                      bookkeeping, outside the Zarr hierarchy
    ├── slots/00000144.json        manifest record per slot
    ├── status.json                written by `watch`
    └── lock.json                  writer lease
```

### Why a regular time axis

Slot *i* is `start + i × 10 min`. A product's slot follows from its nominal start time (within a
quarter cycle). This makes everything that's usually hard about appending simple:

- **Idempotent:** ingesting the same product twice writes the same slot; normally it is skipped.
- **Out of order:** backfill yesterday after today, from several machines in turn, in any order.
- **Gaps are free:** a slot never written has no chunk objects, so it reads as NaN at zero storage cost.
- **Growing** is a metadata resize of the time arrays, plus a consolidated-metadata refresh.

### Why sharding

Zarr v3 sharding stores many chunks in one object. With chunks of (1, 256, 256) and shards of
(1, 2048, 2048), a reader gets small, cheap random reads through byte-range requests, while storage
gets few, large objects: a Europe slot is a handful of objects, not hundreds. Because a shard holds
exactly one slot, **writing a slot never reads or rewrites data of another slot**. That is what makes
parallel and out-of-order ingest safe.

### Packed counts, not floats

The source data are 12-bit counts. Keeping them as uint16 with the file's `scale_factor`/`add_offset`
is lossless and 2× smaller than float32. Any CF reader decodes it: xarray uses the attributes and
the explicit `_FillValue`. Calibration to reflectance or brightness temperature is a cheap, lazy
expression at read time (`fcicube.calibrate`), with coefficients from the array attributes:

- reflectance % = 100 · π · L · d² / E
- BT = (c₂ ν / ln(1 + c₁ ν³ / L) − b) / a

### Commit protocol

Per slot: (1) channel data of every group, (2) the manifest record `_fcicube/slots/<slot>.json`,
(3) `available[slot] = 1` in every group.

Readers that select `available == 1` never see a half-written slot. A crash before (3) leaves the
slot uncommitted: the next `ingest` or `watch` run redoes it, and `validate` reports a record
without its flag. The 1-D per-slot arrays (`available`, `earth_sun_distance`, …) hold many slots
per chunk, so their writes are serialised inside a process. Across processes, the **writer lease**
(`lock.json`, with an owner and an expiry, renewed each pass) keeps a single writer.

### Storage abstraction

Every path goes through fsspec (`LocalStore` for local paths, `FsspecStore` for `s3://`, `gs://`,
…), so the same code and tests run on disk, on MinIO/AWS/Cloudflare R2 and on GCS. Consolidated
metadata is written after creation and after every resize, so opening a remote cube is one request.

## Outputs

- **COG** (`export-cog`): one channel at one time as float32 physical units. On the native grid the
  pixel coordinates are scan angle × satellite height in a PROJ `geos` CRS (sweep=y), so no
  resampling is needed. Alternatively, it can be reprojected bilinearly to any CRS. Tags carry the
  channel, time and units.
- **STAC** (`stac`): a Collection with the datacube and EO extensions and a Zarr asset; one Item
  (projection extension) per COG.
- **Rechunk** (`rechunk`): the cube is optimised for "a map at a time". For "a pixel's history", a
  copy with chunks of (144, 64, 64), one day per chunk, reads a pixel's year in a few objects
  instead of tens of thousands. It is written tile by tile, so memory use stays bounded.

## Module map

| module | role |
|---|---|
| `channels` | the 16 channels, their grid and quantity |
| `geos` | geostationary projection (lon/lat ⇄ scan angles), CF and PROJ descriptions |
| `reader` | chunk-file names and contents (h5py + hdf5plugin) |
| `grid` | full-disc grid, area window, orientation, chunk planning |
| `cube` | the Zarr store: create, open, resize, write, commit, manifest, lease |
| `sources` | Data Store (eumdac) and local files, with retries |
| `pipeline` | the ingest of a product and of a time range |
| `watch` | scheduler and status |
| `ops` | info and validate |
| `calibrate` | physical units, lon/lat, solar zenith |
| `export`, `stac` | COG, rechunk, STAC |
| `testing` | synthetic FCI products and a fake Data Store |
| `cli`, `config` | command line and TOML configuration |
