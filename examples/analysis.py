"""Reading a cube: what analysis looks like once the data is a Zarr datacube.

    pip install fcicube matplotlib
    python examples/analysis.py data/demo.zarr            # or s3://bucket/europe.zarr (+ env for s3fs)

Nothing here downloads satellite files: every read is a few chunks of the cube.
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import fcicube  # noqa: E402
from fcicube.calibrate import add_lonlat, brightness_temperature, reflectance, sel_lonlat  # noqa: E402

store = sys.argv[1] if len(sys.argv) > 1 else "demo.zarr"
cube = fcicube.open_cube(store)          # {"1km": Dataset, "2km": Dataset}, lazy
ir, vis = cube["2km"], cube["1km"]
have = ir.time[ir.available == 1]
print(f"{store}: {int(ir.available.sum())} of {ir.sizes['time']} slots, {str(have[0].values)[:16]} .. {str(have[-1].values)[:16]}")

# 1. a point time series: 10.8 µm brightness temperature over Athens (one 1-pixel read per slot)
athens = sel_lonlat(ir.sel(time=have), 23.73, 37.98)
bt = brightness_temperature(athens, "ir_105")
print("Athens BT10.8 [K]:", np.round(bt.values, 1))

# 2. area statistics over time: the cold-cloud fraction (BT < 240 K) of the whole box
cold = (brightness_temperature(ir.sel(time=have), "ir_105") < 240).mean(["y", "x"])
print("cold-cloud fraction:", np.round(cold.values, 3))

# 3. a map of the latest slot, with the 0.6 µm reflectance next to it
last = have[-1]
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5), constrained_layout=True)
b = brightness_temperature(ir.sel(time=last), "ir_105")
b.plot(ax=ax[0], cmap="Greys", vmin=200, vmax=300, cbar_kwargs={"label": "K"})
r = reflectance(vis.sel(time=last), "vis_06")
r.plot(ax=ax[1], cmap="Greys_r", vmin=0, vmax=100, cbar_kwargs={"label": "%"})
for a, t in zip(ax, ["IR 10.5 µm brightness temperature", "VIS 0.6 µm reflectance"]):
    a.set_title(f"{t}\n{str(last.values)[:16]} UTC")
    a.set_aspect("equal")
fig.savefig("latest.png", dpi=110)

# 4. pixel lon/lat when you need them (computed from the CF geostationary grid mapping)
ll = add_lonlat(ir[["ir_105"]].isel(time=0))
print(f"box spans lon {float(ll.lon.min()):.1f}..{float(ll.lon.max()):.1f}, lat {float(ll.lat.min()):.1f}..{float(ll.lat.max()):.1f}")
print("wrote latest.png")
