"""The 16 channels of the MTG FCI Full Disc High Spectral resolution Imagery (FDHSI)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Channel:
    name: str
    #: central wavelength, micrometres
    wavelength: float
    #: grid of the channel in the FDHSI product: "1km" or "2km"
    grid: str
    #: "reflectance" (solar channels) or "brightness_temperature" (thermal channels)
    quantity: str

    @property
    def solar(self) -> bool:
        return self.quantity == "reflectance"


_LIST = [
    Channel("vis_04", 0.444, "1km", "reflectance"),
    Channel("vis_05", 0.510, "1km", "reflectance"),
    Channel("vis_06", 0.640, "1km", "reflectance"),
    Channel("vis_08", 0.865, "1km", "reflectance"),
    Channel("vis_09", 0.914, "1km", "reflectance"),
    Channel("nir_13", 1.380, "1km", "reflectance"),
    Channel("nir_16", 1.610, "1km", "reflectance"),
    Channel("nir_22", 2.250, "1km", "reflectance"),
    Channel("ir_38", 3.800, "2km", "brightness_temperature"),
    Channel("wv_63", 6.300, "2km", "brightness_temperature"),
    Channel("wv_73", 7.350, "2km", "brightness_temperature"),
    Channel("ir_87", 8.700, "2km", "brightness_temperature"),
    Channel("ir_97", 9.660, "2km", "brightness_temperature"),
    Channel("ir_105", 10.50, "2km", "brightness_temperature"),
    Channel("ir_123", 12.30, "2km", "brightness_temperature"),
    Channel("ir_133", 13.30, "2km", "brightness_temperature"),
]

#: all channels by name, in wavelength order
CHANNELS: dict[str, Channel] = {c.name: c for c in _LIST}

#: a useful default subset: true colour/clouds (vis_06, vis_08, nir_16), fog/fire (ir_38),
#: water vapour (wv_63), surface/cloud-top temperature (ir_105, ir_123)
DEFAULT_CHANNELS = ["vis_06", "vis_08", "nir_16", "ir_38", "wv_63", "ir_105", "ir_123"]

#: grids and their nominal full-disc sizes in the FDHSI product
GRIDS = {"1km": 11136, "2km": 5568}


def resolve(names: str | list[str] | None) -> list[str]:
    """Channel list from names, a comma-separated string, "all" or None (defaults)."""
    if names is None:
        return list(DEFAULT_CHANNELS)
    if isinstance(names, str):
        if names.strip().lower() == "all":
            return list(CHANNELS)
        names = [n.strip() for n in names.split(",") if n.strip()]
    out = []
    for n in names:
        n = n.lower()
        if n not in CHANNELS:
            raise ValueError(f"unknown channel {n!r}; known: {', '.join(CHANNELS)}")
        if n not in out:
            out.append(n)
    if not out:
        raise ValueError("no channels given")
    return sorted(out, key=list(CHANNELS).index)
