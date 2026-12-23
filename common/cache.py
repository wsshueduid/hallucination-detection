"""Public feature interchange. One NPY per signal, never pickle."""

from pathlib import Path
import numpy as np

from .protocol import sha, read_json, write_json

SPECS = {
    "onp": ((4096,), "float32"),
    "halo": ((4099,), "float32"),
    "vib": ((32, 4096), "float16"),
    "james_hidden": ((4096,), "float16"),
    "james_lens": ((162,), "float64"),
    "pas": ((), "float64"),
    "svar": ((), "float64"),
    "tvhd": ((), "float64"),
    "ic": ((), "float64"),
    "glsim": ((2,), "float64"),
    "viser": ((4,), "float64"),
}
NEEDS = {
    "ONP": ["onp"],
    "VIB-Probe": ["vib"],
    "HaloProbe": ["halo"],
    "JAMES": ["james_hidden", "james_lens"],
    "TokenPosition": [],
    "ObjectCategory": [],
    "PAS": ["pas"],
    "SVAR": ["svar"],
    "IC": ["ic"],
    "T-VHD": ["tvhd"],
    "GLSim": ["glsim"],
    "VisER": ["viser"],
}


def names(methods):
    return sorted({k for m in methods for k in NEEDS[m]})


def validate(a, key, n):
    shape, dtype = SPECS[key]
    if a.shape != (n, *shape) or a.dtype != np.dtype(dtype):
        raise ValueError(f"{key} array has an incompatible shape or dtype: {a.shape}, {a.dtype}")
    for i in range(0, n, 128):
        if not np.isfinite(a[i : i + 128]).all():
            raise ValueError("Invalid feature in " + key)


def commit(folder, key, source, n, provenance):
    """Publish an already assembled array and save its digest last."""
    folder = Path(folder)
    tmp = folder / (key + ".part.npy")
    path = folder / (key + ".npy")
    validate(np.load(tmp, mmap_mode="r", allow_pickle=False), key, n)
    meta = dict(
        protocol=1, signal=key, identity=source, rows=n, sha256=sha(tmp), provenance=provenance
    )
    tmp.replace(path)
    write_json(folder / (key + ".json"), meta)


def store(folder, key, source, a, provenance):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / (key + ".part.npy"), a, allow_pickle=False)
    commit(folder, key, source, len(a), provenance)


def read_cache(folder, key, source, n):
    folder = Path(folder)
    meta = read_json(folder / (key + ".json"))
    path = folder / (key + ".npy")
    if (meta["protocol"], meta["identity"], meta["rows"], meta["signal"]) != (1, source, n, key):
        raise ValueError(f"{key} cache does not match rows and captions")
    if sha(path) != meta["sha256"]:
        raise ValueError(f"Corrupt {path}")
    a = np.load(path, allow_pickle=False, mmap_mode="r")
    validate(a, key, n)
    return a
