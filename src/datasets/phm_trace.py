"""Full-file scan for retrospective PHM event review and periodic reference intervals."""

import io
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("data/raw/phm2018/train")
CACHE = Path("data/processed/phm_trace")


def faults(file):
    path = ROOT / "train_faults" / (file.name.split("_DC")[0] + "_train_fault_data.csv")
    d = pd.read_csv(path).drop_duplicates().sort_values("time").reset_index(drop=True)
    if d.time.duplicated().any() or d.Tool.nunique() != 1:
        raise ValueError(path)
    return d


def near(t, times, radius):
    i = np.searchsorted(times, t)
    return (abs(t - times[i.clip(max=len(times) - 1)]) <= radius) | (
        abs(t - times[(i - 1).clip(min=0)]) <= radius
    )


def extract(args):
    file, c = args
    e = faults(file)
    r, p = c["radius"], c["control_period"]
    if p <= 2 * r or r <= 0:
        raise ValueError("Control intervals must be disjoint")
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{file.stem}_{r}_{p}.pkl"
    source = (
        ROOT / "train_faults" / (file.name.split("_DC")[0] + "_train_fault_data.csv")
    )
    if path.exists() and path.stat().st_mtime_ns > max(
        s.stat().st_mtime_ns for s in (file, source)
    ):
        return path
    parts = []
    offset = 0
    with file.open("rb") as f:
        header = f.readline()
        while lines := f.readlines(32 << 20):
            t = np.fromiter(
                (int(line.partition(b",")[0]) for line in lines), dtype=np.int64
            )
            keep = near(t, e.time.values, r) | (t % p < r)
            rows = np.flatnonzero(keep)
            if rows.size:
                a = pd.read_csv(io.BytesIO(header + b"".join(lines[i] for i in rows)))
                a["source_row"] = offset + rows
                if not a.Tool.eq(e.Tool.iloc[0]).all() or not np.array_equal(
                    a.time, t[rows]
                ):
                    raise ValueError(file)
                parts.append(a.drop(columns="ACTUALSTEPDURATION"))
            offset += len(lines)
    d = pd.concat(parts, ignore_index=True).sort_values("time", kind="stable")
    d.attrs["rows_scanned"] = offset
    d.to_pickle(path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)
    print(file.name, offset, len(d), flush=True)
    return path
