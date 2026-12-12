import hashlib
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
import pyreadr

SOURCE = "https://doi.org/10.7910/DVN/6C3JR1"
FILES = {
    "FaultFree_Testing": (3031240, "38ad9810fc871026157086ae2c2f0ee9"),
    "FaultFree_Training": (3031241, "ec126484534331f85001d8c4ebce6d17"),
    "Faulty_Training": (3031242, "c5f594d54c47e620ff877feb58407fda"),
    "Faulty_Testing": (3031243, "556bdb64c83021bc0c5f92e427753565"),
}


def read(c, download=False):
    root = Path("data/raw/tep")
    root.mkdir(parents=True, exist_ok=True)
    parts = []
    n = c["runs"]
    for key, (file, digest) in FILES.items():
        path = root / ("TEP_" + key + ".RData")
        if download and not path.exists():
            tmp = path.with_suffix(".tmp")
            urlretrieve(
                f"https://dataverse.harvard.edu/api/access/datafile/{file}", tmp
            )
            tmp.replace(path)
        with path.open("rb") as fp:
            if hashlib.file_digest(fp, "md5").hexdigest() != digest:
                raise ValueError(path)
        cache = Path("data/processed") / f"{key}_{n}.pkl"
        cache.parent.mkdir(parents=True, exist_ok=True)
        if not cache.exists():
            a = next(iter(pyreadr.read_r(str(path)).values()))
            a[a.simulationRun <= n].to_pickle(cache)
            del a
        d = pd.read_pickle(cache)
        sensors = d.columns[3:].tolist()
        fault = d.faultNumber.astype(int)
        test = key.endswith("Testing")
        d["run"] = (
            key
            + "_"
            + fault.astype(str)
            + "_"
            + d.simulationRun.astype(int).astype(str)
        )
        d["split"] = (
            "test"
            if test
            else np.where(d.simulationRun > min(n - 1, round(0.85 * n)), "val", "train")
        )
        d["time"] = d["sample"].astype(int)
        d["y"] = fault.where(d.time > (160 if test else 20), 0)
        d["step"] = 0
        d["lot"] = d.simulationRun
        parts.append(d)
    return pd.concat(parts, ignore_index=True), sensors, SOURCE
