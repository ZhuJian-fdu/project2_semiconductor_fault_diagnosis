import hashlib
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

SOURCE = "https://raw.githubusercontent.com/STMicroelectronics/ST-AWFD/main/Datasets/"
HASH = {
    "D1": "97b2df4206177c5bc5b89ba18758215674bd437fef8c514320b831404f7674b7",
    "D2": "e93d9f69ecb5c303f7f484647406d1ac2beda5726b99bb2984801867fea36297",
}


def read(part: str, download=False):
    path = Path("data/raw/st_awfd") / (part + ".zip")
    path.parent.mkdir(parents=True, exist_ok=True)
    if download and not path.exists():
        tmp = path.with_suffix(".tmp")
        urlretrieve(SOURCE + path.name, tmp)
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != HASH[part]:
            raise ValueError(tmp)
        tmp.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != HASH[part]:
        raise ValueError(path)
    d = pd.read_csv(path).rename(
        columns={
            "MaterialID": "run",
            "StepID": "step",
            "duration_ms": "time",
            "target": "y",
            "is_test": "test",
        }
    )
    d["lot"] = d.run
    return d, list(d.filter(regex="^feature_")), SOURCE
