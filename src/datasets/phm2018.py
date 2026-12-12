import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

from .download import PHM, phm_download


def unpack(root: Path, archive: Path):
    # 仅流式复制官方训练传感器与故障文件
    import shutil

    with tarfile.open(archive, "r|gz") as tar:
        for item in tar:
            p = Path(item.name)
            if (
                not item.isfile()
                or p.suffix.lower() != ".csv"
                or p.parent.name not in ("train", "train_faults")
            ):
                continue
            dst = root / p.parent.name / p.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            with (
                tar.extractfile(item) as src,
                dst.with_suffix(".tmp").open("wb") as out,
            ):
                shutil.copyfileobj(src, out)
            dst.with_suffix(".tmp").replace(dst)
    (root / "complete").touch()


def warning(d, events, horizon):
    """故障时间只生成预警标签与周期边界，未观测的尾部删失。"""
    t = d.time.to_numpy()
    events = events.sort_values("time", kind="stable").drop_duplicates()
    if events.time.duplicated().any():
        raise ValueError("Conflicting event types at same time")
    modes = events.get("mode", pd.Series(1, index=events.index))

    pos = np.searchsorted(events.time.values, t)
    rul = np.r_[events.time.values, np.inf][pos] - t
    valid = (np.isfinite(rul) | (t + horizon <= t.max())) & (rul > 0)
    return d.assign(
        y=np.where(rul <= horizon, np.r_[modes.values, 0][pos], 0), cycle=pos
    )[valid]


def sampled(file, every):
    """定距选择连续块，保留原文件行号；缓存只含原始观测。"""
    import io
    from itertools import islice

    cache = Path("data/processed") / f"{file.stem}_{every}_{file.stat().st_size}.pkl"
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        return pd.read_pickle(cache)
    chunks = []
    with file.open("rb") as fp:
        header = fp.readline()
        i = 0
        while lines := list(islice(fp, 1000)):
            if i % every == 0:
                df = pd.read_csv(io.BytesIO(header + b"".join(lines)))
                chunks.append(
                    df.assign(
                        block=i // every if every > 1 else 0,
                        source_row=i * 1000 + np.arange(len(df)),
                    )
                )
            i += 1
    a = pd.concat(chunks, ignore_index=True)
    a.to_pickle(cache)
    return a


def read(c, download=False):
    root = Path("data/raw/phm2018")
    archive = phm_download() if download else root / "phm_data_challenge_2018.tar.gz"
    if archive.exists() and not (root / "complete").exists():
        unpack(root, archive)
    files = sorted((root / "train").glob("*.csv"))
    if len(files) < 3:
        raise FileNotFoundError("See data/README.md for train and train_faults")
    frames = []
    for file in files:
        key = file.stem.split("_DC")[0]
        matches = list(root.rglob("train_faults/" + key + "*.csv"))
        if len(matches) != 1:
            raise ValueError((file, matches))
        events = pd.read_csv(matches[0])
        events.columns = events.columns.str.strip().str.lower()
        a = sampled(file, c["block_every"]).sort_values("time", kind="stable")
        a.columns = a.columns.str.lower()
        sensors = [
            k
            for k in a
            if k.startswith(
                ("ion", "etch", "flowcool", "fixture", "rotation", "actualrotation")
            )
        ]
        if not sensors:
            raise ValueError(file)
        if not set(events.tool).issubset(set(a.tool)):
            raise ValueError(file)
        events["mode"] = (
            events.fault_name.str.split(" [", regex=False)
            .str[0]
            .map(
                {
                    "FlowCool Pressure Dropped Below Limit": 1,
                    "Flowcool Pressure Too High Check Flowcool Pump": 2,
                    "Flowcool leak": 3,
                }
            )
        )
        if events["mode"].isna().any():
            raise ValueError("Unknown fault class")
        a = warning(a, events[["time", "mode"]], c["horizon"])
        fields = ["tool", "lot", "runnum", "cycle", "block", "stage", "recipe"]
        segment = a[fields].ne(a[fields].shift()).any(axis=1).cumsum()
        a["run"] = file.stem + "_" + segment.astype(str)
        a["step"] = a.recipe_step.fillna(-1)
        frames.append(a)
    d = pd.concat(frames, ignore_index=True)
    tools = sorted(d.tool.unique())
    n = max(1, round(0.15 * len(tools)))
    d["split"] = np.select(
        [d.tool.isin(tools[-n:]), d.tool.isin(tools[-2 * n : -n])],
        ["test", "val"],
        "train",
    )
    return d, sensors, PHM
