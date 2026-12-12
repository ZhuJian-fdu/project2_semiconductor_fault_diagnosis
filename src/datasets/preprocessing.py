import itertools
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def split(d, c):
    """固定拆分种子，模型种子变化时测试群体不变。"""
    if "split" in d:
        if d.groupby("run").split.nunique().max() > 1:
            raise ValueError("run leakage")
        return d
    g = d.groupby("run")
    if g.test.nunique().max() != 1 or g.y.nunique().max() != 1:
        raise ValueError("inconsistent labels")
    r = g.first()
    if c["protocol"] == "grouped":
        if c["part"] == "D1":
            raise ValueError("D1 only has two positives")
        train, test = train_test_split(r, test_size=0.15, stratify=r.y, random_state=42)
        ratio = 0.15 / 0.85
    else:
        train, test = r[r.test == 0], r[r.test == 1]
        ratio = 0.15
    train, val = train_test_split(
        train, test_size=ratio, stratify=train.y, random_state=42
    )
    tags = pd.concat(
        [
            pd.Series(k, index=v.index)
            for k, v in zip(["train", "val", "test"], [train, val, test])
        ]
    )
    if c.get("smoke"):
        tags = tags.groupby(tags).sample(n=64, random_state=42)
    return d[d.run.isin(tags.index)].assign(split=d.run.map(tags))


def normalize(d, f, c):
    # 两条路线共用正常训练参考系
    normal = (d.split == "train") & (d.y == 0)
    a = d[f].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    t = a[normal]
    keep = t.columns[(t.isna().mean() <= 0.4) & (t.nunique() > 1)]
    med = t[keep].median()
    a = a[keep].fillna(med)
    scalers = {"global": StandardScaler().fit(a[normal])}
    x = scalers["global"].transform(a)
    if c["step_norm"]:
        for step, idx in d.groupby("step").indices.items():
            ref = idx[normal.values[idx]]
            if len(ref) >= 32:
                scaler = StandardScaler().fit(a.iloc[ref])
                scalers[step] = scaler
                x[idx] = scaler.transform(a.iloc[idx])
    return x.astype("f"), list(keep), (med, scalers)


def windows(d, w: int, stride: int, by_step=True):
    """返回窗口在排好序的表中的行号，-1 表示右填充。"""
    if not 0 < stride <= w:
        raise ValueError("Require 0 < stride <= window_size")
    change = d.run.ne(d.run.shift())
    if by_step:
        change |= d.step.ne(d.step.shift())
    cuts = np.r_[np.flatnonzero(change), len(d)]
    rows = []
    for a, b in itertools.pairwise(cuts):
        starts = list(range(a, b - w + 1, stride))
        last = max(a, b - w)
        if not starts or starts[-1] != last:
            starts.append(last)
        for i in starts:
            rows.append((i, min(i + w, b)))
    start, end = np.array(rows).T
    ix = start[:, None] + np.arange(w)
    return np.where(ix < end[:, None], ix, -1), start, end - 1


def prepare(d: pd.DataFrame, f: list[str], c: dict) -> dict:
    """隔离轨迹、保存预处理参数和出处，并返回掩码窗口。"""
    p = Path("data/processed") / c["name"] / c["variant"]
    p.mkdir(parents=True, exist_ok=True)
    d = d.assign(raw=np.arange(len(d)))
    d = split(d, c).sort_values(["run", "time"], kind="stable").reset_index(drop=True)
    if d.time.isna().any():
        raise ValueError("Missing timestamp")
    original = f
    x, f, state = normalize(d, f, c)
    import json

    report = {
        "retained": f,
        "dropped": sorted(set(original) - set(f)),
        "invalid": d[original]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .isna()
        .sum()
        .to_dict(),
        "scalers": list(map(str, state[1])),
        "rows": len(d),
        "duplicates_removed": 0,
    }
    (p / "cleaning.json").write_text(json.dumps(report, indent=2))
    ix, a, b = windows(d, c["window_size"], c["stride"], c["step_windows"])
    meta = d.iloc[b][["run", "lot", "step", "y", "split", "time"]].reset_index(
        drop=True
    )
    meta["start"] = d.time.values[a]
    meta["level"] = "material" if c["dataset"] == "st_awfd" else "endpoint"
    meta["bag"] = (
        pd.factorize(meta.run)[0] if c["dataset"] == "st_awfd" else np.arange(len(meta))
    )
    meta["source_start"] = d.get("source_row", d.raw).values[a]
    meta["source_end"] = d.get("source_row", d.raw).values[b]
    if "tool" in d:
        meta["tool"] = d.tool.values[b]
        meta["cycle"] = d.cycle.values[b]
    meta.to_csv(p / "windows.csv", index=False)
    d[
        [k for k in ["run", "lot", "split", "tool", "cycle", "simulationRun"] if k in d]
    ].drop_duplicates().to_csv(p / "split.csv", index=False)
    np.savez_compressed(
        p / "indices.npz",
        raw=np.where(ix >= 0, d.raw.values[ix], -1),
        step=d.step.values[ix],
    )
    joblib.dump(state, p / "scalers.joblib")
    mask = ix >= 0
    return {
        "x": x[ix] * mask[:, :, None],
        "mask": mask,
        "ix": ix,
        "d": d,
        "f": f,
        "m": meta,
    }
