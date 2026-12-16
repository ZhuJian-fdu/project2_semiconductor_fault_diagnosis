"""Exploratory follow-up using the same time intervals and fitted rows as PCA."""

import json
import os
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
os.chdir(root)
sys.path.insert(0, str(root))
import itertools

import joblib
import numpy as np
import pandas as pd
import yaml

from src.datasets.phm_trace import CACHE
from src.diagnosis.phm_deviation import deviations, reference
from src.evaluation.metrics import binary


def main():
    c = yaml.safe_load(Path("configs/phm_trace.yaml").read_text())
    out = Path("outputs/phm_trace") / str(c["seed"])
    assert c == json.loads((out / "config.json").read_text())
    model, _ = joblib.load(out / "models.joblib")
    fit = pd.read_csv(out / "fit_rows.csv")
    manifest = pd.read_csv(out / "manifest.csv")
    a = pd.read_csv(out / "episodes.csv")
    b = pd.read_csv(out / "segments.csv")
    frames = []
    for m in manifest.query("split=='train'").itertuples():
        d = pd.read_pickle(CACHE / m.cache)
        frames.append(d[d.source_row.isin(fit.loc[fit.Tool == m.tool, "source_row"])])
    train = pd.concat(frames, ignore_index=True)
    assert len(train) == len(fit)
    ref = reference(train, model, c)
    joblib.dump(ref, out / "step_reference.joblib")
    cols = np.array(ref["cols"])
    rows = []
    parts = []
    for m in manifest.itertuples():
        d = pd.read_pickle(CACHE / m.cache)
        z = deviations(d, ref)
        t = d.time.to_numpy()
        q = np.abs(z).max(axis=1)
        f = b[(b.tool == m.tool) & (b.phase == "pre")].copy()
        # Same bounds as original step segments, including duplicate timestamps.
        groups = f.groupby(["phase", "anchor"])
        for w in a[(a.tool == m.tool) & (a.n > 0) & (a.phase != "post")].itertuples():
            i, j = t.searchsorted([w.start, w.stop])
            assert j - i == w.n
            strength = np.quantile(abs(z[i:j]), 0.95, axis=0)
            order = cols[np.argsort(-strength)]
            rows.append(
                {
                    "tool": m.tool,
                    "split": m.split,
                    "phase": w.phase,
                    "anchor": w.anchor,
                    "fault": w.fault,
                    "score": np.quantile(q[i:j], 0.95),
                    "top": order[0],
                    "cool_top3": bool(
                        set(order[:3]) & {"FLOWCOOLFLOWRATE", "FLOWCOOLPRESSURE"}
                    ),
                }
            )
            if w.phase == "pre":
                step = (
                    groups.get_group((w.phase, w.anchor))
                    .sort_values(["first", "source_first"])
                    .copy()
                )
                edges = i + np.r_[0, step.n.to_numpy().cumsum()]
                assert edges[-1] == j and np.array_equal(t[edges[:-1]], step["first"])
                peak = np.array(
                    [abs(z[l:r]).mean(axis=0) for l, r in itertools.pairwise(edges)]
                )
                step["sensor"] = cols[peak.argmax(axis=1)]
                step["deviation"] = peak.max(axis=1)
                parts.append(
                    step[
                        [
                            "tool",
                            "anchor",
                            "split",
                            "stream",
                            "recipe",
                            "step",
                            "first",
                            "last",
                            "n",
                            "sensor",
                            "deviation",
                        ]
                    ]
                )
    results = pd.DataFrame(rows)
    h = results.query("phase=='control' and split=='val'").score.quantile(c["quantile"])
    results["alert"] = results.score > h
    results.to_csv(out / "deviation.csv", index=False)
    pd.concat(parts).sort_values(
        ["tool", "anchor", "deviation"], ascending=[True, True, False]
    ).to_csv(out / "deviation_steps.csv", index=False)
    test = results[results.split == "test"]
    metrics = binary(test.phase.eq("pre").astype(int), test.score, h)
    metrics.update(
        threshold=h, cool_top3=test.groupby("phase").cool_top3.sum().to_dict()
    )
    (out / "deviation.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))
    print(metrics)


if __name__ == "__main__":
    main()
