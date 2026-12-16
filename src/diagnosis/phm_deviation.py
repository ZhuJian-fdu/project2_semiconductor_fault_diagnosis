"""Per-channel deviations from recipe/step training references."""

import numpy as np
import pandas as pd

from src.diagnosis.phm_trace import clean

KEYS = ["recipe", "recipe_step"]


def reference(d, model, c):
    cols = model["features"]
    x = clean(d, cols).fillna(model["median"])
    g = x.groupby([d[k] for k in KEYS])
    enough = g.size().ge(c["min_reference"])
    return {
        "mean": g.mean()[enough],
        "std": g.std(ddof=0)[enough],
        "global_mean": x.mean(),
        "global_std": x.std(ddof=0),
        "cols": cols,
        "median": model["median"],
    }


def deviations(d, ref):
    cols = ref["cols"]
    x = clean(d, cols).fillna(ref["median"]).to_numpy()
    keys = pd.MultiIndex.from_frame(d[KEYS])
    mu = ref["mean"].reindex(keys).fillna(ref["global_mean"]).to_numpy()
    sd = ref["std"].reindex(keys).fillna(ref["global_std"]).to_numpy()
    # A fixed floor prevents near-constant step readings dominating all rankings.
    return (x - mu) / np.maximum(sd, 0.1 * ref["global_std"].to_numpy())
