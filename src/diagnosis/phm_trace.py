"""Event-aligned PHM review. Intervals are half-open in source time units."""

import itertools

import numpy as np

from src.datasets.phm_trace import near


def intervals(d, e, c):
    r, p = c["radius"], c["control_period"]
    t, f = d.time.to_numpy(), e.time.to_numpy()
    # Periodic controls stay at least one radius from every recorded event.
    starts = np.unique(t[t % p < r] // p * p)
    for a in starts[~near(starts + r / 2, f, 1.5 * r)]:
        yield "control", a + r, a, a + r, ""
    for i, end in enumerate(f):
        # Do not reuse pre-event rows for a later event of the same tool.
        a = max(end - r, f[i - 1] + 1) if i else end - r
        b = min(end + r + 1, f[i + 1]) if i + 1 < len(f) else end + r + 1
        yield "pre", end, a, end, e.fault_name.iloc[i]
        yield "post", end, end + 1, b, e.fault_name.iloc[i]


def slices(d, e, c):
    t = d.time.to_numpy()
    for phase, anchor, a, b, fault in intervals(d, e, c):
        i, j = t.searchsorted([a, b])
        yield (
            {"phase": phase, "anchor": anchor, "start": a, "stop": b, "fault": fault},
            slice(i, j),
        )


def clean(d, features):
    return d[features].replace([np.inf, -np.inf], np.nan)


def residuals(d, model):
    x = clean(d, model["features"]).fillna(model["median"])
    z = model["scaler"].transform(x)
    p = model["pca"]
    return (z - p.inverse_transform(p.transform(z))) ** 2


def segments(d, gap):
    keys = ["stage", "Lot", "runnum", "recipe", "recipe_step"]
    changes = d[keys].ne(d[keys].shift()).any(axis=1) | d.time.diff().gt(gap)
    return np.r_[np.flatnonzero(changes), len(d)]


def review(d, e, model, c, split):
    errors = residuals(d, model)
    score = errors.sum(axis=1)
    edges = segments(d, c["max_gap"])
    t = d.time.to_numpy()
    ids = ["stage", "Lot", "runnum", "recipe"]
    stream = (
        (d[ids].ne(d[ids].shift()).any(axis=1) | d.time.diff().gt(c["max_gap"]))
        .cumsum()
        .to_numpy()
    )
    cols = model["features"]
    index = d[
        ["stage", "Lot", "runnum", "recipe", "recipe_step", "source_row"]
    ].to_numpy()
    episodes, details = [], []
    for meta, sl in slices(d, e, c):
        i, j = sl.start, sl.stop
        key = dict(tool=e.Tool.iloc[0], split=split, **meta)
        row = dict(**key, n=j - i)
        episodes.append(row)
        if j == i:
            continue
        q = score[sl]
        total = errors[sl].sum(axis=0)
        row.update(
            first=t[i],
            last=t[j - 1],
            score=np.quantile(q, 0.95),
            peak_time=t[i + q.argmax()],
            lag=meta["anchor"] - t[j - 1],
            top_sensor=cols[total.argmax()],
        )
        for k, v in zip(cols, total / total.sum().clip(min=1e-12)):
            row["share_" + k] = v
        for k in ("FLOWCOOLPRESSURE", "FLOWCOOLFLOWRATE"):
            row["rank_" + k] = 1 + int((total > total[cols.index(k)]).sum())
        bounds = np.r_[
            i, edges[edges.searchsorted(i, side="right") : edges.searchsorted(j)], j
        ]
        for a, b in itertools.pairwise(bounds):
            stage, lot, run, recipe, step, source = index[a]
            ref = model["ref"].get((recipe, step), model["global"])
            local = errors[a:b].sum(axis=0)
            avg = local.sum() / (b - a)
            details.append(
                dict(
                    **key,
                    stream=stream[a],
                    stage=stage,
                    lot=lot,
                    run=run,
                    recipe=recipe,
                    step=step,
                    first=t[a],
                    last=t[b - 1],
                    source_first=source,
                    source_last=index[b - 1, -1],
                    n=b - a,
                    mean_q=avg,
                    z=(avg - ref[0]) / max(ref[1], 1e-8),
                    reference="recipe_step"
                    if (recipe, step) in model["ref"]
                    else "global",
                    top_sensor=cols[local.argmax()],
                    top_share=local.max() / max(local.sum(), 1e-12),
                )
            )
    return episodes, details
