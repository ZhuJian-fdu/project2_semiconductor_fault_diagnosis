from pathlib import Path

import numpy as np
import pandas as pd

from src.datasets.preprocessing import prepare
from src.training.trainer import run

from .metrics import binary

NORMAL = ["pca", "isolation_forest", "autoencoder", "tcn_ae"]
SUP = ["cnn1d", "tcn"]


def models(c):
    enabled = NORMAL.copy()
    if c["dataset"] != "st_awfd" or c["protocol"] == "grouped":
        enabled += SUP
    return [
        m
        for m in enabled
        if c.get("track", "all") in ("all", "A" if m in NORMAL else "B")
    ]


def variants(c):
    selected = models(c)
    for name, kw in [
        ("step_norm", {"step_norm": True}),
        ("global_windows", {"step_windows": False}),
        ("short", {"window_size": 32}),
        ("long", {"window_size": 128}),
        ("latent8", {"latent": 8}),
        ("step_pca", {"step_pca": True}),
        ("plain", {"dilations": [1, 1, 1], "residual": False}),
        ("dilated", {"residual": False}),
        ("no_dilation", {"dilations": [1, 1, 1]}),
    ]:
        if name == "latent8":
            subset = ["autoencoder"]
        elif name == "step_pca":
            subset = ["pca"]
        elif name in ("plain", "dilated", "no_dilation"):
            subset = ["tcn" if "tcn" in selected else "tcn_ae"]
        else:
            subset = ["autoencoder", "tcn" if "tcn" in selected else "tcn_ae"]
        for model in subset:
            if model in selected:
                yield dict(c, **kw, model=model, variant=name)


def robust(b, c, result, net, s, error, path):
    from src.models.pca import Monitor

    if not isinstance(net, Monitor):
        return
    m = b["m"]
    i = (m.split == "test").values
    rng = np.random.default_rng(c["seed"])
    x = b["x"][i]
    rows = []
    original_t2 = net.t2
    for kind in ["noise", "sensor_missing", "time_missing", "drift"]:
        z = x.copy()
        if kind == "noise":
            z += rng.normal(0, 0.1, z.shape)
        if kind == "sensor_missing":
            z[:, :, 0] = 0
        if kind == "time_missing":
            z[rng.random(z.shape[:2]) < 0.1] = 0
        if kind == "drift":
            z[:, :, 0] += np.linspace(0, 1, z.shape[1])
        score, _ = net.score(z, b["mask"][i], m.step.values[i])
        t = m[i].assign(score=score).groupby("bag").agg({"y": "first", "score": "mean"})
        rows.append(
            dict(
                artificial=kind,
                **binary((t.y > 0).astype(int), t.score, result["threshold"]),
            )
        )
    net.t2 = original_t2
    pd.DataFrame(rows).to_csv(path / "artificial.csv", index=False)


def benchmark(d, f, c, stage):
    root = Path("outputs/reports") / c["name"]
    root.mkdir(exist_ok=True, parents=True)
    jobs = []
    if stage != "run_ablation":
        jobs = [dict(c, model=m, seed=s) for s in c["seeds"] for m in models(c)]
    if stage in ["run_all", "run_ablation"] and not c.get("smoke"):
        jobs += list(variants(c))
    previous = None
    results = []
    for cfg in jobs:
        if previous != cfg["variant"]:
            b = prepare(d, f, cfg)
            previous = cfg["variant"]
        file = root / cfg["variant"] / cfg["model"] / str(cfg["seed"]) / "metrics.csv"
        reuse = c.get("reuse") and file.exists()
        if reuse:
            import json

            old = json.loads((file.parent / "config.json").read_text())
            for k in (
                "seed",
                "model",
                "window_size",
                "stride",
                "step_norm",
                "step_windows",
                "step_pca",
                "latent",
                "epochs",
                "lr",
                "weight_decay",
                "channels",
                "dilations",
                "kernel_size",
                "residual",
                "dropout",
                "trees",
                "variance",
                "batch_size",
                "protocol",
                "runs",
                "block_every",
                "horizon",
            ):
                if old.get(k) != cfg.get(k):
                    raise ValueError(f"Incompatible checkpoint setting: {k}")
        output = run(b, cfg, train=not reuse)
        results.append(output[0])
        if cfg["variant"] == "base" and cfg["seed"] == c["seed"]:
            robust(b, cfg, *output)
            if stage == "run_all":
                from src.diagnosis.report import diagnose
                from src.visualization.plots import detail

                detail(b, cfg, *output)
                diagnose(b, cfg, *output)
        pd.DataFrame(results).to_csv(root / "running.csv", index=False)
    return summarize(root, results, stage)


def summarize(root, rows, stage):
    t = pd.DataFrame(rows)
    t.to_csv(root / (stage + ".csv"), index=False)
    summary = t.groupby(["variant", "track", "model"])[
        ["macro_f1", "recall", "ap", "far"]
    ].agg(["mean", "std"])
    summary.to_csv(root / (stage + "_summary.csv"))
    return t
