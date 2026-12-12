from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", font_scale=0.85)


def save(name, title, x="", y=""):
    p = Path("outputs/figures") / name
    p.parent.mkdir(parents=True, exist_ok=True)
    plt.title(title)
    if x:
        plt.xlabel(x)
    if y:
        plt.ylabel(y)
    plt.tight_layout()
    for ext in ["png", "pdf"]:
        plt.savefig(str(p) + "." + ext, dpi=300, bbox_inches="tight")
    plt.close()


def explore(d, f, source, c):
    name = c["name"] + "/"
    p = Path("outputs/reports") / name
    p.mkdir(parents=True, exist_ok=True)
    runs = d.groupby("run").size()
    labels = d.groupby("run").y.max()
    files = {
        str(t): t.stat().st_size
        for t in Path("data/raw", c["dataset"]).rglob("*")
        if t.is_file() and (c["dataset"] != "st_awfd" or c["part"] in t.name)
    }
    pd.Series(
        {
            "source": source,
            "files": files,
            "shape": d.shape,
            "runs": len(runs),
            "sensors": len(f),
            "duplicates": int(d.duplicated().sum()),
            "length": runs.describe().to_dict(),
            "steps": d.step.value_counts().to_dict(),
            "labels": labels.value_counts().to_dict(),
            "rows": d.y.value_counts().to_dict(),
        }
    ).to_json(p / "eda.json", indent=2)
    d[f].describe().T.assign(missing=d[f].isna().sum()).to_csv(p / "sensors.csv")
    corr = d[f].corr()
    corr.to_csv(p / "correlation.csv")
    sns.heatmap(corr, cmap="vlag", center=0)
    save(name + "correlation", "Sensor correlations")
    for key, a in [("status", (labels > 0).astype(int)), ("classes", labels)]:
        a.value_counts().sort_index().plot.bar()
        save(name + key, "Run labels", "Class", "Runs")
    sns.boxplot(data=d, x="step", y=f[0], showfliers=False)
    save(name + "steps", "Signal by process step")
    for state, g in labels.groupby(labels > 0):
        z = d[d.run == g.index[0]].sort_values("time")
        plt.plot(z.time, z[f[0]], label="Positive run" if state else "Normal run")
    plt.legend()
    save(name + "signals", "Released measurements", "Source time", f[0])


def detail(b, c, result, net, s, error, path):
    import numpy as np
    from sklearn.metrics import precision_recall_curve, roc_curve

    key = path.relative_to("outputs/reports")
    pred = pd.read_csv(path / "predictions.csv")
    test = pred[pred.split == "test"]
    model = c["model"]
    title = f"{c['name']} / {model}"
    y = (test.y > 0).astype(int)
    if y.nunique() == 2:
        fpr, tpr, _ = roc_curve(y, test.score)
        plt.plot(fpr, tpr)
        save(key / "roc", title + " ROC", "False positive rate", "True positive rate")
        p, r, _ = precision_recall_curve(y, test.score)
        plt.plot(r, p)
        save(key / "pr", title + " PR", "Recall", "Precision")
    sns.heatmap(
        [[result["tn"], result["fp"]], [result["fn"], result["tp"]]],
        annot=True,
        fmt="g",
        cmap="Blues",
    )
    save(key / "confusion", title, "Predicted", "Observed")
    if (path / "classes.json").exists():
        class_plot(path)
    if model == "pca":
        plt.plot(
            np.arange(1, 1 + net.models[None].n_components_),
            net.models[None].explained_variance_ratio_.cumsum(),
            marker="o",
        )
        save(
            key / "variance", title, "Components retained", "Cumulative variance ratio"
        )
        m = b["m"]
        _fig, axes = plt.subplots(2, 1)
        for ax, z, l in zip(axes, [net.t2, s], ["Hotelling T²", "SPE"]):
            ax.plot(z[m.split == "test"], lw=0.7)
            ax.axhline(
                np.quantile(z[(m.split == "val") & (m.y == 0)], c["quantile"]),
                color="r",
                ls="--",
                label="Validation reference",
            )
            ax.set_ylabel(l)
            ax.legend()
        save(key / "control", "Window index", "Test window")
    elif model == "isolation_forest":
        sns.histplot(x=test.score, hue=y, bins=35, element="step")
        save(key / "distribution", title, "Score", "Count")
    else:
        pd.read_csv(Path("outputs/logs") / key / "loss.csv").set_index("epoch")[
            ["train", "val"]
        ].plot()
        save(key / "loss", title, "Epoch", "Loss")
        if error is not None:
            import torch

            i = b["m"].query("split=='test'").index[0]
            u = torch.as_tensor(b["x"][i : i + 1], device=next(net.parameters()).device)
            mask = torch.as_tensor(b["mask"][i : i + 1], device=u.device)
            with torch.no_grad():
                out = net(u, mask)
            plt.plot(u[mask][:, 0].cpu(), label="Observed")
            plt.plot(out[mask][:, 0].cpu(), label="Reconstructed")
            plt.legend()
            save(key / "reconstruction", title, "Sample", b["f"][0] + " (scaled)")
    if (path / "events.csv").exists():
        delays = pd.read_csv(path / "events.csv").delay_minutes.dropna()
        if len(delays):
            plt.hist(delays, bins=20)
            save(key / "delay", title + " detected events", "Delay (min)", "Count")


def compare(root, t):
    keys = ["macro_f1", "recall", "ap", "far"]
    for name, variants in {
        "models": ["base"],
        "windows": ["base", "short", "long"],
        "steps_ablation": ["base", "step_norm", "global_windows", "step_pca"],
        "structure": ["base", "plain", "dilated", "no_dilation"],
        "latent": ["base", "latent8"],
    }.items():
        a = t[t.variant.isin(variants)]
        if name != "models":
            if a.variant.nunique() < 2:
                continue
            a = a[a.model.isin(a[a.variant != "base"].model)]
            a = a[a.seed == a.seed.min()]
        a.groupby(["track", "model", "variant"])[keys].mean().plot.bar(
            figsize=(10, 6), rot=32
        )
        save(
            root.name + "/" + name,
            root.name + " / " + name,
            "Track, model, setting",
            "Metric",
        )


def class_plot(path):
    import json

    matrix = json.loads((path / "classes.json").read_text())["matrix"]
    key = path.relative_to("outputs/reports")
    if len(matrix) > 5:
        plt.figure(figsize=(13, 10))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", annot_kws={"size": 8})
    save(
        key / "fault_confusion",
        f"{key.parts[0]} / {key.parts[2]} fault classes",
        "Predicted",
        "Observed",
    )
