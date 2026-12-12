"""核查本地运行结果、拆分、图表和检查点，导出精简结果。"""

import json
import shutil

import pandas as pd
from main import ROOT

from src.visualization.plots import class_plot


def verify():
    reports = ROOT / "outputs/reports"
    dst = ROOT / "docs/results"
    dst.mkdir(exist_ok=True, parents=True)
    rows = []
    for file in reports.glob("*/*/*/*/metrics.csv"):
        path = file.parent
        key = path.relative_to(reports)
        model = key.parts[2]
        weights = ROOT / "outputs/checkpoints" / key
        assert (
            weights
            / ("best.joblib" if model in ("isolation_forest", "pca") else "best.pt")
        ).stat().st_size > 0
        cfg = json.loads((path / "config.json").read_text())
        pred = pd.read_csv(path / "predictions.csv")
        assert pred.groupby("run").split.nunique().max() == 1
        r = pd.read_csv(file).iloc[0]
        val = pred[(pred.split == "val") & (pred.y == 0)]
        assert abs(val.score.quantile(cfg["quantile"]) - r.threshold) < 1e-5
        assert r.tp + r.tn + r.fp + r.fn == (pred.split == "test").sum()
        if (path / "classes.json").exists():
            class_plot(path.relative_to(ROOT))
        if "smoke" not in str(key):
            rows.append(r)
    for file in (ROOT / "data/processed").glob("*/*/split.csv"):
        a = pd.read_csv(file)
        assert a.groupby("run").split.nunique().max() == 1
        if "tool" in a:
            assert a.groupby("tool").split.nunique().max() == 1
    figs = list((ROOT / "outputs/figures").rglob("*.png"))
    assert all(p.stat().st_size and p.with_suffix(".pdf").stat().st_size for p in figs)
    t = pd.DataFrame(rows).sort_values(["dataset", "variant", "model", "seed"])
    t.to_csv(dst / "metrics.csv", index=False)
    t[t.variant == "base"].groupby(["dataset", "track", "model"])[
        ["macro_f1", "recall", "ap", "far"]
    ].agg(["mean", "std"]).to_csv(dst / "summary.csv")
    for file in [
        "D2/models",
        "D2/windows",
        "D2/steps_ablation",
        "D2/base/pca/42/case_1_1",
        "D2_grouped/structure",
        "tep_10/base/tcn/42/delay",
    ]:
        p = ROOT / "outputs/figures" / (file + ".png")
        if p.exists():
            shutil.copyfile(p, dst / p.name)
    print(len(t), "non-smoke results,", len(figs), "PNG/PDF pairs checked")


if __name__ == "__main__":
    verify()
