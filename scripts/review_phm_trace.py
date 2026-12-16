"""Verify coverage and build a local step-level case review."""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import yaml
from matplotlib import pyplot as plt


def main():
    root = Path(__file__).resolve().parents[1]
    seed = yaml.safe_load((root / "configs/phm_trace.yaml").read_text())["seed"]
    out = root / "outputs/phm_trace" / str(seed)
    cfg = json.loads((out / "config.json").read_text())
    a = pd.read_csv(out / "episodes.csv")
    b = pd.read_csv(out / "segments.csv")
    m = pd.read_csv(out / "manifest.csv")
    r = json.loads((out / "metrics.json").read_text())
    k = ["tool", "phase", "anchor"]
    assert m.tool.is_unique and a.groupby("tool").split.nunique().max() == 1
    assert not a.duplicated(k).any()
    assert (b["first"] >= b.start).all() and (b["last"] < b.stop).all()
    for phase in ["pre", "post"]:
        assert a.phase.eq(phase).sum() == m.events.sum()
    valid = a[a.n > 0].copy()
    assert valid.set_index(k).n.sort_index().equals(b.groupby(k).n.sum().sort_index())
    assert np.allclose(valid.filter(regex="^share_").sum(axis=1), 1)
    assert np.isclose(
        valid.query("split=='val' and phase=='control'").score.quantile(
            cfg["quantile"]
        ),
        r["threshold"],
    )
    test = valid.query("split=='test' and phase!='post'").copy()
    test["multi"] = test.max_steps.ge(cfg["min_steps"])
    test["hit"] = test.score > r["threshold"]
    assert test.query("phase=='pre'").hit.sum() == r["tp"]
    assert test.query("phase=='control'").hit.sum() == r["fp"]
    summary = test.groupby(["tool", "phase", "multi"]).agg(
        episodes=("n", "size"), alarms=("hit", "sum"), cool_top3=("cool_top3", "sum")
    )
    summary.to_csv(out / "by_tool.csv")
    choices = test.query("phase=='pre' and multi").sort_values(["tool", "anchor"])
    if choices.empty:
        print("No multi-step test event")
        return
    case = choices.iloc[0]
    steps = b[(b.tool == case.tool) & (b.anchor == case.anchor) & (b.phase == "pre")]
    steps.to_csv(out / "example.csv", index=False)
    top = steps.head(8).iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    axes[0].barh(range(len(top)), top.z, color="#167D83")
    axes[0].set_yticks(
        range(len(top)),
        [
            f"R{int(x.recipe)} / step {int(x.step)} / t {int(x.first - case.anchor)}"
            for x in top.itertuples()
        ],
    )
    axes[0].set_title("Process segments by standardized deviation")
    axes[0].set_xlabel("Mean Q relative to reference (z)")
    share = case.filter(regex="^share_").astype(float).nlargest(8).sort_values() * 100
    axes[1].barh(share.index.str.removeprefix("share_"), share, color="#42649F")
    axes[1].set_title("Sensor contribution across the pre-event interval")
    axes[1].set_xlabel("Share of squared residuals (%)")
    fig.suptitle(f"{case.tool}   |   {case.anchor}   |   {case.fault}", fontsize=14)
    fig.savefig(out / "example.png", dpi=150)
    plt.close(fig)
    print(
        summary,
        case[
            ["tool", "anchor", "fault", "n", "score", "hit", "max_steps", "top_sensor"]
        ],
        steps.head(2).T,
        sep="\n",
    )


if __name__ == "__main__":
    main()
