import json

import numpy as np
import pandas as pd

from src.visualization.plots import plt, save, sns

from .sensor import explain
from .temporal import intervals, overlap


def diagnose(b, c, result, net, s, error, path):
    m = b["m"].assign(score=s)
    normal = m[(m.split == "train") & (m.y == 0)]
    val = m[(m.split == "val") & (m.y == 0)]
    h = val.score.quantile(c["quantile"])
    pred = pd.read_csv(path / "predictions.csv")
    test = pred[pred.split == "test"]
    # 各类别与预测组合各取一例
    for (label, status), g in test.groupby(["y", "pred"]):
        if c["dataset"] == "tep" and label not in (0, 1, 3, 9, 15):
            continue
        r = g.iloc[0]
        rows = m[(m.run.astype(str) == str(r.run)) & (m.split == "test")]
        idx = rows.index.to_numpy()
        ix = b["ix"][idx]
        data = b["d"].iloc[ix[ix >= 0].min() : ix.max() + 1]
        times = data.time.to_numpy()
        attr, evidence = explain(net, b, idx, s, error, c)
        heat = overlap(ix, attr)
        curve = overlap(ix, np.broadcast_to(s[idx, None, None], (*ix.shape, 1)))[:, 0]
        spans = intervals(curve, h, c["consecutive"])
        steps = []
        for step, part in rows.groupby("step"):
            ref = normal[normal.step == step].score
            if len(ref) < 10:
                ref = normal.score
            a = part.score
            steps.append(
                {
                    "step": step,
                    "mean": a.mean(),
                    "maximum": a.max(),
                    "p95": a.quantile(0.95),
                    "ratio": (a > h).mean(),
                    "z": (a.mean() - ref.mean()) / max(ref.std(ddof=0), 1e-8),
                }
            )
        table = pd.DataFrame(steps).sort_values("z", ascending=False)
        weights = heat.mean(0)
        sensors = pd.Series(weights / max(weights.sum(), 1e-15), index=b["f"]).nlargest(
            5
        )
        name = f"case_{int(label)}_{int(status)}"
        table.to_csv(path / (name + "_steps.csv"), index=False)
        pd.DataFrame(heat, columns=b["f"]).assign(
            time=times, score=curve, above=curve > h
        ).to_csv(path / (name + ".csv"), index=False)
        info = {
            "run": r.run,
            "truth": label,
            "prediction": status,
            "score": r.score,
            "threshold": result["threshold"],
            "window_threshold": h,
            "peak": times[curve.argmax()],
            "candidate_start": times[spans[0][0]] if spans else None,
            "intervals": [[times[i], times[j]] for i, j in spans],
            "windows": rows[rows.score > h][["start", "time"]].values.tolist(),
            "top_steps": table.step.head(3).tolist(),
            "top_sensors": sensors.to_dict(),
            "fault_type": int(b["logits"][int(r.bag)].argmax())
            if c.get("classes", 1) > 1 and c["model"] in ["cnn1d", "tcn"]
            else "N/A",
            "evidence": evidence,
            "limitations": "离线重叠平均。候选关联不证明物理原因，峰值不等于故障起点。非晶圆任务的预测针对所选窗口，图展示整条轨迹。",
            "endpoint": m.loc[m.bag == r.bag, "time"].iloc[-1],
        }
        (path / (name + ".json")).write_text(
            json.dumps(info, default=lambda v: v.item(), ensure_ascii=False, indent=2),
            encoding="utf8",
        )
        fig, axes = plt.subplots(3, 2, figsize=(12, 9))
        a, z, q, t, u, v = axes.flat
        a.plot(times, data[sensors.index[0]])
        a.set(title="Released signal", ylabel=sensors.index[0], xlabel="Source time")
        z.plot(times, curve)
        z.axhline(h, color="r", ls="--", label="Window threshold")
        z.legend()
        z.set(title="Offline score", xlabel="Source time")
        table.set_index("step").z.head(10).plot.bar(
            ax=q, title="Step score (training z)"
        )
        sensors.plot.barh(ax=t, title="Sensor contribution share")
        sns.heatmap(
            heat.T,
            rasterized=True,
            ax=u,
            yticklabels=b["f"],
            xticklabels=False,
            cmap="magma",
        )
        u.set(title="Attribution", xlabel="Ordered sample")
        v.plot(heat.mean(1))
        v.set(title="Mean contribution", xlabel="Ordered sample")
        fig.suptitle(f"{c['model']} | run {r.run} | class {label} | alarm {status}")
        plt.sca(v)
        save(str(path.relative_to("outputs/reports") / name), "Mean contribution")
