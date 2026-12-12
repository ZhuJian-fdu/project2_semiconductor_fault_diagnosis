import json
from pathlib import Path

import joblib

from src.evaluation.metrics import evaluate
from src.models.isolation_forest import Forest
from src.models.pca import Monitor


def run(b: dict, c: dict, train: bool = True):
    """训练或载入最佳模型，返回指标、模型、窗口分数、残差与报告路径。"""
    model = c["model"]
    key = Path(c["name"]) / c["variant"] / model / str(c["seed"])
    p = Path("outputs/checkpoints") / key
    p.mkdir(exist_ok=True, parents=True)
    m = b["m"]
    if model in ["pca", "isolation_forest"]:
        file = p / "best.joblib"
        if train:
            i = ((m.split == "train") & (m.y == 0)).values
            net = (Monitor if model == "pca" else Forest)(c).fit(
                b["x"][i], b["mask"][i], m.step.values[i]
            )
            joblib.dump(net, file)
        net = joblib.load(file)
        if len(m) > 50000:
            import numpy as np

            scores = []
            controls = []
            for start in range(0, len(m), 10000):
                sl = slice(start, start + 10000)
                scores.append(
                    net.score(b["x"][sl], b["mask"][sl], m.step.values[sl])[0]
                )
                if model == "pca":
                    controls.append(net.t2)
            s, error = np.concatenate(scores), None
            if controls:
                net.t2 = np.concatenate(controls)
        else:
            s, error = net.score(b["x"], b["mask"], m.step.values)
    else:
        from .deep import learn

        net, s, error = learn(b, c, p, train)
    path = Path("outputs/reports") / key
    result = evaluate(b, s, c, path)
    (path / "config.json").write_text(json.dumps(c, indent=2))
    return result, net, s, error, path
