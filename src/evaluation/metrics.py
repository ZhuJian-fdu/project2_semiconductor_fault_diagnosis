import numpy as np
import pandas as pd
from sklearn import metrics as sk


def binary(y, s, threshold: float) -> dict:
    pred = s > threshold
    tn, fp, fn, tp = sk.confusion_matrix(y, pred, labels=[0, 1]).ravel().tolist()
    both = len(set(y)) == 2
    return {
        "accuracy": sk.accuracy_score(y, pred),
        "precision": sk.precision_score(y, pred, zero_division=0),
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": sk.f1_score(y, pred, zero_division=0),
        "macro_f1": sk.f1_score(
            y, pred, average="macro", labels=[0, 1], zero_division=0
        ),
        "balanced": sk.balanced_accuracy_score(y, pred) if both else None,
        "roc_auc": sk.roc_auc_score(y, s) if both else None,
        "ap": sk.average_precision_score(y, s) if both else None,
        "far": fp / (tn + fp) if tn + fp else None,
        "miss": fn / (fn + tp) if fn + tp else None,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def evaluate(b, s, c, path):
    m = b["m"].assign(score=s)
    g = m.groupby("bag").agg(
        {"run": "first", "split": "first", "y": "first", "score": "mean"}
    )
    if c["model"] in ("cnn1d", "tcn") and c.get("classes", 1) == 1:
        from scipy.special import expit

        g["probability"] = expit(g.score)
        m["probability"] = expit(m.score)
    val = g[(g.split == "val") & (g.y == 0)]
    h = float(val.score.quantile(c["quantile"]))
    if not np.isfinite(h):
        raise ValueError("Need normal validation samples")
    test = g[g.split == "test"]
    path.mkdir(parents=True, exist_ok=True)
    g.assign(pred=g.score > h).to_csv(path / "predictions.csv")
    m.to_csv(path / "scores.csv", index=False)
    result = dict(
        dataset=c["name"],
        variant=c["variant"],
        model=c["model"],
        seed=c["seed"],
        track="B" if c["model"] in ("cnn1d", "tcn") else "A",
        threshold=h,
        **binary((test.y > 0).astype(int), test.score, h),
    )
    if c["dataset"] == "tep":
        result.update(events(m[m.split == "test"], h, c["consecutive"], path))
    if c.get("classes", 1) > 1 and c["model"] in ("cnn1d", "tcn"):
        import json

        (path / "classes.json").write_text(
            json.dumps(multiclass(test.y, b["logits"][test.index]), indent=2)
        )
    pd.DataFrame([result]).to_csv(path / "metrics.csv", index=False)
    print(result, flush=True)
    return result


def multiclass(y, logits):
    pred = logits.argmax(1)
    labels = np.arange(logits.shape[1])
    support = np.bincount(y, minlength=len(labels))
    return {
        "support": support.tolist(),
        "accuracy": sk.accuracy_score(y, pred),
        "macro_precision": sk.precision_score(
            y, pred, average="macro", labels=labels, zero_division=0
        ),
        "macro_recall": sk.recall_score(
            y, pred, average="macro", labels=labels, zero_division=0
        ),
        "macro_f1": sk.f1_score(
            y, pred, average="macro", labels=labels, zero_division=0
        ),
        "weighted_f1": sk.f1_score(y, pred, average="weighted", zero_division=0),
        "recall": [
            float(v) if count else None
            for v, count in zip(
                sk.recall_score(y, pred, labels=labels, average=None, zero_division=0),
                support,
            )
        ],
        "matrix": sk.confusion_matrix(y, pred, labels=labels).tolist(),
    }


def events(test, h, n, path):
    """按窗口末端在线决策。注入前的连续计数不能延续到注入后。"""
    from src.diagnosis.temporal import intervals

    rows = []
    for run, d in test.groupby("run"):
        fault = d.y.max() > 0
        before = d[d.time <= 160] if fault else d
        false = len(intervals(before.score, h, n))
        after = d[d.time > 160]
        alarms = intervals(after.score, h, n) if fault else []
        delay = (
            (int(after.time.iloc[alarms[0][0] + n - 1]) - 161) * 3 if alarms else None
        )
        rows.append(
            {
                "run": run,
                "fault": int(d.y.max()),
                "pre_alarms": false if fault else 0,
                "false_events": false,
                "delay_minutes": delay,
                "missed": fault and not alarms,
            }
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(path / "events.csv", index=False)
    hit = frame.delay_minutes.count()
    misses = frame.missed.sum()
    false = frame.false_events.sum()
    recall = hit / max(1, hit + misses)
    return {
        "event_precision": hit / max(1, hit + false),
        "event_recall": recall,
        "event_f1": 2 * hit / max(1, 2 * hit + false + misses),
        "missed_events": misses,
        "missed_event_rate": 1 - recall,
        "pre_alarms": frame.pre_alarms.sum(),
        "mean_delay": frame.delay_minutes.mean(),
        "fault_detection_rate": (test.score[test.y > 0] > h).mean(),
    }
