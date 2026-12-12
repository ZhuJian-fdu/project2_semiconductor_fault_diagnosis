import numpy as np
import pandas as pd

from src.datasets.phm2018 import warning
from src.datasets.preprocessing import prepare
from src.diagnosis.temporal import intervals, overlap
from src.evaluation.metrics import events, multiclass


def test_warning():
    d = pd.DataFrame({"time": [0, 1, 2, 3, 4, 5, 6, 7]})
    a = warning(d, pd.DataFrame({"time": [4]}), 2)
    assert list(a.y) == [0, 0, 1, 1, 0]
    assert list(a.time) == [0, 1, 2, 3, 5]


def test_alarm():
    assert intervals([0, 1, 0, 1, 1, 0], 0.5, 2) == [(3, 4)]
    assert list(
        overlap(np.array([[0, 1], [1, -1]]), np.array([[[0], [2]], [[4], [100]]]))[:, 0]
    ) == [0, 3]


def test_events(tmp_path):
    d = pd.DataFrame(
        {
            "time": [150, 161, 177] * 2,
            "run": [1] * 3 + [2] * 3,
            "score": [1, 1, 1, 0, 0, 1],
            "y": [0, 1, 1] * 2,
        }
    )
    r = events(d, 0.5, 2, tmp_path)
    assert (
        r["mean_delay"] == 48 and r["missed_events"] == 1 and r["event_recall"] == 0.5
    )


def test_multiclass():
    assert multiclass([0, 1, 2], np.eye(3))["macro_f1"] == 1


def test_padding(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    d = pd.DataFrame(
        {
            "run": [0, 0, 1, 2],
            "time": [1, 2, 1, 1],
            "step": 1,
            "lot": 1,
            "y": 0,
            "split": ["train", "train", "val", "test"],
            "sensor": [0, 1, 2, 3],
        }
    )
    b = prepare(
        d,
        ["sensor"],
        {
            "name": "toy",
            "variant": "a",
            "step_norm": False,
            "step_windows": True,
            "window_size": 3,
            "stride": 1,
            "dataset": "tep",
        },
    )
    assert b["x"].shape == (3, 3, 1)
    assert np.all(b["x"][~b["mask"]] == 0)
    assert b["mask"].sum() == len(d)


def test_unsupported_class():
    result = multiclass([0, 0], np.eye(2))
    assert result["support"] == [2, 0] and result["recall"][1] is None


def test_phm_types():
    events = pd.DataFrame({"time": [4, 4, 8], "mode": [1, 1, 3]})
    frame = warning(pd.DataFrame({"time": [1, 2, 4, 7, 8]}), events, 2)
    assert list(frame.y) == [0, 1, 3]


def test_official_train_has_no_supervised_track():
    from src.evaluation.benchmark import models

    assert "tcn" not in models({"dataset": "st_awfd", "protocol": "official"})
    assert "tcn" in models({"dataset": "st_awfd", "protocol": "grouped"})
