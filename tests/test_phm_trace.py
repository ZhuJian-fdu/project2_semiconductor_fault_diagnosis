import numpy as np
import pandas as pd

from src.diagnosis.phm_trace import review, segments, slices
from src.training.phm_trace import fit_controls


def test_incident_bounds():
    d = pd.DataFrame({"time": np.arange(0, 81)})
    e = pd.DataFrame({"time": [20, 23, 70], "fault_name": ["a", "b", "c"]})
    c = {"radius": 5, "control_period": 20}
    groups = {
        (m["phase"], m["anchor"]): d.iloc[s].time.tolist() for m, s in slices(d, e, c)
    }
    assert groups["pre", 20] == list(range(15, 20))
    assert groups["pre", 23] == [21, 22]
    assert groups["post", 20] == [21, 22]
    assert groups["control", 45] == [40, 41, 42, 43, 44]
    assert ("control", 25) not in groups
    assert ("control", 65) not in groups


def test_post_does_not_change_pre(tmp_path):
    c = {
        "radius": 8,
        "control_period": 30,
        "fit_per_tool": 50,
        "seed": 42,
        "variance": 0.95,
        "min_reference": 2,
        "max_gap": 3,
    }
    t = np.arange(90)
    d = pd.DataFrame(
        {
            "time": t,
            "Tool": "a",
            "source_row": t,
            "stage": 1,
            "Lot": 1,
            "runnum": 1,
            "recipe": 1,
            "recipe_step": t // 5,
            "IONGAUGEPRESSURE": t,
            "FLOWCOOLFLOWRATE": t**2,
            "FLOWCOOLPRESSURE": t**3,
            "ETCHAUX2SOURCETIMER": t + 2,
        }
    )
    e = pd.DataFrame({"time": [50], "Tool": ["a"], "fault_name": ["x"]})
    path = tmp_path / "d.pkl"
    d.to_pickle(path)
    model, fit = fit_controls([(path, e, "train"), (None, e, "test")], c)
    assert not fit.source_row.between(42, 58).any()
    a, b = review(d, e, model, c, "test")
    d.loc[d.time >= 50, "FLOWCOOLPRESSURE"] = 1e9
    new, _ = review(d, e, model, c, "test")
    assert a[-2] == new[-2] and a[-1]["score"] != new[-1]["score"]
    assert sum(r["n"] for r in b if r["phase"] == "pre") == 8
    assert all(r["last"] < 50 for r in b if r["phase"] == "pre")
    d.loc[2:, "time"] += 10
    assert 2 in segments(d, 3)


def test_step_reference_uses_only_control_statistics():
    from src.diagnosis.phm_deviation import deviations, reference

    d = pd.DataFrame(
        {
            "recipe": [1] * 4,
            "recipe_step": [1, 1, 2, 2],
            "sensor": [1.0, 3.0, 11.0, 13.0],
        }
    )
    ref = reference(
        d,
        {"features": ["sensor"], "median": d[["sensor"]].median()},
        {"min_reference": 2},
    )
    q = pd.DataFrame(
        {"recipe": [1, 1, 99], "recipe_step": [1, 2, 1], "sensor": [2.0, 2.0, 7.0]}
    )
    np.testing.assert_allclose(deviations(q, ref).ravel(), [0.0, -10.0, 0.0])
