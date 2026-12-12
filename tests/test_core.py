import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from src.datasets.preprocessing import normalize, split, windows
from src.evaluation.metrics import binary
from src.models.autoencoder import Autoencoder
from src.models.cnn1d import CNN
from src.models.isolation_forest import Forest
from src.models.pca import Monitor

with open("configs/st_awfd.yaml") as stream:
    c = yaml.safe_load(stream)


def test_read():
    from pathlib import Path

    from src.datasets.st_awfd import read

    if not Path("data/raw/st_awfd/D2.zip").exists():
        pytest.skip("Download D2")
    d, f, _ = read("D2")
    assert len(f) == 20 and d.run.nunique() == 1156


def test_split():
    d = pd.DataFrame({"run": np.arange(100) // 2, "y": 0, "test": np.arange(100) >= 80})
    assert split(d, c).groupby("run").split.nunique().max() == 1


def test_scaler():
    d = pd.DataFrame(
        {
            "a": [0, 2, 100],
            "split": ["train", "train", "test"],
            "y": 0,
            "step": [1, 1, 2],
        }
    )
    x, _, _ = normalize(d, ["a"], dict(c, step_norm=True))
    assert x[-1] == 99


def test_windows():
    d = pd.DataFrame({"run": [1] * 5 + [2] * 2, "step": [1, 1, 2, 2, 1, 1, 1]})
    ix, _a, _b = windows(d, 3, 1)
    assert ix.shape == (4, 3) and (ix >= 0).sum() == 7
    for row in ix:
        assert d.iloc[row[row >= 0]].drop_duplicates().shape[0] == 1


@pytest.mark.parametrize("model", [Monitor, Forest])
def test_score(model):
    x = np.random.default_rng(1).normal(size=(100, 8, 3))
    x[:, :, 2] = x[:, :, 1]
    m = np.ones(x.shape[:2], bool)
    s = np.ones(len(x))
    net = model(c).fit(x, m, s)
    a, _ = net.score(x, m, s)
    x[:, :, 2] += 50
    b, _ = net.score(x, m, s)
    assert b.mean() > a.mean()


def test_models(tmp_path):
    x = torch.rand(3, 64, 5)
    mask = torch.ones(3, 64, dtype=torch.bool)
    assert Autoencoder(64, 5, 8)(x).shape == x.shape
    net = CNN(5, c, 1)
    assert net(x, mask).shape == (3, 1)
    torch.save(net.state_dict(), tmp_path / "m")
    copy = CNN(5, c, 1)
    copy.load_state_dict(torch.load(tmp_path / "m", weights_only=True))
    torch.testing.assert_close(net(x, mask), copy(x, mask))


def test_metric():
    r = binary([0, 0, 1, 1], np.array([0.0, 0.9, 0.3, 1]), 0.5)
    assert r["macro_f1"] == r["far"] == r["miss"] == 0.5


def test_causal():
    from src.models.tcn import TCN

    x = torch.randn(2, 64, 5)
    mask = torch.ones(2, 64, dtype=torch.bool)
    net = TCN(5, dict(c, model="tcn_ae"), 1).eval()
    assert net.receptive_field == 29
    y = net(x, mask)
    x[:, 30:] += 100
    torch.testing.assert_close(y[:, :30], net(x, mask)[:, :30])
    assert TCN(5, dict(c, model="tcn"), 4)(x, mask).shape == (2, 4)
