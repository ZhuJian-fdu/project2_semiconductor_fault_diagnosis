"""复现论文式子实验，三档 PCA 与中间档 CNN。"""

import gc

import pandas as pd
import yaml
from main import ROOT

from src.datasets.phm2018 import read
from src.datasets.preprocessing import prepare
from src.diagnosis.report import diagnose
from src.training.trainer import run
from src.visualization.plots import detail, explore


def study():
    c = yaml.safe_load((ROOT / "configs/phm2018.yaml").read_text())
    rows = []
    for h in [c["horizon"]] + [a for a in c["horizons"] if a != c["horizon"]]:
        cfg = dict(c, variant="base", name=f"phm_{h}", horizon=h)
        d, f, source = read(cfg)
        main_horizon = h == c["horizon"]
        if main_horizon:
            explore(d, f, source, cfg)
        b = prepare(d, f, cfg)
        for model in ["pca", "cnn1d"] if main_horizon else ["pca"]:
            experiment = dict(cfg, model=model)
            output = run(b, experiment)
            rows.append(output[0])
            pd.DataFrame(rows).to_csv(
                ROOT / "outputs/reports/phm_sensitivity.csv", index=False
            )
            if main_horizon:
                detail(b, experiment, *output)
                diagnose(b, experiment, *output)
            del output
        del b, d
        gc.collect()


if __name__ == "__main__":
    study()
