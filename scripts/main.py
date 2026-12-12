import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "2")
import pandas as pd
import yaml

from src.datasets import phm2018, st_awfd, tep
from src.datasets.preprocessing import prepare
from src.diagnosis.report import diagnose
from src.evaluation.benchmark import NORMAL, SUP, benchmark, models, robust
from src.training.trainer import run
from src.visualization.plots import compare, detail, explore


def main(stage):
    parser = argparse.ArgumentParser(description=stage)
    parser.add_argument("--config")
    parser.add_argument("--dataset", choices=["st_awfd", "phm2018", "tep"])
    parser.add_argument("--part", choices=["D1", "D2"])
    parser.add_argument("--protocol", choices=["official", "grouped"])
    parser.add_argument("--model", choices=NORMAL + SUP)
    parser.add_argument("--track", choices=["A", "B", "all"])
    parser.add_argument("--device")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--horizon", type=int)
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = Path(args.config or f"configs/{args.dataset or 'st_awfd'}.yaml")
    c = yaml.safe_load(config.read_text(encoding="utf8"))
    if args.dataset and args.dataset != c["dataset"]:
        parser.error("Dataset/config mismatch")
    c.update({k: v for k, v in vars(args).items() if v is not None and k != "config"})
    if args.seed is not None:
        c["seeds"] = [args.seed]
    if (
        args.model == "tcn"
        and c["dataset"] == "st_awfd"
        and c["protocol"] == "official"
    ):
        print("Official ST training is normal only. Using tcn_ae.")
        c["model"] = "tcn_ae"
    c["variant"] = "base"
    if c["dataset"] == "st_awfd":
        c["name"] = c["part"] + ("_grouped" if c["protocol"] == "grouped" else "")
        if args.model == "cnn1d" and c["protocol"] == "official":
            parser.error("Use --part D2 --protocol grouped for CNN")
    elif c["dataset"] == "tep":
        c["name"] = "tep_" + str(c["runs"])
    else:
        c["name"] = "phm_" + str(c["horizon"])
    if c.get("smoke"):
        c["name"] += "_smoke"
    if args.epochs:
        c["name"] += "_e" + str(args.epochs)
    download = stage == "download_data"
    if c["dataset"] == "st_awfd":
        if download and not args.part:
            st_awfd.read("D1", True)
        d, f, source = st_awfd.read(c["part"], download)
    else:
        d, f, source = (tep if c["dataset"] == "tep" else phm2018).read(c, download)
    print(c["name"], d.shape, len(f), "sensors", d.run.nunique(), "runs")
    if download:
        return
    if stage in ["analyze_data", "run_all"]:
        explore(d, f, source, c)
    if stage == "analyze_data":
        return
    if stage.startswith("run_"):
        if args.model:
            parser.error("Use --track to select benchmark models")
        t = benchmark(d, f, c, stage)
        root = Path("outputs/reports") / c["name"]
        if stage == "run_ablation":
            base = [
                root / "base" / m / str(c["seed"]) / "metrics.csv" for m in models(c)
            ]
            t = pd.concat([t] + [pd.read_csv(p) for p in base if p.exists()])
        compare(root, t)
        if c["dataset"] == "phm2018" and stage != "run_benchmark":
            for h in c["horizons"]:
                if h == c["horizon"]:
                    continue
                cfg = dict(c, horizon=h, name="phm_" + str(h), model="pca")
                a, features, _ = phm2018.read(cfg)
                run(prepare(a, features, cfg), cfg)
        return
    b = prepare(d, f, c)
    if stage == "prepare_data":
        return
    c.setdefault("model", "pca")
    output = run(b, c, stage == "train")
    if stage == "diagnose":
        diagnose(b, c, *output)
    else:
        robust(b, c, *output)
        detail(b, c, *output)
