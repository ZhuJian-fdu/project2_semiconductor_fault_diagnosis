"""Retrospective PHM experiment, isolated from the original benchmark."""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
os.chdir(ROOT_DIR)
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import joblib
import pandas as pd
import yaml

from src.datasets.phm_trace import ROOT, extract, faults
from src.diagnosis.phm_trace import review
from src.evaluation.phm_trace import evaluate
from src.training.phm_trace import fit_controls


def main():
    c = yaml.safe_load(Path("configs/phm_trace.yaml").read_text())
    files = sorted(ROOT.glob("*.csv"))
    if len(files) != 20:
        raise FileNotFoundError("Expected all 20 PHM train files")
    out = Path("outputs/phm_trace") / str(c["seed"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(c, indent=2))
    with ProcessPoolExecutor(c["workers"]) as pool:
        paths = list(pool.map(extract, [(f, c) for f in files]))
    events = [faults(f) for f in files]
    tools = sorted({e.Tool.iloc[0] for e in events})
    if len(tools) != 20:
        raise ValueError("Duplicate tools")
    records = [
        (
            path,
            e,
            "train"
            if e.Tool.iloc[0] in tools[:14]
            else "val"
            if e.Tool.iloc[0] in tools[14:17]
            else "test",
        )
        for path, e in zip(paths, events)
    ]
    model, fit = fit_controls(records, c)
    fit.to_csv(out / "fit_rows.csv", index=False)
    rows, segments, manifest = [], [], []
    for path, e, split in records:
        d = pd.read_pickle(path)
        a, b = review(d, e, model, c, split)
        rows.extend(a)
        segments.extend(b)
        manifest.append(
            {
                "tool": e.Tool.iloc[0],
                "split": split,
                "events": len(e),
                "cache": path.name,
                "scanned": d.attrs["rows_scanned"],
                "retained": len(d),
            }
        )
        print(path.name, len(a), len(b), flush=True)
    pd.DataFrame(manifest).to_csv(out / "manifest.csv", index=False)
    result, clf = evaluate(pd.DataFrame(rows), pd.DataFrame(segments), c, out)
    result.update(components=int(model["pca"].n_components_), fit_rows=len(fit))
    joblib.dump((model, clf), out / "models.joblib")
    (out / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(result)


if __name__ == "__main__":
    main()
