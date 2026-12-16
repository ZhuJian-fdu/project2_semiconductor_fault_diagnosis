import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.diagnosis.phm_trace import clean, residuals, slices


def fit_controls(records, c):
    samples = []
    for path, e, split in records:
        if split != "train":
            continue
        d = pd.read_pickle(path)
        ref = pd.concat(
            [d.iloc[s] for m, s in slices(d, e, c) if m["phase"] == "control"]
        )
        samples.append(
            ref.sample(min(len(ref), c["fit_per_tool"]), random_state=c["seed"])
        )
    a = pd.concat(samples, ignore_index=True)
    features = list(a.loc[:, "IONGAUGEPRESSURE":"ETCHAUX2SOURCETIMER"])
    x = clean(a, features)
    x = x.loc[:, (x.isna().mean() <= 0.4) & (x.nunique() > 1)]
    med = x.median()
    scaler = StandardScaler().fit(x.fillna(med))
    pca = PCA(c["variance"], svd_solver="full").fit(scaler.transform(x.fillna(med)))
    model = {"features": list(x), "median": med, "scaler": scaler, "pca": pca}
    q = residuals(a, model).sum(axis=1)
    model["global"] = (q.mean(), q.std())
    model["ref"] = {
        k: (v.mean(), v.std(ddof=0))
        for k, v in a.assign(q=q).groupby(["recipe", "recipe_step"]).q
        if len(v) >= c["min_reference"] and v.std(ddof=0) > 1e-8
    }
    return model, a[["Tool", "source_row"]]
