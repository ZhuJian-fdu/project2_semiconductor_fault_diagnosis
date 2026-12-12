import numpy as np
from sklearn.ensemble import IsolationForest


def features(x, mask):
    a = np.where(mask[:, :, None], x, np.nan)
    n = mask.sum(1)[:, None]
    t = np.arange(x.shape[1])[None, :] - (n - 1) / 2
    slope = (x * t[:, :, None] * mask[:, :, None]).sum(1) / (
        (t * t * mask).sum(1)[:, None].clip(1e-8)
    )
    lo, hi = np.nanmin(a, 1), np.nanmax(a, 1)
    return np.hstack(
        [
            np.nanmean(a, 1),
            np.nanstd(a, 1),
            lo,
            hi,
            np.nanmedian(a, 1),
            np.sqrt(np.nanmean(a * a, 1)),
            hi - lo,
            slope,
            np.nansum(abs(np.diff(a, axis=1)), 1) / (n - 1).clip(1),
        ]
    )


class Forest:
    def __init__(self, c):
        self.model = IsolationForest(n_estimators=c["trees"], random_state=c["seed"])

    def fit(self, x, mask, steps):
        self.model.fit(features(x, mask))
        return self

    def score(self, x, mask, steps):
        return -self.model.score_samples(features(x, mask)), None
