import numpy as np
from sklearn.decomposition import PCA


class Monitor:
    def __init__(self, c):
        self.c = c

    def fit(self, x, mask, steps):
        self.models = {}
        for key in [None] + (list(np.unique(steps)) if self.c["step_pca"] else []):
            i = slice(None) if key is None else steps == key
            a = x[i][mask[i]]
            if len(a) >= 32 and a.var(0).sum() > 0:
                self.models[key] = PCA(self.c["variance"], svd_solver="full").fit(a)
        return self

    def score(self, x, mask, steps):
        error = np.zeros_like(x)
        t = np.zeros(mask.shape)
        for step in np.unique(steps):
            i = steps == step
            model = self.models.get(step, self.models[None])
            a = x[i].reshape(-1, x.shape[-1])
            z = model.transform(a)
            error[i] = ((a - model.inverse_transform(z)) ** 2).reshape(x[i].shape)
            t[i] = (
                (z**2 / model.explained_variance_.clip(1e-9))
                .sum(1)
                .reshape(mask[i].shape)
            )
        error *= mask[:, :, None]
        self.t2 = (t * mask).sum(1) / mask.sum(1)
        return error.sum((1, 2)) / mask.sum(1), error
