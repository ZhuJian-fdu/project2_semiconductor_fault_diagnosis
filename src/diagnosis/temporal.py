import numpy as np


def intervals(values, threshold, n):
    hits = np.asarray(values) > threshold
    edges = np.diff(np.r_[0, hits, 0])
    return [
        (int(i), int(j - 1))
        for i, j in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
        if j - i >= n
    ]


def overlap(ix, values):
    """离线平均，短序列的 -1 索引不参与。"""
    valid = ix >= 0
    flat = ix[valid] - ix[valid].min()
    out = np.zeros((flat.max() + 1, values.shape[-1]))
    np.add.at(out, flat, values[valid])
    return out / np.bincount(flat)[:, None].clip(1)
