import numpy as np


def explain(net, b, idx, s, error, c):
    x = b["x"][idx]
    mask = b["mask"][idx]
    if error is None and c["model"] == "pca":
        return net.score(x, mask, b["m"].step.values[idx])[1], {"method": "SPE"}
    if error is not None:
        return error[idx], {
            "method": "SPE" if c["model"] == "pca" else "standardized squared residual"
        }
    if c["model"] == "isolation_forest":
        delta = []
        for i in range(x.shape[-1]):
            z = x.copy()
            z[:, :, i] = 0
            delta.append(abs(s[idx] - net.score(z, mask, None)[0]))
        return np.stack(delta, 1)[:, None, :] * mask[:, :, None], {
            "method": "absolute score change after sensor masking, constant within window"
        }
    import torch

    u = torch.tensor(x, device=next(net.parameters()).device)
    valid = torch.tensor(mask, device=u.device)

    def score(a):
        z = net(a, valid)
        return z[:, 0] if z.shape[1] == 1 else 1 - z.softmax(1)[:, 0]

    def grad(a):
        a = a.detach().requires_grad_()
        return torch.autograd.grad(score(a).sum(), a)[0]

    def ig(a):
        return (a * sum(grad(a * t / 16) for t in range(1, 17)) / 16).abs() * valid[
            :, :, None
        ]

    attr = ig(u)
    noisy = ig(u + 0.01 * torch.randn_like(u) * valid[:, :, None])
    rank = attr.sum((0, 1)).argsort(descending=True)
    ablated = u.clone()
    ablated[:, :, rank[0]] = 0
    return attr.cpu().numpy(), {
        "method": "absolute integrated gradients, zero baseline",
        "saliency": grad(u).abs().mean((0, 1)).tolist(),
        "noise_cosine": torch.cosine_similarity(
            attr.flatten(), noisy.flatten(), dim=0
        ).item(),
        "top_sensor_score_drop": (score(u) - score(ablated)).mean().item(),
    }
