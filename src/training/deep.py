from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.models.autoencoder import Autoencoder
from src.models.cnn1d import CNN


def build(f, c, k):
    if c["model"] == "autoencoder":
        return Autoencoder(c["window_size"], f, c["latent"])
    if c["model"] == "cnn1d":
        return CNN(f, c, k)
    from src.models.tcn import TCN

    return TCN(f, c, k)


def learn(b, c, p, train):
    """分类以袋为批次，重构以正常窗口为批次。"""
    torch.manual_seed(c["seed"])
    rng = np.random.default_rng(c["seed"])
    device = c["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    m = b["m"]
    cls = c["model"] in ("cnn1d", "tcn")
    k = c.get("classes", 1) if cls else 1
    net = build(len(b["f"]), c, k).to(device)
    opt = torch.optim.AdamW(
        net.parameters(), lr=c["lr"], weight_decay=c["weight_decay"]
    )
    x = torch.as_tensor(b["x"], device=device)
    mask = torch.as_tensor(b["mask"], device=device)
    batch = c["batch_size"]
    if str(device).startswith("cuda") and torch.cuda.mem_get_info(device)[0] < 2**31:
        batch = min(batch, 16)
    if cls:
        g = m.drop_duplicates("bag").set_index("bag")
        groups = list(m.groupby("bag").indices.values())
        y = torch.as_tensor(g.y.values, dtype=torch.long, device=device)
        counts = np.bincount(g.y[g.split == "train"], minlength=max(k, 2))
        if counts.min() == 0:
            raise ValueError(
                "Missing training class. Use D2 --protocol grouped for classifiers"
            )
        weights = torch.tensor(counts.sum() / counts, dtype=torch.float, device=device)
        loss_fn = (
            nn.CrossEntropyLoss(weight=weights)
            if k > 1
            else nn.BCEWithLogitsLoss(pos_weight=weights[1] / weights[0])
        )
    else:
        g = m[m.y == 0]

    def epoch(tag):
        training = tag == "train"
        net.train(training)
        ids = g.index[g.split == tag].to_numpy()
        if training:
            ids = rng.permutation(ids)
        total = correct = 0
        for j in range(0, len(ids), batch):
            bags = ids[j : j + batch]
            if cls:
                parts = [groups[i] for i in bags]
                idx = np.concatenate(parts)
                owner = torch.as_tensor(
                    np.repeat(np.arange(len(parts)), list(map(len, parts))),
                    device=device,
                )
            else:
                idx = bags
            u, v = x[idx], mask[idx]
            with torch.set_grad_enabled(training):
                out = net(u, v)
                if cls:
                    logits = (
                        out.new_zeros(len(bags), k).index_add_(0, owner, out)
                        / out.new_tensor(list(map(len, parts)))[:, None]
                    )
                    loss = (
                        loss_fn(logits, y[bags])
                        if k > 1
                        else loss_fn(logits[:, 0], y[bags].float())
                    )
                    correct += (
                        ((logits.argmax(1) if k > 1 else logits[:, 0] > 0) == y[bags])
                        .sum()
                        .item()
                    )
                else:
                    loss = (((out - u) ** 2).mean(2) * v).sum() / v.sum()
                if not torch.isfinite(loss):
                    raise FloatingPointError(tag)
                if training:
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                total += loss.item() * len(bags)
        avg = total / len(ids)
        return avg, correct / len(ids) if cls else avg**0.5

    log = Path("outputs/logs") / p.relative_to("outputs/checkpoints")
    log.mkdir(parents=True, exist_ok=True)
    history = []
    best, stale = float("inf"), 0
    if train and c.get("resume"):
        state = torch.load(p / "last.pt", map_location="cpu", weights_only=False)
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        history, best, stale = state["history"], state["best"], state["stale"]
        rng.bit_generator.state = state["rng"]
        torch.set_rng_state(state["torch"])
        if state["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state(state["cuda"], device)
    if train:
        for e in range(len(history), c["epochs"]):
            tr, a = epoch("train")
            val, v = epoch("val")
            metric = "accuracy" if cls else "rmse"
            history.append(
                {
                    "epoch": e + 1,
                    "train": tr,
                    "val": val,
                    "train_" + metric: a,
                    "val_" + metric: v,
                }
            )
            pd.DataFrame(history).to_csv(log / "loss.csv", index=False)
            if val < best:
                best, stale = val, 0
                torch.save(net.state_dict(), p / "best.pt")
            else:
                stale += 1
            torch.save(
                {
                    "net": net.state_dict(),
                    "opt": opt.state_dict(),
                    "history": history,
                    "best": best,
                    "stale": stale,
                    "rng": rng.bit_generator.state,
                    "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state(device)
                    if str(device).startswith("cuda")
                    else None,
                },
                p / "last.pt",
            )
            if stale >= c["patience"]:
                break
    net.load_state_dict(
        torch.load(p / "best.pt", map_location=device, weights_only=True)
    )
    net.eval()
    with torch.no_grad():
        out = torch.cat([net(a, z) for a, z in zip(x.split(batch), mask.split(batch))])
        if cls:
            b["logits"] = out.cpu().numpy()
            return (
                net,
                (out[:, 0] if k == 1 else 1 - out.softmax(1)[:, 0]).cpu().numpy(),
                None,
            )
        error = (out - x).square() * mask[:, :, None]
        return (
            net,
            (error.mean(2).sum(1) / mask.sum(1)).cpu().numpy(),
            error.cpu().numpy(),
        )
