from torch import nn


class Block(nn.Module):
    def __init__(self, i, o, k, d, c):
        super().__init__()
        layers = []
        for width in (i, o):
            layers.extend(
                [
                    nn.ConstantPad1d(((k - 1) * d, 0), 0),
                    nn.Conv1d(width, o, k, dilation=d),
                    nn.ReLU(),
                    nn.Dropout(c["dropout"]),
                ]
            )
        self.body = nn.Sequential(*layers)
        self.skip = (
            (nn.Identity() if i == o else nn.Conv1d(i, o, 1)) if c["residual"] else None
        )

    def forward(self, x):
        z = self.body(x)
        return z if self.skip is None else z + self.skip(x)


class TCN(nn.Module):
    """左填充保持时间长度，两个卷积共用同一膨胀率。"""

    def __init__(self, f, c, outputs):
        super().__init__()
        widths = [f] + c["channels"]
        kernel = c["kernel_size"]
        self.receptive_field = 1 + 2 * (kernel - 1) * sum(c["dilations"])
        self.encoder = nn.Sequential(
            *(
                Block(i, o, kernel, d, c)
                for i, o, d in zip(widths[:-1], widths[1:], c["dilations"], strict=True)
            )
        )
        self.ae = c["model"] == "tcn_ae"
        self.head = (
            nn.Sequential(
                nn.Linear(widths[-1], max(1, f // 3)),
                nn.ReLU(),
                nn.Linear(max(1, f // 3), f),
            )
            if self.ae
            else nn.Linear(widths[-1], outputs)
        )

    def forward(self, x, mask):
        z = self.encoder(x.transpose(1, 2)).transpose(1, 2)
        if self.ae:
            return self.head(z)
        return self.head((z * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True))
