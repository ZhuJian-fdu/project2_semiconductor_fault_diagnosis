import itertools

from torch import nn


class CNN(nn.Module):
    def __init__(self, f, c, outputs):
        super().__init__()
        widths = [f] + c["channels"]
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Conv1d(i, o, 3, padding=1), nn.ReLU())
            for i, o in itertools.pairwise(widths)
        )
        self.head = nn.Linear(widths[-1], outputs)

    def forward(self, x, mask):
        z = x.transpose(1, 2)
        for block in self.blocks:
            z = block(z) * mask[:, None]
        return self.head(z.sum(-1) / mask.sum(1, keepdim=True))
