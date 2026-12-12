from torch import nn


class Autoencoder(nn.Module):
    def __init__(self, w, f, latent):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(w * f, 128),
            nn.ReLU(),
            nn.Linear(128, latent),
            nn.ReLU(),
            nn.Linear(latent, 128),
            nn.ReLU(),
            nn.Linear(128, w * f),
        )

    def forward(self, x, mask=None):
        return self.layers(x).reshape_as(x)
