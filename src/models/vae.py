import torch
import torch.nn as nn
from .modules import UpBlock2D, DownBlock2D


class Encoder(nn.Module):
    def __init__(self, in_channels: int, latent_channels: int, negative_slope: float = 0.0):
        super().__init__()

        self.encoder_layer = nn.Sequential(
            DownBlock2D(in_channels, 64, kernel_size=3,
                      stride=2, padding=1, bias=False),
            nn.GroupNorm(32, 64),
            nn.LeakyReLU(negative_slope),

            DownBlock2D(64, 128, kernel_size=3,
                      stride=2, padding=1, bias=False),
            nn.GroupNorm(32, 128),
            nn.LeakyReLU(negative_slope),

            DownBlock2D(128, 2 * latent_channels, kernel_size=3,
                      stride=1, padding=1, bias=False),
            nn.GroupNorm(32, 2 * latent_channels),
            nn.LeakyReLU(negative_slope),
        )

    def forward(self, x):
        z = self.encoder_layer(x)
        mean, logvar = torch.chunk(z, 2, dim=1)
        return mean, logvar


class Decoder(nn.Module):
    def __init__(self, latent_channels: int, out_channels: int, negative_slope: float = 0.0):
        super().__init__()

        self.decoder_layer = nn.Sequential(
            UpBlock2D(latent_channels, 128, kernel_size=3,
                    stride=1, padding=1, bias=False),
            nn.GroupNorm(32, 128),
            nn.LeakyReLU(negative_slope),

            UpBlock2D(128, 64, kernel_size=4,
                    stride=2, padding=1, bias=False),
            nn.GroupNorm(32, 64),
            nn.LeakyReLU(negative_slope),

            UpBlock2D(64, out_channels, kernel_size=4,
                    stride=2, padding=1, bias=True),
        )

    def forward(self, x):
        return self.decoder_layer(x)


class VAE(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, latent_channels: int, negative_slope: float = 0.0):
        super().__init__()
        self.encoder = Encoder(in_channels, latent_channels, negative_slope)
        self.decoder = Decoder(latent_channels, out_channels, negative_slope)

    def forward(self, x):
        mean, logvar = self.encoder(x)

        logvar = torch.clamp(logvar, min=-30.0, max=20.0)

        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mean + eps * std

        x_recon = self.decoder(z)
        return x_recon, mean, logvar
