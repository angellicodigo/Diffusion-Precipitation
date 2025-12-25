import torch
import torch.nn as nn
from .modules import UpBlock, DownBlock


class Encoder(nn.Module):
    def __init__(self, in_channels, latent_channels, negative_slope=0):
        super().__init__()

        self.encoder_layer = nn.Sequential(
            DownBlock(in_channels, 64, kernel_size=3,
                      stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(negative_slope),

            DownBlock(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(negative_slope),

            DownBlock(128, 2 * latent_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(2 * latent_channels),
            nn.LeakyReLU(negative_slope),
        )

    def forward(self, x):
        z = self.encoder_layer(x)
        mean, logvar = torch.chunk(z, 2, dim=1)
        return mean, logvar


class Decoder(nn.Module):
    def __init__(self, latent_channels, out_channels, negative_slope=0):
        super().__init__()

        self.decoder_layer = nn.Sequential(
            UpBlock(latent_channels, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(negative_slope),

            UpBlock(128, 64, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(negative_slope),

            UpBlock(64, out_channels, kernel_size=4, stride=2, padding=1, bias=True)
        )

    def forward(self, x):
        return self.decoder_layer(x)


class VAE(nn.Module):
    def __init__(self, in_channels, out_channels, latent_channels, negative_slope=0):
        super().__init__()
        self.encoder = Encoder(in_channels,
                               latent_channels, negative_slope=negative_slope)
        self.decoder = Decoder(
            latent_channels, out_channels, negative_slope=negative_slope)

    def forward(self, x):
        mean, logvar = self.encoder(x)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mean + eps * std
        x_recon = self.decoder(z)
        return x_recon, mean, logvar
    
    def get_encoder(self):
        return self.encoder

    def get_decoder(self):
        return self.decoder