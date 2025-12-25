import torch
import torch.nn as nn
from src.models.vae import Encoder, Decoder
from resunet import ResUNet 
from scheduler.linear_noise_scheduler import LinearNoiseScheduler
        

class LatentDiffusionModel(nn.Module):
    def __init__(self, in_channels, out_channels, latent_channels, num_timesteps=1000, beta_start=0.0001, beta_end=0.02):
        super().__init__()
        self.encoder = Encoder(in_channels, latent_channels)
        self.unet = ResUNet(latent_channels, latent_channels)
        self.decoder = Decoder(latent_channels, out_channels)
        self.scheduler = LinearNoiseScheduler(num_timesteps=num_timesteps, beta_start=beta_start, beta_end=beta_end)

    def forward(self, x, t): 
        z = self.encoder(x)
        noise = torch.randn_like(z)
        noisy_x = self.scheduler.add_noise(z, noise, t)
        noise_pred = self.unet(noisy_x, t)
        pred = self.decoder(z)
        return pred, noise_pred, noise
