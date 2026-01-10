import torch
import torch.nn as nn
from .resunet import ResUNet3D
from scheduler.linear_noise_scheduler import LinearNoiseScheduler
from scheduler.ddim import DDIM


class LatentDiffusionModel(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, encoder, decoder, frame_gap: int = 5, num_timesteps: int = 1000, beta_start: float = 0.0001, beta_end: float = 0.02):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.frame_gap = frame_gap
        # Freeze the weights of encoder and decoder
        for param in self.encoder.parameters():
            param.requires_grad = False
        for param in self.decoder.parameters():
            param.requires_grad = False

        self.backbone = ResUNet3D(in_channels, out_channels)
    
        self.scheduler = LinearNoiseScheduler(
            num_timesteps=num_timesteps, beta_start=beta_start, beta_end=beta_end)
        self.num_timesteps = num_timesteps

    def forward(self, x, cond, t):
        B, T, H, W = x.shape
        self.data_shape = x.shape

        z_targets = []
        z_conds = []
        
        with torch.no_grad():
            for d in range(T):
                frame = x[:, d:d+1, :, :]  # (B, 1, H, W)
                mean, logvar = self.encoder(frame)
                std = torch.exp(0.5 * logvar)
                z = mean + std * torch.randn_like(std)
                z_targets.append(z)  # (B, latent_dim, h, w)

            for i in range(2):
                frame = cond[:, i:i+1, :, :]  # (B, 1, H, W)
                mean, _ = self.encoder(frame)
                z_conds.append(mean)  # (B, latent_dim, h, w)

        z = torch.stack(z_targets, dim=2)
        z_cond = torch.stack(z_conds, dim=2)
        noise = torch.randn_like(z)
        noisy_z = self.scheduler.add_noise(z, noise, t)
        input = torch.cat(
            [z_cond[:, :, 0:1], noisy_z, z_cond[:, :, 1:2]], dim=2)
        noise_pred = self.backbone(input, t)

        return noise_pred, noise

    def sample(self, cond, ddim_steps: int=50, eta: float=0.0):
        with torch.no_grad():
            z_conds = []
            for i in range(2):
                frame = cond[:, i:i+1]
                mean, _ = self.encoder(frame)
                z_conds.append(mean)

        z_cond = torch.stack(z_conds, dim=2) 

        B, latent_dim, _, h, w = z_cond.shape
        z_T = torch.randn(B, latent_dim, self.frame_gap, h, w, device=cond.device)
        z_T_with_cond = torch.cat([z_cond[:, :, 0:1], z_T, z_cond[:, :, 1:2]], dim=2) 

        ddim = DDIM(self.backbone, self.scheduler, ddim_steps, frame_gap=self.frame_gap, eta=eta)
        z_0_with_cond = ddim.sample(z_T_with_cond)
        z_0 = z_0_with_cond[:, :, 1:self.frame_gap + 1]

        with torch.no_grad():
            frames = []
            for t in range(self.frame_gap):
                frames.append(self.decoder(z_0[:, :, t]))

        return torch.stack(frames, dim=1)
