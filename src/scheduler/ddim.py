import torch


class DDIM:
    def __init__(self, model, num_timesteps, ddim_num_timesteps, eta=0, beta_start=0.0001, beta_end=0.02):
        self.ddim_num_timesteps = ddim_num_timesteps
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.eta = eta

        self.betas = torch.linspace(beta_start, beta_end, num_timesteps)
        self.alphas = 1. - self.betas
        self.alpha_cum_prod = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alpha_cum_prod = torch.sqrt(self.alpha_cum_prod)
        self.sqrt_one_minus_alpha_cum_prod = torch.sqrt(1 - self.alpha_cum_prod)
        self.alphas_prev = torch.cat([torch.ones(1), self.alpha_cum_prod[self.ddim_num_timesteps[:-1]]])
        variance = (1 - self.alphas_prev) / (1 - self.alphas) * (1 - self.alphas / self.alphas_prev)
        self.sigmas = self.eta * torch.sqrt(torch.clamp(variance, min=0.0))

    def sample(self, x, noise_pred, t):
        pred_x0 = (x - torch.sqrt(1 - self.alphas[t]) * noise_pred) / torch.sqrt(self.alphas[t])

    def single_ddim_step(self, x, t, noise_pred, step_idx):
        alpha_t = self.alphas[step_idx]
        alpha_prev = self.alphas_prev[step_idx]
        sigma_t = self.sigmas[step_idx]
        sqrt_one_minus_alpha_t = torch.sqrt(1 - alpha_t)
        
        pred_x0 = (x - sqrt_one_minus_alpha_t * noise_pred) / torch.sqrt(alpha_t)
        dir_xt = torch.sqrt(1 - alpha_prev - sigma_t**2) * noise_pred
        noise = sigma_t * torch.randn_like(x)
        x_prev = torch.sqrt(alpha_prev) * pred_x0 + dir_xt + noise
        
        return x_prev, pred_x0

import torch
import numpy as np


class DDIMSampler:
    def __init__(self, model, num_ddim_steps=50, eta=0.0):
        """
        Args:
            model: LatentDiffusionModel instance
            num_ddim_steps: Number of DDIM steps (fewer than DDPM for faster sampling)
            eta: Stochasticity parameter (0 = deterministic, 1 = full stochasticity)
        """
        self._setup_ddim_alphas()
    
    def _make_ddim_timesteps(self):
        """Create linearly spaced timesteps for DDIM sampling"""
        steps = np.linspace(0, self.num_timesteps - 1, self.num_ddim_steps, dtype=int)
        return torch.from_numpy(steps).long().to(self.device)
    
    def _setup_ddim_alphas(self):
        """Precompute alpha values for DDIM steps"""
        self.ddim_alphas = self.alphas_cumprod[self.ddim_timesteps].to(self.device)
        self.ddim_alphas_prev = torch.cat([
            torch.ones(1, device=self.device),
            self.alphas_cumprod[self.ddim_timesteps[:-1]]
        ])
        
        # Compute sigma for stochasticity
        variance = (1 - self.ddim_alphas_prev) / (1 - self.ddim_alphas) * (1 - self.ddim_alphas / self.ddim_alphas_prev)
        self.ddim_sigmas = self.eta * torch.sqrt(torch.clamp(variance, min=0.0))
    
    @torch.no_grad()
    def sample(self, batch_size, shape, x_T):
        """
        Args:
            batch_size: Batch size
            shape: (C, H, W) - latent space shape
            x_T: Initial noise tensor (sampled from N(0,1) if None)
        
        Returns:
            samples: Generated samples in image space
            intermediates: Dict with intermediate results
        """
        
        x = x_T
        intermediates = {'x_inter': [x.cpu()], 'pred_x0': []}
        
        # Reverse timestep order for denoising
        timesteps = reversed(range(len(self.ddim_timesteps)))
        
        iterator = tqdm(timesteps, total=len(self.ddim_timesteps), desc='DDIM Sampling')
        
        for i in iterator:
            t = self.ddim_timesteps[i]
            t_batch = torch.full((batch_size,), t.item(), dtype=torch.long, device=self.device)
            
            x, pred_x0 = self._ddim_step(x, t_batch, i)
            
            intermediates['x_inter'].append(x.cpu())
            intermediates['pred_x0'].append(pred_x0.cpu())
        
        # Decode to image space
        with torch.no_grad():
            samples = self.model.decoder(x)
        
        return samples, intermediates
    
    @torch.no_grad()
    def _ddim_step(self, x, t, step_idx):
        """Single DDIM denoising step"""
        # Predict noise
        noise_pred = self.model.unet(x, t)
        
        # Extract alpha values for current step
        alpha_t = self.ddim_alphas[step_idx]
        alpha_prev = self.ddim_alphas_prev[step_idx]
        sigma_t = self.ddim_sigmas[step_idx]
        sqrt_one_minus_alpha_t = torch.sqrt(1 - alpha_t)
        
        # Predict x_0 from noise prediction
        pred_x0 = (x - sqrt_one_minus_alpha_t * noise_pred) / torch.sqrt(alpha_t)
        
        # Compute direction to x_t
        dir_xt = torch.sqrt(1 - alpha_prev - sigma_t**2) * noise_pred
        
        # Add stochastic noise
        noise = sigma_t * torch.randn_like(x)
        
        # Compute x_{t-1}
        x_prev = torch.sqrt(alpha_prev) * pred_x0 + dir_xt + noise
        
        return x_prev, pred_x0
