import torch


class LinearNoiseScheduler:
    def __init__(self, num_timesteps=1000, beta_start=0.0001, beta_end=0.02):
        self.num_timesteps = num_timesteps
        self.beta_start = beta_start
        self.beta_end = beta_end

        self.betas = torch.linspace(beta_start, beta_end, num_timesteps)
        self.alphas = 1. - self.betas
        self.alpha_cum_prod = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alpha_cum_prod = torch.sqrt(self.alpha_cum_prod)
        self.sqrt_one_minus_alpha_cum_prod = torch.sqrt(
            1 - self.alpha_cum_prod)

    def add_noise(self, x, noise, t):
        sqrt_alpha_cum_prod = self.sqrt_alpha_cum_prod[t].to(x.device)
        sqrt_one_minus_alpha_cum_prod = self.sqrt_one_minus_alpha_cum_prod[t].to(
            x.device)

        # (B,) → (B,1,1,1) so that when broadcasting becomes (B, C, H, W)
        for _ in range(len(x.shape) - 1):
            sqrt_alpha_cum_prod = sqrt_alpha_cum_prod.unsqueeze(-1)
            sqrt_one_minus_alpha_cum_prod = sqrt_one_minus_alpha_cum_prod.unsqueeze(
                -1)

        return (sqrt_alpha_cum_prod.to(x.device) * x + sqrt_one_minus_alpha_cum_prod.to(x.device) * noise)
