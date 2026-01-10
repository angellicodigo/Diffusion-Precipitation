import torch


class DDIM:
    def __init__(self, model, scheduler, ddim_num_timesteps, frame_gap: int=5, eta=0.0):
        self.model = model
        self.scheduler = scheduler
        self.eta = eta
        self.num_timesteps = scheduler.num_timesteps
        self.frame_gap = frame_gap
        self.ddim_timesteps = torch.linspace(
            0, self.num_timesteps - 1,
            ddim_num_timesteps, dtype=torch.long
        )

        self.alphas = scheduler.alpha_cum_prod[self.ddim_timesteps]
        self.alphas_prev = torch.cat(
            [torch.ones(1, device=self.alphas.device), self.alphas[:-1]]
        )

        variance = (1 - self.alphas_prev) / (1 - self.alphas) * \
            (1 - self.alphas / self.alphas_prev)
        self.sigmas = eta * torch.sqrt(torch.clamp(variance, min=0.0))

    @torch.no_grad()
    def single_ddim_step(self, x, noise_pred, step_idx):
        alpha_t = self.alphas[step_idx]
        alpha_prev = self.alphas_prev[step_idx]
        sigma_t = self.sigmas[step_idx]

        sqrt_alpha_t = torch.sqrt(alpha_t)
        sqrt_one_minus_alpha_t = torch.sqrt(1 - alpha_t)

        pred_x0 = (x - sqrt_one_minus_alpha_t * noise_pred) / sqrt_alpha_t

        dir_xt = torch.sqrt(1 - alpha_prev - sigma_t**2) * noise_pred
        noise = sigma_t * torch.randn_like(x)

        x_prev = torch.sqrt(alpha_prev) * pred_x0 + dir_xt + noise
        return x_prev, pred_x0

    @torch.no_grad()
    def sample(self, x):
        for step_idx in range(len(self.ddim_timesteps) - 1, -1, -1):
            t = self.ddim_timesteps[step_idx]
            t_batch = torch.full((x.shape[0],), int(
                t.item()), device=x.device, dtype=torch.long)

            noise_pred = self.model(x, t_batch)
            x, _ = self.single_ddim_step(x, noise_pred, step_idx)

        return x
