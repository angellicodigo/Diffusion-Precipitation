import torch
import torch.nn.functional as F
import numpy as np

def linear_annealing(epoch: int=0, epochs: int=0):
    if epochs == 1:
        return 1
    return epoch / (epochs - 1)

def cosine_annealing(epoch: int = 0, epochs: int = 0):
    if epochs <= 1:
        return 1.0
    return 0.5 * (1 - np.cos(np.pi * epoch / (epochs - 1)))

def vae_objective(x: torch.Tensor, pred: torch.Tensor, mean: torch.Tensor, logvar: torch.Tensor, epoch: int=0, epochs: int=0, kl_annealing: str='linear', beta: float=1.0):
    if kl_annealing == 'linear':
        beta = linear_annealing(epoch, epochs)
    elif kl_annealing =='cosine':
        beta = cosine_annealing(epoch, epochs)

    recon = F.mse_loss(pred, x, reduction='sum') / x.size(0)
    kl = -0.5 * torch.sum(1 + logvar - mean.pow(2) - logvar.exp(), dim=1)
    kl = kl.mean()    
    # kl_divergence = 0.5 * torch.sum(mean.pow(2) + logvar.exp() - 1 - logvar, dim=1).mean()
    return (recon + beta * kl), recon, kl

def MeanSquaredError(x, pred):
    return F.mse_loss(x, pred)

def MeanAbsoluteError(x, pred):
    return F.l1_loss(x, pred)


