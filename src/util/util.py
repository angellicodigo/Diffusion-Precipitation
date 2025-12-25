import torch
import torch.nn as nn
import os


def save_checkpoint(root: str, model: nn.Module, epoch: int, filename: str='', trial=None):
    if isinstance(model, nn.DataParallel):
        model = model.module

    if trial is not None:
        folder_path = os.path.join(root, f'Trial {trial.number}')
    else:
        folder_path = root
    os.makedirs(folder_path, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(
        folder_path, f'epoch_{epoch}_model.pth'))


def generate_save_folder(root: str, foldername: str, trial=None):
    if trial is not None:
        foldername += f"_{trial.number}"
    return os.path.join(root, foldername)


def init_xavier_uniform(layer):
    if isinstance(layer, nn.Conv2d) or isinstance(layer, nn.Linear):
        nn.init.xavier_uniform_(layer.weight)  # or xavier_normal_
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)
