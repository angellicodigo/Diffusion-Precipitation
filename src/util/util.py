import torch
import torch.nn as nn
import os
import json
import torch.nn.functional as F


def save_checkpoint(root: str, model: nn.Module, epoch: int, trial=None):
    if isinstance(model, nn.DataParallel):
        model = model.module

    if trial is not None:
        folder_path = os.path.join(root, f'Trial {trial.number}')
    else:
        folder_path = root
    os.makedirs(folder_path, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(
        folder_path, f'epoch_{epoch}_model.pth'))


def generate_save_folder(root: str, foldername: str, params=None, trial=None):
    if trial is not None:
        foldername += f"_{trial.number}"
    folder_path = os.path.join(root, foldername)
    os.makedirs(folder_path, exist_ok=True)
    if params is not None:
        with open(os.path.join(folder_path, 'params.txt'), 'w') as f:
            params_copy = vars(params).copy()    
            params_copy.pop("device", None)
            params_copy.pop("rank", None)  
            params_copy.pop("trial", None) 
            params_copy.pop("disable_tqdm", None)
            params_copy.pop("save_model", None)
            json.dump(params_copy, f, indent=2)

    return folder_path


def init_xavier_uniform(layer):
    if isinstance(layer, nn.Conv2d) or isinstance(layer, nn.Linear):
        nn.init.xavier_uniform_(layer.weight)  # or xavier_normal_
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)

def load_weights(model, path: str):
    state_dict = torch.load(path, weights_only=True)
    new_state_dict = {}
    for k, v in state_dict.items():
        # remove DataParallel “module.” prefix
        new_key = k.replace("module.", "")
        new_state_dict[new_key] = v

    model.load_state_dict(new_state_dict) 
    return model


def pad(x):
    pad = (1, 1, 0, 0)
    x = F.pad(x, pad, mode="constant", value=0.0)

    return x