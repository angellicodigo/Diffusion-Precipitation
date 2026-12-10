from util.util import load_weights, pad
from models.vae import VAE
from models.ldm import LatentDiffusionModel
import torch
import xarray as xr
import numpy as np
import pandas as pd
import os

MSWEP_PATH = r'/scratch/network/al5098/Diffusion-Precipitation/dataset/mswep_qm.nc'
LDM_PATH = r'/scratch/network/al5098/Diffusion-Precipitation/runs/ldmbs64/epoch_8_model.pth'
VAE_PATH = r'/scratch/network/al5098/Diffusion-Precipitation/runs/vae/epoch_26_model.pth'
DATA_SAVE_PATH = r'/scratch/network/al5098/Diffusion-Precipitation/dataset/'

latent_dim = 64
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

vae = VAE(1, 1, latent_dim)
vae = load_weights(vae, VAE_PATH)
vae = vae.to(device)
vae.eval()

ldm = LatentDiffusionModel(latent_dim, latent_dim, vae.encoder, vae.decoder)
model = load_weights(ldm, LDM_PATH)
model = model.to(device)
model.eval()

sequence = []

with xr.open_dataset(MSWEP_PATH) as ds_mswep:
    original_lon = ds_mswep.lon.values
    original_lat = ds_mswep.lat.values

    mswep = torch.from_numpy(ds_mswep.precip.values).float().to(device)
    mswep = mswep.unsqueeze(1)
    mswep = pad(mswep)
    mswep = mswep.squeeze(1)

    padded_lon = np.concatenate([
        np.array([original_lon[0] - (original_lon[1] - original_lon[0])]),
        original_lon,
        np.array([original_lon[-1] + (original_lon[-1] - original_lon[-2])])
    ])

    for i in range(len(mswep) - 1):
        frame_i = mswep[i].cpu().numpy()
        sequence.append(frame_i)

        cond = torch.stack([mswep[i], mswep[i + 1]], dim=0).unsqueeze(0)

        with torch.no_grad():
            frames = model.sample(cond, ddim_steps=50)
            frames = frames.squeeze(0).squeeze(1)

        for j in range(frames.shape[0]):
            gen_frame = frames[j].cpu().numpy()
            sequence.append(gen_frame)

    last_frame = mswep[-1].cpu().numpy()
    sequence.append(last_frame)

    start_time = pd.to_datetime(ds_mswep.time.values[0])
    end_time = pd.to_datetime(ds_mswep.time.values[-1])
    time = pd.date_range(start=start_time, end=end_time, freq="30min")

sequence = np.stack(sequence, axis=0)

ds = xr.Dataset(
    {
        "precip": (("time", "lat", "lon"), sequence)
    },
    coords={
        "time": time,
        "lat": original_lat,
        "lon": padded_lon,
    }
)
ds["precip"].attrs["units"] = "mm"

output_path = os.path.join(DATA_SAVE_PATH, 'mswep_new.nc')
ds.to_netcdf(output_path)
