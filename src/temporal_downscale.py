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
lon = ''
lat = ''

with xr.open_dataset(MSWEP_PATH) as ds_mswep:
    lon = ds_mswep.lon
    lat = ds_mswep.lat
    mswep = torch.from_numpy(ds_mswep.precip.values).float().to(device)
    print(f"MSWEP shape: {mswep.shape}")
    mswep = mswep.unsqueeze(1) 
    mswep = pad(mswep)
    mswep = mswep.squeeze(1)
    print(f"MSWEP shape: {mswep.shape}")
    for i in range(len(mswep) - 1):
        sequence.append(ds_mswep.precip.values[i])
        cond = torch.stack([mswep[i], mswep[i + 1]], dim=0).unsqueeze(0)  
        with torch.no_grad():
            frames = model.sample(cond, ddim_steps=50).squeeze(0)
        
        for j in range(frames.shape[0]):
            sequence.append(frames[j].cpu().numpy())
    
    time = pd.date_range(
        start=ds_mswep.precip.values[0],
        end=ds_mswep.precip.values[-1],
        freq="30min"
    )

sequence.append(ds_mswep.precip.values[-1])
sequence = np.stack(sequence, axis=0)

ds = xr.Dataset(
    {
        "precip": (("time", "lat", "lon"), sequence)
    },
    coords={
        "time": time,
        "lat": lat,
        "lon": lon,
    }
)

ds["precip"].attrs["units"] = "mm"
ds.to_netcdf(os.path.join(DATA_SAVE_PATH, 'mswep_new.nc'))
