# Diffusion-Precipitation

**Temporal downscaling of global precipitation datasets (3-hourly MSWEP to 30-minute resolution) using a conditional Latent Diffusion Model.**

This repository contains the code, report, and presentation for the 2025 Independent Work project *"Use of Diffusion Models to Increase Resolution of Global Precipitation Datasets"* by Angel Li (advised by Prof. Gabriele Villarini and Prof. Pedro Paredes).

## Overview

Global precipitation datasets often trade off temporal resolution against historical coverage:
- **IMERG** provides 30-minute precipitation at $0.1^\circ$ spatial resolution, but only from 1998 to the present.
- **MSWEP** provides $0.1^\circ$ precipitation back to 1979, but at 3-hour intervals.

To bridge this gap, this project trains a conditional **Latent Diffusion Model (LDM)** on 30-minute IMERG data to generate five intermediate 30-minute frames between two 3-hour boundary frames, then applies **Quantile Delta Mapping (QDM)** to bias-correct MSWEP to match IMERG before running inference.

As a proof of concept, the pipeline is evaluated on 2011 data over the Eastern United States ($84.93^\circ\text{W}$–$66.03^\circ\text{W}$, $24.04^\circ\text{N}$–$47.92^\circ\text{N}$).

## Methodology & Architecture

1. **Variational Autoencoder (`src/models/vae.py`, `src/train_vae.py`)**
   - Compresses $240 \times 192$ padded precipitation frames into a $60 \times 48$ latent representation (`latent_dim=64` in the best configuration) using 2D convolutional `DownBlock2D`/`UpBlock2D` layers with `GroupNorm` and `LeakyReLU`.
   - Trained with MSE reconstruction loss and KL divergence (with optional linear or cosine KL annealing).

2. **Conditional Latent Diffusion Model (`src/models/ldm.py`, `src/models/resunet.py`, `src/train_diffusion.py`)**
   - Freezes the pre-trained VAE encoder and decoder and performs diffusion in latent space.
   - Uses parameter-free frame conditioning: encodes the start ($t_0$) and end ($t_0 + 3\text{h}$) frames and concatenates them around the 5 noisy intermediate target frames along the temporal dimension.
   - Denoises with a 3D Residual U-Net (`ResUNet3D`) conditioned on diffusion timestep $t$, using a linear noise schedule (`LinearNoiseScheduler`, 1000 timesteps) and **DDIM** sampling (`src/scheduler/ddim.py`, 50 steps) for inference.

3. **Bias Correction & Temporal Downscaling (`src/quantile_mapping.py`, `src/temporal_downscale.py`)**
   - Resamples 30-minute IMERG to 3-hourly sums and fits monthly Quantile Delta Mapping (`xsdba.adjustment.QuantileDeltaMapping`, 100 quantiles) to map MSWEP to IMERG's distribution.
   - Runs DDIM inference on the quantile-mapped MSWEP sequence to generate a 30-minute precipitation dataset (`mswep_new.nc`).

![MSWEP 3-Hourly vs. Generated 30-min Data](src/mswep_comparison.png)

## Repository Structure

```text
.
├── README.md
├── written_final_report.pdf        # Final independent work report
├── Fall IW Presentation.pdf        # Project presentation slides
├── data/
│   └── raw/                        # Raw NetCDF files (gitignored; e.g., imerg_2011.nc, mswep_2011.nc)
└── src/
    ├── train_vae.py                # Distributed (DDP/SLURM) VAE training script
    ├── train_diffusion.py          # Distributed (DDP/SLURM) LDM training script
    ├── quantile_mapping.py         # Quantile Delta Mapping bias correction for MSWEP
    ├── temporal_downscale.py       # Downscale 3-hourly MSWEP to 30-minute resolution
    ├── hyperparameter_search.py    # W.I.P. Optuna hyperparameter tuning script
    ├── mswep_comparison.png        # Qualitative comparison of MSWEP vs. generated 30-min frames
    ├── data_loader/
    │   └── data_loader.py          # IMERG PyTorch Dataset and DataLoader
    ├── loss_function/
    │   └── loss_function.py        # VAE objective (with KL annealing), MSE, and MAE
    ├── models/
    │   ├── vae.py                  # 2D VAE (Encoder, Decoder, VAE)
    │   ├── ldm.py                  # LatentDiffusionModel wrapper
    │   ├── resunet.py              # ResUNet3D, ResUNet2D, and ResUNet3DAttention
    │   └── modules.py              # 2D/3D residual blocks, down/up blocks, and time embeddings
    ├── scheduler/
    │   ├── linear_noise_scheduler.py
    │   └── ddim.py                 # DDIM sampler
    └── util/
        └── util.py                 # Checkpointing, weight loading, initialization, and padding
```

## Usage

### Dependencies

Key Python packages used across the pipeline:
- `torch`, `torchvision`
- `xarray`, `netCDF4`, `pandas`, `numpy`
- `xsdba`
- `tqdm`, `tensorboard`
- `optuna` (optional, for `hyperparameter_search.py`)

### Configuration Note

The training, preprocessing, and inference scripts currently reference cluster paths under `/scratch/network/al5098/Diffusion-Precipitation/` (in `src/data_loader/data_loader.py`, `src/train_vae.py`, `src/train_diffusion.py`, `src/quantile_mapping.py`, and `src/temporal_downscale.py`). Update these paths to match your local environment before running.

Additionally, `train_vae.py` and `train_diffusion.py` initialize `torch.distributed` (`nccl`) expecting SLURM/distributed environment variables (`SLURM_PROCID`, `WORLD_SIZE`, `SLURM_LOCALID`). Run from inside `src/` (or with `PYTHONPATH=src`).

### Pipeline Steps

1. **Train the VAE:**
   ```bash
   python train_vae.py --epochs 100 --lr 0.001 --batch_size 128 --latent_dim 64 --run_name vae
   ```

2. **Train the Latent Diffusion Model:**
   ```bash
   python train_diffusion.py <path_to_vae_checkpoint.pth> --epochs 100 --lr 0.001 --batch_size 64 --latent_dim 64 --run_name ldm
   ```

3. **Bias-correct MSWEP with Quantile Delta Mapping:**
   ```bash
   python quantile_mapping.py
   ```

4. **Generate 30-minute downscaled MSWEP data:**
   ```bash
   python temporal_downscale.py
   ```

## Documentation

- [Final Report](written_final_report.pdf)
- [Fall IW Presentation](Fall%20IW%20Presentation.pdf)
