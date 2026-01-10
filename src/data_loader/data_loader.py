import torch
from torch.utils.data import Dataset, Subset
from torch.utils.data import random_split, DataLoader
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist
import numpy as np
import xarray as xr
from util.util import pad

PATH_IMERG = r'/scratch/network/al5098/Diffusion-Precipitation/dataset/imerg_2011.nc'



class IMERG(Dataset):
    def __init__(self, frame_gap: int = 6, transform=None):
        with xr.open_dataset(PATH_IMERG, engine='netcdf4') as ds:
            # self.lon = ds.lon.values
            # self.lat = ds.lat.values
            # self.time = ds.time.values
            precip = ds.precip.values

            self.length = len(precip) - 6
            self.inputs = []

            if frame_gap >= 2:
                for idx in range(self.length):
                    start_frame = torch.tensor(
                        precip[idx], dtype=torch.float32)
                    end_frame = torch.tensor(
                        precip[idx + frame_gap], dtype=torch.float32)
                    target_frames = torch.tensor(
                        precip[idx + 1:idx + frame_gap], dtype=torch.float32)
                    input_frames = torch.cat([start_frame.unsqueeze(
                        0), target_frames, end_frame.unsqueeze(0)], dim=0)

                    if transform is not None:
                        input_frames = transform(input_frames)

                    self.inputs.append(input_frames)
            else:
                self.length = len(precip)
                for idx in range(self.length):
                    frame = torch.tensor(precip[idx], dtype=torch.float32)
                    # Add channel dimension: (1, H, W)
                    frame = frame.unsqueeze(0)

                    if transform is not None:
                        frame = transform(frame)

                    self.inputs.append(frame)

    def __len__(self):
        return self.length

    def __getitem__(self, idx: int):
        return {
            'input': self.inputs[idx],
            'cond_start': self.inputs[idx][0:1],      
            'cond_end': self.inputs[idx][-1:],       
            'target': self.inputs[idx][1:-1]
        }


class IMERGLoader:
    def __init__(self, batch_size: int, train_test_split: float, frame_gap: int = 6, n_samples: int = 0, num_workers: int = 0, pin_memory: bool=False, persistent_workers: bool=False, transform=pad):
        dataset = IMERG(frame_gap=frame_gap, transform=transform)

        if n_samples > 0 and n_samples < len(dataset):
            state = np.random.RandomState(31705)
            sample_indices = state.choice(
                len(dataset), size=n_samples, replace=False)
            dataset = Subset(dataset, sample_indices)  # type: ignore

        train_size = int(train_test_split * len(dataset))
        test_size = len(dataset) - train_size
        self.train_data, self.test_data = random_split(
            dataset, [train_size, test_size])

        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.persistent_workers = persistent_workers
        self.is_distributed = dist.is_available() and dist.is_initialized()
        self.train_sampler = None
        self.test_sampler = None

    def get_loaders(self):
        shuffle = True

        if self.is_distributed:
            rank = dist.get_rank()
            world_size = dist.get_world_size()
            self.train_sampler = DistributedSampler(
                self.train_data,
                num_replicas=world_size,
                rank=rank,
                shuffle=True
            )
            self.test_sampler = DistributedSampler(
                self.test_data,
                num_replicas=world_size,
                rank=rank,
                shuffle=False
            )
            shuffle = False

        train_loader = DataLoader(
            self.train_data,
            batch_size=self.batch_size,
            sampler=self.train_sampler,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers
        )
        test_loader = DataLoader(
            self.test_data,
            batch_size=self.batch_size,
            sampler=self.test_sampler,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers
        )

        return train_loader, test_loader

    def get_samplers(self):
        return self.train_sampler, self.test_sampler