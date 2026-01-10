import torch
from torch import optim
import torch.nn as nn
import argparse
from tqdm import tqdm
import os
from util.util import save_checkpoint, init_xavier_uniform, generate_save_folder, load_weights
from torch.utils.tensorboard import SummaryWriter
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist
from types import SimpleNamespace
from models.vae import VAE
from models.ldm import LatentDiffusionModel
from loss_function.loss_function import MeanSquaredError
from data_loader.data_loader import IMERGLoader

PATH_SAVE_MODEL = r'/scratch/network/al5098/Diffusion-Precipitation/runs'


def train(model: nn.Module, optimizer: optim.Optimizer, loss_fn, params):
    loader = IMERGLoader(params.batch_size, params.train_test_split, frame_gap=6, n_samples=params.n_samples, num_workers=int(os.environ["SLURM_CPUS_PER_TASK"]) if dist.is_initialized() else 4)
    train_loader, test_loader = loader.get_loaders()
    train_sampler, _ = loader.get_samplers()
    test_loss = torch.tensor(0.0, device=params.device)
    epochs_tqdm = tqdm(range(params.epochs), desc="Training",
                       disable=params.disable_tqdm or params.rank != 0)
    writer = None
    checkpoint_path = ''

    if params.save_model and params.rank == 0:
        checkpoint_path = generate_save_folder(
            PATH_SAVE_MODEL, params.run_name, params=params, trial=params.trial)
        writer = SummaryWriter(os.path.join(checkpoint_path))

    for epoch in epochs_tqdm:
        if dist.is_initialized() and train_sampler is not None:
            train_sampler.set_epoch(epoch)
        batch_tqdm = tqdm(train_loader, desc=f"Epoch {epoch+1}/{params.epochs}",
                          disable=params.disable_tqdm or params.rank != 0, position=1, leave=False)
        running_loss = torch.tensor(0.0, device=params.device)
        total_num_samples = torch.tensor(0, device=params.device)
        model.train()

        for batch in batch_tqdm:
            cond_start = batch['cond_start'].to(params.device)
            cond_end = batch['cond_end'].to(params.device)
            target = batch['target'].to(params.device)
            cond = torch.cat([cond_start, cond_end], dim=1)

            batch_size = target.size(0)
            t = torch.randint(0, params.num_timesteps,
                              (batch_size,), device=params.device).long()
            optimizer.zero_grad()
            noise_pred, noise = model(target, cond, t)
            noise_pred = noise_pred[:, :, 1:params.frame_gap + 1, :]
            loss = loss_fn(noise, noise_pred)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += loss.item() * batch_size
            total_num_samples += batch_size

            batch_tqdm.set_postfix({'Running loss': f"{running_loss:.4f}"})

        train_loss = running_loss / total_num_samples
        test_loss = test(model, loss_fn, test_loader, params)

        if dist.is_initialized():
            dist.barrier()

        if writer is not None and params.rank == 0:
            writer.add_scalars('Loss', {
                'train_loss': train_loss,
                'test_loss': test_loss,
            }, global_step=epoch)

        epochs_tqdm.set_postfix({
            'train_loss': f"{train_loss:.4f}",
            'test_loss': f"{test_loss:.4f}"
        })

        if params.save_model and params.rank == 0:
            save_checkpoint(checkpoint_path, model, epoch, trial=params.trial)

        # if trial is not None and rank == 0:
        #     trial.report(test_loss, epoch)
        #     if trial.should_prune():
        #         raise optuna.TrialPruned()

    if writer is not None:
        writer.close()

    return test_loss


def test(model: nn.Module, loss_fn, test_loader, params):
    model.eval()
    running_loss = torch.tensor(0.0, device=params.device)
    total_num_samples = torch.tensor(0, device=params.device)

    with torch.no_grad():
        for batch in test_loader:
            cond_start = batch['cond_start'].to(params.device)
            cond_end = batch['cond_end'].to(params.device)
            target = batch['target'].to(params.device)
            cond = torch.cat([cond_start, cond_end], dim=1)

            batch_size = target.size(0)
            t = torch.randint(0, params.num_timesteps,
                              (batch_size,), device=params.device).long()
            noise_pred, noise = model(target, cond, t)
            noise_pred = noise_pred[:, :, 1:params.frame_gap + 1, :]
            loss = loss_fn(noise, noise_pred)

            running_loss += loss.item() * batch_size
            total_num_samples += batch_size

    if dist.is_initialized():
        dist.all_reduce(running_loss, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_num_samples, op=dist.ReduceOp.SUM)

    test_loss = (running_loss / total_num_samples).item()

    return test_loss


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("vae_path", type=str)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=0.001)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--train_test_split", type=float, default=0.75)
    parser.add_argument("--n_samples", type=int, default=0)
    parser.add_argument("--latent_dim", type=int, default=64)
    parser.add_argument("--num_timesteps", type=int, default=1000)
    parser.add_argument("--frame_gap", type=int, default=5)
    parser.add_argument("--save_model", type=bool, default=True)
    parser.add_argument("--run_name", type=str, default='models')
    parser.add_argument("--disable_tqdm", type=bool, default=False)
    args = parser.parse_args()

    rank = int(os.environ.get("SLURM_PROCID", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("SLURM_LOCALID", 0))
    node_id = int(os.environ.get("SLURM_NODEID", 0))
    dist.init_process_group("nccl", rank=rank, world_size=world_size)

    if dist.is_initialized():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    params = SimpleNamespace(
        vae_path=args.vae_path,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        train_test_split=args.train_test_split,
        n_samples=args.n_samples,
        latent_dim=args.latent_dim,
        num_timesteps=args.num_timesteps,
        frame_gap=args.frame_gap,
        save_model=args.save_model,
        run_name=args.run_name,
        disable_tqdm=args.disable_tqdm,
        rank=rank,
        device=device,
        trial=None
    )

    vae = VAE(1, 1, params.latent_dim)
    vae.eval()
    vae = load_weights(vae, params.vae_path)
    model = LatentDiffusionModel(params.latent_dim, params.latent_dim, vae.encoder, vae.decoder, num_timesteps=params.num_timesteps)
    model.backbone.apply(init_xavier_uniform)
    model = model.to(params.device)

    if dist.is_initialized():
        model = DDP(model, device_ids=[local_rank],
                    gradient_as_bucket_view=True)

    optimizer = optim.Adam(model.parameters(), lr=params.lr,
                           weight_decay=params.weight_decay)

    train(model, optimizer, MeanSquaredError, params)

    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()

