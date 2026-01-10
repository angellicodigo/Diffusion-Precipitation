import torch
from torch import optim
import torch.nn as nn
import torchvision
import argparse
from tqdm import tqdm
import os
from util.util import save_checkpoint, init_xavier_uniform, generate_save_folder
from torch.utils.tensorboard import SummaryWriter
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist
from types import SimpleNamespace
from models.vae import VAE
from loss_function.loss_function import vae_objective
from data_loader.data_loader import IMERGLoader

PATH_SAVE_MODEL = r'/scratch/network/al5098/Diffusion-Precipitation/runs'


def train(model: nn.Module, optimizer: optim.Optimizer, loss_fn, params):
    loader = IMERGLoader(params.batch_size, params.train_test_split, frame_gap=0, num_workers=int(
        os.environ["SLURM_CPUS_PER_TASK"]) if dist.is_initialized() else 4)
    train_loader, test_loader = loader.get_loaders()
    train_sampler, _ = loader.get_samplers()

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
        running_loss = running_recon_loss = running_kl_loss = total_num_samples = 0
        model.train()

        for batch in batch_tqdm:
            input = batch['input'].to(params.device)
            optimizer.zero_grad()
            pred, mean, logvar = model(input)
            loss, recon_loss, kl_loss = loss_fn(
                input, pred, mean, logvar, epoch=epoch, epochs=params.epochs, kl_annealing=params.kl_annealing, beta=params.beta)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += loss.item() * input.size(0)
            running_recon_loss += recon_loss.item() * input.size(0)
            running_kl_loss += kl_loss.item() * input.size(0)
            total_num_samples += input.size(0)

            batch_tqdm.set_postfix({'Running loss': f"{running_loss:.4f}"})

        train_loss = running_loss / total_num_samples
        train_recon_loss = running_recon_loss / total_num_samples
        train_kl_loss = running_kl_loss / total_num_samples

        test_loss, test_recon_loss, test_kl_loss = test(
            model, loss_fn, test_loader, epoch, params)  # type: ignore

        if dist.is_initialized():
            dist.barrier()

        if writer is not None and params.rank == 0:
            writer.add_scalars('Loss', {
                'train_loss': train_loss,
                'test_loss': test_loss,
                'train_kl_loss': train_kl_loss,
                'test_kl_loss': test_kl_loss,
                'train_recon_loss': train_recon_loss,
                'test_recon_loss': test_recon_loss
            }, global_step=epoch)

            images_display = (images[:16] * 255).to(torch.uint8)  
            grid_input = torchvision.utils.make_grid(images_display)
            writer.add_image("Images/Training", grid_input, epoch)

            pred_display = (pred[:16].clamp(0, 1) *  255).to(torch.uint8)
            grid_recon = torchvision.utils.make_grid(pred_display)
            writer.add_image("Images/Reconstruct_Training", grid_recon, epoch)

            writer.flush()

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

    return test_loss  # type: ignore


def test(model: nn.Module, loss_fn, test_loader, epoch, params):
    model.eval()
    running_loss = torch.tensor(0.0, device=params.device)
    running_recon_loss = torch.tensor(0.0, device=params.device)
    running_kl_loss = torch.tensor(0.0, device=params.device)
    total_num_samples = torch.tensor(0, device=params.device)

    with torch.no_grad():
        for batch in test_loader:
            input = batch['input'].to(params.device)
            pred, mean, logvar = model(input)
            loss, recon_loss, kl_loss = loss_fn(
                input, pred, mean, logvar, epoch=epoch, epochs=params.epochs, kl_annealing=params.kl_annealing, beta=params.beta)

            running_loss += loss * input.size(0)
            running_recon_loss += recon_loss * input.size(0)
            running_kl_loss += kl_loss * input.size(0)
            total_num_samples += input.size(0)

    if dist.is_initialized():
        dist.all_reduce(running_loss, op=dist.ReduceOp.SUM)
        dist.all_reduce(running_recon_loss, op=dist.ReduceOp.SUM)
        dist.all_reduce(running_kl_loss, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_num_samples, op=dist.ReduceOp.SUM)

    test_loss = (running_loss / total_num_samples).item()
    test_recon_loss = (running_recon_loss / total_num_samples).item()
    test_kl_loss = (running_kl_loss / total_num_samples).item()

    return test_loss, test_recon_loss, test_kl_loss


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=0.001)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--train_test_split", type=float, default=0.75)
    parser.add_argument("--n_samples", type=int, default=0)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--kl_annealing", type=str, default='linear')
    parser.add_argument("--latent_dim", type=int, default=256)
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
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        train_test_split=args.train_test_split,
        n_samples=args.n_samples,
        beta=args.beta,
        kl_annealing=args.kl_annealing,
        latent_dim=args.latent_dim,
        save_model=args.save_model,
        run_name=args.run_name,
        disable_tqdm=args.disable_tqdm,
        rank=rank,
        device=device,
        trial=None
    )

    model = VAE(1, 1, params.latent_dim)
    model.apply(init_xavier_uniform)
    model = model.to(params.device)

    if dist.is_initialized():
        model = DDP(model, device_ids=[local_rank],
                    gradient_as_bucket_view=True)

    optimizer = optim.Adam(model.parameters(), lr=params.lr,
                           weight_decay=params.weight_decay)

    train(model, optimizer, vae_objective, params)

    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()
