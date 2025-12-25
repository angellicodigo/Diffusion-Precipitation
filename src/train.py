import torch
from torch import optim
import torch.nn as nn
from data_loader.data_loader import 
import argparse
from tqdm import tqdm
import os
from src.loss_function.loss_function import 
from util.util import save_checkpoint, init_xavier_uniform, generate_save_folder
from torch.utils.tensorboard import SummaryWriter
import torchvision
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist
from types import SimpleNamespace

PATH_SAVE_MODEL = r'/scratch/network/al5098/Dissection/runs'


def train(model: nn.Module, optimizer: optim.Optimizer, loss_fn, params):
    loader = (params.dataset, params.batch_size, params.train_test_split, params.n_samples, num_workers=int(os.environ["SLURM_CPUS_PER_TASK"]) if dist.is_initialized() else 4)
    train_loader, test_loader = loader.get_loaders()
    train_sampler, _ = loader.get_samplers()

    epochs_tqdm = tqdm(range(params.epochs), desc="Training", disable=params.disable_tqdm or rank != 0)
    writer = None
    checkpoint_path = ''

    if params.save_model and rank == 0:
        checkpoint_path = generate_save_folder(PATH_SAVE_MODEL, params.run_name, False)
        writer = SummaryWriter(os.path.join(checkpoint_path))

    for epoch in epochs_tqdm:
        if dist.is_initialized() and train_sampler is not None:
            train_sampler.set_epoch(epoch)

        running_loss = running_recon_loss = running_kl_loss = total_num_samples = 0
        model.train()

        for images, _ in train_loader:
            images = images.to(params.device)
            optimizer.zero_grad()
            pred = model(images)
            loss, recon_loss, kl_loss = loss_fn()
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            running_recon_loss += recon_loss.item() * images.size(0)
            running_kl_loss += kl_loss.item() * images.size(0)
            total_num_samples += images.size(0)

        train_loss = running_loss / total_num_samples
        train_recon_loss = running_recon_loss / total_num_samples
        train_kl_loss = running_kl_loss / total_num_samples

        test_loss, test_recon_loss, test_kl_loss = test(
            model, loss_fn, test_loader, device, epoch=epoch, epochs=epochs, beta=beta)  # type: ignore

        if dist.is_initialized():
            dist.barrier()

        if writer is not None and rank == 0:
            writer.add_scalars('Loss', {
                'train_loss': train_loss,
                'test_loss': test_loss,
                'train_kl_loss': train_kl_loss,
                'test_kl_loss': test_kl_loss,
                'train_recon_loss': train_recon_loss,
                'test_recon_loss': test_recon_loss
            }, global_step=epoch)

            images_display = (
                images[:16] * 255).to(torch.uint8)  # type: ignore
            grid_input = torchvision.utils.make_grid(images_display)
            writer.add_image("Images/Training", grid_input, epoch)

            pred_display = (pred[:16].clamp(0, 1) *  # type: ignore
                            255).to(torch.uint8)
            grid_recon = torchvision.utils.make_grid(pred_display)
            writer.add_image("Images/Reconstruct_Training", grid_recon, epoch)

            writer.flush()

        epochs_tqdm.set_postfix(
            train_loss=f"{train_loss:.2f}", test_loss=f"{test_loss:.2f}")

        if params.save_model and rank == 0:
            save_checkpoint(checkpoint_path, model, epoch, trial=False)

        # if trial is not None and rank == 0:
        #     trial.report(test_loss, epoch)
        #     if trial.should_prune():
        #         raise optuna.TrialPruned()

    if writer is not None:
        writer.close()

    return test_loss  # type: ignore


def test(model: nn.Module, loss_fn, test_loader, device):
    model.eval()
    running_loss = torch.tensor(0.0, device=device)
    running_recon_loss = torch.tensor(0.0, device=device)
    running_kl_loss = torch.tensor(0.0, device=device)
    total_num_samples = torch.tensor(0, device=device)

    with torch.no_grad():
        for images, _ in test_loader:
            images = images.to(device)
            pred, mean, logvar = model(images)
            loss, recon_loss, kl_loss = loss_fn(
                images, pred, mean, logvar, epoch=epoch, epochs=epochs, kl_annealing=kl_annealing, beta=beta)

            running_loss += loss * images.size(0)
            running_recon_loss += recon_loss * images.size(0)
            running_kl_loss += kl_loss * images.size(0)
            total_num_samples += images.size(0)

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
    parser.add_argument("--dataset", type=str, default='places365')
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--train_test_split", type=float, default=0.75)
    parser.add_argument("--n_samples", type=int, default=0)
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
        dataset=args.dataset,
        batch_size=args.batch_size,
        train_test_split=args.train_test_split,
        n_samples=args.n_samples,
        save_model=args.save_model,
        run_name=args.run_name,
        disable_tqdm=args.disable_tqdm,
        rank=rank,
        device=device
    )

    model = 
    model.apply(init_xavier_uniform)
    model = model.to(device)

    if dist.is_initialized():
        model = DDP(model, device_ids=[local_rank],
                    gradient_as_bucket_view=True)

    optimizer = optim.Adam(model.parameters(), lr=params.lr, weight_decay=params.weight_decay)

    train(model, optimizer, , params)

    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()
