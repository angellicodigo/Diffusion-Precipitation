# W.I.P. Code

import optuna
import argparse
from models.vae import VAE
from torch import optim
from src.train_diffusion import train
from src.loss_function.loss_function import VAE_objective


def objective(trial):
    lr = trial.suggest_float('lr', 1e-4, 1e-1, log=True)
    weight_decay = trial.suggest_float('weight_decay', 1e-5, 1e-1, log=True)
    latent_dim = trial.suggest_categorical('latent_dim', [16, 32, 64, 128])
    batch_size = trial.suggest_categorical('batch_size', [16, 32, 64, 128, 256])

    model = VAE(in_channels=3, out_channels=3, latent_dim=latent_dim, img_size=224)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    test_loss = train(model, optimizer, VAE_objective, batch_size=batch_size, trial=trial, disable_tqdm=True, epochs=args.epochs, save_model=True, n_samples=args.n_samples)

    return test_loss


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--n_samples", type=int, default=0)
    args = parser.parse_args()

    study = optuna.create_study(
        direction='minimize', pruner=optuna.pruners.MedianPruner())
    study.optimize(objective, n_trials=args.trials)

    print("Best trial: ")
    print(f"\tnumber: {study.best_trial.number}")
    print(f"\tparams: {study.best_trial.params}")
    print(f"\tvalues: {study.best_trial.values}")
