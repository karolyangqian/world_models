import os
import sys
import argparse
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from models.dynamics import LatentDynamicsModel

class SequenceDataset(Dataset):
    """
    Chunks contiguous latent rollouts into sequence windows of length T.
    Ensures sequences never cross episode boundaries.
    """
    def __init__(self, npz_path, seq_len=10):
        data = np.load(npz_path)
        latents = data["latents"]       # (N, 64)
        actions = data["actions"]       # (N, 3)
        collisions = data["collisions"] # (N,)
        ep_starts = data["episode_starts"] # (N,)

        self.samples = []
        n_total = len(latents)

        # Segment dataset into episodes
        ep_indices = np.where(ep_starts)[0]
        ep_indices = np.append(ep_indices, n_total)

        for ep_idx in range(len(ep_indices) - 1):
            start = ep_indices[ep_idx]
            end = ep_indices[ep_idx + 1]

            # Slide window of size seq_len + 1 (input + target)
            for t in range(start, end - seq_len):
                z_in = latents[t : t + seq_len]
                a_in = actions[t : t + seq_len]
                z_target = latents[t + 1 : t + seq_len + 1]
                c_target = collisions[t + 1 : t + seq_len + 1].astype(np.float32)[:, None]

                self.samples.append((
                    torch.from_numpy(z_in).float(),
                    torch.from_numpy(a_in).float(),
                    torch.from_numpy(z_target).float(),
                    torch.from_numpy(c_target).float()
                ))

        print(f"Constructed {len(self.samples)} sequence samples (T={seq_len}) from {len(ep_indices)-1} episodes.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

def train_dynamics(
    dataset_path="dataset/amr_latent_15k.npz",
    epochs=40,
    batch_size=64,
    lr=1e-3,
    seq_len=10,
    hidden_dim=256
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Latent Dynamics on device: {device}")

    save_dir = "checkpoints"
    os.makedirs(save_dir, exist_ok=True)
    assets_dir = "assets"
    os.makedirs(assets_dir, exist_ok=True)

    dataset = SequenceDataset(dataset_path, seq_len=seq_len)
    val_size = int(len(dataset) * 0.1)
    train_size = len(dataset) - val_size
    train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = LatentDynamicsModel(latent_dim=64, action_dim=3, hidden_dim=hidden_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # Positive weight for binary cross entropy to balance sparse collision events (~1-2%)
    pos_weight = torch.tensor([8.0], device=device)
    bce_loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    mse_loss_fn = nn.MSELoss()

    best_val_loss = float("inf")
    history = {"train_loss": [], "val_loss": [], "latent_mse": [], "col_loss": []}

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, total_mse, total_col = 0.0, 0.0, 0.0
        start_t = time.time()

        for z_in, a_in, z_target, c_target in train_loader:
            z_in, a_in = z_in.to(device), a_in.to(device)
            z_target, c_target = z_target.to(device), c_target.to(device)

            optimizer.zero_grad()

            pred_z_seq, pred_col_seq = model.forward_sequence(z_in, a_in)

            latent_mse = mse_loss_fn(pred_z_seq, z_target)
            col_loss = bce_loss_fn(pred_col_seq, c_target)

            loss = latent_mse + 0.2 * col_loss

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(z_in)
            total_mse += latent_mse.item() * len(z_in)
            total_col += col_loss.item() * len(z_in)

        scheduler.step()
        epoch_loss = total_loss / len(train_ds)
        epoch_mse = total_mse / len(train_ds)
        epoch_col = total_col / len(train_ds)

        # Validation
        model.eval()
        val_loss, val_mse = 0.0, 0.0
        with torch.no_grad():
            for z_in, a_in, z_target, c_target in val_loader:
                z_in, a_in = z_in.to(device), a_in.to(device)
                z_target, c_target = z_target.to(device), c_target.to(device)

                pred_z_seq, pred_col_seq = model.forward_sequence(z_in, a_in)
                lmse = mse_loss_fn(pred_z_seq, z_target)
                closs = bce_loss_fn(pred_col_seq, c_target)
                l = lmse + 0.2 * closs

                val_loss += l.item() * len(z_in)
                val_mse += lmse.item() * len(z_in)

        val_loss /= len(val_ds)
        val_mse /= len(val_ds)
        epoch_time = time.time() - start_t

        history["train_loss"].append(epoch_loss)
        history["val_loss"].append(val_loss)
        history["latent_mse"].append(epoch_mse)
        history["col_loss"].append(epoch_col)

        print(f"Epoch {epoch:02d}/{epochs:02d} [{epoch_time:.1f}s] - Loss: {epoch_loss:.4f} (MSE: {epoch_mse:.4f}, Col: {epoch_col:.4f}) | Val Loss: {val_loss:.4f} (Val MSE: {val_mse:.4f})")

        # Save best checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            ckpt_path = os.path.join(save_dir, "dynamics_best.pt")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "latent_dim": 64,
                "action_dim": 3,
                "hidden_dim": hidden_dim
            }, ckpt_path)

    print(f"\n--> Training Complete! Best Validation Loss: {best_val_loss:.4f}")

    # Plot and save training history
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history["train_loss"], label="Train Loss")
    plt.plot(history["val_loss"], label="Val Loss")
    plt.title("Dynamics Total Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history["latent_mse"], label="Latent MSE", color="orange")
    plt.title("Latent State Transition MSE")
    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.legend()

    plt.tight_layout()
    curve_path = os.path.join(assets_dir, "dynamics_training_curve.png")
    plt.savefig(curve_path, dpi=150)
    plt.close()
    print(f"Saved training curve to {curve_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seq_len", type=int, default=10)
    parser.add_argument("--hidden_dim", type=int, default=256)
    args = parser.parse_args()

    train_dynamics(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seq_len=args.seq_len,
        hidden_dim=args.hidden_dim
    )
