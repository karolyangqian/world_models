import os
import sys
import argparse
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from models.vae import ConvVAE

def save_sample_reconstructions(model, val_batch, epoch, save_dir, device):
    model.eval()
    with torch.no_grad():
        val_batch = val_batch.to(device)
        recon_batch, _, _, _ = model(val_batch)

        orig = val_batch[:8].cpu().numpy().transpose(0, 2, 3, 1)
        recon = recon_batch[:8].cpu().numpy().transpose(0, 2, 3, 1)

        fig, axes = plt.subplots(2, 8, figsize=(16, 4))
        for i in range(8):
            axes[0, i].imshow(np.clip(orig[i], 0, 1))
            axes[0, i].axis("off")
            axes[0, i].set_title(f"Orig {i+1}")

            axes[1, i].imshow(np.clip(recon[i], 0, 1))
            axes[1, i].axis("off")
            axes[1, i].set_title(f"Recon {i+1}")

        plt.suptitle(f"Epoch {epoch}: Ground Truth (Top) vs. VAE Reconstruction (Bottom)")
        plt.tight_layout()
        save_path = os.path.join(save_dir, f"recon_epoch_{epoch:02d}.png")
        plt.savefig(save_path)
        plt.close()
        print(f"Saved reconstruction comparison to {save_path}")

def train_vae_fast(dataset_path="dataset/amr_nav_15k.npz", epochs=15, batch_size=256, lr=1.5e-3, beta=1e-4, latent_dim=64):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Conv-VAE on device: {device} (Fast RAM Loader)")

    save_dir = "checkpoints"
    os.makedirs(save_dir, exist_ok=True)

    print(f"Pre-loading dataset into RAM tensor: {dataset_path}...")
    t0 = time.time()
    raw = np.load(dataset_path)
    obs = raw["obs"]  # (N, 64, 64, 3) uint8
    n_samples = len(obs)

    # Convert directly to contiguous (N, 3, 64, 64) float32 tensor in RAM
    tensor_data = torch.from_numpy(obs).permute(0, 3, 1, 2).float() / 255.0
    print(f"Loaded {n_samples} frames into RAM tensor in {time.time()-t0:.2f}s.")

    # Train / Val split (90% / 10%)
    val_size = int(n_samples * 0.1)
    train_size = n_samples - val_size
    perm = torch.randperm(n_samples)
    train_idx = perm[:train_size]
    val_idx = perm[train_size:]

    train_data = tensor_data[train_idx]
    val_data = tensor_data[val_idx]
    fixed_val_batch = val_data[:16].to(device)

    model = ConvVAE(latent_dim=latent_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_loss = float("inf")
    history = {"train_loss": [], "val_loss": [], "recon_loss": [], "kl_div": []}

    print(f"Starting fast VAE training for {epochs} epochs (batch_size={batch_size})...")

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_start = time.time()

        # Shuffle training indices
        shuffle_idx = torch.randperm(train_size)
        total_loss, total_recon, total_kl = 0.0, 0.0, 0.0

        for i in range(0, train_size, batch_size):
            batch_idx = shuffle_idx[i : i + batch_size]
            batch = train_data[batch_idx].to(device)

            optimizer.zero_grad()
            recon_x, mu, logvar, z = model(batch)
            loss, recon_loss, kl_div = model.loss_function(recon_x, batch, mu, logvar, beta=beta)

            loss.backward()
            optimizer.step()

            bs = batch.size(0)
            total_loss += loss.item() * bs
            total_recon += recon_loss.item() * bs
            total_kl += kl_div.item() * bs

        scheduler.step()
        epoch_loss = total_loss / train_size
        epoch_recon = total_recon / train_size
        epoch_kl = total_kl / train_size

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for i in range(0, val_size, batch_size):
                batch = val_data[i : i + batch_size].to(device)
                recon_x, mu, logvar, z = model(batch)
                loss, _, _ = model.loss_function(recon_x, batch, mu, logvar, beta=beta)
                val_loss += loss.item() * batch.size(0)
        val_loss /= val_size

        epoch_time = time.time() - epoch_start
        print(f"Epoch {epoch:02d}/{epochs:02d} [{epoch_time:.1f}s] - Train Loss: {epoch_loss:.2f} (MSE: {epoch_recon:.2f}, KL: {epoch_kl:.2f}) | Val Loss: {val_loss:.2f}")

        history["train_loss"].append(epoch_loss)
        history["val_loss"].append(val_loss)
        history["recon_loss"].append(epoch_recon)
        history["kl_div"].append(epoch_kl)

        # Save visual comparison at milestones
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            save_sample_reconstructions(model, fixed_val_batch, epoch, save_dir, device)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            ckpt_path = os.path.join(save_dir, "vae_best.pt")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "latent_dim": latent_dim
            }, ckpt_path)
            print(f"--> Saved best VAE checkpoint (Val Loss: {val_loss:.2f})")

    # Plot loss curves
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history["train_loss"], label="Train Loss")
    plt.plot(history["val_loss"], label="Val Loss")
    plt.title("Total VAE Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history["recon_loss"], label="Reconstruction MSE")
    plt.plot(history["kl_div"], label="KL Divergence")
    plt.title("Recon vs KL")
    plt.xlabel("Epoch")
    plt.ylabel("Value")
    plt.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "vae_training_curve.png"))
    plt.close()
    print("Fast VAE Training complete! Checkpoint saved to checkpoints/vae_best.pt")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    args = parser.parse_args()

    train_vae_fast(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
