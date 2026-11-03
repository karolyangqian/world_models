import os
import sys
import argparse
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from models.vae import ConvVAE

class ImageDataset(Dataset):
    def __init__(self, npz_path):
        print(f"Loading dataset from {npz_path}...")
        data = np.load(npz_path)
        # obs is (N, 64, 64, 3) uint8
        self.obs = data["obs"]
        print(f"Loaded {len(self.obs)} observations.")

    def __len__(self):
        return len(self.obs)

    def __getitem__(self, idx):
        # Convert (64, 64, 3) uint8 to (3, 64, 64) float32 in [0, 1]
        img = self.obs[idx].astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))
        return torch.from_numpy(img)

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

def train_vae(dataset_path="dataset/amr_nav_15k.npz", epochs=30, batch_size=64, lr=1e-3, beta=1e-4, latent_dim=64):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Conv-VAE on device: {device}")

    save_dir = "checkpoints"
    os.makedirs(save_dir, exist_ok=True)

    dataset = ImageDataset(dataset_path)
    
    # Train/Val split (90% train, 10% val)
    val_size = int(len(dataset) * 0.1)
    train_size = len(dataset) - val_size
    train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    # Fixed batch for visual tracking across epochs
    fixed_val_batch = next(iter(val_loader))

    model = ConvVAE(latent_dim=latent_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_loss = float("inf")
    history = {"train_loss": [], "val_loss": [], "recon_loss": [], "kl_div": []}

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, total_recon, total_kl = 0.0, 0.0, 0.0
        start_t = time.time()

        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}"):
            batch = batch.to(device)
            optimizer.zero_grad()

            recon_x, mu, logvar, z = model(batch)
            loss, recon_loss, kl_div = model.loss_function(recon_x, batch, mu, logvar, beta=beta)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * batch.size(0)
            total_recon += recon_loss.item() * batch.size(0)
            total_kl += kl_div.item() * batch.size(0)

        scheduler.step()
        epoch_loss = total_loss / len(train_ds)
        epoch_recon = total_recon / len(train_ds)
        epoch_kl = total_kl / len(train_ds)

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                recon_x, mu, logvar, z = model(batch)
                loss, _, _ = model.loss_function(recon_x, batch, mu, logvar, beta=beta)
                val_loss += loss.item() * batch.size(0)
        val_loss /= len(val_ds)

        epoch_time = time.time() - start_t
        print(f"Epoch {epoch:02d}/{epochs:02d} [{epoch_time:.1f}s] - Train Loss: {epoch_loss:.2f} (Recon: {epoch_recon:.2f}, KL: {epoch_kl:.2f}) | Val Loss: {val_loss:.2f}")

        history["train_loss"].append(epoch_loss)
        history["val_loss"].append(val_loss)
        history["recon_loss"].append(epoch_recon)
        history["kl_div"].append(epoch_kl)

        # Save sample visual comparisons at first, middle, and last epochs
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            save_sample_reconstructions(model, fixed_val_batch, epoch, save_dir, device)

        # Save best model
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
            print(f"--> Saved new best VAE checkpoint (Val Loss: {val_loss:.2f})")

    # Plot training loss curve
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
    print("Training complete! Model and curves saved in 'checkpoints/' directory.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--beta", type=float, default=1e-4)
    parser.add_argument("--latent_dim", type=int, default=64)
    args = parser.parse_args()

    train_vae(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        beta=args.beta,
        latent_dim=args.latent_dim
    )
