import os
import sys
import argparse

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from models.vae import ConvVAE

def eval_and_cache(
    dataset_path="dataset/amr_nav_15k.npz",
    checkpoint_path="checkpoints/vae_best.pt",
    output_latent_path="dataset/amr_latent_15k.npz",
    eval_fig_path="checkpoints/vae_eval_reconstructions.png"
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running evaluation & latent caching on device: {device}")

    # Load dataset
    print(f"Loading dataset: {dataset_path}")
    raw_data = np.load(dataset_path)
    obs = raw_data["obs"]  # (N, 64, 64, 3) uint8
    actions = raw_data["actions"]
    collisions = raw_data["collisions"]
    episode_starts = raw_data["episode_starts"]
    n_samples = len(obs)

    # Load trained VAE
    print(f"Loading checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device)
    latent_dim = ckpt.get("latent_dim", 64)

    model = ConvVAE(latent_dim=latent_dim).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Pre-encode all frames in batches
    batch_size = 256
    all_latents = np.empty((n_samples, latent_dim), dtype=np.float32)

    total_mse = 0.0

    print("Encoding observations into latent space z in R^64...")
    with torch.no_grad():
        for i in tqdm(range(0, n_samples, batch_size), desc="Encoding"):
            batch_obs = obs[i : i + batch_size].astype(np.float32) / 255.0
            batch_tensor = torch.from_numpy(np.transpose(batch_obs, (0, 3, 1, 2))).to(device)

            mu, logvar = model.encode(batch_tensor)
            recon = model.decode(mu)

            mse = torch.mean((recon - batch_tensor) ** 2).item()
            total_mse += mse * len(batch_obs)

            all_latents[i : i + batch_size] = mu.cpu().numpy()

    mean_mse = total_mse / n_samples
    psnr = 10 * np.log10(1.0 / mean_mse) if mean_mse > 0 else float("inf")
    print(f"\n--- VAE Evaluation Results ---")
    print(f"Reconstruction MSE: {mean_mse:.5f}")
    print(f"Peak Signal-to-Noise Ratio (PSNR): {psnr:.2f} dB")

    # Save latent cache
    print(f"Saving pre-encoded latent dataset to {output_latent_path}...")
    np.savez_compressed(
        output_latent_path,
        latents=all_latents,
        actions=actions,
        collisions=collisions,
        episode_starts=episode_starts
    )
    size_mb = os.path.getsize(output_latent_path) / (1024 * 1024)
    print(f"Latent cache saved successfully ({size_mb:.2f} MB)!")

    # Save visual comparison figure (10 diverse test frames)
    indices = np.linspace(0, n_samples - 1, 10, dtype=int)
    test_obs = obs[indices].astype(np.float32) / 255.0
    test_tensor = torch.from_numpy(np.transpose(test_obs, (0, 3, 1, 2))).to(device)

    with torch.no_grad():
        mu, _ = model.encode(test_tensor)
        recon_test = model.decode(mu).cpu().numpy().transpose(0, 2, 3, 1)

    fig, axes = plt.subplots(2, 10, figsize=(20, 4.5))
    for col in range(10):
        axes[0, col].imshow(np.clip(test_obs[col], 0, 1))
        axes[0, col].axis("off")
        axes[0, col].set_title(f"Target {col+1}", fontsize=10)

        axes[1, col].imshow(np.clip(recon_test[col], 0, 1))
        axes[1, col].axis("off")
        axes[1, col].set_title(f"Recon {col+1}", fontsize=10)

    axes[0, 0].set_ylabel("Ground Truth", fontsize=11, fontweight="bold")
    axes[1, 0].set_ylabel("VAE Output", fontsize=11, fontweight="bold")
    plt.suptitle(f"JetAuto Onboard Vision: Ground Truth vs. VAE Reconstruction (MSE: {mean_mse:.4f}, PSNR: {psnr:.1f} dB)", fontsize=13)
    plt.tight_layout()
    plt.savefig(eval_fig_path, dpi=200)
    plt.close()
    print(f"Saved evaluation figure to {eval_fig_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="dataset/amr_nav_15k.npz")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/vae_best.pt")
    args = parser.parse_args()

    eval_and_cache(dataset_path=args.dataset, checkpoint_path=args.checkpoint)
