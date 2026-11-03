import os
import sys
import argparse
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import mujoco
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import imageio
from tqdm import tqdm

from models.vae import ConvVAE
from models.dynamics import LatentDynamicsModel
from env.amr_env import JetAutoEnv

def evaluate_compounding_drift(dynamics_model, latent_dataset_path, horizons=[1, 2, 3, 4, 5, 6, 8, 10, 12], device="cpu"):
    """
    Evaluates open-loop imagination accuracy across rollout horizons H in latent space.
    Computes Latent MSE and Cosine Similarity as a function of H.
    """
    print("\n--- Running Compounding Drift Analysis ---")
    data = np.load(latent_dataset_path)
    latents = data["latents"]       # (N, 64)
    actions = data["actions"]       # (N, 3)
    ep_starts = data["episode_starts"]
    n_total = len(latents)

    max_h = max(horizons)
    ep_indices = np.where(ep_starts)[0]
    ep_indices = np.append(ep_indices, n_total)

    # Collect valid test trajectories of length max_h + 1
    test_trajs = []
    for ep_idx in range(len(ep_indices) - 1):
        start = ep_indices[ep_idx]
        end = ep_indices[ep_idx + 1]
        for t in range(start, end - max_h, 5):  # Sample every 5 steps
            test_trajs.append((
                latents[t : t + max_h + 1],
                actions[t : t + max_h]
            ))

    print(f"Evaluating {len(test_trajs)} open-loop test rollouts up to horizon H={max_h}...")
    dynamics_model.eval()

    h_mse_dict = {h: [] for h in horizons}
    h_cos_dict = {h: [] for h in horizons}

    with torch.no_grad():
        for z_traj, a_traj in tqdm(test_trajs, desc="Horizon Drift"):
            z_0 = torch.from_numpy(z_traj[0:1]).float().to(device)
            a_seq = torch.from_numpy(a_traj).unsqueeze(0).float().to(device)

            # Open-loop rollout in imagination
            imagined_z_traj, _ = dynamics_model.rollout_imagination(z_0, a_seq)
            imagined_z_traj = imagined_z_traj.squeeze(0).cpu().numpy()  # (max_h, 64)

            # Compare imagined \hat{z}_k against ground truth z_k
            for h in horizons:
                pred_z = imagined_z_traj[h - 1]
                true_z = z_traj[h]

                mse = np.mean((pred_z - true_z) ** 2)
                # Cosine similarity
                norm_p = np.linalg.norm(pred_z)
                norm_t = np.linalg.norm(true_z)
                cos_sim = np.dot(pred_z, true_z) / (norm_p * norm_t + 1e-8)

                h_mse_dict[h].append(mse)
                h_cos_dict[h].append(cos_sim)

    mean_mses = [np.mean(h_mse_dict[h]) for h in horizons]
    mean_coss = [np.mean(h_cos_dict[h]) for h in horizons]

    print("\n--- Empirical Rollout Drift Metrics ---")
    for h, m, c in zip(horizons, mean_mses, mean_coss):
        print(f"Horizon H={h:2d} | Latent MSE: {m:.4f} | Cosine Similarity: {c:.4f}")

    # Plot compounding error drift
    fig, ax1 = plt.subplots(figsize=(8, 4.5))

    color = "tab:red"
    ax1.set_xlabel("Imagination Rollout Horizon (H steps / 0.1s each)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Latent MSE Drift", color=color, fontsize=11, fontweight="bold")
    line1 = ax1.plot(horizons, mean_mses, marker="o", color=color, linewidth=2.5, label="Latent MSE Drift")
    ax1.tick_params(axis="y", labelcolor=color)
    ax1.grid(True, linestyle="--", alpha=0.5)

    ax2 = ax1.twinx()
    color = "tab:blue"
    ax2.set_ylabel("Latent Cosine Similarity", color=color, fontsize=11, fontweight="bold")
    line2 = ax2.plot(horizons, mean_coss, marker="s", color=color, linewidth=2.5, label="Cosine Similarity")
    ax2.tick_params(axis="y", labelcolor=color)
    ax2.set_ylim(0.0, 1.05)

    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="center right")

    plt.title("Action-Conditioned World Model: Multi-Step Imagination Drift", fontsize=12, fontweight="bold")
    plt.tight_layout()
    drift_plot_path = "assets/imagination_drift_curve.png"
    plt.savefig(drift_plot_path, dpi=200)
    plt.close()
    print(f"Saved drift curve to {drift_plot_path}")

    return horizons, mean_mses, mean_coss

def run_counterfactual_experiment(vae_model, dynamics_model, device="cpu"):
    """
    Demonstrates Counterfactual Physical Reasoning:
    Places robot in front of an obstacle.
      - Action Plan A: Move straight ahead (charges into obstacle).
      - Action Plan B: Mecanum strafe right (strafes laterally to clear obstacle).
    Compares Ground Truth execution with World Model Imagination.
    """
    print("\n--- Running Counterfactual Imagination Experiment ---")
    env = JetAutoEnv()
    vae_model.eval()
    dynamics_model.eval()

    # Fixed starting configuration: facing red obstacle directly ahead
    # Red obstacle is at (1.1, 0.9). We place the robot at (0.25, 0.9) facing heading theta=0.0
    env.reset()
    env.data.qpos[env.jx_id] = 0.25
    env.data.qpos[env.jy_id] = 0.90
    env.data.qpos[env.jz_id] = 0.0  # Facing +X directly towards obstacle
    env.data.qvel[:] = 0.0
    mujoco.mj_forward(env.model, env.data)  # Update scene & camera transforms!

    # Initial frame
    initial_obs = env.render()
    initial_obs_norm = torch.from_numpy(np.transpose(initial_obs.astype(np.float32) / 255.0, (2, 0, 1))).unsqueeze(0).to(device)

    with torch.no_grad():
        initial_z, _ = vae_model.encode(initial_obs_norm)

    horizon = 8

    # Plan A: Move Forward [vx=0.8, vy=0.0, wz=0.0]
    actions_plan_a = np.tile([0.8, 0.0, 0.0], (horizon, 1)).astype(np.float32)

    # Plan B: Mecanum Lateral Strafe Right [vx=0.1, vy=-0.8, wz=0.0]
    actions_plan_b = np.tile([0.1, -0.8, 0.0], (horizon, 1)).astype(np.float32)

    # ================= 1. World Model Imagination =================
    with torch.no_grad():
        # Imagination Plan A
        act_tensor_a = torch.from_numpy(actions_plan_a).unsqueeze(0).to(device)
        imagined_z_a, imagined_col_a = dynamics_model.rollout_imagination(initial_z, act_tensor_a)
        imagined_frames_a = vae_model.decode(imagined_z_a.squeeze(0)).cpu().numpy().transpose(0, 2, 3, 1)
        col_probs_a = imagined_col_a.squeeze().cpu().numpy()

        # Imagination Plan B
        act_tensor_b = torch.from_numpy(actions_plan_b).unsqueeze(0).to(device)
        imagined_z_b, imagined_col_b = dynamics_model.rollout_imagination(initial_z, act_tensor_b)
        imagined_frames_b = vae_model.decode(imagined_z_b.squeeze(0)).cpu().numpy().transpose(0, 2, 3, 1)
        col_probs_b = imagined_col_b.squeeze().cpu().numpy()

    # ================= 2. Ground Truth Physics Execution =================
    # Execute Plan A in real physics
    env.data.qpos[env.jx_id] = 0.25
    env.data.qpos[env.jy_id] = 0.90
    env.data.qpos[env.jz_id] = 0.0
    env.data.qvel[:] = 0.0
    mujoco.mj_forward(env.model, env.data)

    real_frames_a, real_cols_a = [], []
    for a in actions_plan_a:
        obs, r, term, trunc, info = env.step(a)
        real_frames_a.append(obs.astype(np.float32) / 255.0)
        real_cols_a.append(info["collision"])

    # Execute Plan B in real physics
    env.data.qpos[env.jx_id] = 0.25
    env.data.qpos[env.jy_id] = 0.90
    env.data.qpos[env.jz_id] = 0.0
    env.data.qvel[:] = 0.0
    mujoco.mj_forward(env.model, env.data)

    real_frames_b, real_cols_b = [], []
    for a in actions_plan_b:
        obs, r, term, trunc, info = env.step(a)
        real_frames_b.append(obs.astype(np.float32) / 255.0)
        real_cols_b.append(info["collision"])

    env.close()

    # ================= 3. Plot Counterfactual Comparison Figure =================
    fig, axes = plt.subplots(4, horizon, figsize=(16, 8.5))

    for t in range(horizon):
        # Row 0: Plan A Ground Truth
        axes[0, t].imshow(np.clip(real_frames_a[t], 0, 1))
        axes[0, t].axis("off")
        axes[0, t].set_title(f"t={t+1} {'[CRASH]' if real_cols_a[t] else ''}", color="red" if real_cols_a[t] else "black", fontsize=9)

        # Row 1: Plan A Imagined
        axes[1, t].imshow(np.clip(imagined_frames_a[t], 0, 1))
        axes[1, t].axis("off")
        axes[1, t].set_title(f"Risk: {col_probs_a[t]*100:.0f}%", color="red" if col_probs_a[t] > 0.4 else "black", fontsize=9)

        # Row 2: Plan B Ground Truth (Strafe)
        axes[2, t].imshow(np.clip(real_frames_b[t], 0, 1))
        axes[2, t].axis("off")
        axes[2, t].set_title(f"t={t+1} (Clear)", color="green", fontsize=9)

        # Row 3: Plan B Imagined (Strafe)
        axes[3, t].imshow(np.clip(imagined_frames_b[t], 0, 1))
        axes[3, t].axis("off")
        axes[3, t].set_title(f"Risk: {col_probs_b[t]*100:.0f}%", color="green", fontsize=9)

    axes[0, 0].set_ylabel("Plan A: Reality\n(Forward)", fontsize=10, fontweight="bold", color="darkred")
    axes[1, 0].set_ylabel("Plan A: Imagination\n(World Model)", fontsize=10, fontweight="bold", color="darkred")
    axes[2, 0].set_ylabel("Plan B: Reality\n(Mecanum Strafe)", fontsize=10, fontweight="bold", color="darkgreen")
    axes[3, 0].set_ylabel("Plan B: Imagination\n(World Model)", fontsize=10, fontweight="bold", color="darkgreen")

    plt.suptitle("Counterfactual Visual Foresight: Moving Forward vs. Mecanum Strafe Around Obstacle", fontsize=13, fontweight="bold")
    plt.tight_layout()
    comp_fig_path = "assets/counterfactual_comparison.png"
    plt.savefig(comp_fig_path, dpi=200)
    plt.close()
    print(f"Saved counterfactual comparison figure to {comp_fig_path}")

    # ================= 4. Create Side-by-Side Animated GIF =================
    gif_frames = []
    for t in range(horizon):
        f_real_a = (real_frames_a[t] * 255).astype(np.uint8)
        f_imag_a = (np.clip(imagined_frames_a[t], 0, 1) * 255).astype(np.uint8)
        f_real_b = (real_frames_b[t] * 255).astype(np.uint8)
        f_imag_b = (np.clip(imagined_frames_b[t], 0, 1) * 255).astype(np.uint8)

        # 2x2 grid: [Plan A Real | Plan A Imagined] / [Plan B Real | Plan B Imagined]
        row_a = np.hstack([f_real_a, f_imag_a])
        row_b = np.hstack([f_real_b, f_imag_b])
        grid_frame = np.vstack([row_a, row_b])
        gif_frames.append(grid_frame)

    gif_path = "assets/counterfactual_imagination.gif"
    imageio.mimsave(gif_path, gif_frames, fps=4)
    print(f"Saved counterfactual animation GIF to {gif_path}")

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running imagination evaluation on: {device}")

    vae_ckpt_path = "checkpoints/vae_best.pt"
    dyn_ckpt_path = "checkpoints/dynamics_best.pt"
    latent_data_path = "dataset/amr_latent_15k.npz"

    # Load VAE
    print(f"Loading VAE checkpoint: {vae_ckpt_path}")
    vae_ckpt = torch.load(vae_ckpt_path, map_location=device)
    vae = ConvVAE(latent_dim=vae_ckpt.get("latent_dim", 64)).to(device)
    vae.load_state_dict(vae_ckpt["model_state_dict"])
    vae.eval()

    # Load Dynamics
    print(f"Loading Dynamics checkpoint: {dyn_ckpt_path}")
    dyn_ckpt = torch.load(dyn_ckpt_path, map_location=device)
    dynamics = LatentDynamicsModel(
        latent_dim=dyn_ckpt.get("latent_dim", 64),
        action_dim=dyn_ckpt.get("action_dim", 3),
        hidden_dim=dyn_ckpt.get("hidden_dim", 256)
    ).to(device)
    dynamics.load_state_dict(dyn_ckpt["model_state_dict"])
    dynamics.eval()

    # 1. Compounding Drift Analysis
    evaluate_compounding_drift(dynamics, latent_data_path, device=device)

    # 2. Counterfactual Experiment
    run_counterfactual_experiment(vae, dynamics, device=device)

if __name__ == "__main__":
    main()
