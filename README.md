# Action-Conditioned World Model for JetAuto Mecanum AMR

A physically grounded 3-day feasibility experiment demonstrating **Action-Conditioned Visual Foresight** and **Latent Imagination Planning** for the **Hiwonder JetAuto Mecanum AMR**.

---

## 1. Project Overview

This repository implements a modular World Model:
* **Perception ($V$)**: Conv-VAE compressing $64 \times 64 \times 3$ first-person RGB observations from the onboard Astra camera into latent states $z_t \in \mathbb{R}^{64}$.
* **Dynamics ($M$)**: Action-conditioned GRU/RSSM transition model predicting $\hat{z}_{t+1} = T_\theta(z_t, a_t)$ with 3-DOF holonomic velocities $a_t = [v_x, v_y, \omega_z]^\top$.
* **Grounding ($C$)**: Auxiliary collision/traversability head predicting obstacle contacts directly in imagination.
* **Edge Deployment**: Profiled on NVIDIA Jetson Orin Nano 8GB via TensorRT/ONNX.

---

## 2. Directory Structure

```
world_models/
├── assets/                  # Rendered simulation screenshots and demonstration GIFs
├── env/
│   ├── amr_arena.xml        # MuJoCo 5m x 5m arena with obstacles & JetAuto AMR
│   └── amr_env.py           # Gymnasium wrapper with holonomic kinematics & Astra camera
├── models/
│   ├── vae.py               # Conv-VAE (Encoder, Decoder, Reparameterization)
│   └── dynamics.py          # Action-Conditioned Latent Transition Model (Day 2)
├── scripts/
│   ├── 01_collect_data.py   # Fast synthetic trajectory collector (15k steps)
│   ├── 02_train_vae.py      # VAE training script with visual checkpointing
│   ├── 03_eval_and_cache_latents.py  # Latent pre-encoding and PSNR evaluation
│   └── view_env.py          # Real-time interactive 3D simulation viewer
├── notebooks/
│   └── colab_runner.ipynb   # Google Colab A100 training notebook
├── dataset/                 # Generated datasets (amr_nav_15k.npz, amr_latent_15k.npz)
├── checkpoints/             # Trained model weights & visual comparison figures
└── scratch/                 # Brainstorming notes & thesis proposals
```

---

## 3. JetAuto AMR Specifications (Calibrated in MuJoCo)

* **Chassis Footprint**: $302 \times 260 \times 256\text{ mm}$
* **Mass**: $3.5\text{ kg}$
* **Mecanum Kinematics**:
  * Forward / Reverse ($v_x$): $[-0.6, +0.6]\text{ m/s}$
  * Lateral Strafe ($v_y$): $[-0.4, +0.4]\text{ m/s}$ (calibrated for 45° roller slip)
  * Angular Yaw ($\omega_z$): $[-1.5, +1.5]\text{ rad/s}$
* **Camera Sensor**: Astra Pro / Dabai RGB camera mounted at $z = 0.22\text{m}$, $60^\circ$ FOV, $5^\circ$ downward tilt.

---

## 4. How to Run (Day 1)

### Option A: Local Execution (Intel Core Ultra 7)
```bash
# 1. Install dependencies
pip install mujoco gymnasium imageio matplotlib tqdm torch

# 2. Collect 15,000 steps of navigation data (< 1 min)
python scripts/01_collect_data.py

# 3. Train Conv-VAE (or run on Google Colab)
python scripts/02_train_vae.py --epochs 30 --batch_size 128

# 4. Evaluate reconstructions and cache latent vectors
python scripts/03_eval_and_cache_latents.py
```

### Option B: Google Colab A100 Training
Open `notebooks/colab_runner.ipynb` in Google Colab, select an **A100 GPU runtime**, and run the cells.
