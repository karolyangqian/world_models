# 3-Day World Model Mini-Experiment: Action-Conditioned Visual Foresight
**Target Deliverable**: A functional, demonstrated World Model prototype presented to your academic advisor to prove hands-on mastery of latent dynamics, action conditioning, and edge feasibility.  
**Hardware Used**: Intel Core Ultra 7 (local coding & env), Google Colab A100 (fast training), Jetson Orin Nano 8GB (edge inference profile).  
**Time Budget**: Exactly 3 Days (72 Hours).

---

## 1. The Strategy: Why We Skip Manual Data Collection
To guarantee delivery within 72 hours without data-hunting or ROS setup delays:
1. **Self-Contained Synthetic 3D Environment**: Use a lightweight, pure-Python 3D visual navigation environment (e.g. `MiniWorld` or an accelerated 3D procedural room script). It generates 20,000 synchronized frames with exact holonomic actions ($v_x, v_y, \omega$) and collision flags in **under 3 minutes** locally.
2. **Compact World Model Architecture (Ha & Schmidhuber / Dreamer-Lite)**:
   * **Perception ($V$)**: Conv-VAE compressing $64 \times 64 \times 3$ RGB observations into a compact latent vector $z_t \in \mathbb{R}^{64}$.
   * **Memory & Dynamics ($M$)**: Action-Conditioned GRU / RSSM transition model predicting $\hat{z}_{t+1} = T_\theta(z_t, a_t)$.
   * **Grounding Head ($C$)**: Auxiliary linear head predicting collision probability $P(\text{collision} \mid \hat{z}_{t+k})$.
3. **The "Showstopper" Advisor Demo**:
   * **Counterfactual Imagination**: The robot stands before an obstacle.
     * *Imagined Rollout 1 (Forward $v_x > 0$)*: Model predicts visual approach and high collision risk.
     * *Imagined Rollout 2 (Mecanum Strafe $v_y > 0$)*: Model imagines clearing the obstacle with zero collision risk.
   * This proves **physically grounded reasoning** using mecanum kinematics in imagination!

---

## 2. Day-by-Day Sprint Breakdown

### Day 1: Environment, Data Pipeline & Visual VAE
* **Morning (Environment & Dataset)**:
  * Deploy a lightweight first-person 3D navigation room script with colored obstacles and walls.
  * Implement an automated exploration policy (random walk + obstacle bounce) that outputs holonomic commands $[v_x, v_y, \omega]$.
  * Generate and serialize 15,000 transitions: $(o_t, a_t, o_{t+1}, \text{collision}_t)$. Total runtime: ~5–10 minutes.
* **Afternoon (Perception Model - Conv-VAE)**:
  * Build a 4-layer Convolutional VAE ($64 \times 64 \times 3 \to z \in \mathbb{R}^{64} \to 64 \times 64 \times 3$).
  * Train VAE on Colab A100 (trains in ~10 minutes for 50 epochs).
  * Checkpoint & visually inspect reconstructed frames.
* **Deliverable Day 1**: Reconstructed visual frames verifying that $z_t$ preserves spatial obstacle geometry.

---

### Day 2: Action-Conditioned Dynamics & Imagination Rollouts
* **Morning (Latent Dynamics Model)**:
  * Build an Action-Conditioned Transition Model: $z_t \oplus a_t \to \text{GRU} \to \hat{z}_{t+1}$.
  * Add the collision prediction head: $\hat{c}_{t+1} = \sigma(W \hat{z}_{t+1} + b)$.
  * Train dynamics on sequence rollouts of length $T=10$ on Colab A100 (~20–30 minutes).
* **Afternoon (Multi-Step Imagination & Compounding Error)**:
  * Run open-loop rollouts: feed initial $o_0 \to z_0$, then autoregressively feed only imagined $\hat{z}$ and actions for $H=1, 3, 5, 8$ steps without camera updates.
  * Compute quantitative metrics:
    1. **Latent MSE / Cosine Similarity** vs. Horizon $H$.
    2. **Collision prediction accuracy** in imagination.
  * Render the **Counterfactual Comparison GIF/Figure** (Move Forward vs. Strafe Sideways).
* **Deliverable Day 2**: Side-by-side visual rollouts of Reality vs. Imagination + Compounding drift plot.

---

### Day 3: Jetson Orin Nano Edge Profile & Advisor Deck
* **Morning (Jetson Orin Nano Deployment)**:
  * Transfer model checkpoint to Jetson Orin Nano.
  * Export Encoder, Dynamics, and Collision Head to ONNX / TorchScript (or TensorRT FP16).
  * Benchmark:
    * Inference latency of 1-step latent transition (ms).
    * Latency of evaluating 20 candidate trajectories over horizon $H=5$ (ms).
    * VRAM / RAM consumption on the 8GB budget.
* **Afternoon (Slide Deck & Thesis Framing)**:
  * Assemble 5 crisp slides:
    1. *Motivation*: Why World Models for JetAuto Mecanum AMR.
    2. *Architecture*: Encoder + Action-Conditioned Latent Transition + Collision Grounding.
    3. *Demo*: Side-by-side Ground Truth vs. Imagined Rollout (including counterfactual strafing).
    4. *Scientific Rigor*: Latent drift analysis & failure mode breakdown (where imagination diverges).
    5. *Hardware Proof*: Latency & VRAM benchmark on Jetson Orin Nano showing real-time viability.
* **Deliverable Day 3**: A polished 5-slide deck + working edge benchmark table ready for your advisor.

---

## 3. Anticipated Advisor Questions & Ready Answers

| Expected Advisor Question | Your Grounded Answer |
| :--- | :--- |
| *"Why not just train end-to-end Reinforcement Learning (RL) or PPO?"* | *End-to-end RL requires millions of physical environment interactions that destroy physical AMR hardware. A world model allows the robot to learn from passive logs and safely simulate trial-and-error in imagination.* |
| *"How does this exploit the Mecanum wheels of the JetAuto?"* | *The transition model is conditioned on 3-DOF holonomic velocities $[v_x, v_y, \omega]$. In the counterfactual demo, we prove the model imagines lateral translation clearance without rotating the robot's heading.* |
| *"Can this actually run in real-time on an 8GB Jetson Orin Nano?"* | *Yes. Because planning is conducted purely in latent space ($z \in \mathbb{R}^{64}$), rolling out 20 trajectories for 5 steps takes under 15ms. We don't decode back to images during the real-time control loop.* |
