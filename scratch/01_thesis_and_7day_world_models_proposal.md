# Thesis Plan & 7-Day World Model Feasibility Study
**Target AMR**: JetAuto Hiwonder Mecanum Robot  
**Hardware Resources**: Intel Core Ultra 7 Laptop, Google Colab A100 GPU, Jetson Orin Nano 8GB  
**Long-Term Thesis Goal**: Physically grounded reasoning and visual navigation stack on edge AMR

---

## 1. Project Motivation & Research Context

### The Academic Gap
Classical autonomous mobile robot (AMR) navigation relies heavily on:
1. Static 2D costmaps (Occupancy Grid Maps from 2D LiDAR)
2. Classical local trajectory planners (e.g., Dynamic Window Approach - DWA, Timed Elastic Band - TEB)
3. Geometric assumptions that ignore visual context, surface traction, deformability, and dynamic physical interactions.

### The World Model Paradigm
A **World Model** enables an AMR to maintain an internal representation of environment dynamics and "imagine" future outcomes of candidate actions in latent space before executing them mechanically.
* **Separation of Perception and Dynamics**: Visual observations $o_t$ are compressed into compact latent states $z_t$.
* **Action-Conditioned Forward Simulation**: An internal dynamics transition model predicts $\hat{z}_{t+1} = f(z_t, a_t)$.
* **Holonomic Mecanum Kinematics**: Unlike differential-drive robots (unicycles), mecanum wheels allow omnidirectional velocities $a_t = [v_x, v_y, \omega_z]^\top$ (forward/reverse, lateral strafe, yaw rotation).

---

## 2. Core Architecture: Action-Conditioned Latent Dynamics

```
[Observation o_t] ---> [Visual Encoder (E_phi)] -------------> Latent z_t
                                                                    |
[Action a_t = (v_x, v_y, w)] -----------------------------------> [Dynamics Transition (T_theta)]
                                                                    |
                                                            Latent z_{t+1}
                                                             /          \
                                 [Aux Head: Collision/Traversability]   [Decoder: Reconstructed o_{t+1}]
```

1. **Visual Encoder ($E_\phi$)**: Compresses high-dimensional RGB/RGB-D observations into $z_t \in \mathbb{R}^d$ ($d=128\dots 256$).
2. **Dynamics Model ($T_\theta$)**: Recurrent State Space Model (RSSM) or Action-Conditioned GRU predicting $\hat{z}_{t+1} = T_\theta(z_t, a_t)$.
3. **Traversability/Collision Head ($C_\xi$)**: Predicts binary collision probability or distance-to-obstacle directly in latent space without decoding images.
4. **Decoder ($D_\psi$)**: Decodes latent states into RGB frames $\hat{o}_{t+1}$ for telemetry and qualitative inspection.

---

## 3. Original 7-Day Sprint Roadmap

* **Day 1: Scoping & Dataset**
  * Collect/acquire synchronized trajectories: $[o_t, (v_x, v_y, \omega_z)_t, c_t]$ (observations, velocities, collision flags).
  * Sources: JetAuto Gazebo simulation, ROS 2 bag from physical robot, or indoor benchmark datasets (SCAND, Freiburg).
* **Day 2: Data Pipeline & Preprocessing**
  * Form windowed rollout episodes ($T=10$ to $T=20$).
  * Normalize holonomic velocity actions and normalize imagery.
* **Day 3: Model Training on Colab A100**
  * Train Encoder-Dynamics-Decoder pipeline.
  * Objective: $\mathcal{L} = \mathcal{L}_{\text{recon}}(o_{t+1}, \hat{o}_{t+1}) + \lambda \mathcal{L}_{\text{latent}}(z_{t+1}, \hat{z}_{t+1}) + \beta \mathcal{L}_{\text{collision}}$.
* **Day 4: Multi-Step Rollout & Drift Diagnostics**
  * Evaluate open-loop latent rollouts for horizons $H \in \{1, 3, 5, 8, 12\}$.
  * Quantify latent divergence and visual hallucination thresholds.
* **Day 5: Imaginative Model Predictive Control (MPC)**
  * Sample 5 candidate mecanum action primitives (forward, strafe left, strafe right, diagonal, rotate).
  * Roll each candidate out $H=5$ steps in imagination; rank safety using latent collision predictions.
* **Day 6: Jetson Orin Nano Edge Deployment**
  * Export to ONNX / TensorRT FP16.
  * Profile latency (ms/step) and memory footprint on 8GB unified memory.
* **Day 7: Academic Advisor Presentation Deck**
  * Assemble deck with quantitative metrics, counterfactual rollout videos, and edge feasibility tables.

---

## 4. Advisor Presentation Structure

1. **Slide 1: Problem Definition & Motivation**: Limitations of classical 2D costmaps vs. visual world models.
2. **Slide 2: Mathematical Formulation**: State space, action conditioning for mecanum kinematics, latent rollouts.
3. **Slide 3: Qualitative Results**: Comparison grid of Ground Truth vs. Imagined Rollouts vs. Counterfactuals ("What if the robot strafed instead?").
4. **Slide 4: Quantitative Evaluation**: Compounding error curves over horizon $H$, divergence metrics.
5. **Slide 5: Edge Feasibility Profile**: TensorRT latency and memory consumption on Jetson Orin Nano 8GB.
6. **Slide 6: Proposed Thesis Scope & Timeline**: 4-6 month milestones for full thesis on JetAuto.
