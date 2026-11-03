import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from tqdm import tqdm
from env.amr_env import JetAutoEnv

def collect_trajectories(num_episodes=150, episode_length=100, output_path="dataset/amr_nav_15k.npz"):
    """
    Collects exploratory navigation trajectories from JetAutoEnv.
    Uses correlated random-walk with collision-avoidance reflex.
    Saves compressed numpy dataset.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    env = JetAutoEnv()

    total_steps = num_episodes * episode_length
    print(f"Collecting {total_steps} steps across {num_episodes} episodes (length={episode_length})...")

    all_obs = np.empty((total_steps, 64, 64, 3), dtype=np.uint8)
    all_actions = np.empty((total_steps, 3), dtype=np.float32)
    all_collisions = np.empty((total_steps,), dtype=bool)
    all_episode_starts = np.zeros((total_steps,), dtype=bool)

    step_idx = 0
    collision_count = 0
    start_time = time.time()

    for ep in tqdm(range(num_episodes), desc="Episodes"):
        obs, info = env.reset()
        all_episode_starts[step_idx] = True

        # Action correlation parameters (smooth exploration)
        current_action = np.zeros(3, dtype=np.float32)

        for t in range(episode_length):
            all_obs[step_idx] = obs

            # Resample action occasionally or smoothly interpolate
            if t % 5 == 0:
                # Bias forward velocity vx, allow lateral strafe vy, and gentle turning wz
                target_vx = np.random.uniform(0.1, 1.0)
                target_vy = np.random.uniform(-0.8, 0.8)
                target_wz = np.random.uniform(-0.6, 0.6)
                current_action = np.array([target_vx, target_vy, target_wz], dtype=np.float32)
            else:
                # Add small noise to maintain smooth velocity
                current_action += np.random.normal(0, 0.05, size=3).astype(np.float32)
                current_action = np.clip(current_action, -1.0, 1.0)

            # If previous step had collision, back up and strafe away
            if info["collision"]:
                current_action[0] = -0.8  # reverse
                current_action[1] = np.random.choice([-0.8, 0.8])  # lateral strafe

            all_actions[step_idx] = current_action

            # Step environment
            obs, reward, terminated, truncated, info = env.step(current_action)

            all_collisions[step_idx] = info["collision"]
            if info["collision"]:
                collision_count += 1

            step_idx += 1

    env.close()
    elapsed = time.time() - start_time
    fps = total_steps / elapsed

    print(f"Data collection completed in {elapsed:.1f}s ({fps:.1f} FPS)!")
    print(f"Total steps: {step_idx}, Collision events: {collision_count} ({collision_count/step_idx*100:.1f}%)")
    print(f"Saving compressed dataset to {output_path}...")

    np.savez_compressed(
        output_path,
        obs=all_obs,
        actions=all_actions,
        collisions=all_collisions,
        episode_starts=all_episode_starts
    )

    file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"Saved successfully! File size: {file_size_mb:.2f} MB")

if __name__ == "__main__":
    collect_trajectories()
