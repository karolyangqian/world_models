import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import mujoco
import mujoco.viewer
from env.amr_env import JetAutoEnv

def main():
    print("Launching interactive 3D MuJoCo viewer...")
    print("---------------------------------------------------------")
    print("Controls in Viewer:")
    print("  - Left click + drag: Rotate / Orbit camera")
    print("  - Right click + drag: Pan camera")
    print("  - Scroll wheel: Zoom in / out")
    print("  - Double click on any object: Select and track it")
    print("  - Press [C]: Cycle cameras (view onboard Astra camera!)")
    print("  - Spacebar: Pause / resume simulation")
    print("---------------------------------------------------------")

    env = JetAutoEnv()
    obs, info = env.reset()

    step = 0
    current_action = np.array([0.5, 0.0, 0.0], dtype=np.float32)

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        while viewer.is_running():
            step_start = time.time()

            # Every 30 steps, pick a smooth exploratory action (forward, strafe, or turn)
            if step % 30 == 0:
                vx = np.random.uniform(0.2, 0.8)
                vy = np.random.uniform(-0.6, 0.6)  # Mecanum strafe!
                wz = np.random.uniform(-0.5, 0.5)
                current_action = np.array([vx, vy, wz], dtype=np.float32)

            obs, reward, terminated, truncated, info = env.step(current_action)

            # If collision, reverse and strafe away
            if info["collision"]:
                current_action[0] = -0.8
                current_action[1] = np.random.choice([-0.8, 0.8])

            viewer.sync()
            step += 1

            # Match real-time ~10 Hz control loop
            time_until_next_step = 0.1 - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)

    env.close()

if __name__ == "__main__":
    main()
