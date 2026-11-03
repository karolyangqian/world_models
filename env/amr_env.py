import os
import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces

class JetAutoEnv(gym.Env):
    """
    Gymnasium environment for Hiwonder JetAuto Mecanum AMR in MuJoCo.
    Action Space: Continuous [-1.0, 1.0]^3 mapped to [v_x, v_y, w_z].
      - v_x: forward / backward velocity in [-0.6, 0.6] m/s
      - v_y: lateral strafe velocity in [-0.4, 0.4] m/s (mecanum holonomic)
      - w_z: angular yaw velocity in [-1.5, 1.5] rad/s
    Observation Space: First-person RGB image (64, 64, 3) uint8 from onboard Astra camera.
    """
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, xml_path=None, img_size=(64, 64), frame_skip=5):
        super().__init__()
        if xml_path is None:
            xml_path = os.path.join(os.path.dirname(__file__), "amr_arena.xml")
        
        self.xml_path = xml_path
        self.img_size = img_size
        self.frame_skip = frame_skip  # dt=0.02 * 5 = 0.1s control step (10 Hz)

        self.model = mujoco.MjModel.from_xml_path(self.xml_path)
        self.data = mujoco.MjData(self.model)

        # Offscreen renderer
        self.renderer = mujoco.Renderer(self.model, height=self.img_size[0], width=self.img_size[1])

        # Action space: normalized [vx, vy, wz]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)

        # Observation space: 64x64x3 RGB
        self.observation_space = spaces.Box(
            low=0, high=255, shape=(self.img_size[0], self.img_size[1], 3), dtype=np.uint8
        )

        # Velocity limits (calibrated to JetAuto specs)
        self.vx_limit = 0.6
        self.vy_limit = 0.4
        self.wz_limit = 1.5

        # Cache geom IDs for collision checking
        self.robot_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "amr_chassis")
        self.floor_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        
        # Joint IDs
        self.jx_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "slide_x")
        self.jy_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "slide_y")
        self.jz_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "hinge_z")

    def _check_collision(self):
        """Returns True if amr_chassis is in contact with any obstacle or wall."""
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            g1, g2 = contact.geom1, contact.geom2
            if g1 == self.robot_geom_id or g2 == self.robot_geom_id:
                other_geom = g2 if g1 == self.robot_geom_id else g1
                # Ignore floor contact
                if other_geom != self.floor_geom_id:
                    return True
        return False

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)

        # Randomize initial robot position and heading within a safe central region
        max_attempts = 50
        for _ in range(max_attempts):
            rx = np.random.uniform(-1.6, 1.6)
            ry = np.random.uniform(-1.6, 1.6)
            r_theta = np.random.uniform(-np.pi, np.pi)

            self.data.qpos[self.jx_id] = rx
            self.data.qpos[self.jy_id] = ry
            self.data.qpos[self.jz_id] = r_theta
            self.data.qvel[:] = 0.0

            mujoco.mj_forward(self.model, self.data)
            if not self._check_collision():
                break

        obs = self.render()
        info = {
            "collision": False,
            "pos": np.array([rx, ry, r_theta], dtype=np.float32)
        }
        return obs, info

    def step(self, action):
        action = np.clip(action, -1.0, 1.0)
        
        # Scale normalized actions to JetAuto body-frame velocity commands
        vx_cmd = float(action[0] * self.vx_limit)
        vy_cmd = float(action[1] * self.vy_limit)
        wz_cmd = float(action[2] * self.wz_limit)

        # Transform body-frame velocities (vx forward, vy strafe) to world-frame using robot heading theta
        theta = float(self.data.qpos[self.jz_id])
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)
        vx_world = cos_t * vx_cmd - sin_t * vy_cmd
        vy_world = sin_t * vx_cmd + cos_t * vy_cmd

        self.data.ctrl[0] = vx_world
        self.data.ctrl[1] = vy_world
        self.data.ctrl[2] = wz_cmd

        # Step physics forward (0.1s total duration per step)
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        obs = self.render()
        is_collision = self._check_collision()

        info = {
            "collision": is_collision,
            "action": action.copy(),
            "action_scaled": np.array([vx_cmd, vy_cmd, wz_cmd], dtype=np.float32),
            "pos": np.array([
                self.data.qpos[self.jx_id],
                self.data.qpos[self.jy_id],
                self.data.qpos[self.jz_id]
            ], dtype=np.float32)
        }

        reward = -1.0 if is_collision else 0.0
        terminated = False
        truncated = False

        return obs, reward, terminated, truncated, info

    def render(self):
        self.renderer.update_scene(self.data, camera="front_cam")
        return self.renderer.render()

    def close(self):
        self.renderer.close()
