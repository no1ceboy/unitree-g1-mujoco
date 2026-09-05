"""Render captured G1 states without importing PyTorch (OSMesa compatibility)."""
import argparse
import os
import platform

if platform.system() == "Linux":
    os.environ.setdefault("MUJOCO_GL", "osmesa")

import imageio.v2 as imageio
import mujoco
import numpy as np
from g1_env import G1WalkEnv


def render(states_path, output):
    env = G1WalkEnv(render_mode="rgb_array")
    try:
        with np.load(states_path, allow_pickle=False) as states:
            with imageio.get_writer(output, fps=env.metadata["render_fps"], codec="libx264") as writer:
                for qpos, qvel, ctrl in zip(states["qpos"], states["qvel"], states["ctrl"], strict=True):
                    env.data.qpos[:] = qpos
                    env.data.qvel[:] = qvel
                    env.data.ctrl[:] = ctrl
                    mujoco.mj_forward(env.model, env.data)
                    writer.append_data(env.render())
    finally:
        env.close()
    print(f"Rendered {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    render(args.states, args.output)
