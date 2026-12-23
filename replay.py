"""Render an animation of recorded dynamic states (not a new simulation)."""
import argparse
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from scene import build_model, load_fixture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, default=Path("runs/full/shortcut_pd_bias_ff.npz"))
    parser.add_argument("--scene", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs/replay.gif"))
    args = parser.parse_args()
    _, obstacle, radius = load_fixture()
    model = build_model(obstacle, radius, args.scene)
    data = mujoco.MjData(model)
    with np.load(args.log, allow_pickle=False) as log:
        q, t = log["q"], log["t"]
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0.15, 0.15, 0.45]
    camera.distance = 1.85
    camera.azimuth = 125
    camera.elevation = -22
    fps = 20
    indices = np.unique(np.minimum(np.searchsorted(t, np.arange(0, t[-1], 1/fps)), len(t)-1))
    frames = []
    with mujoco.Renderer(model, height=360, width=480) as renderer:
        for i in indices:
            data.qpos[:] = q[i]
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=camera)
            frames.append(Image.fromarray(renderer.render().copy()))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=50, loop=0)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
