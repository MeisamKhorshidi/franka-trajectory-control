"""Construct the FR3 scene and validate a joint-space reference."""
import json
from pathlib import Path

import mujoco
import numpy as np

from trajectory import DT

FIXTURE = Path(__file__).resolve().parent / "data" / "path_fixture.json"
VALID_RES = np.deg2rad(0.125)


def load_fixture():
    data = json.loads(FIXTURE.read_text())
    return ({key: np.asarray(value, dtype=float) for key, value in data["paths"].items()},
            np.asarray(data["obstacle_position"], dtype=float), float(data["obstacle_radius"]))


def build_model(obstacle, radius, xml=None):
    if xml is None:
        import mujoco_menagerie
        xml = mujoco_menagerie.get("franka_fr3").path() / "scene.xml"
    spec = mujoco.MjSpec.from_file(str(xml))
    spec.worldbody.add_geom(
        name="obstacle", type=mujoco.mjtGeom.mjGEOM_SPHERE,
        pos=obstacle, size=[radius, 0, 0], rgba=[0.9, 0.15, 0.15, 1],
        contype=1, conaffinity=1,
    )
    model = spec.compile()
    if (model.nq != 7 or model.nv != 7 or model.njnt != 7
            or not np.array_equal(model.jnt_qposadr, np.arange(7))
            or not np.all(model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE)
            or not np.all(model.jnt_limited)):
        raise ValueError("Expected seven limited hinge joints")
    if not np.isclose(model.opt.timestep, DT, rtol=0, atol=1e-12):
        raise ValueError("Model timestep differs from reference timestep")
    return model


def state_violation(model, data):
    if not np.all(np.isfinite(data.qpos)) or not np.all(np.isfinite(data.qvel)):
        return "nonfinite state"
    if np.any(data.qpos < model.jnt_range[:, 0]) or np.any(data.qpos > model.jnt_range[:, 1]):
        return "joint limit violation"
    for i in range(data.ncon):
        c = data.contact[i]
        if c.dist <= 0:
            names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(g)) or str(g)
                     for g in (c.geom1, c.geom2)]
            return f"contact: {names[0]} / {names[1]}"
    return ""


def validate_reference(model, path, reference):
    data = mujoco.MjData(model)
    def check(q, label):
        data.qpos[:] = q
        data.qvel[:] = 0
        mujoco.mj_forward(model, data)
        failure = state_violation(model, data)
        if failure:
            raise ValueError(f"{label}: {failure}")

    spatial = 0
    for i, (qa, qb) in enumerate(zip(path[:-1], path[1:])):
        n = max(1, int(np.ceil(np.max(np.abs(qb-qa)) / VALID_RES)))
        for u in np.linspace(0, 1, n+1):
            check(qa + u*(qb-qa), f"segment {i}")
            spatial += 1
    for i, q in enumerate(reference.q):
        check(q, f"reference sample {i}")
    return spatial, len(reference.t)
