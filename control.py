"""Torque control and time-stepped MuJoCo dynamics."""
import mujoco
import numpy as np

from scene import state_violation

KP = np.array([500, 500, 400, 400, 200, 150, 100], dtype=float)
KD = np.array([45, 45, 35, 35, 20, 15, 10], dtype=float)
CONTROLLERS = ("pd", "pd_bias", "pd_bias_ff")


def configure_torque_actuators(model):

    # Verify actuator structure
    if (
        model.nu != 7
        or model.na != 0
        or not np.array_equal(
            model.actuator_trnid[:, 0],
            np.arange(7)
        )
        or not np.all(
            model.actuator_trntype
            == mujoco.mjtTrn.mjTRN_JOINT
        )
        or not np.allclose(
            model.actuator_gear[:, 0], 1
        )
        or not np.allclose(
            model.actuator_gear[:, 1:], 0
        )
        or not np.all(model.actuator_forcelimited)
        or not np.all(
            model.actuator_dyntype
            == mujoco.mjtDyn.mjDYN_NONE
        )
    ):
        raise RuntimeError(
            "Expected seven direct unit-gear "
            "force-limited FR3 actuators."
        )

    limits = model.actuator_forcerange.copy()

    if (
        not np.all(np.isfinite(limits))
        or np.any(limits[:, 0] >= 0)
        or np.any(limits[:, 1] <= 0)
    ):
        raise RuntimeError(
            "Invalid actuator force limits."
        )

    # Convert position actuators to torque actuators
    model.actuator_gaintype[:] = (
        mujoco.mjtGain.mjGAIN_FIXED
    )

    model.actuator_gainprm[:] = 0
    model.actuator_gainprm[:, 0] = 1

    model.actuator_biastype[:] = (
        mujoco.mjtBias.mjBIAS_NONE
    )

    model.actuator_biasprm[:] = 0

    # Set control limits equal to torque limits
    model.actuator_ctrlrange[:] = limits
    model.actuator_ctrllimited[:] = 1

    # Avoid double gravity compensation
    model.body_gravcomp[:] = 0

    # Keep original friction and damping

    return limits


def commanded_torque(M, bias, q, dq, qd, dqd, ddqd, limits, mode):
    """Return requested and actuator-limited torque at the measured state."""
    if mode not in CONTROLLERS:
        raise ValueError(f"Unknown controller: {mode}")
    raw = KP * (qd - q) + KD * (dqd - dq)
    if mode != "pd":
        raw += bias
    if mode == "pd_bias_ff":
        raw += M @ ddqd
    return raw, np.clip(raw, limits[:, 0], limits[:, 1])


def simulate(model, reference, limits, mode):
    """Reset once, then integrate dynamics using only torque commands.

    Each observed state is checked at the simulation timestep. A failed
    state terminates the rollout before another torque is applied.
    """
    data, desired = mujoco.MjData(model), mujoco.MjData(model)
    data.qpos[:] = reference.q[0]
    data.qvel[:] = reference.dq[0]
    M = np.zeros((7, 7))
    site = model.site("attachment_site").id
    log = {key: [] for key in ("t", "q", "dq", "ddq", "raw_tau", "tau", "ee", "ee_ref")}
    failure, steps = "", 0
    for i, t in enumerate(reference.t):
        mujoco.mj_forward(model, data)
        failure = state_violation(model, data)
        if not np.isclose(data.time, t, rtol=0, atol=1e-8):
            failure = "unexpected simulation time"
        if failure:
            break
        mujoco.mj_fullM(model, data, M)
        raw, tau = commanded_torque(M, data.qfrc_bias, data.qpos, data.qvel,
                                    reference.q[i], reference.dq[i], reference.ddq[i],
                                    limits, mode)
        if not np.all(np.isfinite(raw)):
            failure = "nonfinite torque"
            break
        data.ctrl[:] = tau
        mujoco.mj_forward(model, data)
        if not np.all(np.isfinite(data.qacc)):
            failure = "nonfinite acceleration"
            break
        desired.qpos[:] = reference.q[i]
        desired.qvel[:] = reference.dq[i]
        mujoco.mj_forward(model, desired)
        values = (data.time, data.qpos, data.qvel, data.qacc, raw, tau,
                  data.site_xpos[site], desired.site_xpos[site])
        for key, value in zip(log, values):
            log[key].append(np.array(value, copy=True))
        if i < len(reference.t)-1:
            mujoco.mj_step(model, data)
            steps += 1
    return {key: np.asarray(value) for key, value in log.items()}, failure, steps


def metrics(log, reference, failure, steps, move_samples):
    """Report motion-period errors only for complete motion windows."""
    n = len(log["t"])
    completed = not failure and n == len(reference.t)
    motion_complete = n >= move_samples
    row = dict(completed=completed, motion_complete=motion_complete, steps=steps,
               stop_reason=failure, last_valid_time_s=float(log["t"][-1]) if n else None,
               joint_rmse_deg=None, peak_joint_error_deg=None,
               ee_rmse_mm=None, peak_ee_error_mm=None, final_ee_error_mm=None,
               saturated_step_pct=None, peak_abs_torque_nm=None)
    if n:
        e = np.rad2deg(reference.q[:n] - log["q"])
        ee = 1000*np.linalg.norm(log["ee_ref"] - log["ee"], axis=1)
        if motion_complete:
            row.update(joint_rmse_deg=float(np.sqrt(np.mean(e[:move_samples]**2))),
                       peak_joint_error_deg=float(np.max(np.abs(e[:move_samples]))),
                       ee_rmse_mm=float(np.sqrt(np.mean(ee[:move_samples]**2))),
                       peak_ee_error_mm=float(np.max(ee[:move_samples])))
        if completed:
            row["final_ee_error_mm"] = float(ee[-1])
        applied = min(steps, n)
        if applied:
            row["saturated_step_pct"] = float(100*np.mean(np.any(
                np.abs(log["raw_tau"][:applied] - log["tau"][:applied]) > 1e-9, axis=1)))
            row["peak_abs_torque_nm"] = float(np.max(np.abs(log["tau"][:applied])))
    return row
