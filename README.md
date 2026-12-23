# Franka FR3 trajectory control

A geometric path describes **where** a robot can move. A trajectory also defines **when** it moves; a torque controller must then track it under simulated dynamics. This project connects collision-checked joint paths with quintic time parameterization and compares three joint-space torque controllers on a seven-DOF Franka FR3 in MuJoCo.

![Replay of recorded dynamic tracking states around the obstacle](results/replay.gif)

*Replay of the shortened path with PD, bias compensation, and inertia feedforward. Frames come from the integrated simulation states; playback is illustrative.*

## Results

I compared the original nine-waypoint RRT path with its four-waypoint shortcut from the [motion-planning project](https://github.com/MeisamKhorshidi/franka-motion-planning). Both connect the same start and goal around the same 45 mm sphere. With identical reference velocity and acceleration bounds, shortcutting reduced the planned motion duration from **8.090 s to 4.972 s (38.5%)**.

| Input path | Torque controller | Completed | Motion joint RMSE (deg) | Motion Cartesian RMSE (mm) | Peak Cartesian error (mm) | Final Cartesian error (mm) |
|---|---|---|---:|---:|---:|---:|
| Raw | PD | No (contact) | — | — | — | — |
| Raw | PD + bias | Yes | 0.154 | 2.892 | 7.342 | 0.264 |
| Raw | PD + bias + inertia FF | Yes | 0.143 | 2.054 | 3.163 | 0.412 |
| Shortcut | PD | No (contact) | — | — | — | — |
| Shortcut | PD + bias | Yes | 0.163 | 2.617 | 7.342 | 0.264 |
| Shortcut | PD + bias + inertia FF | Yes | 0.152 | 1.564 | 2.785 | 0.412 |

![Reference duration and tracking accuracy for both paths](results/comparison.png)

Pure PD reached obstacle contact on both paths; its simulation stopped at the first detected invalid state. Both compensated controllers completed the motion and three-second hold without detected contact or joint-limit violation or commanded torque clipping. On the shortened path, inertia feedforward reduced motion-period Cartesian RMSE by **40.2%** relative to PD with bias alone and reduced peak error from 7.342 to 2.785 mm. It did not improve final holding error in this experiment. The improvement concerns transient tracking, not a guarantee of better accuracy at every instant.

![Joint-space errors, Cartesian errors, and commanded torque utilization](results/tracking.png)

*Shaded area: final stationary hold. The cross marks the last valid state of the interrupted PD rollout. Torque utilization is the largest absolute fraction of the applicable actuator bound across joints at each sample.*

[Full results (CSV)](results/summary.csv)

## 1. Reference trajectory

For each consecutive pair of waypoints, use a straight joint-space segment with the quintic blend

```text
s(u) = 10u^3 - 15u^4 + 6u^5,   u = t / T
q_d(t) = q_a + (q_b - q_a) s(u)
```

The first two derivatives are analytic. Velocity and acceleration are zero at each waypoint. Choose a segment duration that satisfies both constraints for every joint:

```text
T_v = max_j [1.875 |delta_q_j| / v_max_j]
T_a = max_j sqrt[(10/sqrt(3)) |delta_q_j| / a_max_j]
T   = ceil(max(T_v, T_a) / dt) * dt
```

Use a 2 ms timestep, 0.5 rad/s velocity bound and 1.0 rad/s² acceleration bound for all joints. These are experiment reference bounds, not manufacturer limits. Validate each original geometric segment at 0.125° maximum per-joint sample spacing and every generated reference configuration for joint limits and nonpositive contact distances under the model's collision filters.

![Analytic position, velocity, and acceleration references](results/reference.png)

## 2. Torque control

Convert the seven direct unit-gear position actuators to force-limited torque actuators. Use the same diagonal gains for all controllers:

```text
Kp = [500, 500, 400, 400, 200, 150, 100]
Kd = [45, 45, 35, 35, 20, 15, 10]
```

Every controller begins with joint-space PD feedback. The ablation adds MuJoCo's bias forces (gravity and velocity-dependent dynamic terms), then an inertia feedforward term:

```text
tau_PD = Kp (q_d - q) + Kd (dq_d - dq)
tau_bias = tau_PD + qfrc_bias(q, dq)
tau_FF = tau_bias + M(q) ddq_d
```

Here M is the inertia matrix evaluated at the measured configuration. The simulation retains original passive damping and friction, disables built-in body gravity compensation to avoid double counting, and clips torque at the model's actuator limits (±87 Nm for joints 1–4 and ±12 Nm for joints 5–7). The controller does not explicitly compensate for passive friction or damping.

Each rollout starts from the same path's initial configuration at zero velocity. Thereafter, the dynamics advance using `mj_step` with torque commands; actual joint positions are never overwritten by the desired trajectory. At each observed timestep, check actual joint ranges, contact, numerical validity and simulation time. Report interrupted trials distinctly rather than comparing their partial error windows with complete movements.

## 3. Evaluation protocol

- Fixed original and shortened waypoint arrays and obstacle geometry in [data/path_fixture.json](data/path_fixture.json). The fixture preserves numerical waypoints from the 30° RRT scene, seed 42.
- Same dynamics model, gains, timestep, reference limits and hold duration across all controller variants.
- Motion joint RMSE pools error across joints and samples from start to the end of the reference movement. Cartesian error is Euclidean distance between actual and desired attachment-site positions.
- Final Cartesian error is measured after the three-second hold. Torque clipping percentage counts only applied simulation steps. For stopped rollouts, the CSV retains the last valid sample time, stopping reason and available torque statistics; full-motion errors are intentionally blank.

## Reproduce

Python 3.12. The benchmark runs without a display and downloads the [FR3 model from MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/c78175e250ba36b0c131b8886bdce64eb77bb22a/franka_fr3) on first use. The model retains its original license.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python benchmark.py --out runs/full
```

Open `runs/full/summary.csv` and the three PNGs. Full numerical rollout logs (compressed NumPy arrays) are saved locally in the same folder. The benchmark does not modify the checked-in results. For a local Menagerie checkout, pass `--scene /path/to/franka_fr3/scene.xml` to the benchmark and replay. To generate the animation with a working MuJoCo rendering backend:

```bash
python replay.py --out runs/replay.gif
```

On headless Linux, EGL can be selected by setting `MUJOCO_GL=egl` before invoking replay.

## Project structure

| File | Purpose |
|---|---|
| [trajectory.py](trajectory.py) | Quintic reference and analytic rate-limit timing |
| [scene.py](scene.py) | Scene construction, path fixture and sampled collision validation |
| [control.py](control.py) | Torque controller, dynamic integration and tracking metrics |
| [benchmark.py](benchmark.py) | Six paired simulation cases and numerical logs |
| [report.py](report.py) | Reference, tracking and comparison figures |
| [replay.py](replay.py) | Animation of recorded simulated states |
| [tests/](tests/) | Automated geometry, timing, clipping and dynamic tracking checks |

## Scope

This is a deterministic simulation study on one start–goal pair and obstacle geometry. The same model supplies the simulated dynamics and model-based controller compensation; robustness to model mismatch, disturbances and other scenes is not established. Sampled collision checks can miss intersample contact. The stop-at-waypoint policy is not time-optimal and does not impose a jerk bound. Reference rate limits do not certify actual hardware motion, and simulated torque limits are not hardware safety guarantees. No real robot commands are issued.
