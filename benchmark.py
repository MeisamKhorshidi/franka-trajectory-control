"""Compare three torque controllers on the original and shortened FR3 paths."""
import argparse
import csv
from pathlib import Path

import numpy as np

from control import CONTROLLERS, configure_torque_actuators, metrics, simulate
from scene import build_model, load_fixture, validate_reference
from trajectory import DT, make_trajectory

HOLD = 3.0


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(out, xml=None):
    paths, obstacle, radius = load_fixture()
    out.mkdir(parents=True, exist_ok=True)
    model = build_model(obstacle, radius, xml)
    limits = configure_torque_actuators(model)
    rows, references, logs = [], {}, {}
    for name, path in paths.items():
        motion = make_trajectory(path)
        spatial, temporal = validate_reference(model, path, motion)
        ref = motion.with_hold(HOLD, DT)
        references[name] = (motion, ref)
        for mode in CONTROLLERS:
            log, failure, steps = simulate(model, ref, limits, mode)
            row = dict(path=name, controller=mode, waypoints=len(path),
                       move_time_s=float(motion.t[-1]), hold_time_s=HOLD,
                       spatial_checks=spatial, reference_checks=temporal,
                       **metrics(log, ref, failure, steps, len(motion.t)))
            rows.append(row)
            logs[name, mode] = log
            print(f"{name:8} {mode:12} completed={row['completed']} "
                  f"motion RMSE (mm)={row['ee_rmse_mm']} {failure}", flush=True)
            np.savez_compressed(out / f"{name}_{mode}.npz", **log,
                                ref_t=ref.t, q_ref=ref.q, dq_ref=ref.dq, ddq_ref=ref.ddq,
                                torque_limits=limits, move_samples=len(motion.t),
                                completed=row["completed"], stop_reason=failure)
    write_csv(out / "summary.csv", rows)
    from report import plot_results
    plot_results(out, rows, references, logs, limits)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, help="Local Menagerie franka_fr3/scene.xml")
    parser.add_argument("--out", type=Path, default=Path("runs/full"))
    args = parser.parse_args()
    run(args.out, args.scene)


if __name__ == "__main__":
    main()
