"""Plots of reference profiles, dynamic tracking and controller comparison."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from trajectory import V_MAX, A_MAX

COLORS = {"pd": "#a86e30", "pd_bias": "#2763a4", "pd_bias_ff": "#008578"}
LABELS = {"pd": "PD", "pd_bias": "PD + bias", "pd_bias_ff": "PD + bias + inertia FF"}


def style(ax):
    ax.grid(alpha=.22)
    ax.spines[["top", "right"]].set_visible(False)


def save(fig, path):
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)


def plot_results(out, rows, references, logs, limits):
    motion, ref = references["shortcut"]
    fig, axes = plt.subplots(3, 1, figsize=(9.5, 7), sharex=True, layout="constrained")
    for ax, values, label in zip(axes, (motion.q, motion.dq, motion.ddq),
                                  ("Position (rad)", "Velocity (rad/s)", "Acceleration (rad/s²)")):
        for j in range(7):
            ax.plot(motion.t, values[:, j], lw=1.4, label=f"J{j+1}")
        for t in motion.t[motion.waypoint_indices]:
            ax.axvline(t, color="#8b96a1", lw=.75, ls=":")
        ax.set_ylabel(label)
        style(ax)
    for ax, maxval in zip(axes[1:], (V_MAX[0], A_MAX[0])):
        ax.axhline(maxval, color="#68737b", ls="--", lw=.9)
        ax.axhline(-maxval, color="#68737b", ls="--", lw=.9)
    axes[0].legend(ncol=7, frameon=False, fontsize=9, loc="lower center", bbox_to_anchor=(.5, 1.02))
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Franka FR3 | Stop-at-waypoint quintic reference", fontsize=15, weight="bold")
    save(fig, out / "reference.png")

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, layout="constrained")
    for (path, mode), log in logs.items():
        if path != "shortcut" or not len(log["t"]):
            continue
        n = len(log["t"])
        joint = np.rad2deg(ref.q[:n] - log["q"])
        ee = 1000*np.linalg.norm(log["ee_ref"] - log["ee"], axis=1)
        usage = np.abs(log["tau"]) / np.where(log["tau"] >= 0, limits[:, 1], -limits[:, 0])
        for ax, values in zip(axes, (np.sqrt(np.mean(joint**2, axis=1)), ee, 100*usage.max(axis=1))):
            ax.plot(log["t"], values, color=COLORS[mode], label=LABELS[mode], lw=1.7)
        if n < len(ref.t):
            axes[1].scatter(log["t"][-1], ee[-1], marker="x", color=COLORS[mode], s=45, zorder=3)
    for ax, label in zip(axes, ("Joint error RMS (deg)", "Attachment-site error (mm)", "Peak torque utilization (%)")):
        ax.set_ylabel(label)
        ax.axvspan(motion.t[-1], ref.t[-1], color="#a2afbc", alpha=.13)
        style(ax)
    axes[0].legend(frameon=False, fontsize=9)
    zoom = axes[1].inset_axes([0.46, 0.33, 0.51, 0.58])
    for mode in ("pd_bias", "pd_bias_ff"):
        log = logs["shortcut", mode]
        ee = 1000*np.linalg.norm(log["ee_ref"] - log["ee"], axis=1)
        zoom.plot(log["t"], ee, color=COLORS[mode], lw=1.4)
    zoom.set_title("Compensated controllers (zoom)", fontsize=9)
    zoom.set_ylabel("mm", fontsize=8)
    zoom.set_ylim(0, 8)
    zoom.tick_params(labelsize=8)
    style(zoom)
    axes[2].axhline(100, color="#68737b", ls="--", lw=1)
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Dynamic tracking | Shortened path", fontsize=15, weight="bold")
    save(fig, out / "tracking.png")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4), layout="constrained")
    for i, path in enumerate(("raw", "shortcut")):
        row = next(r for r in rows if r["path"] == path)
        bars = axes[0].bar(i, row["move_time_s"], width=.5, color="#496a87")
        axes[0].bar_label(bars, fmt="%.2f s", padding=3, fontsize=10)
    axes[0].set_ylabel("Reference duration (s)")
    axes[0].set_ylim(0, 9.2)
    for ax, key, ylabel in zip(axes[1:], ("ee_rmse_mm", "peak_ee_error_mm"),
                               ("Motion RMSE (mm)", "Peak motion error (mm)")):
        for i, path in enumerate(("raw", "shortcut")):
            for j, mode in enumerate(("pd_bias", "pd_bias_ff")):
                row = next(r for r in rows if r["path"] == path and r["controller"] == mode)
                value = row[key]
                if value is not None:
                    bars = ax.bar(i + (j-.5)*.35, value, width=.30, color=COLORS[mode],
                                  label=LABELS[mode] if i == 0 else None)
                    ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, ax.get_ylim()[1]*1.14)
    for ax in axes:
        ax.set_xticks([0, 1], ["9 waypoints", "4 waypoints"])
        style(ax)
    axes[1].legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle("Path structure and torque control | Same start, goal and obstacle",
                 fontsize=14, weight="bold")
    save(fig, out / "comparison.png")
