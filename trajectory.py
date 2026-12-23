"""Piecewise quintic time parameterization of seven-joint geometric paths."""

from dataclasses import dataclass
import numpy as np

DT = 0.002
V_MAX = np.full(7, 0.5)  # rad/s
A_MAX = np.full(7, 1.0)  # rad/s^2


@dataclass
class Reference:
    t: np.ndarray
    q: np.ndarray
    dq: np.ndarray
    ddq: np.ndarray
    waypoint_indices: np.ndarray

    def with_hold(self, duration, dt):
        """Append a stationary goal reference without repeating a sample."""
        if not np.isfinite(duration) or duration < 0:
            raise ValueError("Hold duration must be finite and nonnegative")
        n = int(np.ceil(duration / dt))
        return Reference(
            np.concatenate((self.t, self.t[-1] + dt*np.arange(1, n+1))),
            np.vstack((self.q, np.repeat(self.q[-1:], n, axis=0))),
            np.vstack((self.dq, np.zeros((n, 7)))),
            np.vstack((self.ddq, np.zeros((n, 7)))),
            self.waypoint_indices.copy(),
        )


def quintic(u):
    """Position, first and second derivatives of the normalized blend."""
    return (10*u**3 - 15*u**4 + 6*u**5,
            30*u**2 - 60*u**3 + 30*u**4,
            60*u - 180*u**2 + 120*u**3)


def make_trajectory(path, dt=DT, v_max=V_MAX, a_max=A_MAX):
    """Stop at each waypoint, satisfying analytic per-joint rate limits."""
    path = np.asarray(path, dtype=float)
    v_max, a_max = np.asarray(v_max, dtype=float), np.asarray(a_max, dtype=float)
    if path.ndim != 2 or path.shape[1] != 7 or len(path) < 2 or not np.all(np.isfinite(path)):
        raise ValueError("Expected at least two finite seven-joint waypoints")
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("Invalid timestep")
    for limit in (v_max, a_max):
        if limit.shape != (7,) or not np.all(np.isfinite(limit)) or np.any(limit <= 0):
            raise ValueError("Limits must contain seven finite positive values")
    time_parts, q_parts, dq_parts, ddq_parts = [], [], [], []
    indices = [0]
    steps = 0
    for qa, qb in zip(path[:-1], path[1:]):
        delta = qb - qa
        if not np.any(delta):
            raise ValueError("Consecutive identical waypoints")
        tv = np.max(1.875 * np.abs(delta) / v_max)
        ta = np.max(np.sqrt((10 / np.sqrt(3)) * np.abs(delta) / a_max))
        n = max(1, int(np.ceil(max(tv, ta) / dt)))
        T = n * dt
        u = np.linspace(0.0, 1.0, n + 1)
        s, ds, dds = quintic(u)
        q = qa + s[:, None] * delta
        dq = ds[:, None] * delta / T
        ddq = dds[:, None] * delta / T**2
        q[0], q[-1] = qa, qb
        dq[[0, -1]] = 0
        ddq[[0, -1]] = 0
        keep = slice(None) if steps == 0 else slice(1, None)
        time_parts.append((steps + np.arange(n+1))[keep] * dt)
        q_parts.append(q[keep])
        dq_parts.append(dq[keep])
        ddq_parts.append(ddq[keep])
        steps += n
        indices.append(steps)
    ref = Reference(np.concatenate(time_parts), np.concatenate(q_parts),
                    np.concatenate(dq_parts), np.concatenate(ddq_parts), np.asarray(indices))
    if not np.array_equal(ref.q[ref.waypoint_indices], path):
        raise RuntimeError("Waypoint mismatch")
    if np.any(np.abs(ref.dq) > v_max + 1e-10) or np.any(np.abs(ref.ddq) > a_max + 1e-10):
        raise RuntimeError("Reference rate limit exceeded")
    return ref
