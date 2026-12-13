"""Named observations with a common world frame and metric optical depth."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import numpy as np


def exposure(frame, dt_s=None):
    """Physical exposure, independent of reading time, frame rate and inference latency."""
    t = getattr(frame, "t_phys_s", None)
    if t is None:
        t = getattr(frame, "meta", {}).get("t_phys_s")
    if t is None:
        dt = getattr(frame, "dt_s", None) or dt_s
        if dt is None or not math.isfinite(dt) or dt <= 0:
            raise ValueError("a calibrated control period or physical exposure is required")
        t = frame.step * dt
    if not math.isfinite(t) or t < 0:
        raise ValueError("physical exposure must be finite and nonnegative")
    return float(t)


@dataclass
class Frame:
    name: str
    rgb: np.ndarray          # (H,W,3) uint8, row 0 = top of image
    depth: np.ndarray        # (H,W) float32 metric z-depth along optical axis
    K: np.ndarray            # (3,3) pinhole intrinsics (pixel centers at i+0.5)
    T_wc: np.ndarray         # (4,4) camera->world, OpenCV axes (x right, y down, z forward)
    robot_mask: np.ndarray   # (H,W) bool
    step: int
    q: np.ndarray            # robot joint state at capture
    meta: dict = field(default_factory=dict)
    require_center_depth: bool = False
    t_phys_s: float | None = None
    dt_s: float | None = None

    def project(self, pts):
        """World points (N,3) -> pixel edge coords (N,2) float, camera z (N,)."""
        R, t = self.T_wc[:3, :3], self.T_wc[:3, 3]
        pc = (np.asarray(pts, float) - t) @ R
        z = pc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = self.K[0, 0] * pc[:, 0] / z + self.K[0, 2]
            v = self.K[1, 1] * pc[:, 1] / z + self.K[1, 2]
        return np.stack([u, v], axis=1), z

    def backproject(self, mask=None, stride=1):
        """Pixels (optionally masked) -> world points (N,3) and their (row, col)."""
        H, W = self.depth.shape
        rows, cols = np.mgrid[0:H:stride, 0:W:stride]
        sel = np.ones(rows.shape, bool) if mask is None else mask[::stride, ::stride]
        edge = self.meta.get("edge_mask")
        if edge is not None:
            sel = sel & (~edge[::stride, ::stride])
        d = self.depth[::stride, ::stride]
        sel = sel & np.isfinite(d) & (d > 0.02) & (d < 5.0)
        r, c, z = rows[sel], cols[sel], d[sel]
        x = (c + 0.5 - self.K[0, 2]) / self.K[0, 0] * z
        y = (r + 0.5 - self.K[1, 2]) / self.K[1, 1] * z
        pc = np.stack([x, y, z], axis=1)
        pw = pc @ self.T_wc[:3, :3].T + self.T_wc[:3, 3]
        return pw, np.stack([r, c], axis=1)

    def pixel_ray_point(self, u, v):
        """Median-filter a measured pixel. An unmeasured ray has no world point."""
        H, W = self.depth.shape
        c, r = int(np.clip(round(u), 0, W - 1)), int(np.clip(round(v), 0, H - 1))
        edge = self.meta.get("edge_mask")
        window = np.s_[max(0, r - 2):r + 3, max(0, c - 2):c + 3]
        patch = self.depth[window]
        if edge is None and not self.require_center_depth:
            measured = np.isfinite(patch)
        else:
            if not 0.02 < self.depth[r, c] < 5.0 or (edge is not None and edge[r, c]):
                return np.full(3, np.nan)
            measured = np.isfinite(patch) & (patch > 0.02) & (patch < 5.0)
            if edge is not None:
                measured &= ~edge[window]
        if not measured.any():
            return np.full(3, np.nan)
        z = float(np.median(patch[measured]))
        x = (c + 0.5 - self.K[0, 2]) / self.K[0, 0] * z
        y = (r + 0.5 - self.K[1, 2]) / self.K[1, 1] * z
        return self.T_wc[:3, :3] @ np.array([x, y, z]) + self.T_wc[:3, 3]


class FrameSet(dict):
    """Ordered calibrated views, all from the same physical step."""

    @classmethod
    def from_sensors(cls, names, frames, *, dt_s):
        """Validate physical sensor identities before replacing any name by a model alias."""
        names, frames = tuple(names), tuple(frames)
        by_name = {frame.name: frame for frame in frames}
        if len(by_name) != len(frames) or set(by_name) != set(names):
            raise ValueError("frame sensors do not match the calibration")
        return cls(names, (by_name[name] for name in names), dt_s=dt_s)

    def __init__(self, names, frames, *, dt_s=None):
        names, frames = tuple(names), tuple(frames)
        if not names or len(names) != len(set(names)) or len(names) != len(frames):
            raise ValueError("a unique camera name is required for each observation")
        super().__init__(zip(names, frames))
        self.step = frames[0].step
        if any(f.step != self.step for f in frames):
            raise ValueError("cannot combine RGB-D views from different steps")
        joints = [np.asarray(f.q, float) for f in frames if getattr(f, "q", None) is not None]
        if joints and (len(joints) != len(frames) or not np.isfinite(joints[0]).all()
                       or any(q.shape != joints[0].shape or not np.allclose(q, joints[0], atol=1.e-7, rtol=0)
                              for q in joints[1:])):
            raise ValueError("camera encoder readings must describe the same robot state")
        stamped = [exposure(f, dt_s) for f in frames if dt_s is not None or getattr(f, "dt_s", None)
                   or getattr(f, "t_phys_s", None) is not None or "t_phys_s" in getattr(f, "meta", {})]
        if stamped and (len(stamped) != len(frames) or max(stamped) - min(stamped) > 1.e-7):
            raise ValueError("cannot fuse asynchronous exposures")
        self.t_phys_s = stamped[0] if stamped else None
