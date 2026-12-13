"""Hand and payload envelopes for TRACE plans, flight checks and braking."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist

from traceplan.contract import GROUPS, Spheres
from .motion import LOAD_POINT_RADIUS, REGISTRATION_VOXEL, collision_surface, load_identity, supplemental_surfaces


BODY = {"palm": 0.012, "finger": 0.008, "link": 0.02, "payload": 0.015, "payload_r": 0.009, "payload_gap": 0.003}


def _cover(pts, spacing, r0):
    """Voxel-downsample at `spacing`: one sphere per occupied voxel at the middle of its points' box, radius = its
    farthest point + r0, so the spheres cover every sample sphere."""
    _, inv = np.unique(np.floor(pts / spacing).astype(np.int64), axis=0, return_inverse=True)
    inv = inv.ravel()
    n = inv.max() + 1
    lo, hi = np.full((n, 3), np.inf), np.full((n, 3), -np.inf)
    np.minimum.at(lo, inv, pts)
    np.maximum.at(hi, inv, pts)
    c = 0.5 * (lo + hi)
    r = np.zeros(n)
    np.maximum.at(r, inv, np.linalg.norm(pts - c[inv], axis=1))
    return c, r + r0


def hand_spheres(rm, finger, cfg=BODY):
    """Palm and finger collision samples at this finger opening plus link 7 (rigid with the hand), as spheres in
    the grip-site frame (groups palm, finger, link)."""
    qf = rm.full_q(np.zeros((1, 7)), finger)
    Rs, ps = rm.site_pose(qf)
    L = (rm.points_world(qf)[0] - ps[0]) @ Rs[0]
    g, rad, body = rm.points.group, rm.points.radius, rm.points.body
    parts = (("palm", g == 1), ("finger", g == 2), ("link", body == rm.arm_body_of_joint[-1]))
    C, R, G = [], [], []
    for name, sel in parts:
        c, r = _cover(L[sel], cfg[name], rad[sel].max())
        C.append(c)
        R.append(r)
        G.append(np.full(len(c), GROUPS.index(name)))
    return Spheres(np.concatenate(C), np.concatenate(R), np.concatenate(G))


def payload_spheres(attached, cfg=BODY):
    """The held object's closed collision model as spheres (group payload). Radius at least 0.9 cm and always the
    voxel's farthest sample plus half the hull-sample spacing, so the surface between samples is covered too."""
    c, r = _cover(collision_surface(attached), cfg["payload"], cfg["payload_gap"])
    return Spheres(c, np.maximum(r, cfg["payload_r"]), np.full(len(c), GROUPS.index("payload")))


class _LocalSurface:
    """Snapshot of measured collision points, independent of storage and row order."""

    def __init__(self, points):
        self.points = np.array(points, dtype=float, copy=True)
        self.points.flags.writeable = False

    def __eq__(self, other):
        if not isinstance(other, _LocalSurface):
            return NotImplemented
        a, b = self.points, other.points
        if a.shape != b.shape:
            return False
        # The common case is an unchanged exposure. Only sort if its
        # ordering may have changed. Never round or quantize coordinates.
        return np.array_equal(a, b) or np.array_equal(a[np.lexsort(a.T)], b[np.lexsort(b.T)])


@dataclass(frozen=True)
class LoadSnapshot:
    """Load owner, physical collision model and exact additional in-hand samples."""

    held: object
    native: object
    visual: _LocalSurface | None
    registered: _LocalSurface | None

    @property
    def supplemental(self):
        return [s.points for s in (self.visual, self.registered) if s is not None]

    def envelope(self):
        """Space for the measured samples plus one registration voxel of headroom.

        The reserve is paid up front in the planner and step guard. Reuse still
        requires a geometric proof against these actual, fixed request spheres.
        """
        clouds = self.supplemental
        if not clouds:
            return None
        points = np.concatenate(clouds)
        c, r = _cover(points, BODY["payload"], LOAD_POINT_RADIUS + REGISTRATION_VOXEL)
        return Spheres(c, r, np.full(len(c), GROUPS.index("payload")))

    def covers_static(self, update, request_bodies):
        """Only rigid, static TRACE checks may exploit containment.

        Moving obstacles and contact previews use individual point distances,
        so their certificates still require exact equality of both clouds.
        A new native shape, a change of ownership or lost evidence invalidates
        flight even if the old geometry would happen to cover it.
        """
        if self.native is None or self.native != update.native or self.held != update.held:
            return False
        if ((self.visual is None) != (update.visual is None)
                or (self.registered is None) != (update.registered is None)):
            return False
        payload = request_bodies.select("payload")
        for points in update.supplemental:
            for start in range(0, len(points), 512):
                d = cdist(points[start:start + 512], payload.centers)
                if not (d + LOAD_POINT_RADIUS <= payload.radii).any(axis=1).all():
                    return False
        return True


def load_snapshot(h, runtime=None):
    if runtime is None:
        runtime = getattr(getattr(h, "motion", None), "runtime", None)
    load = getattr(getattr(h, "checker", None), "attached", None)
    extras = supplemental_surfaces(runtime, load, native=load is not None)
    surfaces = (_LocalSurface(p) if p is not None and len(p) else None for p in extras)
    return LoadSnapshot(getattr(h, "held", None), load_identity(load), *surfaces)
