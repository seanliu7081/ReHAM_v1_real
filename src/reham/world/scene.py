"""S2 perception: multi-view RGB-D fusion into a voxel scene map + object models.

* SceneMap: 1 cm voxels with UNKNOWN / FREE / OCC state, object labels, shadow
  labels (unknown space hidden under an object's visible surface belongs to it),
  ESDF queries with per-object exclusions.
* ObjectModel: fused surface points + a 2.5D solid (per-cell top height above a
  support) for inside tests, extents, principal axes.
* Region growing on depth as a segmentation fallback.
* NearField: exact near-contact distances (observed surface points, unknown voxel cubes) for the
  places where the 1 cm voxel ESDF is too coarse (grasping, placing, operating parts).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree, ConvexHull
from traceplan.support import support_distance
from reham.perception.evidence import independent_pair

from .surfaces import SurfaceHistory
from .visibility import UNKNOWN, FREE, OCC, object_shadow, out_of_view_prior


def voxel_down(pts, s):
    if len(pts) == 0:
        return pts
    k = np.floor(pts / s).astype(np.int64)
    _, idx = np.unique(k, axis=0, return_index=True)
    return pts[idx]


def depth_disproves_points(frame, points, margin, occlusion_mask=None):
    """Identify points that a current depth ray sees through, protecting foreground edges."""
    gone = np.zeros(len(points), bool)
    if not len(points):
        return gone
    uv, z = frame.project(points)
    u, v = np.floor(uv).T
    h, w = frame.depth.shape
    indices = np.flatnonzero((z > 0.03) & (u >= 0) & (u < w) & (v >= 0) & (v < h))
    ui, vi = u[indices].astype(int), v[indices].astype(int)
    d = frame.depth
    through = np.where(d >= 10.0, 100.0, np.where(d > 0.02, d, 0.0))
    edge = getattr(frame, "meta", {}).get("edge_mask")
    if edge is not None:
        through[edge] = 0.
    # A far-clipped return sees through. A missing return or nearby foreground does not.
    dmin = ndimage.minimum_filter(through, size=3)[vi, ui]
    gone[indices] = (dmin > 0.03) & (z[indices] < dmin - margin)
    if occlusion_mask is not None:
        gone[indices] &= ~occlusion_mask[vi, ui]
    return gone


def _clear_patch(frame, points, margin):
    """Require finite direct depth through a point over its complete 3x3 footprint."""
    uv, z = frame.project(points)
    h, w = frame.depth.shape
    visible = ((z > .03) & (uv[:, 0] >= 1) & (uv[:, 0] < w - 1)
               & (uv[:, 1] >= 1) & (uv[:, 1] < h - 1))
    ids = np.flatnonzero(visible)
    if len(ids):
        u, v = np.floor(uv[ids]).astype(int).T
        offsets = np.arange(-1, 2)
        rc = (v[:, None, None] + offsets[:, None], u[:, None, None] + offsets)
        depth = frame.depth[rc]
        clear = (~frame.robot_mask[rc] & np.isfinite(depth) & (depth < 5.)
                 & (depth > (z[ids] + margin)[:, None, None]))
        for key in ("edge_mask", "held_mask", "dynamic_mask"):
            mask = frame.meta.get(key)
            if mask is not None:
                clear &= ~mask[rc]
        visible[ids] &= clear.all(axis=(1, 2))
    return visible


def hull_surface_samples(pts, spacing=0.006):
    """Points on the surface of the convex hull of `pts` (N,3), about `spacing` apart, plus the hull
    vertices. Returns an empty array when the points are degenerate (flat / collinear)."""
    pts = np.asarray(pts, float)
    if len(pts) < 8:
        return np.zeros((0, 3))
    try:
        hull = ConvexHull(pts)
    except Exception:
        return np.zeros((0, 3))
    out = [pts[hull.vertices]]
    for tri in hull.simplices:
        a, b, c = pts[tri]
        n = int(np.ceil(max(np.linalg.norm(b - a), np.linalg.norm(c - a), np.linalg.norm(c - b)) / spacing))
        if n < 1:
            continue
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        keep = (i + j) <= n
        u, v = i[keep] / n, j[keep] / n
        out.append(a + u[:, None] * (b - a) + v[:, None] * (c - a))
    return voxel_down(np.concatenate(out), 0.5 * spacing)


def estimate_table_support(frames, base_xy, reach=1.15, *, base_z=0.):
    """Estimate primary horizontal tabletop height and XY bounds from calibrated external RGB-D."""
    clouds = []
    for fr in frames:
        pts, _ = fr.backproject(mask=~fr.robot_mask, stride=2)
        if len(pts):
            clouds.append(pts)
    if not clouds:
        raise ValueError("insufficient visible support samples")
    pts = np.concatenate(clouds, axis=0)
    dx = pts[:, 0] - base_xy[0]
    sel = (dx > 0.12) & (dx < reach) & (np.abs(pts[:, 1] - base_xy[1]) < 0.70) & (pts[:, 2] > base_z - .35) & (pts[:, 2] < base_z + .45)
    if sel.sum() < 50:
        raise ValueError("insufficient visible support samples")
    sub = pts[sel]
    z = sub[:, 2]
    bins = np.arange(z.min(), max(z.min() + .009, z.max() + .006), .006)
    h, e = np.histogram(z, bins=bins)
    k = int(np.argmax(h))
    inliers = sub[(z > e[k] - 0.008) & (z < e[k + 1] + 0.008)]
    tz = float(np.median(inliers[:, 2]))
    x_lo, y_lo = np.percentile(inliers[:, :2], 2.0, axis=0)
    x_hi, y_hi = np.percentile(inliers[:, :2], 98.0, axis=0)
    return tz, (float(x_lo), float(x_hi), float(y_lo), float(y_hi))


@dataclass
class ObjectModel:
    oid: int
    name: str
    category: str
    role: str
    support_z: float
    points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    part_of: int | None = None
    cell: float = 0.005
    pixel_hint: tuple | None = None
    views: list = field(default_factory=list)
    held: bool = False
    prompts: list = field(default_factory=list)      # all of S1's segmenter prompts for it (category = the first)
    voxel_labels: bool = False                  # exact cloud and occupancy share temporary target labels

    def register_grasp_shell(self, material, shell):
        """Associate pregrasp RGB-D samples with the independently measured in-hand envelope."""
        supported = np.empty((0, 3))
        if self.held and len(material) and len(shell):
            near = cKDTree(shell).query(material, distance_upper_bound=.003)[0] < .003
            supported = material[near]
        self._grasp_surface = cKDTree(supported) if len(supported) else None
        self.grasp_revision = getattr(self, "grasp_revision", 0) + 1
        return voxel_down(supported, .003)

    def add_points(self, pts, max_points=40000):
        pts = np.asarray(pts, float)
        if len(pts) == 0:
            return
        pts = pts[pts[:, 2] > self.support_z + 0.003]
        self.points = voxel_down(np.concatenate([self.points, pts], 0), 0.003)
        if len(self.points) > max_points:
            self.points = self.points[np.random.default_rng(0).choice(len(self.points), max_points, replace=False)]
        self._finalize()

    def set_points(self, pts):
        self.points = voxel_down(np.asarray(pts, float), 0.003)
        self._finalize()

    def _finalize(self):
        p = self.points
        if len(p) == 0:
            self.hm = None
            return
        self.tree = cKDTree(p)
        self.lo_xy = p[:, :2].min(0) - 2 * self.cell
        n = np.ceil((p[:, :2].max(0) + 2 * self.cell - self.lo_xy) / self.cell).astype(int) + 1
        hm = np.full(n, -np.inf)
        ij = np.floor((p[:, :2] - self.lo_xy) / self.cell).astype(int)
        np.maximum.at(hm, (ij[:, 0], ij[:, 1]), p[:, 2])
        # close small holes (unseen cells inside the footprint)
        filled = ndimage.grey_closing(np.where(np.isfinite(hm), hm, -10.0), size=(3, 3))
        filled[filled < -5] = -np.inf
        self.hm = filled
        self.bottom_z = self.support_z if not self.held else float(p[:, 2].min())

    # ------------------------------------------------------------ geometry
    @property
    def centroid(self):
        return self.points.mean(0)

    @property
    def top_z(self):
        return float(np.percentile(self.points[:, 2], 99.5))

    @property
    def bbox(self):
        return self.points.min(0), self.points.max(0)

    def footprint_center(self):
        """Centre of the top-view footprint (mid-range of xy extents of the solid)."""
        if self.hm is None:
            return self.centroid[:2]
        ij = np.argwhere(np.isfinite(self.hm))
        xy = self.lo_xy + (ij + 0.5) * self.cell
        return 0.5 * (xy.min(0) + xy.max(0))

    def footprint_xy(self):
        ij = np.argwhere(np.isfinite(self.hm))
        return self.lo_xy + (ij + 0.5) * self.cell

    def principal_axes_xy(self, pts=None):
        p = (self.points if pts is None else pts)[:, :2]
        c = p.mean(0)
        w, v = np.linalg.eigh(np.cov((p - c).T) + 1e-9 * np.eye(2))
        return c, v[:, 1], v[:, 0], np.sqrt(np.maximum(w[::-1], 0))

    def inside(self, pts, tol=0.0):
        """Points (N,3) inside the 2.5D solid (cell occupied and bottom <= z <= top)."""
        pts = np.asarray(pts, float)
        if self.hm is None or len(pts) == 0:
            return np.zeros(len(pts), bool)
        ij = np.floor((pts[:, :2] - self.lo_xy) / self.cell).astype(int)
        ok = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < self.hm.shape[0]) & (ij[:, 1] < self.hm.shape[1])
        res = np.zeros(len(pts), bool)
        top = np.full(len(pts), -np.inf)
        top[ok] = self.hm[ij[ok, 0], ij[ok, 1]]
        res = ok & np.isfinite(top) & (pts[:, 2] <= top + tol) & (pts[:, 2] >= self.bottom_z - tol)
        return res

    def surface_distance(self, pts):
        if len(self.points) == 0:
            return np.full(len(pts), np.inf)
        d, _ = self.tree.query(np.asarray(pts, float), k=1)
        shell = getattr(self, "_grasp_surface", None)
        if self.held and shell is not None:
            measured = shell.query(pts, distance_upper_bound=NearField.SAMPLING)[0]
            d = np.minimum(d, measured)
        return d

    def signed_clearance(self, pts):
        """Distance to the object's surface, negative if the point is inside its solid."""
        d = self.surface_distance(pts)
        ins = self.inside(pts, tol=-0.002)
        return np.where(ins, -d, d)

    def summary(self):
        lo, hi = self.bbox
        return {"id": self.oid, "name": self.name, "category": self.category, "role": self.role,
                "centroid": np.round(self.centroid, 3).tolist(), "size": np.round(hi - lo, 3).tolist(),
                "top_z": round(self.top_z, 3), "n_points": int(len(self.points)), "held": self.held}


class SceneMap:
    """Occupancy, measured surfaces, support geometry and voxel evidence.

    All exposures use the same measured support, time-stamped witnesses,
    ownership and reversible visibility rules.
    """
    device_esdf = None

    def __init__(self, lo, hi, res=0.01, table_z=None, table_xy=None):
        self.table_xy = table_xy
        self.lo = np.asarray(lo, float)
        self.res = float(res)
        self.shape = tuple(int(x) for x in np.ceil((np.asarray(hi, float) - self.lo) / res))
        self.hi = self.lo + np.array(self.shape) * res
        self.state = np.full(self.shape, UNKNOWN, np.int8)
        self.inferred = np.zeros(self.shape, bool)
        self.label = np.zeros(self.shape, np.int16)
        self.shadow = np.zeros(self.shape, np.int16)
        self.skin = np.zeros(self.shape, bool)        # voxels straddling / just in front of an observed surface
        self.seen = np.zeros(self.shape, bool)        # voxels inside at least one camera frustum
        self.seen_clear = np.zeros(self.shape, bool)
        self.prior_free = np.zeros(self.shape, bool)
        self.dynamic_shadow = None                   # unknown space behind measured moving surfaces
        self.out_of_view_free_z = None                # never-in-view space above this height is assumed free
        self.cloud = np.zeros((0, 3))                 # observed surface points (3 mm), free-space carved
        self._chunks = []
        self.cloud_first_step = np.empty(0, np.int32)
        self.cloud_last_step = np.empty(0, np.int32)
        # The collision representative is stable within a sampling cell.
        # Its last observation may have had a different measured position.
        self._history_chunks = []
        self.vox_first_step = np.full(self.shape, -1, np.int32)
        self.vox_last_step = np.full(self.shape, -1, np.int32)
        self.vacated_unknown = np.zeros(self.shape, bool)
        self.observation_step = 0
        self.cloud_version = 0
        self.table_z = table_z
        g = [self.lo[i] + (np.arange(self.shape[i]) + 0.5) * res for i in range(3)]
        self.centers = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3).astype(np.float32)
        self.version = 0
        self._cache = {}
        self.robot_zone = None          # (cx, cy, radius, z_lo, z_hi): robot-owned volume around the base

    # ------------------------------------------------------------ indexing
    def plane_distance(self, points):
        return support_distance(points, self.table_z, self.table_xy)

    def _table_points(self, points):
        if self.table_z is None:
            return np.zeros(len(points), bool)
        on_top = np.abs(points[:, 2] - self.table_z) <= 0.008
        if self.table_xy is not None:
            xmin, xmax, ymin, ymax = self.table_xy
            on_top &= ((points[:, 0] >= xmin) & (points[:, 0] <= xmax)
                       & (points[:, 1] >= ymin) & (points[:, 1] <= ymax))
        return on_top

    # ------------------------------------------------------------ indexing
    def _retract_free_priors(self):
        if self.prior_free.any():
            self.state[self.prior_free & (self.state == FREE)] = UNKNOWN
            self.prior_free.fill(False)

    def _apply_free_priors(self):
        """Mark the base and unseen headroom, keeping measured geometry and inferred solids."""
        if self.robot_zone is None and self.out_of_view_free_z is None:
            return
        unknown = (self.state == UNKNOWN) & ~self.inferred & ~self.vacated_unknown
        xyz = self.centers.reshape(*self.shape, 3)
        if self.robot_zone is not None:
            cx, cy, radius, z_min, z_max = self.robot_zone
            xy = xyz[:, :, 0, :2]
            base_xy = (xy[..., 0] - cx) ** 2 + (xy[..., 1] - cy) ** 2 <= radius ** 2
            z = xyz[0, 0, :, 2]
            self.prior_free |= unknown & base_xy[..., None] & ((z >= z_min) & (z <= z_max))
        if self.out_of_view_free_z is not None and self.table_z is not None:
            base_axis = None if self.robot_zone is None else self.robot_zone[:2]
            self.prior_free |= out_of_view_prior(
                self.state, self.label, unknown, self.seen, self.seen_clear,
                xyz[0, 0, :, 2], xyz[:, :, 0, :2], self.table_z, self.table_xy,
                base_axis, self.out_of_view_free_z, self.res)
        self.prior_free[self.vacated_unknown] = False
        if self.dynamic_shadow is not None:
            self.prior_free[self.dynamic_shadow] = False
        self.state[self.prior_free] = FREE

    def index(self, pts):
        return np.floor((np.asarray(pts, float) - self.lo) / self.res).astype(int)

    def inside(self, idx):
        return np.all((idx >= 0) & (idx < np.array(self.shape)), axis=-1)

    def layer(self, z):
        """Index of the voxel layer whose lower face is at height z, for heights that sit on a layer boundary by
        construction (table top, free-above rules). Snapped: (z - lo) / res is computed in floating point and an
        exact 6.0 can come out as 5.999..., which a bare floor turns into the layer below."""
        return int(np.floor((z - self.lo[2]) / self.res + 1e-6))

    def _touch(self):
        self.version += 1
        self._cache.clear()

    # ------------------------------------------------------------ updates
    def integrate(self, frame, labels=None, extra_mask=None, held_box=None, dynamic_mask=None,
                  *, confirm_free_rays=False, held_points=None):
        """Fuse one RGB-D frame. labels: (H,W) int16 object ids (0 = unlabeled).

        held_box: optional (R, p, lo, hi): depth points inside this box (the held object's volume in the hand frame
        at capture) are the held object itself and never enter the map.
        dynamic_mask: moving surfaces carve only the measured free ray in front of them.
        """
        self._retract_free_priors()
        # A prior-only camera may not carry a control timestamp. Dynamic updates
        # still require one to disambiguate withdrawn and reobserved material.
        step = getattr(frame, "step", self.observation_step)
        self.observation_step = max(self.observation_step, int(step))
        H, W = frame.depth.shape
        if dynamic_mask is None:
            dynamic_mask = getattr(frame, "meta", {}).get("dynamic_mask")
        if dynamic_mask is not None:
            dynamic_mask = np.asarray(dynamic_mask, dtype=bool)
            if dynamic_mask.shape != (H, W):
                raise ValueError("dynamic_mask and depth must have the same shape")
        st = self.state.reshape(-1)
        lb = self.label.reshape(-1)
        uv, z = frame.project(self.centers)
        u = np.floor(uv[:, 0])
        v = np.floor(uv[:, 1])
        ok = (z > 0.03) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        idx = np.nonzero(ok)[0]
        self.seen.reshape(-1)[idx] = True
        ui = u[idx].astype(int)
        vi = v[idx].astype(int)
        self.seen_clear.flat[idx[~frame.robot_mask[vi, ui]]] = True
        d = frame.depth[vi, ui]
        zz = z[idx]
        carve = zz < d - 1.5 * self.res
        edge = getattr(frame, "meta", {}).get("edge_mask")
        free_depth = None
        if confirm_free_rays or getattr(frame, "meta", {}).get("confirm_free_rays", False):
            covered = frame.robot_mask.copy()
            if edge is not None:
                covered |= edge
            if extra_mask is not None:
                covered |= extra_mask
            if dynamic_mask is not None:
                covered |= dynamic_mask
            valid = np.isfinite(frame.depth) & (frame.depth > .03) & ~covered
            free_depth = ndimage.minimum_filter(np.where(valid, frame.depth, 0.), size=3, mode="constant")
            carve &= zz < free_depth[vi, ui] - 1.5 * self.res
        # Only directly observed, unmasked rays can resolve a withdrawn obstacle.
        withdrawn = self.vacated_unknown.flat[idx]
        if withdrawn.any():
            valid = np.isfinite(d) & ~frame.robot_mask[vi, ui]
            # A mixed ray can bound free space in front of its nearest
            # return. It cannot resolve a previously withdrawn obstacle.
            if edge is not None:
                valid &= ~edge[vi, ui]
            if extra_mask is not None:
                valid &= ~extra_mask[vi, ui]
            if dynamic_mask is not None:
                valid &= ~dynamic_mask[vi, ui]
            carve &= ~withdrawn | valid
        sel = idx[carve]
        occupied = st[sel] == OCC
        occupied_to_check = sel[occupied]
        sel = sel[~occupied]
        self.vacated_unknown.flat[sel] = False
        st[sel] = FREE
        self.inferred.reshape(-1)[sel] = False
        lb[sel] = 0
        # skin: voxels the carving test leaves unknown only because an observed surface passes through or
        # right behind them; their obstacle content is that surface, which the point cloud represents exactly
        band = (zz >= d - 1.5 * self.res) & (zz < d + 0.5 * self.res)
        if dynamic_mask is not None:
            dynamic = dynamic_mask[vi, ui]
            if self.dynamic_shadow is None:
                self.dynamic_shadow = np.zeros(self.shape, dtype=bool)
            self.dynamic_shadow.flat[idx[dynamic & ~carve & (st[idx] == UNKNOWN)]] = True
            band &= ~dynamic
        self.skin.reshape(-1)[idx[band & ~self.vacated_unknown.flat[idx]]] = True
        mask = ndimage.binary_dilation(frame.robot_mask, iterations=2)
        if extra_mask is not None and held_box is None:
            # A depth-matched attachment mask already identifies individual surface returns.
            # Image-space dilation would suppress thin, independent adjacent walls.
            extra = extra_mask if frame.meta.get("held_surface_exact") else ndimage.binary_dilation(extra_mask, iterations=2)
            mask = mask | extra
        surface_mask = mask if dynamic_mask is None else mask | dynamic_mask
        pts, rc = frame.backproject(mask=~surface_mask)
        if held_box is not None and len(pts):
            Rb, pb, blo, bhi = held_box
            L = (pts - pb) @ Rb
            keep = ~np.all((L >= blo) & (L <= bhi), axis=1)
            pts, rc = pts[keep], rc[keep]
        if held_points is not None and len(held_points) and len(pts):
            # query's upper bound is exclusive; retain the inclusive 12 mm surface band.
            distance, _ = cKDTree(held_points).query(pts, distance_upper_bound=np.nextafter(.012, np.inf))
            keep = ~np.isfinite(distance)
            pts, rc = pts[keep], rc[keep]
        # Rays still carve up to the raw depth. The tabletop itself is represented by its
        # analytic support, so neither the cloud nor the OCC grid gets a second copy.
        support = self._table_points(pts)
        hit = self.index(pts[support])
        hit = hit[self.inside(hit)]
        if len(hit):
            keys = tuple(hit.T)
            eligible = (self.state[keys] == UNKNOWN) & ~self.vacated_unknown[keys]
            self.state[keys] = np.where(eligible, FREE, self.state[keys])
        pts, rc = pts[~support], rc[~support]
        covered = frame.robot_mask
        for exclusion in (extra_mask, dynamic_mask, getattr(frame, "meta", {}).get("edge_mask")):
            if exclusion is not None:
                covered = covered | exclusion
        self._update_visible_cloud(frame, pts, occupied_to_check, step=step, covered=covered)
        vix = self.index(pts)
        ins = self.inside(vix)
        vix, rc = vix[ins], rc[ins]
        lin = np.ravel_multi_index(vix.T, self.shape)
        st[lin] = OCC
        self._stamp_occupied(lin, step)
        if labels is not None:
            lab = labels[rc[:, 0], rc[:, 1]]
            has = lab != 0
            lb[lin[has]] = lab[has]
        self._touch()

    def _update_visible_cloud(self, frame, pts, occupied_to_check, *, step, covered):
        """Remove earlier cloud points this view sees through (they are gone), then add this view's points."""
        keep = np.all((pts >= self.lo) & (pts < self.hi), axis=1)
        observed = pts[keep]
        fresh = self._downsample_cloud(observed)
        old_pts = np.concatenate(self._chunks) if self._chunks else np.empty((0, 3))
        history = self._cloud_history()
        gone = depth_disproves_points(frame, old_pts, 0.006, occlusion_mask=covered)
        # Two calibrated views at one step can disagree on a silhouette.
        # A through-ray cannot erase a simultaneous occupied witness.
        gone &= history.last < step
        if gone.any():
            indices = np.flatnonzero(gone)
            samples = history.samples(indices)
            gone[indices] = samples.all(depth_disproves_points(frame, samples.xyz, .006, occlusion_mask=covered))
            history = history.retain(~gone)
        self._chunks = [old_pts[~gone], fresh]
        self._history_chunks = [history, SurfaceHistory.exposure(fresh, step)]
        if gone.any():
            removed = np.ravel_multi_index(self.index(old_pts[gone]).T, self.shape)
            unlabelled = (self.state.flat[removed] == OCC) & (self.label.flat[removed] == 0)
            occupied_to_check = np.concatenate((occupied_to_check, removed[unlabelled]))
        if len(occupied_to_check):
            surviving = np.ravel_multi_index(self.index(np.concatenate(self._chunks)).T, self.shape)
            empty = np.setdiff1d(occupied_to_check, surviving)
            empty = empty[self.vox_last_step.flat[empty] < step]
            self.state.flat[empty] = FREE
            self.inferred.flat[empty] = False
            self.label.flat[empty] = 0
        self.cloud_version += 1

    def _stamp_occupied(self, lin, step):
        first, last = self.vox_first_step.ravel(), self.vox_last_step.ravel()
        first[lin] = np.where(first[lin] < 0, step, np.minimum(first[lin], step))
        last[lin] = np.maximum(last[lin], step)
        self.vacated_unknown.flat[lin] = False

    def _cloud_history(self):
        if not self._history_chunks:
            return SurfaceHistory.exposure(self.cloud[:0], 0)
        return SurfaceHistory.combine(self._history_chunks)

    @property
    def cloud_last_xyz(self):
        """One actual latest return per merged bin. Use surface_samples for ownership."""
        history = self._cloud_history()
        xyz = np.empty((len(history.last), 3), dtype=history.xyz.dtype)
        latest = history.step == history.last[history.row]
        xyz[history.row[latest]] = history.xyz[latest]
        return xyz

    def surface_samples(self, indices):
        """All witnesses for selected rows of the merged collision cloud."""
        return self._cloud_history().samples(indices)

    def _sampling_keys(self, pts):
        # Ravel in XYZ order so sorting the scalar key preserves the
        # lexicographic order and the first ray of each 3 mm bin.
        fine = np.floor(pts / .003).astype(np.int64)
        fine -= fine.min(axis=0)
        key = np.ravel_multi_index(fine.T, fine.max(axis=0) + 1)
        cells = np.ravel_multi_index(self.index(pts).T, self.shape)
        return key, cells

    @staticmethod
    def _sample_indices(fine, cells):
        # Keep a witness in each measured occupancy cell when 3 mm bins straddle its faces.
        _, take = np.unique(fine, return_index=True)
        if len(take) == len(fine):
            return take
        occupied, first = np.unique(cells, return_index=True)
        missing = ~np.isin(occupied, cells[take])
        return np.concatenate((take, first[missing]))

    def _downsample_cloud(self, pts):
        return pts[self._sample_indices(*self._sampling_keys(pts))] if len(pts) else pts

    def merge_cloud(self):
        """Deduplicate each occupancy cell independently, preserving its evidence interval."""
        if not self._chunks:
            return
        if len(self._chunks) > 1:
            pts = np.concatenate(self._chunks)
            history = self._cloud_history()
            if len(pts):
                # A 3 mm sampling cell may straddle an occupancy-cell face.
                # Keep independent witnesses on each side, combining only their own history.
                fine_key, coarse = self._sampling_keys(pts)
                key = fine_key * self.state.size + coarse
                keys, groups = np.unique(key, return_inverse=True)
                take = self._sample_indices(fine_key, coarse)
                history = history.merge(groups, groups[take], len(keys))
                pts = pts[take]
            self._chunks, self._history_chunks = [pts], [history]
        self.cloud = self._chunks[0]
        history = self._history_chunks[0]
        self.cloud_first_step, self.cloud_last_step = history.first, history.last

    def withdraw_surface(self, gone, *, max_step=None):
        """Remove owned witnesses, returning the exact mask of unsupported occupied cells."""
        removed = self.cloud[gone]
        kept = ~gone
        self._chunks = [self.cloud[kept]]
        self._history_chunks = [self._cloud_history().retain(kept)]
        self.merge_cloud()
        cells = np.ravel_multi_index(self.index(removed).T, self.shape)
        survivors = np.ravel_multi_index(self.index(self.cloud).T, self.shape)
        empty = np.setdiff1d(cells, survivors)
        which = (self.state.flat[empty] == OCC) & (self.label.flat[empty] == 0)
        if max_step is not None:
            which &= self.vox_last_step.flat[empty] <= max_step
        mask = np.zeros(self.shape, bool)
        mask.flat[empty[which]] = True
        self.state[mask] = UNKNOWN
        self.skin[mask] = self.inferred[mask] = False
        self.shadow[mask] = 0
        self.vacated_unknown[mask] = True
        self.vox_first_step[mask] = self.vox_last_step[mask] = -1
        self.cloud_version += 1
        self._touch()
        return mask

    def carve_points(self, pts, radius):
        """Mark voxels within radius of points as FREE (robot body occupies them now)."""
        if len(pts) == 0:
            return
        r = int(np.ceil(radius / self.res))
        idx = self.index(pts)
        idx = idx[self.inside(idx)]
        if len(idx) == 0:
            return
        m = np.zeros(self.shape, bool)
        m[idx[:, 0], idx[:, 1], idx[:, 2]] = True
        if r > 0:
            # full 26-neighbourhood: a diamond-shaped (6-connected) dilation leaves diagonal neighbours unknown
            m = ndimage.binary_dilation(m, structure=np.ones((3, 3, 3), bool), iterations=max(1, r - 1))
        clear = m & ((self.state == UNKNOWN) | self.prior_free) & ~self.vacated_unknown
        if clear.any():                  # a new version only when the geometry changed (TRACE certificates key on it)
            self.prior_free[clear] = False
            self.state[clear] = FREE
            self.inferred[clear] = False
            self._touch()

    def carve_hulls(self, hulls):
        """Mark non-occupied voxels inside posed convex hulls as FREE.
        hulls: list of (delaunay_in_body_frame, R (3,3), p (3,), corners_world (K,3))."""
        changed = False
        for tri, R, p, corners in hulls:
            lo = np.clip(self.index(corners.min(0)), 0, np.array(self.shape) - 1)
            hi = np.clip(self.index(corners.max(0)), 0, np.array(self.shape) - 1)
            if np.any(hi < lo):
                continue
            sub = np.stack(np.meshgrid(*[np.arange(lo[i], hi[i] + 1) for i in range(3)], indexing="ij"), -1).reshape(-1, 3)
            ctr = self.lo + (sub + 0.5) * self.res
            ins = tri.find_simplex((ctr - p) @ R) >= 0
            sel = sub[ins]
            if len(sel):
                st = self.state[sel[:, 0], sel[:, 1], sel[:, 2]]
                keep = (st != OCC) & ~self.vacated_unknown[tuple(sel.T)]
                ix = tuple(sel[keep].T)
                self.prior_free[ix] = False
                self.state[ix] = FREE
                self.inferred[ix] = False
                changed = True
        if changed:
            self._touch()

    def clear_disproved_near(self, frames, query, radius):
        """Retire unlabelled witnesses seen through in a current view before testing local clearance."""
        self.merge_cloud()
        points = self.cloud
        nearby = np.flatnonzero(np.all((points >= query.min(0) - radius) &
                                       (points <= query.max(0) + radius), axis=1))
        if not len(nearby):
            return
        cells = np.ravel_multi_index(self.index(points).T, self.shape)
        candidates = nearby[self.label.flat[cells[nearby]] == 0]
        if not len(candidates):
            return
        samples = self.surface_samples(candidates)
        gone = np.zeros(len(candidates), bool)
        for fr in frames:
            covered = fr.robot_mask
            for key in ("edge_mask", "held_mask", "dynamic_mask"):
                if fr.meta.get(key) is not None:
                    covered = covered | fr.meta[key]
            gone |= ((self.cloud_last_step[candidates] < fr.step)
                     & samples.all(depth_disproves_points(fr, samples.xyz, .006, occlusion_mask=covered)))
        if gone.any():
            removed = candidates[gone]
            changed = cells[removed]
            self._remove_cloud_samples(points, cells, removed, changed[
                self.vox_last_step.flat[changed] < max(fr.step for fr in frames)])

    def clear_box(self, R, p, lo, hi, margin, observed_world, *, max_step=None, keep_unknown=False):
        """Withdraw directly matched, unlabelled returns inside a grasp box.

        A vacated surface becomes unknown until an unobstructed ray confirms
        free space. A current measured surface may be carved by the load itself.
        """
        measured = np.asarray(observed_world, float).reshape(-1, 3)
        if keep_unknown and max_step is None:
            raise ValueError("surface retirement requires the last eligible observation step")
        if not np.isfinite(measured).all():
            raise ValueError("surface retirement requires measured points")
        empty = np.zeros(self.shape, bool) if keep_unknown else 0
        if not len(measured) or not self._chunks:
            return empty
        points = np.concatenate(self._chunks)
        cells = np.ravel_multi_index(self.index(points).T, self.shape)
        local = (points - p) @ R
        inside = np.all((local >= lo - margin) & (local <= hi + margin), axis=1)
        candidates = np.flatnonzero(inside)
        if not len(candidates):
            return empty
        # A measured sample may own several views of one bin but must
        # not take an ambiguous neighbour with it or rejuvenate an old point.
        samples = self._cloud_history().samples(candidates)
        local = (samples.xyz - p) @ R
        inside = np.all((local >= lo - margin) & (local <= hi + margin), axis=1)
        distance, idx = cKDTree(measured).query(samples.xyz)
        tolerance = min(.004, .5*self.res)
        nearest = np.full(len(measured), np.inf)
        np.minimum.at(nearest, idx, distance)
        near = (distance <= tolerance + 1.e-9) & (distance <= nearest[idx] + 1.e-9)
        owned = samples.unique_matches(idx, len(measured), eligible=near)
        # A direct return cannot also claim a distinct runner-up in its own
        # bin. Multiple matching rays must each have submillimetre support.
        repeats = np.bincount(idx[near], minlength=len(measured))[idx] > 1
        owned &= (near & ~repeats) | (distance <= .0005)
        owned &= inside & (distance <= tolerance + 1.e-9) & ~self._table_points(samples.xyz)
        if max_step is not None:
            age = max_step - samples.step
            owned &= (age == 0) | ((age > 0) & (distance <= .0005))
        removed = candidates[samples.all(owned) & (self.label.flat[cells[candidates]] == 0)]
        if not len(removed):
            return empty
        to_clear = cells[removed]
        if max_step is not None:
            to_clear = to_clear[self.vox_last_step.flat[to_clear] <= max_step]
        result = self._remove_cloud_samples(points, cells, removed, to_clear, keep_unknown=keep_unknown)
        return result if keep_unknown else len(removed)

    def _remove_cloud_samples(self, points, cells, removed, to_clear, *, keep_unknown=False):
        """Keep a cell occupied while any independent surface sample in it survives."""
        keep = np.ones(len(points), bool)
        keep[removed] = False
        empty = np.setdiff1d(to_clear, cells[keep])
        withdrawn = np.zeros(self.shape, bool) if keep_unknown else None
        if len(empty):
            if keep_unknown:
                # Withdrawing the load's old witnesses proves neither empty space
                # nor the absence of newly occluded obstacles.
                withdrawn.flat[empty] = True
                self.vacated_unknown.flat[empty] = True
                self.skin.flat[empty] = False
                self.shadow.flat[empty] = 0
                self.vox_first_step.flat[empty] = self.vox_last_step.flat[empty] = -1
            self.state.flat[empty] = UNKNOWN if keep_unknown else FREE
            self.prior_free.flat[empty] = False
            self.inferred.flat[empty] = False
        if len(removed):
            self._history_chunks = [self._cloud_history().retain(keep)]
            self._chunks = [points[keep]]
            self.cloud_version += 1
            self.merge_cloud()
        if len(empty) or len(removed):
            self._touch()
        return withdrawn

    def add_surface(self, pts, *, step=None):
        """Observed surface points from touch (a contact the cameras did not show): into the surface cloud and as
        occupied, unlabelled voxels."""
        pts = np.asarray(pts, float).reshape(-1, 3)
        idx = self.index(pts)
        ok = self.inside(idx)
        if not ok.any():
            return
        sampled = self._downsample_cloud(pts[ok])
        step = self.observation_step if step is None else int(step)
        self._chunks.append(sampled)
        self._history_chunks.append(SurfaceHistory.exposure(sampled, step))
        self._stamp_occupied(np.ravel_multi_index(idx[ok].T, self.shape), step)
        self.cloud_version += 1
        self.merge_cloud()
        ii = tuple(idx[ok].T)
        self.state[ii] = OCC
        self.prior_free[ii] = False
        self.skin[ii] = True
        self._touch()

    def clear_label(self, oid):
        sel = (self.label == oid) | (self.shadow == oid)
        self.state[sel] = FREE
        self.prior_free[sel] = False
        self.inferred[sel] = False
        self.label[sel] = 0
        self.shadow[sel] = 0
        self._touch()

    def insert_object(self, obj: ObjectModel, seen_free=None, force=False, hollow=False, shell=0.02):
        """Insert an object model's solid (surface points + 2.5D fill) with its label. The fill below the observed
        surface is an inference: it never overwrites space a camera saw free (now: FREE in this map; earlier:
        seen_free, the remembered free space), so a cavity under a roof that a camera has looked into stays free.
        force: the object has just been put there (released): its whole solid is occupied whatever was seen before.
        hollow: a container (something is put in it): the fill is only a wall's thickness (`shell`) below its
        observed surface; the unseen space its walls and roof enclose stays as it was (unknown until a camera looks
        in), not inferred solid."""
        pts = obj.points
        if len(pts) == 0:
            return
        idx = self.index(pts)
        idx = idx[self.inside(idx)]
        surface_cells = tuple(idx.T)
        self.state[surface_cells] = OCC
        self.prior_free[surface_cells] = False
        self.label[surface_cells] = obj.oid
        # fill the column below the surface down to the object's bottom
        lo, hi = obj.bbox
        a = self.index(np.array([lo[0], lo[1], obj.bottom_z]))
        b = self.index(np.array([hi[0], hi[1], hi[2]]))
        a = np.clip(a, 0, np.array(self.shape) - 1)
        b = np.clip(b, 0, np.array(self.shape) - 1)
        sub = self.centers.reshape(*self.shape, 3)[a[0]:b[0] + 1, a[1]:b[1] + 1, a[2]:b[2] + 1].reshape(-1, 3)
        ins = obj.inside(sub, tol=0.0)
        if ins.any():
            idx2 = self.index(sub[ins])
            idx2 = idx2[self.inside(idx2)]
            if hollow and not force and len(idx2):
                kt = np.full(self.shape[:2], -1, int)            # the observed surface's top voxel per column
                np.maximum.at(kt, (idx[:, 0], idx[:, 1]), idx[:, 2])
                depth = kt[idx2[:, 0], idx2[:, 1]] - idx2[:, 2]
                idx2 = idx2[(depth >= 0) & (depth <= max(1, int(round(shell / self.res))))]
            if not force:
                ii = (idx2[:, 0], idx2[:, 1], idx2[:, 2])
                keep = (self.state[ii] != FREE) | self.prior_free[ii]
                if seen_free is not None:
                    keep &= ~seen_free[ii]
                idx2 = idx2[keep]
            solid_cells = tuple(idx2.T)
            self.state[solid_cells] = OCC
            self.prior_free[solid_cells] = False
            self.label[solid_cells] = obj.oid
        self._touch()

    def propagate_label(self, obj, radius_vox=1):
        """Unlabelled occupied / unknown voxels touching an object's points belong to that object."""
        if len(obj.points) == 0:
            return
        idx = self.index(obj.points)
        idx = idx[self.inside(idx)]
        m = np.zeros(self.shape, bool)
        m[idx[:, 0], idx[:, 1], idx[:, 2]] = True
        m = ndimage.binary_dilation(m, iterations=radius_vox)
        occ = m & (self.state == OCC) & (self.label == 0)
        self.label[occ] = obj.oid
        unk = m & (self.state == UNKNOWN) & (self.shadow == 0)
        self.shadow[unk] = obj.oid
        self._touch()

    def _infer_table_solids(self):
        """Fill occluded columns of compact measured surfaces above the support plane."""
        self.inferred.fill(False)
        if self.table_z is None:
            return
        tz = getattr(self, "visual_table_z", None)
        tz = self.table_z if tz is None else tz
        txy = getattr(self, "table_xy", None)
        k0 = int(np.clip(self.layer(tz), 0, self.shape[2] - 2))
        k_lo = min(k0 + 3, self.shape[2])
        k_hi = int(np.clip(self.layer(tz + .30), k_lo + 1, self.shape[2]))
        if k_lo >= k_hi:
            return
        band = self.state[:, :, k_lo:k_hi] == OCC
        tall = (self.state[:, :, k_hi:] == OCC).any(axis=2)
        neighbors = np.ones((3, 3), bool)
        components, _ = ndimage.label(band.any(axis=2), structure=neighbors)
        free = (self.state[:, :, k0 + 1:k_hi] == FREE).any(axis=2)
        for component, bounds in enumerate(ndimage.find_objects(components), 1):
            if any(axis.stop - axis.start > 20 for axis in bounds):
                continue
            if txy is not None:
                cx = self.lo[0] + 0.5 * (bounds[0].start + bounds[0].stop) * self.res
                cy = self.lo[1] + 0.5 * (bounds[1].start + bounds[1].stop) * self.res
                if not (txy[0] - 0.03 <= cx <= txy[1] + 0.03 and txy[2] - 0.03 <= cy <= txy[3] + 0.03):
                    continue
            # One-cell border lets closing bridge isolated sampling gaps at a curved edge.
            roi = tuple(slice(max(0, axis.start - 1), min(n, axis.stop + 1))
                        for axis, n in zip(bounds, self.shape[:2]))
            mask = components[roi] == component
            if mask.sum() > 220 or tall[roi][mask].any():
                continue
            top = np.where(mask, k_hi - 1 - band[roi][:, :, ::-1].argmax(axis=2), -1)
            envelope = ndimage.binary_dilation(mask, structure=neighbors)
            closed = ndimage.grey_closing(top, size=(3, 3), mode="constant", cval=-1)
            top = np.where(envelope & ~free[roi], np.maximum(top, closed), top)
            for i, j in np.argwhere(top > k0 + 1):
                x, y, k = i + roi[0].start, j + roi[1].start, top[i, j]
                if (self.state[x, y, k0 + 1:k - 1] == FREE).any():
                    continue
                column = (x, y, slice(k0 + 1, k))
                self.inferred[column] |= (self.state[column] == UNKNOWN) & ~self.skin[column]

    def finalize(self):
        """Recompute reversible priors and shadows from measured, time-stamped geometry."""
        self._retract_free_priors()
        self.merge_cloud()
        self._infer_table_solids()
        self._apply_free_priors()
        self.shadow = object_shadow(self.state, self.label)
        self.inferred[(self.state != UNKNOWN) | self.vacated_unknown] = False
        self.shadow[self.vacated_unknown] = 0
        self._touch()
        if self.device_esdf is not None:
            self.device_esdf.field(self, (), include_unknown=False)

    # ------------------------------------------------------------ queries
    def obstacles(self, exclude=(), include_unknown=True):
        solid = (self.state == OCC) | self.inferred
        obs = solid.copy()
        if include_unknown:
            obs = obs | (self.state == UNKNOWN)
        if include_unknown and self.table_z is not None:
            # Unknown voxels inside the support are already handled by its analytic
            # constraint. Keep measured OCC, including lower shelves outside the footprint.
            k = int(np.clip(self.layer(self.table_z), 0, self.shape[2]))
            region = (slice(None), slice(None), slice(None, k))
            if self.table_xy is not None:
                xmin, xmax, ymin, ymax = self.table_xy
                ix = np.ceil((np.array([xmin, ymin]) - self.lo[:2]) / self.res).astype(int)
                end = np.floor((np.array([xmax, ymax]) - self.lo[:2]) / self.res).astype(int)
                region = (slice(max(0, ix[0]), max(0, end[0])), slice(max(0, ix[1]), max(0, end[1])), slice(None, k))
            obs[region] = solid[region]
        for oid in exclude:
            obs &= ~((self.label == oid) & solid)
            obs &= ~(self.shadow == oid)
        return obs

    def esdf(self, exclude=(), include_unknown=True):
        key = tuple(sorted(int(e) for e in exclude)) + (() if include_unknown else ("known_only",))
        if key not in self._cache:
            obs = self.obstacles(exclude, include_unknown)
            self._cache[key] = (ndimage.distance_transform_edt(~obs) * self.res).astype(np.float32)
        return self._cache[key]

    def esdf_from(self, obs):
        return (ndimage.distance_transform_edt(~obs) * self.res).astype(np.float32)

    def support_slab(self, xy_lo, xy_hi, z_top):
        """Boolean grid of voxels forming a support surface slab (z <= z_top) inside an xy box."""
        m = np.zeros(self.shape, bool)
        a = np.clip(self.index(np.array([xy_lo[0], xy_lo[1], self.lo[2]])), 0, np.array(self.shape) - 1)
        b = np.clip(self.index(np.array([xy_hi[0], xy_hi[1], z_top])), 0, np.array(self.shape) - 1)
        m[a[0]:b[0] + 1, a[1]:b[1] + 1, a[2]:b[2] + 1] = True
        return m

    def clearance(self, pts, exclude=(), dist=None, include_unknown=True):
        """Conservative distance from points (...,3) to the nearest obstacle voxel surface (unobserved space counts
        unless include_unknown is False)."""
        if dist is None and self.device_esdf is not None:
            return self.device_esdf.lookup(self, pts, exclude, include_unknown)
        dist = self.esdf(exclude, include_unknown) if dist is None else dist
        shp = pts.shape[:-1]
        p = pts.reshape(-1, 3)
        idx = self.index(p)
        ok = self.inside(idx)
        out = np.zeros(len(p), np.float32)
        out[ok] = dist[idx[ok, 0], idx[ok, 1], idx[ok, 2]] - self.res
        above = (~ok) & (p[:, 2] >= self.hi[2])
        out[above] = 1.0
        return out.reshape(shp)

    def occupied_labels_near(self, pts, radius=0.02):
        idx = self.index(pts)
        idx = idx[self.inside(idx)]
        return np.unique(self.label[idx[:, 0], idx[:, 1], idx[:, 2]])

    def heightmap(self, x_rng, y_rng, exclude=(), z_min=None):
        """Max occupied height per xy cell (voxel columns) within ranges; -inf if empty."""
        obs = self.state == OCC
        for oid in exclude:
            obs &= ~(self.label == oid)
        a = self.index(np.array([x_rng[0], y_rng[0], self.lo[2]]))
        b = self.index(np.array([x_rng[1], y_rng[1], self.lo[2]]))
        a = np.clip(a, 0, np.array(self.shape) - 1)
        b = np.clip(b, 0, np.array(self.shape) - 1)
        sub = obs[a[0]:b[0] + 1, a[1]:b[1] + 1, :]
        zs = self.lo[2] + (np.arange(self.shape[2]) + 1.0) * self.res
        h = np.where(sub, zs[None, None, :], -np.inf).max(axis=2)
        return h, (self.lo[0] + a[0] * self.res, self.lo[1] + a[1] * self.res)


def mask_points(frame, mask, erode=2):
    if erode > 0:
        mask = ndimage.binary_erosion(mask, iterations=erode)
    mask = mask & ~ndimage.binary_dilation(frame.robot_mask, iterations=2)
    pts, _ = frame.backproject(mask=mask)
    return pts


def grow_region(frame, seed_rc, table_z, radius=0.12, step=0.012, min_height=0.004):
    """Depth-continuous region growing from a seed pixel (segmentation fallback)."""
    H, W = frame.depth.shape
    pts, rc = frame.backproject()
    P = np.full((H, W, 3), np.nan)
    P[rc[:, 0], rc[:, 1]] = pts
    r0, c0 = int(np.clip(seed_rc[0], 0, H - 1)), int(np.clip(seed_rc[1], 0, W - 1))
    seed = P[r0, c0]
    if not np.all(np.isfinite(seed)):
        return np.zeros((H, W), bool)
    valid = np.isfinite(P[..., 2]) & (P[..., 2] > table_z + min_height) & ~frame.robot_mask
    valid &= np.linalg.norm(np.nan_to_num(P, nan=1e3) - seed, axis=2) < radius
    out = np.zeros((H, W), bool)
    if not valid[r0, c0]:
        # snap to nearest valid pixel
        cand = np.argwhere(valid)
        if len(cand) == 0:
            return out
        k = np.argmin(np.abs(cand - [r0, c0]).sum(1))
        r0, c0 = cand[k]
    stack = [(r0, c0)]
    out[r0, c0] = True
    while stack:
        r, c = stack.pop()
        p = P[r, c]
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            rr, cc = r + dr, c + dc
            if 0 <= rr < H and 0 <= cc < W and not out[rr, cc] and valid[rr, cc]:
                if np.linalg.norm(P[rr, cc] - p) < step:
                    out[rr, cc] = True
                    stack.append((rr, cc))
    return out


def project_mask(frame, pts, radius_px=3):
    H, W = frame.depth.shape
    m = np.zeros((H, W), bool)
    if len(pts) == 0:
        return m
    uv, z = frame.project(pts)
    ok = (z > 0.03) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    if not ok.any():
        return m
    u = uv[ok, 0].astype(int)
    v = uv[ok, 1].astype(int)
    # keep only points that are visible (not occluded) in this frame
    vis = z[ok] <= frame.depth[v, u] + 0.02
    m[v[vis], u[vis]] = True
    if radius_px > 0:
        m = ndimage.binary_dilation(m, iterations=radius_px)
        m = ndimage.binary_closing(m, iterations=2)
    return m


def near_label_key(scene, objects):
    """Exact model identity, including insertion order for ties in surface distance."""
    models = []
    voxel_labels = False
    for oid, model in objects.items():
        voxel = bool(getattr(model, "voxel_labels", False))
        voxel_labels |= voxel
        shell = getattr(model, "_grasp_surface", None) if model.held else None
        models.append((oid, bool(model.held), bool(getattr(model, "virtual", False)), voxel,
                       np.asarray(model.points, float).tobytes(), getattr(model, "grasp_revision", 0),
                       None if shell is None else shell.data.tobytes()))
    return scene, scene.cloud_version, scene.version if voxel_labels else None, tuple(models)


def near_filter_key(ignore_box, free_near):
    """A micrometre change to a contact exemption may change a guard decision."""
    box = None if ignore_box is None else tuple(np.r_[ignore_box[0][:2], ignore_box[1][:2], ignore_box[2]])
    free = tuple((np.asarray(points, float).tobytes(), float(radius), bool(returns))
                 for points, radius, returns in (free_near or ()) if len(points))
    return box, free


class NearField:
    """Exact near-contact distances (used where the 1 cm voxel ESDF is too coarse).

    Obstacles: the fused surface cloud (3 mm samples, carved by later views), labelled by proximity to
    object models; unknown voxels except the skin of observed surfaces, as exact cubes; occupied voxels
    without observed points (inferred solids). The table top stays an analytic plane (checked
    separately). Points of held objects are dropped (the object is in the hand, not where it was seen).
    """
    SAMPLING = 0.002           # half the spacing of the 3 mm surface samples

    def __init__(self, get_scene, objects):
        self._get_scene = get_scene
        self.objects = objects
        self._lab_key = None
        self._struct = {}
        self._struct_ver = None

    def reconcile_grasp_source(self, grasp_surface, first, second, dt_s):
        """Use intermediate views of a lifted object, before the hand hides its origin again.

        No labels, pose extrapolation or interpolated depth can certify empty space.
        Retire only exact acquired returns and require both the sample and its voxel
        center to have been seen through in both views. Independent samples survive.
        """
        cutoff, source = grasp_surface
        scene = self._get_scene()
        if (not source.n or first.step <= cutoff or first.step < scene.observation_step
                or not independent_pair(first, second, dt_s)):
            return 0
        scene.merge_cloud()
        self._labels(scene)
        candidates = np.flatnonzero((self.lab == 0) & (scene.cloud_last_step <= cutoff)
                                    & np.all((self.cloud >= source.mins - 1.e-6)
                                             & (self.cloud <= source.maxes + 1.e-6), axis=1))
        if not len(candidates):
            return 0
        samples = scene.surface_samples(candidates)
        d = source.query(samples.xyz, distance_upper_bound=1.e-6)[0]
        ids = candidates[samples.all(np.isfinite(d) & ~scene._table_points(samples.xyz))]
        if not len(ids):
            return 0
        samples = scene.surface_samples(ids)
        cells = np.ravel_multi_index(scene.index(self.cloud[ids]).T, scene.shape)
        eligible = (scene.label.flat[cells] == 0) & (scene.vox_last_step.flat[cells] <= cutoff)
        for frame in (first, second):
            eligible &= samples.all(_clear_patch(frame, samples.xyz, .008))
            eligible &= _clear_patch(frame, scene.centers[cells], 1.5 * scene.res)
            if not eligible.any():
                return 0
        removed = ids[eligible]
        all_cells = np.ravel_multi_index(scene.index(self.cloud).T, scene.shape)
        scene._remove_cloud_samples(self.cloud, all_cells, removed, all_cells[removed])
        return len(removed)

    def _labels(self, scene):
        key = near_label_key(scene, self.objects)
        if key == self._lab_key:
            return
        voxel_oids = tuple(oid for oid, obj in self.objects.items() if getattr(obj, "voxel_labels", False))
        cloud = scene.cloud
        lab = np.zeros(len(cloud), np.int32)
        best = np.full(len(cloud), 0.006)
        held = []
        for oid, m in self.objects.items():
            if len(m.points) == 0 or len(cloud) == 0 or getattr(m, "virtual", False):
                continue
            if oid in voxel_oids:
                continue
            d = m.surface_distance(cloud)
            sel = d < best
            lab[sel] = oid
            best[sel] = d[sel]
            if m.held:
                held.append(oid)
        if voxel_oids:
            idx = scene.index(cloud)
            valid = scene.inside(idx)
            grid_lab = np.zeros_like(lab)
            grid_lab[valid] = scene.label[tuple(idx[valid].T)]
            sync = np.isin(grid_lab, voxel_oids)
            lab[sync] = grid_lab[sync]
        self.held = tuple(held)
        self.cloud, self.lab = cloud, lab
        self._lab_key = key
        self._struct = {}

    def _structs(self, exclude, ignore_box, free_near=None, unknown=True, opening_surface=None,
                 grasp_surface=None, grasp_edges=()):
        scene = self._get_scene()
        self._labels(scene)
        ver = (scene, scene.version, scene.cloud_version)
        if ver != self._struct_ver:
            self._struct = {}
            self._struct_ver = ver
            idx = scene.index(self.cloud)
            ok = scene.inside(idx)
            has = np.zeros(scene.shape, bool)
            has[tuple(idx[ok].T)] = True
            self._cube_base = (((scene.state == UNKNOWN) | scene.inferred) & ~scene.skin) | ((scene.state == OCC) & ~has)
        ex = tuple(sorted(set(int(e) for e in exclude) | set(self.held)))
        key = (ex, *near_filter_key(ignore_box, free_near), bool(unknown))
        if opening_surface is not None:
            key += ("opening", opening_surface[0], opening_surface[1].data.tobytes())
        if grasp_surface is not None:
            key += ("grasp", grasp_surface[0], grasp_surface[1].data.tobytes())
            key += tuple((stamp, tree.data.tobytes()) for stamp, tree in grasp_edges)
        if key in self._struct:
            return self._struct[key]
        keep = ~np.isin(self.lab, ex) if ex else np.ones(len(self.lab), bool)
        if grasp_surface is not None:
            # A confirmed two-pad hold can precede the first transit object.
            # Its own query must not hit the same pre-close RGB-D samples.
            # Never modify the map, hide a newer witness or infer empty cubes.
            cutoff, surface = grasp_surface
            ids = np.flatnonzero(keep & (self.lab == 0) & (scene.cloud_last_step <= cutoff))
            cells = scene.index(self.cloud[ids])
            inside = scene.inside(cells)
            ids = ids[inside][scene.label[tuple(cells[inside].T)] == 0]
            if len(ids):
                samples = scene.surface_samples(ids)
                distance, match = surface.query(samples.xyz, distance_upper_bound=.0005)
                unique = samples.unique_matches(match, surface.n + 1)
                # Repeated center rays can give the same surface two samples
                # straddling a voxel boundary. Sub-50 µm repeats are below the
                # registration precision. Keep distinct runners-up.
                owned = (unique | (distance < .00005)) & np.isfinite(distance) & ~scene._table_points(samples.xyz)
                if grasp_edges:
                    # A separately reobserved edge can corroborate a second
                    # return in an acquired bin, never claim a bin by itself.
                    paired = np.bincount(samples.row[owned], minlength=len(ids))[samples.row] > 0
                    paired &= ~np.isfinite(distance) & ~scene._table_points(samples.xyz)
                    bins = ids[samples.row]
                    for stamp, edges in grasp_edges:
                        selected = paired & (scene.cloud_first_step[bins] == stamp) & (scene.cloud_last_step[bins] == stamp)
                        if selected.any():
                            d = edges.query(samples.xyz[selected], distance_upper_bound=1.e-6)[0]
                            owned[selected] |= np.isfinite(d)
                keep[ids[samples.all(owned)]] = False
        if opening_surface is not None:
            # A pending load can be visible in a new frame before separation is
            # proven. Exclude only its directly measured returns, only from its
            # own query. Older points, independent labels and cubes stay solid.
            start, surface = opening_surface
            idx = np.flatnonzero(keep & (self.lab == 0) & (scene.cloud_first_step >= start))
            cells = scene.index(self.cloud[idx])
            valid = scene.inside(cells)
            idx = idx[valid][scene.label[tuple(cells[valid].T)] == 0]
            if len(idx):
                samples = scene.surface_samples(idx)
                distance = surface.query(samples.xyz, distance_upper_bound=self.SAMPLING)[0]
                keep[idx[samples.all((distance < self.SAMPLING) & ~scene._table_points(samples.xyz))]] = False
        cubes = scene.obstacles(ex) & self._cube_base
        if not unknown:
            cubes &= (scene.state != UNKNOWN) | scene.inferred
        if ignore_box is not None:
            lo, hi, ztop = ignore_box
            c = self.cloud
            inb = (c[:, 0] >= lo[0]) & (c[:, 0] <= hi[0]) & (c[:, 1] >= lo[1]) & (c[:, 1] <= hi[1]) & (c[:, 2] <= ztop)
            keep &= ~inb
            cubes &= ~scene.support_slab(lo, hi, ztop)
        for q, r, pts_too in (free_near or ()):
            # observed but unsegmented surface hugging a part (e.g. the rest of a handle) belongs to it
            q = np.asarray(q, float)
            if not pts_too or len(q) == 0:
                continue
            c = self.cloud
            lo_, hi_ = q.min(0) - r, q.max(0) + r
            cand = np.nonzero(keep & np.all((c >= lo_) & (c <= hi_), axis=1))[0]
            if len(cand):
                dq, _ = cKDTree(q).query(c[cand], distance_upper_bound=r)
                keep[cand[np.isfinite(dq) & (self.lab[cand] == 0)]] = False
        pts = self.cloud[keep]
        ct = cKDTree(pts) if len(pts) else None
        if free_near:
            # ... and so does the space hugging them that no surface explains (occluded / unlabelled voxels): a point
            # in such a voxel is not inside an obstacle
            cubes = cubes.copy()
            for q, r, _ in free_near:
                q = np.asarray(q, float)
                if len(q) == 0:
                    continue
                a = np.clip(scene.index(q.min(0) - r), 0, np.array(scene.shape) - 1)
                b = np.clip(scene.index(q.max(0) + r), 0, np.array(scene.shape) - 1)
                sub = cubes[a[0]:b[0] + 1, a[1]:b[1] + 1, a[2]:b[2] + 1]
                cid = np.argwhere(sub)
                if len(cid):
                    cen = scene.lo + (cid + a + 0.5) * scene.res
                    dq, _ = cKDTree(q).query(cen, distance_upper_bound=r + 0.5 * scene.res)
                    hit = cid[np.isfinite(dq)]
                    sub[hit[:, 0], hit[:, 1], hit[:, 2]] = False
        full = cubes
        # only boundary cubes can be nearest to a point outside the unknown region (inside ones: distance 0)
        cubes = cubes & ~ndimage.binary_erosion(cubes, structure=np.ones((3, 3, 3), bool), border_value=1)
        cidx = np.argwhere(cubes)
        centers = scene.lo + (cidx + 0.5) * scene.res
        for q, r, _ in (free_near or ()):
            # unobserved space hugging these surfaces belongs to them (occluded gaps of a part / fixture)
            q = np.asarray(q, float)
            if len(q) == 0 or len(centers) == 0:
                continue
            lo_, hi_ = q.min(0) - r - scene.res, q.max(0) + r + scene.res
            cand = np.nonzero(np.all((centers >= lo_) & (centers <= hi_), axis=1))[0]
            if len(cand):
                dq, _ = cKDTree(q).query(centers[cand], distance_upper_bound=r + 0.5 * scene.res)
                centers = np.delete(centers, cand[np.isfinite(dq)], axis=0)
        ut = cKDTree(centers) if len(centers) else None
        self._struct[key] = (ct, ut, centers, scene.res, full)
        if len(self._struct) > 8:
            self._struct.pop(next(iter(self._struct)))
        return self._struct[key]

    def free_boundary(self, point, exclude=(), free_near=None):
        """Distance and closest point on a known-free cube next to this solid region."""
        scene = self._get_scene()
        full = self._structs(exclude, None, free_near, False)[-1]
        idx = scene.index(point)
        if not scene.inside(idx) or not full[tuple(idx)]:
            return None
        cache = getattr(self, "_free_boundary_cache", None)
        if cache is None or cache[0] is not full:
            adjacent = ndimage.binary_dilation(full, structure=np.ones((3, 3, 3), bool))
            free = adjacent & (scene.state == FREE) & ~full
            centers = scene.lo + (np.argwhere(free) + .5) * scene.res
            cache = self._free_boundary_cache = full, cKDTree(centers) if len(centers) else None
        tree = cache[1]
        if tree is None:
            return np.inf, None
        # A cube whose center lies farther than best distance + half its diagonal
        # cannot improve the exact point-to-AABB distance.
        _, k = tree.query(point)
        half = .5 * scene.res
        shell = np.maximum(np.abs(point - tree.data[k]) - half, 0.)
        bound = np.linalg.norm(shell) + np.sqrt(3.) * half
        candidates = tree.data[tree.query_ball_point(point, bound + 1.e-12)]
        nearest = np.clip(point, candidates - half, candidates + half)
        distances = np.linalg.norm(nearest - point, axis=1)
        best = distances.argmin()
        return float(distances[best]), nearest[best]

    def distance(self, P, exclude=(), ignore_box=None, horizon=0.08, free_near=None, unknown=True,
                 opening_surface=None, grasp_surface=None, grasp_edges=()):
        """Exact distance (m) from points (N,3) to the nearest obstacle (capped at `horizon`)."""
        if opening_surface is None and grasp_surface is None and getattr(self, "gpu", None) is not None:
            return self.gpu.query(self, np.asarray(P).reshape(-1, 3), exclude, ignore_box, horizon, free_near, unknown)
        ct, ut, centers, res, full = self._structs(exclude, ignore_box, free_near, unknown, opening_surface,
                                                  grasp_surface, grasp_edges)
        P = np.asarray(P, float).reshape(-1, 3)
        d = np.full(len(P), horizon)
        if len(P) == 0:
            return d
        scene = self._get_scene()
        idx = scene.index(P)
        ins = scene.inside(idx)
        within = np.zeros(len(P), bool)
        within[ins] = full[idx[ins, 0], idx[ins, 1], idx[ins, 2]]
        # Each exact KD query is independent. Amortize worker startup only
        # for large batches when an episode opts into parallel queries.
        workers = getattr(self, "query_workers", 1) if len(P) >= 2048 else 1
        if getattr(self, "use_cell_candidates", False) and len(P) >= 8192 and ins.all():
            from .cell_query import cell_distances
            cached = cell_distances(self, (ct, ut, centers, res, full), scene.lo, P, idx, within, horizon, workers)
            if cached is not None:
                return cached
        if ct is not None:
            dc, _ = ct.query(P, k=1, distance_upper_bound=horizon, workers=workers)
            d = np.minimum(d, dc - self.SAMPLING)
        if ut is not None:
            k = min(6, len(centers))
            du, iu = ut.query(P, k=k, distance_upper_bound=horizon + res, workers=workers)
            if k == 1:
                du, iu = du[:, None], iu[:, None]
            valid = iu < len(centers)
            if valid.any():
                C = centers[np.where(valid, iu, 0)]
                gap = np.maximum(np.abs(P[:, None, :] - C) - 0.5 * res, 0.0)
                dd = np.where(valid, np.linalg.norm(gap, axis=2), np.inf)
                d = np.minimum(d, dd.min(axis=1))
        d[within] = 0.0                       # inside unknown / inferred-solid space
        return d
