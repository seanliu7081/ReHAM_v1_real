"""Shared robot-body clearance, joint-space routes and trajectory geometry."""
from __future__ import annotations

import time
from dataclasses import dataclass
from hashlib import blake2b

import numpy as np
from reham.world.scene import NearField
from traceplan.support import support_distance

# voxel clearance below which distances are recomputed exactly: up to the largest sphere (link, 23.6 mm) plus TRACE's
# largest margin (22.55 mm), so the conservative voxel value (up to ~1 voxel short) never decides a safety term
EXACT_BELOW = 0.06
LOAD_POINT_RADIUS = .004
REGISTRATION_VOXEL = .003


@dataclass
class Attached:
    oid: int | None            # No scene exclusion for a pad-confirmed, unlabelled surface.
    pts_site: np.ndarray        # closed payload collision model (observed points + hull surface), grip-site frame
    bottom_site: float          # lowest payload point along world -z at grasp (site frame z)
    model_site: np.ndarray | None = None   # the observed points alone (the object's model after release)
    up_site: np.ndarray | None = None      # the object's up (world +z at grasp) in the grip-site frame (tilt terms)


def attached_exclusion(attached):
    oid = getattr(attached, "oid", None)
    return () if oid is None else (oid,)


def observed_surface(attached):
    """Surface actually measured at attachment or in a later held RGB-D observation."""
    model = getattr(attached, "model_site", None)
    return model if model is not None else attached.pts_site


def collision_surface(attached):
    """Include last verified in-hand geometry solely for collision queries."""
    extra = getattr(attached, "guard_extra_site", None)
    if extra is None:
        return attached.pts_site
    return np.concatenate((attached.pts_site, extra))


def load_identity(load):
    """Detect a changed owner or in-place collision-geometry update between decisions."""
    if load is None:
        return None
    if getattr(load, "pts_site", None) is None:
        return id(load)
    geometry = np.ascontiguousarray(collision_surface(load), dtype=np.float64)
    return id(load), getattr(load, "oid", None), geometry.shape, blake2b(geometry, digest_size=16).digest()


def supplemental_surfaces(runtime, attached, *, native):
    """Local collision samples in addition to the native attachment and its guard shell."""
    visual = None if native else getattr(runtime, "payload_local", None)
    read = getattr(runtime, "registered_collision_surface", None)
    registered = read() if read is not None else None
    carried = getattr(attached, "guard_extra_site", None)
    if registered is carried or (carried is not None and np.array_equal(registered, carried)):
        registered = None
    return visual, registered


def guarded_points(checker, Q, finger):
    """Additional in-hand geometry belongs to collision checks, never to free-space carving."""
    body, payload = checker.world_points(Q, finger)
    extra = getattr(getattr(checker, "attached", None), "guard_extra_site", None)
    if extra is not None and len(extra):
        rotation, site = checker.rm.site_pose(checker.rm.full_q(np.atleast_2d(Q)[:, :7], finger))
        shell = site[:, None, :] + np.einsum("nij,kj->nki", rotation, extra)
        payload = shell if payload is None else np.concatenate((payload, shell), axis=1)
    return body, payload


class Checker:
    def __init__(self, rm, scene, objects=None):
        self.rm = rm
        self.scene = scene
        self.objects = objects if objects is not None else {}
        self.attached: Attached | None = None
        self.pg = rm.points.group
        self.pr = rm.points.radius
        self.n_checks = 0
        self.near = NearField(lambda: self.scene, self.objects)
        self.free_near = None          # [(points, radius)]: unobserved space hugging these belongs to them

    def point_clearance(self, P, exclude=(), ignore_box=None, exact=True, unknown=True):
        """Clearance (m) of world points (...,3) to the scene (no point radius subtracted); unknown=False: unobserved
        space is not an obstacle."""
        if getattr(self.near, "gpu", None) is not None:
            return self.near.gpu.query(self.near, P, exclude, ignore_box, free_near=self.free_near,
                                       unknown=unknown, lookup=True, exact=exact)
        P = np.asarray(P, float)
        shp = P.shape[:-1]
        flat = P.reshape(-1, 3)
        c = self.scene.clearance(flat, tuple(exclude), include_unknown=unknown)
        if exact:
            m = (c < EXACT_BELOW) & self.scene.inside(self.scene.index(flat))   # outside the map stays blocked
            if m.any():
                c = c.astype(float)
                c[m] = self.near.distance(flat[m], exclude, ignore_box, free_near=self.free_near, unknown=unknown)
        return c.reshape(shp)

    def world_points(self, Q, finger=0.04):
        Q = np.atleast_2d(Q)
        qf = self.rm.full_q(Q[:, :7], finger)
        R, P = self.rm.fk(qf)
        if (samples := getattr(self.rm, "_collision_samples", None)) is not None and samples.points is self.rm.points:
            W = samples(R, P)
        else:
            out = []
            for bi, pts in enumerate(self.rm.points.local):
                if len(pts):
                    out.append(P[:, bi, None, :] + np.einsum("nij,kj->nki", R[:, bi], pts))
            W = np.concatenate(out, axis=1)
        att = None
        if self.attached is not None:
            Rs, ps = self.rm.site_pose(qf, R, P)
            att = ps[:, None, :] + np.einsum("nij,kj->nki", Rs, self.attached.pts_site)
        return W, att

    def clearance(self, Q, exclude=(), finger=0.04, dist=None, ignore_box=None, exact=True, unknown=True):
        """Per-config min clearance per group: dict(arm, palm, finger, payload) arrays (N,)."""
        self.n_checks += len(np.atleast_2d(Q))
        W, att = guarded_points(self, Q, finger)
        excl = tuple(exclude) + attached_exclusion(self.attached)
        if exact and dist is None:
            c = self.point_clearance(W, excl, ignore_box, unknown=unknown) - self.pr[None, :]
        else:
            c = self.scene.clearance(W, excl, dist, include_unknown=unknown) - self.pr[None, :]
        tz = self.scene.table_z
        # the table is a plane: sample spacing matters only half as much against it as against points
        cp = support_distance(W, tz, getattr(self.scene, "table_xy", None)) - 0.5 * self.pr[None, :] if tz is not None else None
        res = {}
        for g, name in ((0, "arm"), (1, "palm"), (2, "finger")):
            sel = self.pg == g
            res[name] = c[:, sel].min(axis=1) if sel.any() else np.full(len(c), 1.0)
            if cp is not None and sel.any():
                res["plane_" + name] = cp[:, sel].min(axis=1)
        if att is not None:
            if exact and dist is None:
                ca = self.point_clearance(att, excl, ignore_box, unknown=unknown) - LOAD_POINT_RADIUS
            else:
                ca = self.scene.clearance(att, excl, dist, include_unknown=unknown) - LOAD_POINT_RADIUS
            res["payload"] = ca.min(axis=1)
            if tz is not None:
                res["plane_payload"] = support_distance(att, tz, getattr(self.scene, "table_xy", None)).min(axis=1)
        return res

    def ok(self, Q, margins, exclude=(), finger=0.04, dist=None, ignore_box=None, unknown=True):
        c = self.clearance(Q, exclude, finger, dist, ignore_box, unknown=unknown)
        good = np.ones(len(np.atleast_2d(Q)), bool)
        for k, v in c.items():
            good &= v >= margins.get(k, margins.get("default", 0.02))
        return good, c

    def fine(self, Q, oids, finger=0.04):
        """Exact signed clearance to specific objects: dict group -> (N,) min distance."""
        W, att = guarded_points(self, Q, finger)
        N = W.shape[0]
        out = {"arm": np.full(N, np.inf), "palm": np.full(N, np.inf), "finger": np.full(N, np.inf),
               "payload": np.full(N, np.inf)}
        for oid in oids:
            obj = self.objects.get(oid)
            if obj is None or len(obj.points) == 0:
                continue
            flat = W.reshape(-1, 3)
            d = obj.signed_clearance(flat).reshape(N, -1) - self.pr[None, :]
            for g, name in ((0, "arm"), (1, "palm"), (2, "finger")):
                sel = self.pg == g
                if sel.any():
                    out[name] = np.minimum(out[name], d[:, sel].min(axis=1))
            if att is not None and (self.attached is None or self.attached.oid != oid):
                da = obj.signed_clearance(att.reshape(-1, 3)).reshape(N, -1)
                out["payload"] = np.minimum(out["payload"], da.min(axis=1))
        return out


def densify(path, max_step=0.03, return_index=False):
    path = np.asarray(path, float)
    out = [path[0]]
    idx = [0]
    for a, b in zip(path[:-1], path[1:]):
        n = int(np.ceil(np.abs(b - a).max() / max_step))
        for k in range(1, max(n, 1) + 1):
            out.append(a + (b - a) * k / max(n, 1))
        idx.append(len(out) - 1)
    if return_index:
        return np.array(out), idx
    return np.array(out)


class Planner:
    def __init__(self, checker, rng=None, log=None):
        self.ck = checker
        self.rm = checker.rm
        self.rng = rng or np.random.default_rng(0)
        self.log = log or (lambda *a, **k: None)
        lim = self.rm.limits[:7]
        self.lo = lim[:, 0] + 0.03
        self.hi = lim[:, 1] - 0.03
        self.relax = None
        self.goal_relax = None

    def path_ok(self, path, margins, exclude=(), finger=0.04, max_step=0.03):
        d = densify(path, max_step)
        return self._check_dense(d, margins, exclude, finger)

    def _check_dense(self, d, margins, exclude, finger):
        good, c = self.ck.ok(d, margins, exclude, finger)
        if self.relax is not None and not good.all():
            # configs near the start config may keep the (lower) clearance they already have
            q_ref, c_ref = self.relax
            near = np.abs(d - q_ref).max(axis=1) < 0.12
            if near.any():
                ok2 = np.ones(len(d), bool)
                for k, v in c.items():
                    need = min(margins.get(k, margins.get("default", 0.02)), c_ref.get(k, 1.0) - 0.004)
                    ok2 &= v >= need
                good = good | (near & ok2)
        if self.goal_relax is not None and not good.all():
            # the last few centimetres into a near-contact goal use near-contact margins
            q_goals, m_near = self.goal_relax
            near = np.zeros(len(d), bool)
            for qg in q_goals:
                near |= np.abs(d - qg).max(axis=1) < 0.15
            if near.any():
                ok3 = np.ones(len(d), bool)
                for k, v in c.items():
                    ok3 &= v >= m_near.get(k, 0.004)
                good = good | (near & ok3)
        return bool(good.all()), c, d

    def set_relax(self, q0, margins=None, exclude=(), finger=0.04):
        """Allow motions that start inside a low-clearance region to leave it."""
        if q0 is None:
            self.relax = None
            return
        c = self.ck.clearance(np.asarray(q0, float)[None, :7], exclude, finger)
        self.relax = (np.asarray(q0, float)[:7], {k: float(v[0]) for k, v in c.items()})

    def edge_ok(self, a, b, margins, exclude, finger):
        return self.path_ok([a, b], margins, exclude, finger)[0]

    def rrt_connect(self, q0, goals, margins, exclude=(), finger=0.04, max_iter=2500, step=0.25,
                    time_budget=6.0):
        t0 = time.time()
        Ta = [np.asarray(q0, float)]
        Pa = [-1]
        Tb = [np.asarray(g, float) for g in goals]
        Pb = [-1] * len(Tb)
        trees = [(Ta, Pa), (Tb, Pb)]
        start_side = 0

        def nearest(T, q):
            A = np.array(T)
            return int(np.argmin(np.abs(A - q).max(axis=1)))

        def extend(T, P, q, max_steps=1):
            i = nearest(T, q)
            a = T[i]
            d = q - a
            n = np.abs(d).max()
            new = a + d * min(1.0, step / max(n, 1e-9))
            if self.path_ok([new], margins, exclude, finger)[0] and self.edge_ok(a, new, margins, exclude, finger):
                T.append(new)
                P.append(i)
                return len(T) - 1, np.abs(new - q).max() < 1e-6
            return None, False

        def connect(T, P, q):
            last = None
            while True:
                idx, reached = extend(T, P, q)
                if idx is None:
                    return last, False
                last = idx
                if reached:
                    return last, True

        for it in range(max_iter):
            if time.time() - t0 > time_budget:
                break
            qr = self.rng.uniform(self.lo, self.hi) if self.rng.random() > 0.1 else np.array(trees[1][0][0])
            (TA, PA), (TB, PB) = trees
            ia, _ = extend(TA, PA, qr)
            if ia is not None:
                ib, ok = connect(TB, PB, TA[ia])
                if ok:
                    def trace(T, P, i):
                        out = []
                        while i != -1:
                            out.append(T[i])
                            i = P[i]
                        return out
                    pa = trace(TA, PA, ia)[::-1]
                    pb = trace(TB, PB, ib)
                    path = pa + pb[1:] if np.allclose(pa[-1], pb[0]) else pa + pb
                    if start_side == 1:
                        path = path[::-1]
                    self.log("rrt", iters=it, nodes=len(Ta) + len(Tb), seconds=round(time.time() - t0, 2))
                    return np.array(path)
            trees = trees[::-1]
            start_side = 1 - start_side
        self.log("rrt_fail", iters=it, seconds=round(time.time() - t0, 2))
        return None

    def _shortcut_step(self, path, margins, exclude, finger, rejected=None):
        i, j = sorted(self.rng.choice(len(path), 2, replace=False))
        if j - i < 2 or (rejected is not None and (i, j) in rejected):
            return path
        if self.edge_ok(path[i], path[j], margins, exclude, finger):
            if rejected is not None:
                rejected.clear()  # The retained waypoints have new indices.
            return path[:i + 1] + path[j:]
        if rejected is not None:
            rejected.add((i, j))
        return path

    def shortcut(self, path, margins, exclude=(), finger=0.04, iters=40):
        path = [np.asarray(p) for p in path]
        for _ in range(iters):
            if len(path) < 3:
                break
            path = self._shortcut_step(path, margins, exclude, finger)
        return np.array(path)

    def plan(self, q0, goals, margins, exclude=(), finger=0.04, lift_z=None, time_budget=6.0, allow_rrt=True):
        """Joint path from q0 to the first reachable goal (list of configs)."""
        q0 = np.asarray(q0, float)[:7]
        goals = [np.asarray(g, float)[:7] for g in goals]
        if not goals:
            return None, "no_goal"
        goals.sort(key=lambda g: np.abs(g - q0).max())
        for g in goals[:6]:
            ok, c, _ = self.path_ok([q0, g], margins, exclude, finger)
            if ok:
                return np.array([q0, g]), "direct"
        if lift_z is not None:
            for lz in (lift_z if isinstance(lift_z, (list, tuple)) else [lift_z]):
                for g in goals[:4]:
                    via = self.lift_route(q0, g, lz, margins, exclude, finger)
                    if via is not None:
                        return via, "lift"
        if not allow_rrt:
            return None, "no_simple_route"
        path = self.rrt_connect(q0, goals[:8], margins, exclude, finger, time_budget=time_budget)
        if path is None:
            return None, "rrt_fail"
        path = self.shortcut(path, margins, exclude, finger)
        return path, "rrt"

    def _lift_ik(self, R, p, q, finger, deadline):
        options = {} if deadline is None else {"deadline": deadline}
        return self.rm.solve_ik(R, p, q, n_random=8, finger=finger, **options)

    def lift_route(self, q0, g, lift_z, margins, exclude, finger, *, deadline=None):
        """Up-over-down route: raise EEF to lift_z, move above the goal, descend."""
        R0, p0 = self.rm.site_pose(self.rm.full_q(q0[None], finger))
        Rg, pg = self.rm.site_pose(self.rm.full_q(g[None], finger))
        R0, p0, Rg, pg = R0[0], p0[0], Rg[0], pg[0]
        za = max(lift_z, p0[2])
        zb = max(lift_z, pg[2])
        a = self._lift_ik(R0, np.array([p0[0], p0[1], za]), q0, finger, deadline)
        if len(a) == 0 or (deadline is not None and time.perf_counter() >= deadline):
            return None
        b = self._lift_ik(Rg, np.array([pg[0], pg[1], zb]), g, finger, deadline)
        if len(b) == 0:
            return None
        path = [q0, a[0], b[0], g]
        ok, _, _ = self.path_ok(path, margins, exclude, finger)
        return np.array(path) if ok else None


def path_distance(p, P):
    """Distance from the point p to the polyline P (n,3), n >= 1."""
    if len(P) == 1:
        return float(np.linalg.norm(p - P[0]))
    a, s = P[:-1], np.diff(P, axis=0)
    w = np.clip(((p - a) * s).sum(1) / np.maximum((s * s).sum(1), 1e-12), 0.0, 1.0)
    return float(np.linalg.norm(a + w[:, None] * s - p, axis=1).min())
