"""Seeded damped least-squares posture search on a calibrated seven-joint arm."""
from time import perf_counter

import numpy as np

from reham.geometry import rot_err


class ArmIK:
    """Use native FK, the grip-site Jacobian and joint limits for each physical model."""

    def ik(self, R_target, p_target, seeds, q_rest=None, iters=120, tol_p=1e-3, tol_r=1e-2,
           limit_margin=0.04, null_gain=0.1, finger=0.04, deadline=None):
        """Batched DLS IK for the grip site. Returns (q (S,7), ok (S,), err_p, err_r)."""
        q = np.array(np.atleast_2d(seeds)[:, :7], dtype=float)
        lo = self.limits[:7, 0] + limit_margin
        hi = self.limits[:7, 1] - limit_margin
        q = np.clip(q, lo, hi)
        if q_rest is None:
            q_rest = 0.5 * (lo + hi)
        R_target = np.broadcast_to(np.asarray(R_target, dtype=float), (len(q), 3, 3))
        p_target = np.asarray(p_target, dtype=float)
        lam = 0.03
        eye6 = (lam ** 2) * np.eye(6)[None]
        eye7 = np.eye(7)[None]
        for it in range(iters):
            if deadline is not None and perf_counter() >= deadline:
                break
            qf = self.full_q(q, finger)
            R, P = self.fk(qf)
            Rs, ps = self.site_pose(qf, R, P)
            ep = p_target - ps
            er = rot_err(R_target, Rs)
            npn = np.linalg.norm(ep, axis=1, keepdims=True)
            nrn = np.linalg.norm(er, axis=1, keepdims=True)
            if it > 5 and np.all((npn[:, 0] < tol_p) & (nrn[:, 0] < tol_r)):
                break
            ep = ep * np.minimum(1.0, 0.08 / np.maximum(npn, 1e-9))
            er = er * np.minimum(1.0, 0.4 / np.maximum(nrn, 1e-9))
            e = np.concatenate([ep, er], axis=1)
            J = self.jacobian(qf, R, P)
            JJt = J @ np.swapaxes(J, 1, 2) + eye6
            x = np.linalg.solve(JJt, e[..., None])
            dq = (np.swapaxes(J, 1, 2) @ x)[..., 0]
            Jpinv = np.swapaxes(J, 1, 2) @ np.linalg.inv(JJt)
            Nmat = eye7 - Jpinv @ J
            dq += (Nmat @ (null_gain * (q_rest - q))[..., None])[..., 0]
            q = np.clip(q + dq, lo, hi)
        qf = self.full_q(q, finger)
        Rs, ps = self.site_pose(qf)
        err_p = np.linalg.norm(p_target - ps, axis=1)
        err_r = np.linalg.norm(rot_err(R_target, Rs), axis=1)
        ok = (err_p < tol_p * 2) & (err_r < tol_r * 2)
        return q, ok, err_p, err_r

    def solve_ik(self, R_target, p_target, q_ref, n_random=24, rng=None, q_rest=None, finger=0.04, deadline=None):
        """IK with the reference config plus random seeds; returns list of solutions sorted by distance to q_ref."""
        rng = rng or np.random.default_rng(0)
        lo = self.limits[:7, 0] + 0.05
        hi = self.limits[:7, 1] - 0.05
        q_ref = np.asarray(q_ref, dtype=float)[:7]
        seeds = [q_ref]
        noise = rng.normal(0, 0.35, (n_random // 2, 7))
        seeds += list(np.clip(q_ref + noise, lo, hi))
        seeds += list(rng.uniform(lo, hi, (n_random - n_random // 2, 7)))
        options = {} if deadline is None else {"deadline": deadline}
        q, ok, ep, er = self.ik(R_target, p_target, np.array(seeds), q_rest=q_ref if q_rest is None else q_rest,
                                finger=finger, **options)
        sols = q[ok]
        if len(sols) == 0:
            return np.zeros((0, 7))
        d = np.abs(sols - q_ref).max(axis=1)
        sols = sols[np.argsort(d)]
        # deduplicate
        keep = []
        for s in sols:
            if all(np.abs(s - k).max() > 0.05 for k in keep):
                keep.append(s)
        return np.array(keep)
