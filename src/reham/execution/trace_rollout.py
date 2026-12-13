"""Fused float64 controller rollout using the episode's robot kinematics."""
import numpy as np
from .trace_kinematics import _forward, _jacobian, kernel, njit


@kernel
def _so3_log(R):
    """Markley's unit quaternion and its principal rotation vector, including half turns."""
    trace = R[0, 0] + R[1, 1] + R[2, 2]
    i = 0
    for j in range(1, 3):
        if R[j, j] > R[i, i]:
            i = j
    v = np.empty(3)
    if trace > R[i, i]:
        w = 1. + trace
        v[0], v[1], v[2] = R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]
    else:
        j, k = (i + 1) % 3, (i + 2) % 3
        w = R[k, j] - R[j, k]
        v[i] = 1. - trace + 2. * R[i, i]
        v[j], v[k] = R[j, i] + R[i, j], R[k, i] + R[i, k]
    # Choose the same representative of the double cover as SciPy as_rotvec.
    if w < 0. or (w == 0. and (v[0] < 0. or (v[0] == 0. and
                                   (v[1] < 0. or (v[1] == 0. and v[2] < 0.))))):
        w = -w
        v = -v
    n = np.sqrt(np.dot(v, v))
    if n == 0.:
        return v
    return v * (2. * np.arctan2(n, w) / n)


@kernel
def _link_poses(q, arrays):
    # Use the drive's physical rest state, with all mimic joints expanded.
    rest = arrays[-1]
    qf = np.empty((len(q), 7 + len(rest)))
    qf[:, :7] = q
    qf[:, 7:] = rest
    return _forward(qf, *arrays[:-1])


@kernel
def _dls_rows(q, target_R, target_p, q_ref, lo, hi, damping_sq, null_damping_sq, null_gain,
              arrays, site, site_R, site_p, arm):
    R, p = _link_poses(q, arrays)
    jac = _jacobian(R, p, site, site_p, arm, arrays[6], arrays[7])
    large_step = False
    for i in range(len(q)):
        hand = R[i, site]
        dp = target_p[i] - (p[i, site] + hand @ site_p)
        dr = _so3_log(target_R[i] @ (hand @ site_R).T)
        err = np.empty(6)
        err[:3] = dp * min(1., .08 / max(np.sqrt(np.dot(dp, dp)), 1e-9))
        err[3:] = dr * min(1., .4 / max(np.sqrt(np.dot(dr, dr)), 1e-9))
        J = jac[i]
        gram = J @ J.T
        for j in range(6):
            gram[j, j] += damping_sq
        # J+ e + (I - J+ J) u = u + J.T solve(J J.T + lambda^2 I, e - J u).
        u = null_gain * (q_ref[i] - q[i])
        if null_damping_sq == damping_sq:
            dq = u + J.T @ np.linalg.solve(gram, err - J @ u)
        else:
            # The command predictor can have a separately damped null projector.
            dq = u + J.T @ np.linalg.solve(gram, err)
            for j in range(6):
                gram[j, j] += null_damping_sq - damping_sq
            dq -= J.T @ np.linalg.solve(gram, J @ u)
        for j in range(7):
            # Large moves in a single local linearization can switch IK branches.
            if abs(dq[j]) > .35:
                large_step = True
            q[i, j] = min(hi[j], max(lo[j], q[i, j] + dq[j]))

    return large_step


@kernel
def _rollout(q0, target_R, target_p, q_ref, keys, lo, hi, key_iters, iters,
             damping_sq, null_damping_sq, null_gain, arrays, site, site_R, site_p, arm):
    q = np.empty((1, 7))
    for j in range(7):
        q[0, j] = min(hi[j], max(lo[j], q0[j]))
    large_step = False
    keys_q = np.empty((len(keys), 7))
    for i, k in enumerate(keys):
        for _ in range(key_iters):
            large_step |= _dls_rows(q, target_R[k:k + 1], target_p[k:k + 1], q_ref[k:k + 1],
                                    lo, hi, damping_sq, null_damping_sq, null_gain, arrays, site, site_R, site_p, arm)
        keys_q[i] = q[0]
    path = np.empty((len(target_p), 7))
    for j in range(7):
        path[:, j] = np.interp(np.arange(len(path)), keys, keys_q[:, j])
    for _ in range(iters):
        large_step |= _dls_rows(path, target_R, target_p, q_ref, lo, hi, damping_sq, null_damping_sq, null_gain,
                                arrays, site, site_R, site_p, arm)
    R, p = _link_poses(path, arrays)
    ep, er = np.empty(len(path)), np.empty(len(path))
    for i in range(len(path)):
        hand = R[i, site]
        ep[i] = np.linalg.norm(target_p[i] - (p[i, site] + hand @ site_p))
        er[i] = np.linalg.norm(_so3_log(target_R[i] @ (hand @ site_R).T))
    return path, ep, er, large_step


def prepare_rollout(cm, arm_limits, *, null_damping_sq=None):
    rm, c = cm.rm, cm.cfg
    chain = getattr(rm, "_chain", None)
    if chain is None or not chain.compiled:
        return None
    arm = chain.arm

    def run(q0, R, p, q_ref, keys, lo, hi):
        # Normalize layout and writeability so a strided/read-only q_reference does not
        # trigger a second JIT specialization inside the planning budget.
        R, p, q_ref = (np.require(a, np.float64, requirements=['C', 'W']) for a in (R, p, q_ref))
        # SciPy is also the reference for a caller who supplied an imperfect rotation matrix.
        valid_rotations = (np.allclose(R @ R.transpose(0, 2, 1), np.eye(3), rtol=0., atol=1e-13)
                           and (np.linalg.det(R) > 0.).all())
        if not valid_rotations or not all(np.isfinite(x).all() for x in (q0, p, q_ref)):
            return None
        arrays = (*chain.arrays(rm), chain.default_hand)
        damping = c["lam"] ** 2
        path, ep, er, large_step = _rollout(
            q0, R, p, q_ref, keys, lo, hi, c["key_iters"], c["iters"], damping,
            damping if null_damping_sq is None else null_damping_sq, c["null_gain"],
            arrays, rm.site_body, rm.site_R, rm.site_p, arm)
        # Roundoff in a nonconvergent sequential warm start can grow across keyframes.
        # Reproduce the original arithmetic for large local updates and marginal or failed paths.
        if (large_step or not (ep < arm_limits["err_p"] - 1e-10).all() or not (er < arm_limits["err_r"] - 1e-10).all()
                or np.any(np.abs(np.diff(path, axis=0)) >= arm_limits["dq_max"] - 1e-10)):
            return None
        return path, ep, er
    return run


def warm_rollout():
    """Precompile the rollout before the policy wall clock starts, without scene or target input."""
    if njit is None:
        return
    R = np.eye(3)
    p = np.zeros(3)
    joints = np.full((8, 2), -1, dtype=np.int64)
    axes, pivots = np.zeros((8, 3)), np.zeros((8, 3))
    skew = np.zeros((8, 3, 3))
    arrays = (R, p, np.arange(-1, 7), np.repeat(R[None], 8, axis=0), pivots,
              joints, axes, pivots, skew, skew, np.zeros(2))
    q = np.zeros(7)
    _rollout(q, R[None], p[None], q[None], np.array([0]), q - 1., q + 1., 1, 1,
             .03 ** 2, .03 ** 2, .3, arrays, 7, R, p, np.arange(1, 8))
