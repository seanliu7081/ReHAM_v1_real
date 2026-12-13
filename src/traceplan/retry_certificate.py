"""Request-local retries using the original dense and arm certificates."""
import pickle
import time

import numpy as np

from .scene import PlanExactCache
from .spline import basis_matrix


def payload_lift(req, snap, obj, spline, theta, rows):
    """Propose one translation-only detour above an interior unseen-space witness.

    The scene's horizontal support plane has outward normal +z. Raising the
    active control points by one voxel raises the path by at most one voxel
    because the cubic basis is nonnegative and sums to one. The first and
    last free controls remain fixed as well, preserving both endpoint tangents.
    """
    if (req.mode != "trace" or req.holding is None or req.free_end is not None
            or not spline.pin_end or obj.program.allow_contact
            or snap.table_z is None or not np.isfinite(snap.table_z)
            or not np.isfinite(snap.res) or snap.res <= 0.):
        return None
    if any(not np.isfinite(r["max_violation"]) for r in rows):
        return None
    bad = [r for r in rows if r["role"] != "prefer" and r["max_violation"] > 1.]
    if len(bad) != 1:
        return None
    witness = bad[0]
    term = next((t for t in obj.terms if t.id == witness["term"]), None)
    if (term is None or term.prim != "clearance" or term.role != "require"
            or term.scope != "path" or term.level != "strict"
            or term.args.get("body") != "payload"
            or not (term.args.get("field") or {}).get("unknown")):
        return None
    t = witness["at_t"]
    if not 0. < t < 1.:
        return None
    active = basis_matrix([t], spline.K)[0, 1:-1] > 0.
    active[0] = active[-1] = False
    if not active.any():
        return None
    trial = theta.detach().clone()
    trial[:3*spline.n_ctrl].view(-1, 3)[:, 2] += trial.new_tensor(active) * snap.res
    return trial


def check_straight_cached(plan, obj, theta, candidate, shared):
    # The harness pairs the requests by identity of its unmodified live snapshot. A plan-local
    # exact-query cache wraps that snapshot in a temporary view, so compare the underlying owner.
    source = obj.snap.exact.source if isinstance(obj.snap.exact, PlanExactCache) else obj.snap
    if shared.setdefault("source", source) is not source:
        return plan.certify(obj, theta, candidate)

    sp = obj.spline
    # All inputs to dense_report, including the fused program and its exact thresholds. Store bytes
    # themselves as keys. Identical Cartesian paths with different joint references can share only
    # a geometric rejection: those references first take effect in the subsequent ArmClear.
    inputs = (source.version, plan.n_dense, obj.terms, obj.program.holding, obj.program.allow_contact,
              obj.bodies, obj.start, obj.end, obj.flags, obj.margins, sp.R0, sp.p0, sp.Rg, sp.pg,
              sp.K, sp.pin_end, sp.phi_max, theta.detach().cpu().double().numpy())
    key = pickle.dumps(inputs, protocol=5)
    stored = shared.get(key)
    if plan.req.mode != "straight" and stored is not None:
        certificate, original_ms = stored
        plan.stats["retry_dense_hits"] = plan.stats.get("retry_dense_hits", 0) + 1
        plan.stats["retry_dense_original_ms"] = plan.stats.get("retry_dense_original_ms", 0.0) + original_ms
        return False, pickle.loads(certificate)

    start = time.perf_counter()
    ok, cert = plan.certify(obj, theta, candidate)
    elapsed_ms = (time.perf_counter() - start) * 1e3
    if plan.req.mode == "straight" and not ok and cert.get("reason", "").startswith("terms:"):
        data = pickle.dumps(cert, protocol=5)
        # The owner takes one dict entry. Up to 32 certificates, <= 8 MiB of keys and reports.
        if len(shared) <= 32 and len(key) + len(data) <= 256 * 1024:
            shared[key] = (data, elapsed_ms)
    return ok, cert
