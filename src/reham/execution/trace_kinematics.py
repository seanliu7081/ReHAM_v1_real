"""Batched float64 forward kinematics for repeated TRACE IK and arm certificates."""
import numpy as np
try:
    from numba import njit
except (ImportError, AttributeError):
    njit = None


def kernel(fn):
    # Compiled code is optional and is called only on an available chain.
    return fn if njit is None else njit(cache=True)(fn)


@kernel
def _forward(q, root_R, root_p, parent, local_R, local_p, joints, axes, pivots, skew, skew2):
    n, bodies = len(q), len(parent)
    rotations = np.empty((n, bodies, 3, 3))
    positions = np.empty((n, bodies, 3))
    local = np.empty((3, 3))
    before = np.empty((3, 3))
    for config in range(n):
        for body in range(bodies):
            R, p = rotations[config, body], positions[config, body]
            ancestor = parent[body]
            if ancestor < 0:
                R[:] = root_R
                p[:] = root_p
            else:
                Rp = rotations[config, ancestor]
                for i in range(3):
                    p[i] = positions[config, ancestor, i] + np.dot(Rp[i], local_p[body])
                    for j in range(3):
                        R[i, j] = (Rp[i, 0] * local_R[body, 0, j] + Rp[i, 1] * local_R[body, 1, j]
                                   + Rp[i, 2] * local_R[body, 2, j])
            joint, kind = joints[body]
            if joint < 0:
                continue
            value = q[config, joint]
            if kind == 1:  # revolute: Rodrigues about the joint pivot in body coordinates
                sine, versine = np.sin(value), 1.0 - np.cos(value)
                before[:] = R
                for i in range(3):
                    for j in range(3):
                        local[i, j] = (i == j) + sine * skew[body, i, j] + versine * skew2[body, i, j]
                for i in range(3):
                    for j in range(3):
                        R[i, j] = (before[i, 0] * local[0, j] + before[i, 1] * local[1, j]
                                   + before[i, 2] * local[2, j])
                    p[i] += np.dot(before[i], pivots[body]) - np.dot(R[i], pivots[body])
            else:  # prismatic
                for i in range(3):
                    p[i] += np.dot(R[i], axes[body]) * value
    return rotations, positions


@kernel
def _jacobian(R, p, site_body, site_offset, arm, axes, pivots):
    jac = np.empty((len(R), 6, 7))
    for config in range(len(R)):
        site = p[config, site_body] + R[config, site_body] @ site_offset
        for i, body in enumerate(arm):
            axis = R[config, body] @ axes[body]
            rel = site - (p[config, body] + R[config, body] @ pivots[body])
            jac[config, 0, i] = axis[1] * rel[2] - axis[2] * rel[1]
            jac[config, 1, i] = axis[2] * rel[0] - axis[0] * rel[2]
            jac[config, 2, i] = axis[0] * rel[1] - axis[1] * rel[0]
            jac[config, 3:, i] = axis
    return jac


class PackedChain:
    """Physical joints per body. Each drive expands its own measured state first."""
    def __init__(self, robot, joints, default_hand):
        n = len(robot.parent)
        self.joints = np.full((n, 2), -1, np.int64)
        self.axes, self.pivots = np.zeros((n, 3)), np.zeros((n, 3))
        self.skew = np.zeros((n, 3, 3))
        self.default_hand = np.asarray(default_hand, float)
        self.arm = np.array(robot.arm_body_of_joint, np.int64)
        for body, index, revolute, axis, pivot in joints:
            self.joints[body] = [index, int(revolute)]
            self.axes[body], self.pivots[body] = axis, pivot
            x, y, z = axis
            self.skew[body] = [[0, -z, y], [z, 0, -x], [-y, x, 0]]
        self.skew2 = self.skew @ self.skew
        self.width = 7 + len(self.default_hand)
        if self.joints[:,0].max() >= self.width:
            raise ValueError("joint outside physical state")
        self.compiled = njit is not None

    def arrays(self, robot):
        # The base can be calibrated after construction. Never cache its old pose.
        return (robot.root_R, robot.root_p, robot.parent, robot.local_R, robot.local_p,
                self.joints, self.axes, self.pivots, self.skew, self.skew2)

    def fk(self, robot, q):
        if q.ndim != 2 or q.shape[1] != self.width:
            raise ValueError("expected a full physical joint state")
        return _forward(np.ascontiguousarray(q, float), *self.arrays(robot))

    def jacobian(self, robot, R, P):
        return _jacobian(R, P, robot.site_body, robot.site_p, self.arm, self.axes, self.pivots)


class CollisionSamples:
    """Transform only the requested samples, preserving their concatenated body order."""

    def __init__(self, points):
        self.points = points
        self.selections = {}

    def __call__(self, rotations, positions, groups=None):
        key = None if groups is None else tuple(groups)
        if key not in self.selections:
            offset = count = 0
            links = []
            for body, local in enumerate(self.points.local):
                end = offset + len(local)
                if key is not None:
                    local = local[np.isin(self.points.group[offset:end], key)]
                if len(local):
                    links.append((body, local, slice(count, count + len(local))))
                    count += len(local)
                offset = end
            self.selections[key] = links, count
        links, count = self.selections[key]
        world = np.empty((len(rotations), count, 3), dtype=rotations.dtype)
        for body, local, dest in links:
            # Same three-product contraction as RobotModel.points_world. The sample
            # dimension is contiguous during evaluation of each output coordinate.
            coords = np.einsum("nij,kj->nik", rotations[:, body], local)
            coords += positions[:, body, :, None]
            world[:, dest] = coords.transpose(0, 2, 1)
        return world
