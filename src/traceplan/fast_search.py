"""Compiled 26-neighbor weighted A* and local corridor penalties for gpu_trace."""
import heapq
import math

import numpy as np
from numba import njit


@njit(cache=True)
def astar(cost, start, goal, weight, max_expand):
    nx, ny, nz = cost.shape
    stride = ny * nz
    si = (start[0] * ny + start[1]) * nz + start[2]
    gi = (goal[0] * ny + goal[1]) * nz + goal[2]
    # Every corridor uses the reference Euclidean heuristic. A tighter
    # lower bound changes weighted A* ordering and hence the later seeds.
    dist = np.full(cost.size, np.inf)
    parent = np.full(cost.size, -1)
    closed = np.zeros(cost.size, np.bool_)
    dist[si] = 0.0
    # Numba stores this binary heap in a flat native array of (f, index)
    # pairs. Equal f-scores expand the lower flat index, as in Python.
    heap = [(0.0, si)]
    n = 0
    while heap:
        _, i = heapq.heappop(heap)
        if i == gi:
            length = 1
            while parent[i] != -1:
                length += 1
                i = parent[i]
            path = np.empty((length, 3), np.int64)
            j = gi
            for row in range(length - 1, -1, -1):
                path[row, 0], path[row, 1], path[row, 2] = j // stride, j // nz % ny, j % nz
                j = parent[j]
            return path
        if closed[i]:
            continue
        closed[i] = True
        n += 1
        if n > max_expand:
            break
        x, y, z = i // stride, i // nz % ny, i % nz
        for dx in range(-1, 2):
            xx = x + dx
            if xx < 0 or xx >= nx:
                continue
            for dy in range(-1, 2):
                yy = y + dy
                if yy < 0 or yy >= ny:
                    continue
                for dz in range(-1, 2):
                    zz = z + dz
                    if zz < 0 or zz >= nz or (dx == 0 and dy == 0 and dz == 0):
                        continue
                    j = (xx * ny + yy) * nz + zz
                    length = math.sqrt(dx * dx + dy * dy + dz * dz)
                    nd = dist[i] + length * cost[xx, yy, zz]
                    if nd < dist[j]:
                        dist[j], parent[j] = nd, i
                        gx, gy, gz = xx - goal[0], yy - goal[1], zz - goal[2]
                        h = weight * math.sqrt(gx * gx + gy * gy + gz * gz)
                        heapq.heappush(heap, (nd + h, j))
    return None


@njit(cache=True)
def adjust_corridor(cost, points, origin, lo, res, radius, delta, unblock=False):
    """Visit only voxel centers inside a ball around a waypoint; apply once per corridor."""
    mark = np.zeros(cost.shape, np.bool_)
    for p in points:
        ix = np.floor((p - origin) / res - lo).astype(np.int64)
        steps = int(math.ceil(radius / res))
        for x in range(max(0, ix[0] - steps), min(cost.shape[0], ix[0] + steps + 1)):
            dx = origin[0] + (lo[0] + x + 0.5) * res - p[0]
            for y in range(max(0, ix[1] - steps), min(cost.shape[1], ix[1] + steps + 1)):
                dy = origin[1] + (lo[1] + y + 0.5) * res - p[1]
                for z in range(max(0, ix[2] - steps), min(cost.shape[2], ix[2] + steps + 1)):
                    if mark[x, y, z]:
                        continue
                    dz = origin[2] + (lo[2] + z + 0.5) * res - p[2]
                    if math.sqrt(dx * dx + dy * dy + dz * dz) < radius:
                        mark[x, y, z] = True
                        cost[x, y, z] = 1.0 if unblock else cost[x, y, z] + delta


def warmup():
    cost = np.ones((2, 2, 2), np.float64)
    lo = np.zeros(3, np.int64)
    origin = np.zeros(3, np.float64)
    astar(cost, lo, lo + 1, 1.5, 20)
    adjust_corridor(cost, origin[None], origin, lo, 0.02, 0.05, 1.0, True)
