"""Exact near-field queries accelerated by certified candidate lists at voxel centres."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from weakref import ref

import numpy as np
from numba import njit


# Two filtered geometries cover the observed/unknown pair. Under these bounds
# the two lookup grids and candidate arrays together occupy less than 38 MiB.
_MAX_FIELDS = 2
_MAX_CELLS = 3072
_MAX_GRID = 2 ** 21
_CLOUD_K = 256
_CUBE_K = 32
_COLD_BATCH = 16384
_WARM_BATCH = 8192
_ROUNDOFF = 1e-12  # decline ambiguous comparisons in metre coordinates


@njit(nogil=True, cache=True)
def _evaluate(points, slots, inside_cube, cell_centers, cloud, cubes,
              cloud_dist, cloud_ids, cube_dist, cube_ids, resolution, horizon, sampling):
    out = np.full(len(points), horizon)
    retry = np.zeros((len(points), 2), np.bool_)
    for row in range(len(points)):
        if inside_cube[row]:
            out[row] = 0.
            continue
        x, y, z = points[row]
        cell = slots[row]
        gx, gy, gz = cell_centers[cell]
        offset = np.sqrt((x-gx)**2 + (y-gy)**2 + (z-gz)**2)

        # Neighbours are sorted by distance to the cell centre. By the triangle
        # inequality every unseen neighbour has distance >= d_next - offset.
        best = horizon
        for k in range(cloud_dist.shape[1]):
            if cloud_dist[cell, k] > best + offset + _ROUNDOFF:
                break
            if k == cloud_dist.shape[1] - 1:
                retry[row, 0] = True
                break
            a, b, c = cloud[cloud_ids[cell, k]]
            distance = np.sqrt((a-x)**2 + (b-y)**2 + (c-z)**2)
            if abs(distance - horizon) <= _ROUNDOFF:
                retry[row, 0] = True
                break
            if distance < best:
                best = distance
                out[row] = best - sampling

        # A cube lies within its centre's circumscribed sphere. If the
        # lower bound already exceeds the cloud's answer no cube can win.
        lower = cube_dist[cell, 0] - offset - .5 * np.sqrt(3.) * resolution
        if not retry[row, 0] and lower > out[row] + _ROUNDOFF:
            continue

        # P2.2 evaluates box distance for exactly its six nearest *centres*.
        # Keep a seventh to detect selection ties and delegate those to SciPy.
        cutoff = horizon + resolution
        nearest = np.full(7, cutoff)
        ids = np.full(7, -1, np.int32)
        for k in range(cube_dist.shape[1]):
            if cube_dist[cell, k] > nearest[5] + offset + _ROUNDOFF:
                break
            if k == cube_dist.shape[1] - 1:
                retry[row, 1] = True
                break
            i = cube_ids[cell, k]
            a, b, c = cubes[i]
            distance = np.sqrt((a-x)**2 + (b-y)**2 + (c-z)**2)
            if abs(distance - cutoff) <= _ROUNDOFF:
                retry[row, 1] = True
                break
            if distance >= nearest[6]:
                continue
            rank = 6
            while rank > 0 and distance < nearest[rank-1]:
                nearest[rank], ids[rank] = nearest[rank-1], ids[rank-1]
                rank -= 1
            nearest[rank], ids[rank] = distance, i
        if ids[6] >= 0 and nearest[6] - nearest[5] <= _ROUNDOFF:
            retry[row, 1] = True
        if not retry[row, 1]:
            for i in ids[:6]:
                if i < 0:
                    break
                a, b, c = cubes[i]
                dx = max(abs(x-a) - .5*resolution, 0.)
                dy = max(abs(y-b) - .5*resolution, 0.)
                dz = max(abs(z-c) - .5*resolution, 0.)
                out[row] = min(out[row], np.sqrt(dx*dx + dy*dy + dz*dz))
    return out, retry


@lru_cache(maxsize=1)
def _pool():
    # A bounded GIL-free pool avoids changing process-global Numba thread settings.
    return ThreadPoolExecutor(max_workers=4, thread_name_prefix="exact_near")


class _Field:
    def __init__(self, structures, origin):
        self.ct, self.ut, self.cubes, self.res, self.full = structures
        self.origin = np.array(origin, copy=True)
        self.lookup = np.full(self.full.size, -1, np.int32)
        self.centers = np.empty((_MAX_CELLS, 3), float)
        self.cloud_dist = np.empty((_MAX_CELLS, _CLOUD_K+1), float)
        self.cloud_ids = np.empty(self.cloud_dist.shape, np.int32)
        self.cube_dist = np.empty((_MAX_CELLS, _CUBE_K+1), float)
        self.cube_ids = np.empty(self.cube_dist.shape, np.int32)
        self.count = 0

    def prepare(self, flat, inside_cube, workers):
        cells = np.unique(flat[~inside_cube])
        missing = cells[self.lookup[cells] < 0]
        end = self.count + len(missing)
        if end > _MAX_CELLS or len(missing) * 8 > len(flat):
            return False
        if not len(missing):
            return True
        centers = self.origin + (np.array(np.unravel_index(missing, self.full.shape)).T + .5) * self.res
        rows = slice(self.count, end)
        self.centers[rows] = centers
        self.cloud_dist[rows], self.cloud_ids[rows] = self.ct.query(centers, k=_CLOUD_K+1, workers=workers)
        self.cube_dist[rows], self.cube_ids[rows] = self.ut.query(centers, k=_CUBE_K+1, workers=workers)
        # Publish fully populated rows only (a seed deadline can interrupt a query).
        new_slots = np.arange(self.count, end, dtype=np.int32)
        self.count = end
        self.lookup[missing] = new_slots
        return True

    def query(self, points, flat, inside_cube, horizon, sampling, workers):
        slots = self.lookup[flat]
        args = (self.centers, self.ct.data, self.cubes, self.cloud_dist, self.cloud_ids,
                self.cube_dist, self.cube_ids, self.res, horizon, sampling)
        # Compilation, if needed, runs in the caller before parallel evaluation.
        if not _evaluate.signatures:
            _evaluate(points[:0], slots[:0], inside_cube[:0], *args)
        chunks = np.array_split(np.arange(len(points)), min(workers, 4))
        jobs = []
        for indices in chunks:
            s = slice(indices[0], indices[-1] + 1)
            jobs.append(_pool().submit(_evaluate, points[s], slots[s], inside_cube[s], *args))
        pieces = [job.result() for job in jobs]
        d = np.concatenate([piece[0] for piece in pieces])
        retry = np.concatenate([piece[1] for piece in pieces])
        cloud = retry[:, 0]
        if cloud.any():
            dc, _ = self.ct.query(points[cloud], distance_upper_bound=horizon, workers=workers)
            d[cloud] = np.minimum(d[cloud], dc - sampling)
        cubes = retry[:, 1]
        if cubes.any():
            q = points[cubes]
            _, idx = self.ut.query(q, k=6, distance_upper_bound=horizon+self.res, workers=workers)
            valid = idx < len(self.cubes)
            centers = self.cubes[np.where(valid, idx, 0)]
            gap = np.maximum(np.abs(q[:, None] - centers) - .5 * self.res, 0.)
            exact = np.where(valid, np.linalg.norm(gap, axis=2), np.inf).min(axis=1)
            d[cubes] = np.minimum(d[cubes], exact)
        return d


def cell_distances(owner, structures, origin, points, voxel_indices, within, horizon, workers):
    """Return None for a small/unsuitable batch so the caller uses its original KD trees."""
    ct, ut, centers, res, full = structures
    if (len(points) < _WARM_BATCH or ct is None or ut is None or len(ct.data) <= _CLOUD_K
            or len(centers) <= _CUBE_K or full.size > _MAX_GRID or workers < 1):
        return None
    key = (id(ct), id(ut), id(centers), id(full), res, tuple(origin))
    cache = getattr(owner, "_cell_fields", None)
    if cache is None or cache[0]() is not owner:
        if len(points) < _COLD_BATCH:
            return None
        # Seed planners shallow-copy the parent near field; keep each cache private.
        cache = owner._cell_fields = ref(owner), OrderedDict()
    fields = cache[1]
    field = fields.get(key)
    if field is None:
        if len(points) < _COLD_BATCH:
            return None
        if len(fields) == _MAX_FIELDS:
            fields.popitem(last=False)
        field = fields[key] = _Field(structures, origin)
    fields.move_to_end(key)
    flat = np.ravel_multi_index(voxel_indices.T, full.shape)
    if not field.prepare(flat, within, workers):
        return None
    return field.query(points, flat, within, horizon, owner.SAMPLING, workers)
