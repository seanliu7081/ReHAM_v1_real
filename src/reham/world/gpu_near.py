"""Episode-local float64 CUDA near-field geometry. Voxel and cloud indices are immutable after publication."""
from collections import OrderedDict
from dataclasses import dataclass
import math
from threading import RLock

import numpy as np
import torch
import torch.nn.functional as F
from numba import cuda, float64
from numba.cuda import libdevice

from .scene import near_filter_key, near_label_key


@cuda.jit(device=True, inline=True)
def _squared(x, y, z):
    # SciPy accumulates (dx² + dy²) + dz². Keep each IEEE rounding at the
    # strict upper bounds used by cKDTree.query.
    return libdevice.dadd_rn(libdevice.dadd_rn(libdevice.dmul_rn(x, x), libdevice.dmul_rn(y, y)),
                             libdevice.dmul_rn(z, z))


@cuda.jit(device=True, inline=True)
def _cell(x, origin, width, n):
    return max(0, min(n - 1, int(math.floor((x - origin) / width))))


@cuda.jit(device=True, inline=True)
def _warp_min(value):
    for shift in (16, 8, 4, 2, 1):
        other = cuda.shfl_xor_sync(0xffffffff, value, shift)
        value = min(value, other)
    return value


@cuda.jit(device=True, inline=True)
def _bin_lower(x, origin, width, k, n):
    # First/last buckets extend to infinity because outside points are clamped.
    low = origin + k*width - x if k > 0 else 0.
    high = x - (origin + (k+1)*width) if k < n-1 else 0.
    return max(low-1.e-12, high-1.e-12, 0.)


@cuda.jit(device=True)
def _nearest(x, y, z, pts, bins, origin, width, radius):
    nx, ny, nz = bins.shape[0] - 1, bins.shape[1], bins.shape[2]
    ix = _cell(x, origin[0], width, nx)
    iy = _cell(y, origin[1], width, ny)
    iz = _cell(z, origin[2], width, nz)
    reach = int(math.ceil(radius / width))
    upper = radius * radius
    best = upper
    lane = cuda.laneid
    for a in range(max(ix-reach, 0), min(ix+reach+1, nx)):
        bx = _bin_lower(x, origin[0], width, a, nx)
        for b in range(max(iy-reach, 0), min(iy+reach+1, ny)):
            by = _bin_lower(y, origin[1], width, b, ny)
            for c in range(max(iz-reach, 0), min(iz+reach+1, nz)):
                bz = _bin_lower(z, origin[2], width, c, nz)
                if _squared(bx, by, bz) > upper:
                    continue
                cell = (a*ny+b)*nz+c
                for i in range(bins.flat[cell]+lane, bins.flat[cell+1], 32):
                    dx, dy, dz = x-pts[i, 0], y-pts[i, 1], z-pts[i, 2]
                    best = min(best, _squared(dx, dy, dz))
    best = _warp_min(best)
    return math.sqrt(best) if best < upper else math.inf


@cuda.jit(cache=True)
def _filter_distance(queries, pts, bins, origin, width, radius, out):
    j = cuda.grid(1) // 32
    if j < len(queries):
        value = _nearest(queries[j, 0], queries[j, 1], queries[j, 2], pts, bins, origin, width, radius)
        if cuda.laneid == 0:
            out[j] = value


@cuda.jit(cache=True)
def _distances(queries, cloud, cloud_bins, cubes, cube_bins, origin, full, coarse, top,
               res, width, horizon, sampling, lookup, exact, boxes, out):
    j = cuda.grid(1) // 32
    if j >= len(queries):
        return
    x, y, z = queries[j, 0], queries[j, 1], queries[j, 2]
    box_distance = math.inf
    for t in range(len(boxes)):
        dx = max(boxes[t, 0, 0]-x, x-boxes[t, 1, 0])
        dy = max(boxes[t, 0, 1]-y, y-boxes[t, 1, 1])
        dz = max(boxes[t, 0, 2]-z, z-boxes[t, 1, 2])
        gap = math.sqrt(_squared(max(dx, 0.),max(dy, 0.),max(dz, 0.))) + min(max(dx, dy, dz), 0.)
        box_distance = min(box_distance, gap)
    out[j, 2] = box_distance
    i = int(math.floor((x-origin[0])/res))
    k = int(math.floor((y-origin[1])/res))
    l = int(math.floor((z-origin[2])/res))
    inside = 0 <= i < full.shape[0] and 0 <= k < full.shape[1] and 0 <= l < full.shape[2]
    # Second column encodes both NumPy's native result precision and rare
    # sixth-neighbour ambiguities. Every row, including N=1, runs here.
    out[j, 1] = 0.
    if lookup:
        if not inside:
            out[j, 0] = 1. if z >= top else 0.
            return
        approx = np.float32(coarse[i, k, l] - np.float32(res))
        if not exact or approx >= np.float32(.06):
            out[j, 0] = approx
            return
    out[j, 1] = 1.
    if inside and full[i, k, l]:
        out[j, 0] = 0.
        return
    cloud_gap = min(horizon, _nearest(x, y, z, cloud, cloud_bins, origin, width, horizon) - sampling)
    out[j, 0] = cloud_gap
    if not len(cubes) or cloud_gap <= 0.:
        return
    nx, ny, nz = cube_bins.shape[0]-1, cube_bins.shape[1], cube_bins.shape[2]
    ix = _cell(x, origin[0], width, nx)
    iy = _cell(y, origin[1], width, ny)
    iz = _cell(z, origin[2], width, nz)
    cutoff = horizon + res
    reach = int(math.ceil(cutoff / width))
    # In addition to the native six, retain the seventh for tie detection.
    ds = cuda.local.array(7, float64)
    gaps = cuda.local.array(7, float64)
    upper = min(cutoff, cloud_gap + math.sqrt(3.)*.5*res + 1.e-12)**2
    for t in range(7):
        ds[t] = upper
        gaps[t] = math.inf
    h = .5 * res
    lane = cuda.laneid
    for a in range(max(ix-reach, 0), min(ix+reach+1, nx)):
        bx = _bin_lower(x, origin[0], width, a, nx)
        for b in range(max(iy-reach, 0), min(iy+reach+1, ny)):
            by = _bin_lower(y, origin[1], width, b, ny)
            for c in range(max(iz-reach, 0), min(iz+reach+1, nz)):
                bz = _bin_lower(z, origin[2], width, c, nz)
                if _squared(bx, by, bz) > upper:
                    continue
                cell = (a*ny+b)*nz+c
                for m in range(cube_bins.flat[cell]+lane, cube_bins.flat[cell+1], 32):
                    dx, dy, dz = x-cubes[m, 0], y-cubes[m, 1], z-cubes[m, 2]
                    sq = _squared(dx, dy, dz)
                    if sq < ds[6]:
                        rank = 6
                        while rank and sq < ds[rank-1]:
                            ds[rank], gaps[rank] = ds[rank-1], gaps[rank-1]
                            rank -= 1
                        ds[rank] = sq
                        gaps[rank] = math.sqrt(_squared(max(abs(dx)-h, 0.), max(abs(dy)-h, 0.),
                                                        max(abs(dz)-h, 0.)))
    # Merge 32 ordered lane-local lists. Select one lane on each exact tie,
    # then check whether *any* valid SciPy tie order could change the answer.
    head = 0
    best = stable = cloud_gap
    sixth = 0.
    selected = cuda.local.array(6, float64)
    chosen_gaps = cuda.local.array(6, float64)
    for t in range(6):
        sixth = _warp_min(ds[head])
        if sixth >= upper:
            if lane == 0:
                out[j, 0] = best
            return
        winners = cuda.ballot_sync(0xffffffff, ds[head] == sixth)
        winner = cuda.ffs(winners)-1
        gap = cuda.shfl_sync(0xffffffff, gaps[head], winner)
        best = min(best, gap)
        selected[t], chosen_gaps[t] = math.sqrt(sixth), gap
        if lane == winner:
            head += 1
    seventh = _warp_min(ds[head])
    if seventh < upper and math.sqrt(seventh)-math.sqrt(sixth) <= 1.e-12:
        for t in range(6):
            if math.sqrt(sixth)-selected[t] > 1.e-12:
                stable = min(stable, chosen_gaps[t])
        if stable > math.sqrt(sixth)-math.sqrt(3.)*h-1.e-12:
            # Usually all tied lattice neighbours have identical cube gaps
            # (axis permutation/reflection). Only genuinely different answers
            # require replicating cKDTree's implementation-specific choice.
            min_gap, max_gap = math.inf, -math.inf
            for a in range(max(ix-reach, 0), min(ix+reach+1, nx)):
                for b in range(max(iy-reach, 0), min(iy+reach+1, ny)):
                    for c in range(max(iz-reach, 0), min(iz+reach+1, nz)):
                        cell = (a*ny+b)*nz+c
                        for m in range(cube_bins.flat[cell]+lane, cube_bins.flat[cell+1], 32):
                            dx, dy, dz = x-cubes[m, 0], y-cubes[m, 1], z-cubes[m, 2]
                            if abs(math.sqrt(_squared(dx,dy,dz))-math.sqrt(sixth)) <= 1.e-12:
                                gap = math.sqrt(_squared(max(abs(dx)-h,0.), max(abs(dy)-h,0.), max(abs(dz)-h,0.)))
                                min_gap, max_gap = min(min_gap,gap), max(max_gap,gap)
            gmin = _warp_min(min_gap)
            gmax = -_warp_min(-max_gap)
            if min(stable,gmax)-min(stable,gmin) > 1.e-15:
                if lane == 0:
                    out[j, 1] = 2.
                return
    if lane == 0:
        out[j, 0] = best


def _device_view(x):
    # Amortize CUDA array-interface conversion for cached scene tensors. The
    # detached owner keeps storage alive without a Python reference cycle.
    view = getattr(x, "_near_cuda_view", None)
    if view is None:
        view = x._near_cuda_view = cuda.as_cuda_array(x.detach(), sync=False)
    return view


def _launch(kernel, n, *args):
    if n:
        device = next(x.device for x in args if isinstance(x, torch.Tensor))
        stream = cuda.external_stream(torch.cuda.current_stream(device).cuda_stream)
        values = [_device_view(x) if isinstance(x, torch.Tensor) else x for x in args]
        kernel[(n*32+127)//128, 128, stream](*values)


class _Bins:
    """Counting offsets into a spatially sorted float64 cloud. Edge bins include outside points."""
    def __init__(self, pts, origin, shape, width):
        self.width = width
        nx, ny, nz = shape
        ijk = torch.floor((pts-origin)/width).to(torch.long)
        key = (ijk[:, 0].clamp(0,nx-1)*ny + ijk[:, 1].clamp(0,ny-1))*nz + ijk[:, 2].clamp(0,nz-1)
        order = torch.argsort(key)
        self.points = pts[order].contiguous()
        # Padding one x plane lets the last cell use the same end offset as all others.
        starts = torch.arange((nx+1)*ny*nz, device=pts.device)
        self.offsets = torch.searchsorted(key[order], starts, out_int32=True).reshape(nx+1, ny, nz)

    def nearest(self, pts, origin, radius):
        out = pts.new_empty(len(pts))
        _launch(_filter_distance, len(pts), pts, self.points, self.offsets, origin, self.width, radius, out)
        return out


@dataclass
class _Geometry:
    full: torch.Tensor
    cloud: _Bins
    cubes: _Bins
    ordered_centers: torch.Tensor
    tie_tree: object = None

    def resolve_ties(self, pts, res, horizon):
        # SciPy's tie winner depends on the original cKDTree traversal. This
        # is needed only when that arbitrary choice can affect clearance.
        from scipy.spatial import cKDTree
        if self.tie_tree is None:
            self.tie_tree = cKDTree(self.ordered_centers.cpu().numpy())
        _, idx = self.tie_tree.query(pts, k=6, distance_upper_bound=horizon+res)
        valid = idx < self.tie_tree.n
        centers = self.tie_tree.data[np.where(valid, idx, 0)]
        gap = np.maximum(np.abs(pts[:, None]-centers)-.5*res, 0.)
        return np.where(valid, np.linalg.norm(gap, axis=2), np.inf).min(axis=1)


class GPUNearField:
    """Shared by the episode's checkers, including an interrupted optional seed search."""
    def __init__(self, device):
        self.device = torch.device(device)
        self.lock = RLock()
        self.cached_base = None
        self.cached_boxes = None
        self.stream = torch.cuda.Stream(device=self.device)
        self.tie_rows = 0
        self.query_rows = 0

    def _tensor(self, x):
        return torch.as_tensor(x, device=self.device)

    def _bins(self, points, scene, origin, width):
        shape = tuple(max(1, math.ceil(n*scene.res/width)) for n in scene.shape)
        return _Bins(points, origin, shape, width)

    def _base(self, owner, scene):
        # Object metadata follows NearField._labels: insertion order resolves
        # coincident surfaces, voxel-labelled objects override surface labels.
        models = owner.objects
        key = (scene.version, near_label_key(scene, models))
        if self.cached_base is not None and self.cached_base[0] == key:
            return self.cached_base[1]
        origin, cloud = self._tensor(scene.lo), self._tensor(np.asarray(scene.cloud, float))
        label = self._tensor(scene.label)
        state, inferred = self._tensor(scene.state), self._tensor(scene.inferred)
        grid_labels = cloud.new_zeros(len(cloud), dtype=torch.int32)
        idx = torch.floor((cloud-origin)/scene.res).long()
        valid = ((idx >= 0) & (idx < self._tensor(scene.shape))).all(1)
        pos = tuple(idx[valid].T)
        has = torch.zeros_like(inferred)
        has[pos] = True
        grid_labels[valid] = label[pos].int()
        cube_base = (((state == -1) | inferred) & ~self._tensor(scene.skin)) | ((state == 1) & ~has)
        lab = torch.zeros_like(grid_labels)
        best = cloud.new_full((len(cloud),), .006)
        held = []
        for oid, m in models.items():
            if not len(m.points) or not len(cloud) or getattr(m, "virtual", False) or getattr(m, "voxel_labels", False):
                continue
            d = self._bins(self._tensor(np.asarray(m.points, float)), scene, origin, .035).nearest(cloud, origin, .006)
            shell = getattr(m, "_grasp_surface", None)
            if m.held and shell is not None:
                samples = self._bins(self._tensor(shell.data), scene, origin, .035)
                d = torch.minimum(d, samples.nearest(cloud, origin, owner.SAMPLING))
            lab = torch.where(d < best, oid, lab)
            best = torch.minimum(best, d)
            if m.held:
                held.append(oid)
        for oid, m in models.items():
            if getattr(m, "voxel_labels", False):
                lab = torch.where(grid_labels == oid, oid, lab)
        base = (origin, cloud, lab, cube_base, tuple(held))
        self.cached_base = (key, base, OrderedDict())
        return base

    def _geometry(self, owner, scene, exclude, ignore_box, free_near, unknown):
        origin, cloud, lab, cube_base, held = self._base(owner, scene)
        ex = tuple(sorted(set(exclude) | set(held)))
        key = (ex, *near_filter_key(ignore_box, free_near), bool(unknown))
        fields = self.cached_base[2]
        if key in fields:
            return fields[key]
        keep = torch.ones(len(cloud), dtype=torch.bool, device=self.device)
        # SceneMap owns support bounds, measured occupancy, shadow and
        # exclusion semantics. Never clear a whole layer under a finite shelf.
        # Use precisely the fine-checker's mask before local geometric filters.
        cubes = self._tensor(scene.obstacles(ex, include_unknown=unknown)) & cube_base
        for oid in ex:
            keep &= lab != oid
        if ignore_box is not None:
            lo, hi, top = ignore_box
            keep &= ~((cloud[:, 0]>=lo[0]) & (cloud[:, 0]<=hi[0]) &
                      (cloud[:, 1]>=lo[1]) & (cloud[:, 1]<=hi[1]) & (cloud[:, 2]<=top))
            a = scene.index([lo[0], lo[1], scene.lo[2]]).clip(0, np.array(scene.shape)-1)
            b = scene.index([hi[0], hi[1], top]).clip(0, np.array(scene.shape)-1)
            cubes[tuple(slice(i,j+1) for i,j in zip(a,b))] = False
        filters = [(np.asarray(q, dtype=float), float(r), bool(pts)) for q, r, pts in (free_near or ()) if len(q)]
        filters_gpu = []
        for q, r, pts_too in filters:
            radius = r + .5 * scene.res
            bins = self._bins(self._tensor(q), scene, origin, max(radius,.035))
            low, high = q.min(0)-r, q.max(0)+r
            if pts_too:
                select = keep & (lab == 0) & ((cloud >= self._tensor(low)) & (cloud <= self._tensor(high))).all(1)
                keep[select] = ~bins.nearest(cloud[select], origin, r).isfinite()
            a, b = (scene.index(v).clip(0,np.array(scene.shape)-1) for v in (low,high))
            sub = cubes[tuple(slice(i,j+1) for i,j in zip(a,b))]
            ijk = torch.nonzero(sub)
            centers = origin + (ijk.double() + self._tensor(a) + .5) * scene.res
            hit = bins.nearest(centers, origin, radius).isfinite()
            sub[tuple(ijk[hit].T)] = False
            filters_gpu.append((bins, radius, self._tensor(low-scene.res), self._tensor(high+scene.res)))
        # MaxPool3d pads with -inf, so no out-of-grid free voxel can erode the solid.
        near_free = F.max_pool3d((~cubes)[None,None].float(), 3, stride=1, padding=1)[0,0].bool()
        ijk = torch.nonzero(cubes & near_free)
        centers = origin + (ijk.double()+.5)*scene.res
        for bins, radius, low, high in filters_gpu:
            select = ((centers >= low) & (centers <= high)).all(1)
            keep_centers = torch.ones_like(select)
            keep_centers[select] = ~bins.nearest(centers[select], origin, radius).isfinite()
            centers = centers[keep_centers]
        width = .08+scene.res
        geom = _Geometry(cubes, self._bins(cloud[keep],scene,origin,width), self._bins(centers,scene,origin,width),
                         centers)
        fields[key] = geom
        if len(fields) > 8:
            fields.popitem(last=False)
        return geom

    def query(self, owner, points, exclude=(), ignore_box=None, horizon=.08, free_near=None, unknown=True,
              lookup=False, exact=True, boxes=()):
        points = np.asarray(points, float)
        flat = np.ascontiguousarray(points.reshape(-1,3))
        if not len(flat):
            return np.empty(points.shape[:-1], dtype=np.float32 if lookup else float)
        # All consumers, including shallow seed copies and caller-owned CUDA
        # streams, use this ordered stream. A signal can interrupt cache setup
        # between Python statements, so publish each complete cache atomically.
        with self.lock, torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            scene = owner._get_scene()
            geom = self._geometry(owner, scene, exclude, ignore_box, free_near, unknown)
            coarse = scene.device_esdf.field(scene, exclude, unknown) if lookup else geom.full
            box_array = np.asarray(boxes, float).reshape(-1, 2, 3)
            box_key = box_array.tobytes()
            if self.cached_boxes is None or self.cached_boxes[0] != box_key:
                self.cached_boxes = (box_key, self._tensor(box_array))
            q = self._tensor(flat)
            out = q.new_empty((len(q),3))
            _launch(_distances, len(q), q, geom.cloud.points, geom.cloud.offsets, geom.cubes.points, geom.cubes.offsets,
                    self.cached_base[1][0], geom.full, coarse, scene.hi[2], scene.res, geom.cloud.width, float(horizon),
                    owner.SAMPLING, lookup, exact, self.cached_boxes[1], out)
            host = out.cpu().numpy()
            distances, status, box_distance = host.T
            self.query_rows += len(flat)
            retry = status == 2
            if retry.any():
                self.tie_rows += retry.sum()
                distances[retry] = np.minimum(distances[retry], geom.resolve_ties(flat[retry], scene.res, horizon))
            if len(box_array):
                distances = np.minimum(distances, box_distance)
            elif lookup and not status.any():
                distances = distances.astype(np.float32)
            return distances.reshape(points.shape[:-1])


def warm_near(device):
    from .scene import NearField, SceneMap
    from .gpu_esdf import DeviceESDF
    scene = SceneMap(np.zeros(3), np.full(3,.08))
    scene.cloud = np.array([[.035,.035,.035]])
    scene.device_esdf = DeviceESDF(device)
    near = NearField(lambda: scene, {})
    near.gpu = GPUNearField(device)
    for lookup in (False, True):
        near.gpu.query(near, scene.cloud, free_near=[(scene.cloud,.005,True)], lookup=lookup)
