"""Corroborate a slanted, sparsely sampled held face over multiple hand poses."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import NamedTuple

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from reham.perception.evidence import center_sampled, raw_frame
from reham.world.tracker import _chroma, _contradicts_depth


NORMAL_BASELINE_M = .008
MATERIAL_RADIUS_M = .004


def _sparse_corners(grid, pixels, world, rgb):
    """Nominate a plane from two opposing measured Ls across a long pixel edge.

    At grazing incidence two neighboring scan lines can overlap for just
    one pixel. Each corner must have two further samples along its line.
    No missing fourth pixel is inferred, matched or added to the patch.
    """
    rows, cols = pixels.T
    for dr, dc in ((0, 1), (1, 0)):
        neighbors = grid[rows+dr, cols+dc]
        a = np.flatnonzero(neighbors >= 0)
        b = neighbors[a]
        sparse = np.linalg.norm(world[a] - world[b], axis=1) > MATERIAL_RADIUS_M
        a, b = a[sparse], b[sparse]
        if not len(a):
            continue
        for sign in (-1, 1):
            r, c = sign*dc, sign*dr
            first = grid[rows[a]+r, cols[a]+c]
            second = grid[rows[b]-r, cols[b]-c]
            left = grid[rows[a]+2*r, cols[a]+2*c]
            right = grid[rows[b]-2*r, cols[b]-2*c]
            sample = np.column_stack((a, b, first, second, left, right))
            sample = sample[(sample >= 0).all(1)]
            if not len(sample):
                continue
            sample = sample[(np.ptp(rgb[sample], axis=1) < 22).all(1)]
            if not len(sample):
                continue
            p, q, u, v = world[sample[:, :4].T]
            edge = q-p
            # Both actual triangles must vote for the same plane using the
            # original normal and offset tolerances. A line has no normal.
            normals = np.stack((np.cross(edge, u-p), np.cross(-edge, v-q)), axis=1)
            lengths = np.linalg.norm(normals, axis=2)
            keep = (lengths > 1.e-9).all(1)
            normals /= np.maximum(lengths, 1.e-9)[..., None]
            keep &= np.linalg.norm(normals[:, 0] - normals[:, 1], axis=1) <= .002
            residual = np.einsum("nki,nji->nkj", world[sample]-p[:, None], normals)
            keep &= (abs(residual) < .00008).all(axis=(1, 2))
            # A full, coplanar cell already has a regular proposal. Sparse
            # nominations must not turn one ordinary cell into two votes.
            for opp in (grid[rows[sample[:, 0]]-r, cols[sample[:, 0]]-c],
                        grid[rows[sample[:, 1]]+r, cols[sample[:, 1]]+c]):
                coplanar = abs(((world[opp]-p)*normals[:, 0]).sum(1)) < .00008
                keep &= ~((opp >= 0) & coplanar & (abs(rgb[opp]-rgb[sample[:, 0]]).max(1) < 22))
            if keep.any():
                yield sample[keep], normals[keep]


def _proposals(anchors, normals, world, measured, eye, site):
    """Coalesce duplicate proposals before the connected fit and per-ray tests."""
    if not len(anchors):
        return
    pivot = world[anchors]
    normals *= np.where((normals * (eye-pivot)).sum(1) < 0, -1, 1)[:, None]
    bins = np.column_stack((normals / .002, ((pivot-site)*normals).sum(1) / .0001))
    _, ids = np.unique(bins.round(), axis=0, return_index=True)
    votes = cKDTree(bins).query_ball_point(bins[ids], 1., return_length=True)
    order = np.argsort(-votes, kind="stable")
    ids = ids[order[votes[order] >= 2][:128]]
    witnesses = world[measured]
    dist = witnesses[::max(1, len(witnesses)//1024)] @ normals[ids].T
    dist -= (pivot[ids] * normals[ids]).sum(1)
    for j in ids[(abs(dist) < .00008).sum(0) >= 3][:32]:
        yield j, normals[j]


class _Edge(NamedTuple):
    end: int
    inside: int
    outside: np.ndarray
    background_z: float


def _measured_edges(head, rc, local, pixels, shape):
    """Retain just the measured silhouette, never a filled pixel or an entire historical image."""
    if not center_sampled(head) or len(rc) > 4096:
        return ()
    r, c = pixels.T
    index = np.full(shape, -1, dtype=int)
    index[r, c] = np.arange(len(rc))
    # A narrow edge needs a fully measured cell even after all the per-ray filters.
    cells = ((index[r+1, c] >= 0) & (index[r, c+1] >= 0) & (index[r+1, c+1] >= 0))
    if not cells.any():
        return ()
    neighbors = np.stack((index[r+1, c], index[r, c+1], index[r-1, c], index[r, c-1]))
    axis, end = np.nonzero(neighbors[:2] >= 0)
    if not np.any(np.linalg.norm(local[end] - local[neighbors[axis, end]], axis=1) > MATERIAL_RADIUS_M):
        return ()
    axis, end = np.nonzero((neighbors >= 0) & (np.roll(neighbors, 2, axis=0) < 0))
    inside = neighbors[axis, end]
    out = rc[end] - rc[inside]
    outside = rc[end, None] + out[:, None] * np.array([1, 2])[None, :, None]
    valid = ((outside >= 0) & (outside < head.depth.shape)).all(axis=(1, 2))
    end, inside, outside = end[valid], inside[valid], outside[valid]
    rows, cols = outside.transpose(2, 0, 1)
    depth = head.depth[rows, cols]
    base = head.depth[tuple(rc[end].T)]
    color = head.rgb[rows, cols].astype(float)
    contrast = abs(color - head.rgb[tuple(rc[end].T)][:, None]).max(2)
    # Require two contiguous, contrasting returns behind the edge. An invalid ray,
    # another close surface, a depth discontinuity or a masked return cannot vote.
    clear = ((~head.robot_mask[rows, cols]) & np.isfinite(depth) & (depth < 5.)
             & (depth > base[:, None] + .008) & (contrast > 22)).all(1)
    clear[clear] &= (np.ptp(depth[clear], axis=1) < .008) & (np.ptp(color[clear], axis=1).max(1) < 22)
    if (exclude := head.meta.get("edge_mask")) is not None:
        clear &= ~exclude[rows, cols].any(1)
    return tuple(_Edge(end[k], inside[k], outside[k, 0], float(depth[k].min())) for k in np.flatnonzero(clear))


class _Projection(NamedTuple):
    valid: np.ndarray
    index: np.ndarray
    pixels: np.ndarray
    depth: np.ndarray
    on_plane: np.ndarray


@dataclass(frozen=True)
class FaceExposure:
    """Only measured faces from an intermediate pose, without full camera frames."""
    step: int
    time_s: float
    faces: tuple


@dataclass
class MeasuredFace:
    """One observed, connected depth patch with direct material witnesses."""
    rc: np.ndarray
    local: np.ndarray
    rgb: np.ndarray
    normal: np.ndarray
    center: np.ndarray
    projection: np.ndarray
    eye: np.ndarray
    rotation: np.ndarray
    site: np.ndarray
    sparse: bool = False
    edges: tuple[_Edge, ...] = ()
    centered: bool = False

    @classmethod
    def collect(cls, head, wrist, world, rc, measured, rotation, site, gap):
        # At grazing incidence the actual sample spacing can exceed 1 cm.
        # Use the two diagonals of fully observed raster cells to nominate
        # planes. No interpolated point enters a mask or a model.
        if np.count_nonzero(measured) < 3 or len(world) < 12:
            return ()
        origin = rc.min(0) - 2
        pixels = rc - origin
        grid = np.full(pixels.max(0) + 3, -1, int)
        grid[tuple(pixels.T)] = np.arange(len(rc))
        rows, cols = pixels.T
        indices = np.column_stack((grid[rows+1, cols], grid[rows, cols+1], grid[rows+1, cols+1]))
        anchors = np.flatnonzero((indices >= 0).all(1))
        pivot = world[anchors]
        y, x, opposite = world[indices[anchors].T]
        normals = np.cross(opposite-pivot, y-x)
        length = np.linalg.norm(normals, axis=1)
        keep = (length > 1.e-9) & (abs(((y-pivot)*normals).sum(1)) < .00008 * length)
        normals = normals[keep] / length[keep, None]
        anchors = anchors[keep]
        cloud = (world - site) @ rotation
        eye = (head.T_wc[:3, 3] - site) @ rotation
        project = head.K @ head.T_wc[:3, :3].T @ rotation
        rgb = head.rgb[tuple(rc.T)].astype(float)
        result = []
        seen = np.zeros(len(rc), bool)

        def proposals():
            camera = head.T_wc[:3, 3]
            for j, normal in _proposals(anchors, normals, world, measured, camera, site):
                yield anchors[j], normal, None
            for corners, votes in _sparse_corners(grid, pixels, world, rgb):
                edge = corners[:, :2].ravel()
                for j, normal in _proposals(edge, votes.reshape(-1, 3), world, measured, camera, site):
                    yield edge[j], normal, corners[j//2]

        for index, (anchor, proposal, support) in enumerate(proposals()):
            if index >= 32:
                break
            if seen[anchor]:
                continue
            plane = abs((world-world[anchor]) @ proposal) < .00008
            plane &= abs(rgb - rgb[anchor]).max(1) < 22
            if plane.sum() < 12 or np.count_nonzero(measured & plane) < 3:
                continue
            raster = np.zeros_like(grid, bool)
            raster[tuple(pixels[plane].T)] = True
            component, _ = ndimage.label(raster)
            patch = component[tuple(pixels.T)] == component[tuple(pixels[anchor])]
            if patch.sum() < 12 or np.count_nonzero(measured & patch) < 3:
                continue
            center = cloud[patch].mean(0)
            shift = cloud[patch] - center
            eig, basis = np.linalg.eigh(shift.T @ shift / len(shift))
            if eig[0] > .00008**2 or eig[1] < .0005**2:
                continue
            normal = basis[:, 0]
            rays = cloud - eye
            slope = abs(rays @ normal) / (rays @ project[2])
            patch &= (slope > .05) & (abs((cloud-center) @ normal) < .0005*slope)
            if np.count_nonzero(measured & patch) < 3:
                continue
            patch[patch] &= cKDTree(cloud[measured & patch]).query(cloud[patch])[0] < gap
            patch[patch] &= ~_contradicts_depth(raw_frame(wrist), world[patch])
            # Discard disconnected remnants after depth, range and visibility filtering.
            raster.fill(False)
            raster[tuple(pixels[patch].T)] = True
            component, _ = ndimage.label(raster)
            patch &= component[tuple(pixels.T)] == component[tuple(pixels[anchor])]
            if patch.sum() < 12 or np.count_nonzero(measured & patch) < 3:
                continue
            if support is not None and not patch[support].all():
                continue
            seen |= patch
            roi, local = rc[patch], cloud[patch]
            edges = () if support is not None else _measured_edges(head, roi, local, pixels[patch], grid.shape)
            result.append(cls(roi, local, rgb[patch], normal, center, project, eye,
                              rotation.copy(), site.copy(), sparse=support is not None, edges=edges,
                              centered=center_sampled(head)))
        return tuple(result)

    def separate(self, other):
        """Tangential motion on a static surface cannot establish ownership."""
        normal = self.rotation @ self.normal
        return abs((self.site-other.site) @ normal) > NORMAL_BASELINE_M

    def undersampled(self):
        """Adjacent pixels can skip the entire 4 mm material association radius."""
        left, right = cKDTree(self.rc).query_pairs(1, output_type="ndarray").T
        return np.any(np.linalg.norm(self.local[left] - self.local[right], axis=1) > MATERIAL_RADIUS_M)

    def project(self, current):
        """Test the measured ray and the depth relative to this particular plane separately."""
        if abs(self.normal @ current.normal) < .999 or not self.separate(current):
            return None
        ray = current.local-self.eye
        projected = ray @ self.projection.T
        depth = projected[:, 2]
        rc = np.floor(projected[:, 1::-1] / np.maximum(depth, .03)[:, None])
        distance, idx = cKDTree(self.rc).query(rc)
        slope = abs(ray @ self.normal) / np.maximum(depth, .03)
        rgb = self.rgb[idx]
        on_plane = ((depth > .03) & (slope > .05)
                    & (abs((current.local-self.center) @ self.normal) < .0005*slope))
        valid = (on_plane & (distance == 0)
                 & (np.linalg.norm(current.local-self.local[idx], axis=1) < .008)
                 & (abs(current.rgb-rgb).max(1) < 22)
                 & (np.linalg.norm(_chroma(current.rgb/255.)-_chroma(rgb/255.), axis=1) < .06))
        return _Projection(valid, idx, rc, depth, on_plane)

    def validate(self, current):
        """Require a measured pixel at the projected ray, with compatible optical depth."""
        projected = self.project(current)
        return None if projected is None else projected.valid


def _mutual(src, dst, forward):
    """Indices of real source rays supported in both directions by the same two pixels."""
    reverse = src.project(dst)
    if reverse is None:
        return np.zeros(len(src.rc), bool)
    return forward.valid & reverse.valid[forward.index] & (reverse.index[forward.index] == np.arange(len(src.rc)))


def _confirm_edge(face, early, later, first, second, mask):
    """Confirm an actual silhouette return at a sampling boundary, never its unobserved neighbor.

    The current end and inside pixel must correspond reciprocally to two adjacent
    earlier pixels. Another independent view must see the same inside pixel in
    both views, with measured contrasting background where the end projects.
    """
    if not face.edges or not later.edges or not early.centered or face.sparse or later.sparse:
        return
    links = None
    for x, y, _, _ in face.edges:
        pixel = tuple(face.rc[x])
        if (mask[pixel] or not first.valid[x] or not first.valid[y] or not second.valid[y]
                or not second.on_plane[x] or second.valid[x]):
            continue
        a, b, z = first.index[x], first.index[y], second.index[y]
        edge = next((e for e in later.edges if e.end == z and np.array_equal(e.outside, second.pixels[x])
                     and e.background_z > second.depth[x] + .008), None)
        if edge is None:
            continue
        delta = face.local[x] - face.local[y]
        prior = early.local[a] - early.local[b]
        if (abs(early.rc[a] - early.rc[b]).sum() != 1 or np.linalg.norm(delta) >= MATERIAL_RADIUS_M
                or np.linalg.norm(prior) >= MATERIAL_RADIUS_M or np.linalg.norm(delta - prior) >= .0005
                or np.linalg.norm(later.local[z]-face.local[x]) >= MATERIAL_RADIUS_M
                or abs(later.rgb[z]-face.rgb[x]).max() >= 22
                or np.linalg.norm(_chroma(later.rgb[z:z+1]/255.)-_chroma(face.rgb[x:x+1]/255.)) >= .06):
            continue
        # The oldest view must measure this ray inside a continuous strip,
        # with face samples on both sides. A wall just beyond the endpoint
        # or a one-sided strip is insufficient.
        beyond = 2*early.rc[a] - early.rc[b]
        if not np.any((early.rc == beyond).all(1)):
            continue
        # Two distinct interior rays must be seen in both earlier views.
        # One isolated neighbor offers no evidence for a continuing edge.
        inner = np.flatnonzero((face.rc == 2*face.rc[y] - face.rc[x]).all(1))
        if not len(inner):
            continue
        inside = inner[0]
        if (second.index[inside] != edge.inside or
                not np.array_equal(early.rc[first.index[inside]], 2*early.rc[b] - early.rc[a])):
            continue
        if links is None:
            pair = early.project(later)
            if pair is None:
                return
            links = (_mutual(face, early, first), _mutual(face, later, second),
                     _mutual(later, early, pair), pair.index)
        left, right, shared, corresponding = links
        if (left[x] and left[y] and left[inside] and right[y] and right[inside]
                and shared[z] and corresponding[z] in (a, b)):
            mask[pixel] = True


def match_faces(now, history, mask):
    """Only two distinct earlier exposures with independent normal travel can corroborate a return."""
    for face in now.faces:
        hits = []
        for past in history:
            if past.step >= now.step or past.time_s >= now.time_s:
                continue
            for old in past.faces:
                accepted = old.project(face)
                if accepted is not None and accepted.valid.sum() >= 3:
                    hits.append((past, old, accepted))
        for (a, left, first), (b, right, second) in combinations(hits, 2):
            # Two parallel strips on different surfaces can resemble a
            # single tilted plane in every sparse exposure. At least one
            # view must corroborate it with complete measured cells.
            if face.sparse and left.sparse and right.sparse:
                continue
            if a.step != b.step and a.time_s != b.time_s and left.separate(right):
                common = first.valid & second.valid
                if common.sum() >= 3:
                    mask[tuple(face.rc[common].T)] = True
                    if a.step < b.step and a.time_s < b.time_s:
                        _confirm_edge(face, left, right, first, second, mask)
                    elif b.step < a.step and b.time_s < a.time_s:
                        _confirm_edge(face, right, left, second, first, mask)
