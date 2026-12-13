"""RGB-D material-anchor tracking in control time (world metres, radians, seconds)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


class SamPointMasks:
    """Official SAM 3.1 interactive point head, sharing the P2.2 visual backbone."""

    def __init__(self, segmenter):
        self.segmenter = segmenter
        self.decoder = None
        self._image = None

    def _load(self):
        import torch
        from sam3.sam.mask_decoder import MaskDecoder
        from sam3.sam.prompt_encoder import PromptEncoder
        from sam3.sam.transformer import TwoWayTransformer

        seg = self.segmenter
        seg.load()
        encoder = PromptEncoder(256, (72, 72), (1008, 1008), 16)
        decoder = MaskDecoder(
            num_multimask_outputs=3,
            transformer=TwoWayTransformer(2, 256, 8, 2048),
            transformer_dim=256,
            iou_head_depth=3,
            iou_head_hidden_dim=256,
            use_high_res_features=True,
            iou_prediction_use_sigmoid=False,
            pred_obj_scores=True,
            pred_obj_scores_mlp=True,
            use_multimask_token_for_obj_ptr=True,
        )
        state = torch.load(seg.checkpoint, map_location="cpu", weights_only=True, mmap=True)
        state = state.get("model", state)
        prefix = (
            "tracker.model."
            if "tracker.model.interactivity_no_mem_embed" in state
            else "sam2_predictor.model."
        )
        for name, module in [
            ("interactive_sam_prompt_encoder", encoder),
            ("interactive_sam_mask_decoder", decoder),
        ]:
            p = prefix + name + "."
            module.load_state_dict({k[len(p) :]: v for k, v in state.items() if k.startswith(p)}, strict=True)
            module.to(seg.device).eval()
        self.bias = state[prefix + "interactivity_no_mem_embed"].to(seg.device).reshape(1, 256, 1, 1)
        self.encoder, self.decoder = encoder, decoder

    def predict(self, rgb, pixel):
        import torch
        from PIL import Image
        from torchvision.transforms.v2.functional import to_image

        seg = self.segmenter
        with seg._lock, torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            if self.decoder is None:
                self._load()
            if rgb is not self._image:
                image = seg._proc.transform(to_image(Image.fromarray(rgb)).to(seg.device))[None]
                feats = seg._proc.model.backbone.forward_image(
                    image, need_sam3_out=False, need_propagation_out=False
                )["interactive"]["backbone_fpn"]
                low, mid, high = [f.tensors for f in feats[-3:]]
                self._features = [self.decoder.conv_s0(low), self.decoder.conv_s1(mid)], high + self.bias
                self._image = rgb
            h, w = rgb.shape[:2]
            uv = torch.as_tensor(
                (np.asarray(pixel) + 0.5) * [1008 / w, 1008 / h], device=seg.device, dtype=torch.float32
            ).view(1, 1, 2)
            label = torch.ones((1, 1), device=seg.device, dtype=torch.int)
            sparse, dense = self.encoder(points=(uv, label), boxes=None, masks=None)
            detail, embedding = self._features
            logits, iou, _, presence = self.decoder(
                image_embeddings=embedding,
                image_pe=self.encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse,
                dense_prompt_embeddings=dense,
                multimask_output=True,
                repeat_image=True,
                high_res_features=detail,
            )
            masks = torch.nn.functional.interpolate(
                logits.float(), (h, w), mode="bilinear", align_corners=False
            )
            valid = masks[0].gt(0).cpu().numpy()
            scores = iou[0].float().cpu().numpy()
            if presence.item() <= 0:
                return []
        return [(valid[i], float(scores[i])) for i in np.argsort(-scores)]


SE3_POSE = "SE3_POSE"
R3_POSITION = "R3_POSITION"
UNTRACKED = "UNTRACKED"
from reham.perception.frames import exposure


def pose_time(anchor, step):
    """Always prefer the recorded exposure over reconstructing time from the step index."""
    t = getattr(anchor, "_times", {}).get(step)
    if t is not None:
        return t
    dt = getattr(anchor, "dt_s", None) or getattr(getattr(anchor, "_frame", None), "dt_s", None)
    if dt is None:
        # Unstamped historical poses can only be interpolated with a known endpoint.
        latest = max(getattr(anchor, "_poses", {}), default=0)
        if not latest or anchor.current_time <= 0:
            raise ValueError("pose history has no physical clock")
        dt = anchor.current_time / latest
    return step * dt


class TrackingLost(ValueError):
    """A material anchor does not have sufficient live visual evidence."""


def _transform(T, points):
    return np.asarray(points) @ T[:3, :3].T + T[:3, 3]


def _rigid(x, y, normal_cov=None):
    xc, yc = x.mean(0), y.mean(0)
    cov = (x - xc).T @ (y - yc)
    if normal_cov is not None:
        cov += normal_cov
    u, _, v = np.linalg.svd(cov)
    R = v.T @ u.T
    if np.linalg.det(R) < 0:
        v[-1] *= -1
        R = v.T @ u.T
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, yc - R @ xc
    return T


def _skew(w):
    x, y, z = w
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def _jacobian(w):
    a = np.linalg.norm(w)
    W = _skew(w)
    if a < 1.0e-5:
        return np.eye(3) + 0.5 * W + W @ W / 6
    return np.eye(3) + ((1 - np.cos(a)) / a**2) * W + ((a - np.sin(a)) / a**3) * (W @ W)


def _left_increment(center, linear, angular, seconds):
    w = angular * seconds
    R = Rotation.from_rotvec(w).as_matrix()
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, center - R @ center + _jacobian(w) @ (linear * seconds)
    return T


def _robust_slope(t, y):
    t = np.asarray(t)[:, None]
    A = np.c_[np.ones(len(t)), t]
    w = np.ones(len(y))
    for _ in range(4):
        b = np.linalg.lstsq(A * w[:, None], y * w[:, None], rcond=None)[0]
        e = np.linalg.norm(y - A @ b, axis=1)
        w = np.sqrt(np.minimum(1.0, max(1.0e-6, 1.483 * np.median(e)) / np.maximum(e, 1.0e-9)))
    return b[1]


def _twist(history, center0):
    if len(history) < 2:
        return np.zeros(3), np.zeros(3)
    tlast, last = history[-1]
    origin = _transform(last, center0)
    inv = np.linalg.inv(last)
    values, times = [], []
    for t, T in history:
        delta = T @ inv
        w = Rotation.from_matrix(delta[:3, :3]).as_rotvec()
        p = _transform(delta, origin) - origin
        values.append(np.r_[np.linalg.solve(_jacobian(w), p), w])
        times.append(t - tlast)
    y = np.array(values)
    linear, angular = _robust_slope(times, y[:, :3]), _robust_slope(times, y[:, 3:])
    if len(y) >= 3:
        t = np.asarray(times)
        denom = max(0.05, float(np.linalg.norm(t - t.mean())))
        rotation_noise = y[:, 3:] - t[:, None] * angular
        rotation_noise -= np.median(rotation_noise, axis=0)
        scale = 1.483 * np.median(np.linalg.norm(rotation_noise, axis=1))
        uncertainty = 2 * scale / denom
        if np.linalg.norm(angular) < max(0.022, uncertainty):
            angular = np.zeros(3)
        z_noise = y[:, 2] - t * linear[2]
        z_noise -= np.median(z_noise)
        z_unc = 2.0 * 1.483 * float(np.median(np.abs(z_noise))) / denom
        if abs(linear[2]) < max(0.0035, z_unc):
            linear = linear.copy()
            linear[2] = 0.0
    if np.linalg.norm(linear) < 0.005 and np.linalg.norm(angular) < 0.02:
        return np.zeros(3), np.zeros(3)
    return linear, angular


def _excluded(frame):
    """A blended depth edge supplies neither geometry nor a registration residual."""
    mask = frame.robot_mask
    for name in ("held_mask", "edge_mask"):
        if frame.meta.get(name) is not None:
            mask = mask | np.asarray(frame.meta[name], bool)
    return mask


def _supported_depth(frame, mask, points):
    """Reject blended depth fringes that lack a locally measured surface patch.

    Inverse z-depth is affine across the pixels of a visible plane. Two independent
    image directions must continue the selected material, allowing one-sided stencils
    at real corners. A single antialiased edge line cannot form a collision surface.
    """
    uv, _ = frame.project(points)
    x, y = np.floor(uv).astype(int).T
    return mask[y, x] & surface_continuation(frame, mask, x, y)


def surface_continuation(frame, mask, x, y):
    """Test a measured pixel against its masked neighbours on two independent axes."""
    if not len(x):
        return np.zeros(0, bool)
    h, w = mask.shape
    z = frame.depth[y, x].astype(float)
    rgb = frame.rgb[y, x].astype(float) / 255.0
    chrom = _chroma(rgb)
    tol = 0.00065 + 0.0010 * z
    dirs = np.zeros(len(z), dtype=int)
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        znear = []
        oknear = []
        axis = np.zeros(len(z), bool)
        for sign in (-1, 1):
            xx = x + sign * dx
            yy = y + sign * dy
            inside = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
            xx, yy = xx.clip(0, w - 1), yy.clip(0, h - 1)
            near = frame.depth[yy, xx]
            ok = inside & mask[yy, xx] & (abs(near - z) < 0.015)
            ok &= np.linalg.norm(_chroma(frame.rgb[yy, xx] / 255.0) - chrom, axis=1) < 0.14
            znear.append(near)
            oknear.append(ok)
            xx = x + 2 * sign * dx
            yy = y + 2 * sign * dy
            inside = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
            xx, yy = xx.clip(0, w - 1), yy.clip(0, h - 1)
            far = frame.depth[yy, xx]
            valid = ok & inside & mask[yy, xx] & (abs(far - near) < 0.015)
            valid &= np.linalg.norm(_chroma(frame.rgb[yy, xx] / 255.0) - chrom, axis=1) < 0.14
            # Equivalent to extrapolating inverse depth, written without division.
            error = abs(z * (2 * far - near) - near * far)
            axis |= valid & (error < tol * np.maximum(0.02, abs(2 * far - near)))
        left, right = znear
        axis |= oknear[0] & oknear[1] & (abs(z * (left + right) - 2 * left * right) < tol * (left + right))
        dirs += axis
    return dirs >= 2


def _cloud(frame, mask, table_z, limit=1800):
    mask = mask & ~_excluded(frame)
    pts, rc = frame.backproject(mask)
    if table_z is not None:
        keep = pts[:, 2] > table_z + 0.002
        pts, rc = pts[keep], rc[keep]
    if len(pts) < 12:
        raise TrackingLost("anchor_tracking_lost")
    mask = np.zeros(mask.shape, bool)
    mask[tuple(rc.T)] = True
    if len(rc) > limit:
        indices = np.linspace(0, len(rc) - 1, limit, dtype=int)
        pts, rc = pts[indices], rc[indices]
    return mask, pts, frame.rgb[tuple(rc.T)].astype(float) / 255.0


def _material_component(frame, mask, pixel):
    """Keep the depth-connected surface containing the actual SAM click.

    A SAM silhouette may cover two sides of an occluding finger, the underlying
    rail and mixed-depth edge pixels. Connectivity is checked on calibrated depth
    and chromaticity, so those pixels cannot become part of the rigid template.
    """
    mask = mask & ~_excluded(frame)
    v, u = int(pixel[1]), int(pixel[0])
    if not mask[v, u]:
        raise TrackingLost("anchor_tracking_lost")
    rows, cols = np.where(mask)
    y, x = int(rows.min()), int(cols.min())
    roi = np.s_[y : rows.max() + 1, x : cols.max() + 1]
    active, depth = mask[roi], frame.depth[roi]
    rgb = frame.rgb[roi].astype(np.float32) + 8
    chroma = rgb / rgb.sum(axis=2, keepdims=True)
    # Antialiasing can interpolate a continuous sequence across two different surface
    # colours. Neighbour tests alone would therefore join a payload to its platform.
    seed_chroma = chroma[v - y, u - x]
    if np.ptp(seed_chroma) > 0.12:
        active = active & (np.max(abs(chroma - seed_chroma), axis=2) < 0.20)
    # A doubled lattice represents independent horizontal and vertical graph edges.
    h, w = active.shape
    grid = np.zeros((2 * h - 1, 2 * w - 1), bool)
    grid[::2, ::2] = active

    def connected(a, b):
        threshold = 0.003 + 2.5 * np.minimum(depth[a], depth[b]) / min(frame.K[0, 0], frame.K[1, 1])
        return (
            active[a]
            & active[b]
            & (abs(depth[a] - depth[b]) < threshold)
            & (np.max(abs(chroma[a] - chroma[b]), axis=-1) < 0.21)
        )

    grid[::2, 1::2] = connected(np.s_[:, :-1], np.s_[:, 1:])
    grid[1::2, ::2] = connected(np.s_[:-1, :], np.s_[1:, :])
    labels = ndimage.label(grid)[0][::2, ::2]
    component = labels == labels[v - y, u - x]
    result = np.zeros_like(mask)
    result[roi] = component
    return result


def _chroma(colors):
    value = colors + 0.03
    return value / value.sum(axis=1, keepdims=True)


def _contradicts_depth(frame, world):
    """A valid, unoccluded depth neighborhood beyond the point proves observed free space."""
    uv, z = frame.project(world)
    x, y = np.floor(np.nan_to_num(uv, nan=-1.0)).astype(int).T
    h, w = frame.depth.shape
    inside = (x >= 1) & (x < w - 1) & (y >= 1) & (y < h - 1) & (z > 0.02)
    idx = np.flatnonzero(inside)
    free = np.zeros(len(world), bool)
    if not len(idx):
        return free
    x, y, z = x[idx], y[idx], z[idx]
    # At a silhouette, a one-pixel pose or resampling error may exchange foreground and
    # background. Require all nine rays to pass the point with clearance.
    depth = np.full(len(idx), np.inf)
    good = np.ones(len(idx), bool)
    exclude = _excluded(frame)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            observed = frame.depth[y + dy, x + dx]
            depth = np.minimum(depth, observed)
            good &= ~exclude[y + dy, x + dx] & np.isfinite(observed) & (observed > 0.02) & (observed < 5.0)
    free[idx] = good & (depth > z + 0.008 + 2.5 * z / frame.K[0, 0])
    return free


def _appearance_cost(frame, world, colors):
    uv, z = frame.project(world)
    x, y = np.floor(np.nan_to_num(uv, nan=-1.0)).astype(int).T
    h, w = frame.depth.shape
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h) & (z > 0.02)
    costs = np.full(len(world), np.inf)
    idx = np.flatnonzero(inside)
    x, y, z = x[idx], y[idx], z[idx]
    valid = ~_excluded(frame)[y, x]
    measured = frame.rgb[y, x] / 255.0
    color_error = np.linalg.norm(_chroma(measured) - _chroma(colors[idx]), axis=1)
    depth_error = np.minimum(abs(frame.depth[y, x] - z), 0.025) / 0.025
    costs[idx[valid]] = (color_error + 0.3 * depth_error)[valid]
    return costs


def _publish_surface(a, frame, surface, colors, T, mask=None):
    """Publish only registered inliers and previously observed rigid geometry.

    New material enters the collision geometry after independent frames observed it
    moving with the existing object. A single gripper crossing the depth silhouette
    cannot expand it, and an occluded carrier cannot shrink to the payload.
    """
    if mask is not None:
        good = _supported_depth(frame, mask, surface)
        surface, colors = surface[good], colors[good]
    canonical = _transform(np.linalg.inv(T), surface)
    chroma = _chroma(colors)
    features = np.c_[canonical, 0.024 * chroma]
    if a._geometry is None:
        a._geometry = np.c_[a._reference, 0.024 * _chroma(a._colors)]
    # Occupied evidence behind an occluder survives. Material hallucinated inside a
    # container cannot survive an unobstructed ray to its actual floor.
    expected = _transform(T, a._geometry[:, :3])
    free = _contradicts_depth(frame, expected)
    if free.any():
        supported = a._geometry[~free]
        if len(supported) < 8:
            raise TrackingLost("anchor_tracking_lost")
        a._geometry = supported
    dist = cKDTree(a._geometry).query(features)[0]
    radius = 0.006
    if a._palette is None:
        bins = np.rint(_chroma(a._colors) * 32).astype(int)
        unique, counts = np.unique(bins, axis=0, return_counts=True)
        palette = unique[counts >= max(1, len(bins) * 0.001)]
        a._palette = cKDTree(palette / 32)
    color_agrees = a._palette.query(chroma)[0] < 0.12
    live = (dist < radius) & color_agrees
    if len(features) and a._pending is not None and len(a._pending[1]) and frame.step > a._pending[0]:
        _, pending, prior, previous_frame = a._pending
        coherence = cKDTree(pending).query(features)[0] < 0.0045
        moved = np.linalg.norm(_transform(T, a._origin) - _transform(prior, a._origin)) > 0.004
        new = ~live & color_agrees & (dist < 0.023) & coherence & moved
        if np.any(new) and a._capture is not None:
            new[np.flatnonzero(new)] &= ~_contradicts_depth(a._capture, canonical[new])
        if np.any(new):
            # Repeated sightings of a homogeneous *stationary* belt or table do not
            # prove carriage. The dynamic reprojection must explain the new samples
            # better than the same material remaining fixed in the world.
            moving_cost = _appearance_cost(previous_frame, _transform(prior, canonical[new]), colors[new])
            static_cost = _appearance_cost(previous_frame, surface[new], colors[new])
            verified = np.isfinite(moving_cost) & (moving_cost + 0.018 < static_cost)
            new[np.flatnonzero(new)] = verified
        if np.any(new):
            samples = np.vstack([a._geometry, features[new]])
            cells = np.floor(samples[:, :3] / 0.0025).astype(int)
            selected = np.unique(cells, axis=0, return_index=True)[1]
            a._geometry = samples[np.sort(selected)]
            live |= new
    # Store unconfirmed samples for exactly one observation. A changing or growing
    # foreground must produce consistent measurements again before extending a surface.
    a._pending = frame.step, features, T, frame
    a.live_points = surface[live]
    return np.vstack([_transform(T, a._geometry[:, :3]), a.live_points])


def _planar_outline(points):
    """Fit a measured horizontal footprint and its dominant horizontal surface height."""
    import cv2

    xy = np.asarray(points[:, :2], np.float32)
    hull = cv2.convexHull(xy).reshape(-1, 2)
    if len(hull) < 4:
        return None
    area, perimeter = cv2.contourArea(hull), cv2.arcLength(hull, True)
    (cx, cy), (w, h), angle = cv2.minAreaRect(hull)
    if min(w, h) < 0.008:
        return None
    # Only level faces support this 2-D measurement. A tilted grasp continues
    # through the full 3-D registration path.
    heights = points[:, 2]
    bins = np.floor(heights / 0.003).astype(int)
    values, counts = np.unique(bins, return_counts=True)
    peak = values[np.argmax(counts)]
    flat = abs(heights - (peak + 0.5) * 0.003) < 0.0025
    if flat.mean() < 0.26 or np.ptp(points[flat, :2], axis=0).min() < 0.42 * min(w, h):
        return None
    z = np.median(heights[flat])
    circularity = 4 * np.pi * area / max(perimeter**2, 1.0e-12)
    fill = area / (w * h)
    if circularity > 0.925 and min(w, h) / max(w, h) > 0.83:
        # Equal arc-length weights avoid favouring highly sampled near-camera edges.
        radial = hull - [cx, cy]
        lengths = np.linalg.norm(np.roll(hull, -1, axis=0) - hull, axis=1)
        weights = np.sqrt((lengths + np.roll(lengths, 1)) / 2)
        A = np.c_[2 * radial, np.ones(len(radial))]
        offset = np.linalg.lstsq(A * weights[:, None], (radial * radial).sum(1) * weights, rcond=None)[0][:2]
        center = np.r_[np.array([cx, cy]) + offset, z]
        radius = np.median(np.linalg.norm(hull - center[:2], axis=1))
        return "round", center, np.array([2 * radius, 2 * radius]), 0.0
    if fill > 0.89 and max(w, h) / min(w, h) > 1.12:
        return "rect", np.array([cx, cy, z]), np.sort([w, h]), np.deg2rad(angle + (90 if w < h else 0))
    return None


def _outline_registration(anchor, frame, mask, points, colors, prediction):
    original = anchor._outline
    if original is None or frame.name != anchor._capture.name:
        return None
    supported = _supported_depth(frame, mask, points)
    if supported.sum() < 24:
        return None
    current = _planar_outline(points[supported])
    if current is None or current[0] != original[0] or np.max(abs(current[2] / original[2] - 1)) > 0.13:
        return None
    T = np.eye(4)
    if original[0] == "rect" and anchor.state == SE3_POSE:
        predicted_yaw = np.arctan2(prediction[1, 0], prediction[0, 0])
        if np.linalg.norm(prediction[:2, 2]) > 0.09:
            return None
        measured = current[3] - original[3]
        yaw = measured + np.pi * np.round((predicted_yaw - measured) / np.pi)
        if abs(yaw) < 0.12 or abs(yaw - predicted_yaw) > 0.24:
            return None
        T[:3, :3] = Rotation.from_rotvec([0.0, 0.0, yaw]).as_matrix()
    elif original[0] != "round" or anchor.state != R3_POSITION:
        return None
    T[:3, 3] = current[1] - T[:3, :3] @ original[1]
    try:
        coverage = _visible_coverage(frame, mask, anchor._reference, T)
    except TrackingLost:
        return None
    if coverage < 0.67:
        return None
    # Only mutually visible source samples constrain residual. The back wall of
    # a tray rotating through pi can be wholly occluded by its near wall.
    predicted = _transform(T, anchor._reference)
    uv, z = _project(frame, predicted)
    u, v = uv.T
    dz = frame.depth[v, u] - z
    valid = mask[v, u] & ~_excluded(frame)[v, u] & (dz > -0.004 - 1.5 * z / frame.K[0, 0])
    if valid.sum() < max(16, 0.12 * len(predicted)):
        return None
    residual = float(np.median(abs(dz[valid])))
    if residual > 0.004:
        return None
    anchor.registration_evidence["outline_step"] = frame.step
    anchor.registration_evidence["outline_coverage"] = coverage
    return T, coverage, residual


def _observed_walls(anchor, frame, prediction):
    """Recover a partially occluded, previously registered horizontal rectangle from its own side walls."""
    import cv2

    shape = anchor._outline
    if (
        anchor.state != SE3_POSE
        or shape is None
        or shape[0] != "rect"
        or frame.step - anchor._frame.step > 8
        or np.linalg.norm(prediction[:2, 2]) > 0.08
    ):
        raise TrackingLost("anchor_tracking_lost")
    _, center, dimensions, angle = shape
    dimensions = dimensions[::-1]
    low, high = np.quantile(anchor._reference[:, 2], [0.4, 0.98])
    if high - low < 0.016:
        raise TrackingLost("anchor_tracking_lost")
    world = _transform(prediction, anchor._reference)
    projected = _project_mask(frame, world)
    palette = _chroma(anchor._colors)
    color = np.median(palette, axis=0)
    if projected.sum() < 24 or np.quantile(np.linalg.norm(palette - color, axis=1), 0.8) > 0.10:
        raise TrackingLost("anchor_tracking_lost")
    rgb = frame.rgb.astype(np.float32) + 8
    matches = np.linalg.norm(rgb / rgb.sum(2, keepdims=True) - color, axis=2) < 0.105
    n, labels = cv2.connectedComponents((matches & ~_excluded(frame)).astype(np.uint8))
    support = np.bincount(labels[projected], minlength=n)
    support[0] = 0
    if support.max() < max(22, 0.35 * projected.sum()):
        raise TrackingLost("anchor_tracking_lost")
    mask, points, colors = _cloud(frame, labels == support.argmax(), anchor._table_z)
    supported = points[_supported_depth(frame, mask, points)]
    pivot = _transform(prediction, center)
    height = supported[:, 2] - (pivot[2] - center[2])
    sides = (height > low + 0.003) & (height < high - 0.003)
    top = abs(height - high) < 0.0018
    if sides.sum() < 50 or top.sum() < 8:
        raise TrackingLost("anchor_tracking_lost")
    xy = supported[sides, :2] - pivot[:2]
    heading = angle + np.arctan2(prediction[1, 0], prediction[0, 0])

    def face_measure(yaw):
        basis = Rotation.from_euler("z", yaw).as_matrix()[:2, :2]
        local = xy @ basis
        counts, planes = [], []
        for axis, dim in enumerate(dimensions):
            hits = 0
            for sign in (-1, 1):
                v = local[:, axis] * sign
                bins = np.arange(0.22 * dim, 0.71 * dim, 0.00065)
                h = np.histogram(v, bins)[0]
                best = np.argmax(h[1:] + h[:-1])
                peak = bins[best + 1]
                near = abs(v - peak) < 0.00135
                if (
                    near.sum() >= max(14, 0.02 * len(xy))
                    and np.ptp(local[near, 1 - axis]) > 0.24 * dimensions[1 - axis]
                ):
                    hits += near.sum()
                    planes.append((axis, sign, near))
            counts.append(hits)
        return np.sqrt(float(counts[0] * counts[1])), planes, local, basis

    # Opposite faces can have different inner/outer offsets. Estimate each line's
    # intercept independently while using their shared orientation to infer yaw.
    yaw = max(heading + np.linspace(-0.12, 0.12, 19), key=lambda a: face_measure(a)[0])
    for _ in range(5):
        score, planes, local, basis = face_measure(yaw)
        if score < max(25, 0.13 * len(xy)) or len(planes) < 3:
            raise TrackingLost("anchor_tracking_lost")
        numerator = denominator = 0.0
        for axis, _, near in planes:
            u = local[near, 1 - axis] - np.median(local[near, 1 - axis])
            v = local[near, axis] - np.median(local[near, axis])
            numerator += (1 if axis else -1) * np.dot(u, v)
            denominator += np.dot(u, u)
        yaw += np.clip(numerator / max(denominator, 1.0e-9), -0.03, 0.03)
    _, planes, local, basis = face_measure(yaw)
    shifts = []
    for axis, dim in enumerate(dimensions):
        offsets = [np.median(local[near, axis]) - sign * dim / 2 for j, sign, near in planes if j == axis]
        if not offsets or np.ptp(offsets) > 0.012:
            raise TrackingLost("anchor_tracking_lost")
        shifts.append(np.mean(offsets))
    if np.linalg.norm(shifts) > 0.018:
        raise TrackingLost("anchor_tracking_lost")
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("z", yaw - angle).as_matrix()
    measured_center = pivot + np.r_[basis @ shifts, np.median(height[top]) - high]
    T[:3, 3] = measured_center - T[:3, :3] @ center
    coverage = _visible_coverage(frame, mask, anchor._reference, T)
    uv, z = _project(frame, _transform(T, anchor._reference))
    u, v = uv.T
    dz = frame.depth[v, u] - z
    visible = mask[v, u] & ~_excluded(frame)[v, u] & (dz > -0.004 - 1.5 * z / frame.K[0, 0])
    if coverage < 0.68 or visible.sum() < max(20, 0.10 * len(world)):
        raise TrackingLost("anchor_tracking_lost")
    residual = float(np.median(abs(dz[visible])))
    if residual > 0.0035:
        raise TrackingLost("anchor_tracking_lost")
    anchor.registration_evidence.update(
        outline_step=frame.step, wall_axes=2, wall_planes=len(planes), wall_template_coverage=coverage
    )
    return mask, points, colors, (T, coverage, residual)


def _observability(points, colors):
    """Normal Jacobian for rotational observability with the centre as origin.

    A flat visible top has no yaw information in its normals. A measured noncircular
    rim supplies independent silhouette normals. Chroma features can also identify
    material points on a geometrically symmetric surface.
    """
    from scipy.spatial import ConvexHull, QhullError

    centered = points - points.mean(0)
    radius = max(0.003, np.percentile(np.linalg.norm(centered, axis=1), 90))
    nn = cKDTree(points).query(points, k=min(15, len(points)))[1]
    neighborhoods = points[nn]
    neighborhoods -= neighborhoods.mean(1, keepdims=True)
    _, _, vt = np.linalg.svd(neighborhoods, full_matrices=False)
    J = np.cross(centered / radius, vt[:, -1])
    circle_err = 0.0
    axisymmetric = False
    try:
        hull = ConvexHull(points[:, :2])
        xy = centered[hull.vertices, :2]
        edges = np.roll(xy, -1, axis=0) - xy
        norms = np.linalg.norm(edges, axis=1)
        rhs = np.sum(xy**2, 1)
        c = np.linalg.lstsq(np.c_[2 * xy, np.ones(len(xy))], rhs, rcond=None)[0][:2]
        rs = np.linalg.norm(xy - c, axis=1)
        if 4 * np.pi * hull.volume / hull.area**2 > 0.90:
            # A coloured concentric rim cannot reveal yaw. Rotate the observed cloud
            # about its fitted axis and compare colour at matching material points.
            # A directional slot/coloured mark instead changes geometry or appearance.
            center = c + points.mean(0)[:2]
            tree = cKDTree(points)
            chroma = _chroma(colors)
            tests = []
            for angle in (0.60, 1.35, 2.20):
                ct, st = np.cos(angle), np.sin(angle)
                rotated = points.copy()
                rotated[:, :2] = (points[:, :2] - center) @ np.array([[ct, st], [-st, ct]]) + center
                ds, ix = tree.query(rotated, k=min(8, len(points)))
                close = ds[:, 0] < max(0.002, 0.065 * radius)
                if close.mean() < 0.72:
                    continue
                distance = np.linalg.norm(chroma[:, None, :] - chroma[ix], axis=2)
                distance[ds > max(0.003, 0.085 * radius)] = np.inf
                tests.append(np.mean(np.min(distance, axis=1)[close] > 0.10) < 0.025)
            axisymmetric = len(tests) >= 2 and all(tests)
        # Include edge interiors so a square with four equidistant corners differs from a circle.
        mids = xy + edges * 0.5
        radial = np.r_[rs, np.linalg.norm(mids - c, axis=1)]
        circle_err = (np.percentile(radial, 93) - np.percentile(radial, 7)) / max(0.004, np.median(rs))
        normals = np.c_[edges[:, 1], -edges[:, 0], np.zeros(len(edges))] / np.maximum(1.0e-8, norms[:, None])
        # Normal information distributed along each edge, weighted by observed edge length.
        border = np.vstack(
            [
                np.cross(np.c_[xy + f * edges, np.zeros(len(xy))] / radius, normals)
                * np.sqrt(len(J) * norms[:, None] / max(1.0e-6, norms.sum()) / 3)
                for f in (0.15, 0.5, 0.85)
            ]
        )
        J = np.vstack([J, border])
    except QhullError:
        pass
    # Shading of a smooth bowl changes intensity with camera direction. Chroma landmarks
    # with distinct 3-D locations can constrain yaw without relying on brightness.
    chroma = colors - colors.mean(1, keepdims=True)
    distinct = chroma - np.median(chroma, axis=0)
    distinctive = np.linalg.norm(distinct, axis=1) > 0.10
    textured = (
        0.04 < distinctive.mean() < 0.7 and np.linalg.norm(centered[distinctive, :2].mean(0)) > 0.24 * radius
    )
    outline = _planar_outline(points)
    if outline is not None and outline[0] == "round":
        # Occlusion can hide the reverse wall of a bowl. A level circular envelope,
        # uniform intrinsic colour and radially invariant interior still provide no yaw.
        center, diameter = outline[1], outline[2][0]
        r = np.linalg.norm(points[:, :2] - center[:2], axis=1)
        interior = r < 0.41 * diameter
        chromaticity = _chroma(colors)
        chromatic_error = np.linalg.norm(chromaticity - np.median(chromaticity, axis=0), axis=1)
        if interior.sum() >= 25 and np.quantile(chromatic_error, 0.995) < 0.08:
            bins = np.floor(16 * r[interior] / diameter).astype(int)
            heights = points[interior, 2]
            deviation = np.concatenate(
                [abs(heights[bins == b] - np.median(heights[bins == b])) for b in np.unique(bins)]
            )
            if np.quantile(deviation, 0.94) < 0.003:
                axisymmetric = True
    if textured:
        for axis in np.eye(3):
            J = np.vstack([J, np.cross(centered[distinctive] / radius, axis)])
    eig = np.linalg.eigvalsh(J.T @ J / len(J))
    cond = float(eig[-1] / max(1.0e-10, eig[0]))
    yaw_info = float(np.mean(J[:, 2] ** 2))
    observable = cond < 230.0 and yaw_info > 0.006 and (circle_err > 0.23 or textured)
    return (SE3_POSE if observable and not axisymmetric else R3_POSITION), cond


def _features(frame, mask, points):
    # Identify corners and material boundaries on genuinely observed pixels. A camera
    # raster edge cannot constrain the pose of an object extending out of the view.
    import cv2

    image = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY)
    edge = cv2.Canny(image, 15, 45) != 0
    padded = np.pad(mask, 2, mode="edge")
    boundary = (padded & ~ndimage.binary_erosion(padded, iterations=2))[2:-2, 2:-2]
    edge |= boundary
    edge[:2] = edge[-2:] = edge[:, :2] = edge[:, -2:] = False
    uv = np.floor(frame.project(points)[0]).astype(int)
    x, y = uv.T
    # Local calibrated depth derivatives give a stable orientation measurement along
    # visible faces. Exclude depth discontinuities and neighborhoods touching the mask edge.
    h, w = frame.depth.shape
    xc, yc = np.clip(x, 1, w - 2), np.clip(y, 1, h - 2)
    fx, fy = frame.K[0, 0], frame.K[1, 1]
    d = frame.depth
    z = d[yc, xc]
    dx = (d[yc, xc + 1] - d[yc, xc - 1]) * 0.5
    dy = (d[yc + 1, xc] - d[yc - 1, xc]) * 0.5
    xn, yn = (xc + 0.5 - frame.K[0, 2]) / fx, (yc + 0.5 - frame.K[1, 2]) / fy
    px = np.stack([z / fx + xn * dx, yn * dx, dx], 1)
    py = np.stack([xn * dy, z / fy + yn * dy, dy], 1)
    normals = np.cross(py, px) @ frame.T_wc[:3, :3].T
    valid = ndimage.binary_erosion(mask)[yc, xc] & (np.maximum(abs(dx), abs(dy)) < 0.008)
    normals /= np.maximum(1.0e-12, np.linalg.norm(normals, axis=1)[:, None])
    normals[~valid] = 0
    return edge[y, x], normals


def _align(template, color0, current, colors, initial_R, allow_rotation=True, edges=None, frame=None, initial_T=None, jump_refine=False):
    """Occlusion-aware trimmed coloured ICP; template points occluded by robot/payload in `frame` are not forced to match."""
    if edges is None:
        edge0, normals0 = np.zeros(len(template), bool), np.zeros_like(template)
        edge1, normals1 = np.zeros(len(current), bool), np.zeros_like(current)
    else:
        (edge0, normals0), (edge1, normals1) = edges
    if len(template) > 520:
        i = np.linspace(0, len(template) - 1, 520, dtype=int)
        template, color0, edge0, normals0 = template[i], color0[i], edge0[i], normals0[i]
    if len(current) > 900:
        i = np.linspace(0, len(current) - 1, 900, dtype=int)
        current, colors, edge1, normals1 = current[i], colors[i], edge1[i], normals1[i]
    x0 = np.median(template, axis=0)
    xc = np.median(current, axis=0)
    excl = ndimage.binary_dilation(_excluded(frame), iterations=2) if frame is not None else None
    current_feat = np.c_[current, 0.023 * colors]
    ref_feat = 0.023 * color0
    target = cKDTree(current_feat)
    use_edges = min(edge0.sum(), edge1.sum()) > 8
    if use_edges:
        target_edges = cKDTree(current_feat[edge1])
    radius = max(1e-3, float(np.percentile(np.linalg.norm(template - x0, axis=1), 85)))
    has_normals = np.any(normals0, axis=1)

    def unoccluded_mask(pts_world):
        if frame is None:
            return np.ones(len(pts_world), dtype=bool)
        uv, z = frame.project(pts_world)
        uv = np.floor(np.nan_to_num(uv, nan=-1.0, posinf=-1.0, neginf=-1.0)).astype(int)
        h, w = frame.depth.shape
        inside = (z > 0.02) & (uv >= 0).all(1) & (uv < [w, h]).all(1)
        vis = np.zeros(len(pts_world), dtype=bool)
        if inside.any():
            u_in, v_in = uv[inside, 0], uv[inside, 1]
            vis_in = ~excl[v_in, u_in]
            d_meas = frame.depth[v_in, u_in]
            vis_in &= (~np.isfinite(d_meas)) | (d_meas <= 0.02) | (z[inside] <= d_meas + 0.025)
            vis[inside] = vis_in
        return vis

    T = np.eye(4)
    T[:3, :3], T[:3, 3] = initial_R, xc - initial_R @ x0
    if excl is not None and excl.any():
        occ0 = 1.0 - float(unoccluded_mask(_transform(T, template)).mean())
        occ_init = (
            1.0 - float(unoccluded_mask(_transform(initial_T, template)).mean())
            if initial_T is not None
            else 0.0
        )
        if max(occ0, occ_init) > 0.05:
            candidates = [T]
            if initial_T is not None and not np.allclose(initial_T, T, atol=1.0e-5):
                candidates.append(initial_T.copy())
            if float(np.std(colors)) > 0.015 and float(np.std(color0)) > 0.015:
                dc, ic = cKDTree(color0).query(colors)
                keep_c = dc <= max(0.05, float(np.quantile(dc, 0.50)))
                if keep_c.sum() >= 8:
                    Tc = np.eye(4)
                    Tc[:3, :3] = initial_R
                    Tc[:3, 3] = np.median(current[keep_c], axis=0) - initial_R @ np.median(template[ic[keep_c]], axis=0)
                    candidates.append(Tc)
            if len(candidates) > 1:
                def _rev_score(Tc):
                    w = _transform(Tc, template)
                    d_rev = cKDTree(np.c_[w, ref_feat]).query(current_feat)[0]
                    return float(np.quantile(d_rev, 0.85))
                T = min(candidates, key=_rev_score)

    for it in range(22):
        warped = _transform(T, template)
        vis = unoccluded_mask(warped)
        if vis.sum() < 12:
            # If initial translation guess landed under robot mask, recenter once on observed cloud median.
            if it == 0:
                T[:3, 3] = xc - T[:3, :3] @ x0
                warped = _transform(T, template)
                vis = unoccluded_mask(warped)
            if vis.sum() < 12:
                raise TrackingLost("anchor_tracking_lost")
        distances, index = target.query(np.c_[warped, 0.023 * color0])
        vis_d = distances[vis]
        thresh = max(0.0025, float(np.quantile(vis_d, 0.86)))
        good = vis & (distances <= thresh)
        if good.sum() < 8:
            raise TrackingLost("anchor_tracking_lost")
        match0, match1 = template[good], current[index[good]]
        occluded_frac = 1.0 - float(vis.mean())
        if occluded_frac > 0.05 and not jump_refine:
            # Under partial occlusion, anchor observed points -> complete template so
            # the template cannot slide asymmetrically into the occluded shadow.
            d_rev, idx_rev = cKDTree(np.c_[warped, ref_feat]).query(current_feat)
            good_rev = d_rev <= max(0.0025, float(np.quantile(d_rev, 0.88)))
            if good_rev.sum() >= 8:
                r0, r1 = template[idx_rev[good_rev]], current[good_rev]
                match0 = np.vstack([match0, r0, r0])
                match1 = np.vstack([match1, r1, r1])
        vis_edges = edge0 & vis
        if use_edges and vis_edges.sum() > 4:
            de, idx = target_edges.query(np.c_[warped[vis_edges], ref_feat[vis_edges]])
            good_edges = de <= max(0.003, float(np.quantile(de, 0.8)))
            if good_edges.any():
                repeats = max(1, min(30, len(match0) // max(1, int(good_edges.sum()))))
                match0 = np.vstack([match0, np.tile(template[vis_edges][good_edges], (repeats, 1))])
                match1 = np.vstack([match1, np.tile(current[edge1][idx[good_edges]], (repeats, 1))])
        if allow_rotation:
            normal_pairs = good & has_normals & np.any(normals1[index], axis=1)
            aligned = (normals0 @ T[:3, :3].T * normals1[index]).sum(1) > 0.94
            normal_pairs &= aligned
            normal_cov = None
            if normal_pairs.sum() > 8:
                normal_cov = normals0[normal_pairs].T @ normals1[index[normal_pairs]]
                normal_cov *= radius**2 * len(match0) / normal_pairs.sum()
            new = _rigid(match0, match1, normal_cov)
        else:
            new = np.eye(4)
            new[:3, 3] = np.mean(match1 - match0, axis=0)
        stable = np.max(np.abs(new - T)) < 1.0e-5
        T = new
        if stable:
            break
    warped = _transform(T, template)
    vis = unoccluded_mask(warped)
    if vis.sum() < max(10, int(0.16 * len(template))):
        raise TrackingLost("anchor_tracking_lost")
    forward, _ = target.query(np.c_[warped[vis], 0.023 * color0[vis]])
    reverse, _ = cKDTree(np.c_[warped, 0.023 * color0]).query(np.c_[current, 0.023 * colors])
    quality = min(float(np.mean(forward < 0.010)), float(np.mean(reverse < 0.010)))
    if quality < 0.50:
        raise TrackingLost("anchor_tracking_lost")
    return T, quality, float(np.median(forward))


@dataclass
class TrackedAnchor:
    anchor_id: str
    state: str = UNTRACKED
    reason: str = "anchor_tracking_lost"
    measured_transform: np.ndarray = field(default_factory=lambda: np.eye(4))
    center: np.ndarray = field(default_factory=lambda: np.zeros(3))
    linear_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    angular_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    current_time: float = 0.0
    inlier_fraction: float = 0.0
    rotation_condition: float = np.inf
    position_sigma: float = 0.0
    ever_moved: bool = False
    pre_motion_pts: np.ndarray | None = None
    object_arrival_step: int | None = None
    object_depart_step: int | None = None
    independent_release: bool = False
    max_excursion: float = 0.0
    mask: np.ndarray | None = None
    points: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    _frame: object = None
    _reference: np.ndarray | None = None
    _colors: np.ndarray | None = None
    _origin: np.ndarray | None = None
    _table_z: float | None = None
    _history: deque = field(default_factory=deque)
    _poses: dict = field(default_factory=dict)
    _times: dict = field(default_factory=dict)
    dt_s: float | None = None
    _outline: tuple | None = None
    _edges: tuple | None = None
    _appearance: np.ndarray | None = None
    _static_observation: tuple | None = None
    _views: dict = field(default_factory=dict)
    _geometry: np.ndarray | None = None
    _reference_surface: np.ndarray | None = None
    _pending: tuple | None = None
    _palette: object = None
    _capture: object = None
    capture_mask: np.ndarray | None = None
    companion_samples: np.ndarray | None = None
    _last_supported_state: str = UNTRACKED
    _crossview_masks: dict = field(default_factory=dict)
    registration_evidence: dict = field(default_factory=dict)
    live_points: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    settled_map_step: int | None = None

    def remember_static_surface(self, points, step):
        if self.ever_moved or not len(points):
            return
        if self.object_arrival_step is None:
            self.object_arrival_step = step
            self.pre_motion_pts = points.copy()
        else:
            fresh = cKDTree(self.pre_motion_pts).query(points, distance_upper_bound=.003)[0] > .003
            if fresh.any():
                from .scene import voxel_down
                self.pre_motion_pts = voxel_down(np.vstack([self.pre_motion_pts, points[fresh]]), .003)
        self.object_depart_step = step

    @property
    def collision_points(self):
        """Cached world-space rigid surface, updated only when a new observation is accepted."""
        return self.points

    @property
    def measured_poses(self):
        """Read-only, time-ordered capture-to-observation transforms from successful measurements."""
        result = []
        for T in self._poses.values():
            view = T.view()
            view.flags.writeable = False
            result.append(view)
        return tuple(result)

    @property
    def reference_points(self):
        """Visible material template expressed in the original capture's world coordinates."""
        points = np.empty((0, 3)) if self._reference_surface is None else self._reference_surface.view()
        points.flags.writeable = False
        return points

    def transform_at(self, t):
        if self.state == UNTRACKED:
            raise TrackingLost(self.reason)
        return (
            _left_increment(self.center, self.linear_velocity, self.angular_velocity, t - self.current_time)
            @ self.measured_transform
        )

    def check_orientation(self, directional, carrier_rotating):
        if self.state == UNTRACKED:
            return self.reason
        if self.state == R3_POSITION and directional and carrier_rotating:
            return "yaw_unobservable_reobserve"
        return None


def _project(frame, points):
    uv, z = frame.project(points)
    uv = np.floor(np.nan_to_num(uv, nan=-1.0, posinf=-1.0, neginf=-1.0)).astype(int)
    h, w = frame.depth.shape
    inside = (z > 0.02) & (uv >= 0).all(1) & (uv < [w, h]).all(1)
    return uv[inside], z[inside]


def _project_mask(frame, points):
    uv, z = _project(frame, points)
    mask = np.zeros_like(frame.robot_mask)
    if not len(z):
        return mask
    u, v = uv.T
    d = frame.depth[v, u]
    tol = 0.005 + 2 * z / frame.K[0, 0]
    good = np.abs(d - z) < tol
    # Limit dilation to the observed material's depth; never mark a foreground occluder.
    if np.any(good):
        visible = np.full(mask.shape, np.inf)
        np.minimum.at(visible, (v[good], u[good]), z[good])
        near = ndimage.minimum_filter(visible, size=5)
        mask = np.isfinite(near) & (np.abs(frame.depth - near) < 0.012)
    return mask & ~_excluded(frame)


def _other_view_surface(frame, seed, world, colors):
    """Extend a projection only with connected, measured material in the second view.

    A near wrist camera samples a thin wall more densely than the fixed camera.
    Require four nearby 3-D observations, matching material colour, the object's
    observed extent and a connected path to a depth-confirmed projected pixel.
    """
    if not seed.any() or len(world) < 4:
        return seed, np.empty((0, 3))
    pixels, depths = _project(frame, world)
    if not len(depths):
        return seed, np.empty((0, 3))
    u, v = pixels.T
    radius = 0.009
    pad = int(np.ceil(radius * frame.K[0, 0] / max(0.02, np.quantile(depths, 0.04)))) + 3
    h, w = seed.shape
    roi = np.s_[
        max(0, v.min() - pad) : min(h, v.max() + pad + 1), max(0, u.min() - pad) : min(w, u.max() + pad + 1)
    ]
    candidate = np.zeros_like(seed)
    candidate[roi] = ~_excluded(frame)[roi] & ~seed[roi]
    points, rc = frame.backproject(candidate)
    inside = (points >= world.min(0) - 0.002).all(1) & (points <= world.max(0) + 0.002).all(1)
    points, rc = points[inside], rc[inside]
    distances, indices = cKDTree(world).query(points, k=4, distance_upper_bound=radius)
    supported = np.isfinite(distances[:, -1])
    points, rc, indices = points[supported], rc[supported], indices[supported]
    rgb = frame.rgb[tuple(rc.T)] / 255.0
    difference = np.linalg.norm(_chroma(rgb)[:, None] - _chroma(colors)[indices], axis=2)
    consistent = np.min(difference, axis=1) < 0.11
    points, rc = points[consistent], rc[consistent]
    result = seed.copy()
    result[tuple(rc.T)] = True
    result[roi] = ndimage.binary_propagation(seed[roi], mask=result[roi])
    return result, points[result[tuple(rc.T)]]


def _motion_evidence(frame, track):
    """Compare reprojection of the observed texture/depth with and without motion."""

    def error(T):
        pts = _transform(T, track._reference)
        uv, z = frame.project(pts)
        x, y = np.floor(np.nan_to_num(uv, nan=-1.0)).astype(int).T
        h, w = frame.depth.shape
        keep = (x >= 0) & (x < w) & (y >= 0) & (y < h) & (z > 0.02)
        x, y, z = x[keep], y[keep], z[keep]
        valid = ~_excluded(frame)[y, x]
        if valid.sum() < 8:
            return np.inf
        rgb_err = np.mean(abs(frame.rgb[y, x] / 255.0 - track._colors[keep]), axis=1)
        depth_err = np.minimum(0.10, abs(frame.depth[y, x] - z)) / 0.10
        return float(np.mean((rgb_err + 0.3 * depth_err)[valid]))

    static, dynamic = error(np.eye(4)), error(track.measured_transform)
    track.registration_evidence.update(static_reprojection_error=static, moving_reprojection_error=dynamic)
    return np.isfinite(dynamic) and dynamic + 0.002 < 0.92 * static


def _supports_static_world_pose(a, frame, mask):
    """Verify the previous world pose after a camera move or partial robot occlusion."""
    if np.linalg.norm(a.linear_velocity) > 0.005 or np.linalg.norm(a.angular_velocity) > 0.02:
        return False
    reference = _transform(a.measured_transform, a._reference)
    uv, z = frame.project(reference)
    x, y = np.floor(np.nan_to_num(uv, nan=-1.0)).astype(int).T
    h, w = frame.depth.shape
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h) & (z > 0.02)
    x, y, z = x[inside], y[inside], z[inside]
    dz = frame.depth[y, x] - z
    tolerance = 0.0015 + 0.45 * z / frame.K[0, 0]
    visible = ~_excluded(frame)[y, x] & (dz >= -tolerance)
    rim = visible & a._edges[0][inside]
    if visible.sum() < max(12, 0.07 * len(reference)) or rim.sum() < max(7, 0.06 * a._edges[0].sum()):
        return False
    color_error = np.linalg.norm(
        _chroma(frame.rgb[y, x].astype(float) / 255.0) - _chroma(a._colors[inside]), axis=1
    )
    support = mask[y, x] & (abs(dz) < tolerance) & (color_error < 0.14)
    return support[visible].mean() > 0.945 and support[rim].mean() > 0.88


def _visible_coverage(frame, mask, reference, T):
    """Confirm a spread of source material on the current mask, ignoring measured occlusion."""
    uv, z = frame.project(_transform(T, reference))
    x, y = np.floor(np.nan_to_num(uv, nan=-1.0)).astype(int).T
    h, w = frame.depth.shape
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h) & (z > 0.02)
    x, y, z = x[inside], y[inside], z[inside]
    observed = frame.depth[y, x]
    tol = 0.004 + 1.5 * z / frame.K[0, 0]
    visible = ~_excluded(frame)[y, x] & (observed >= z - tol)
    supports = visible & mask[y, x] & (abs(observed - z) <= tol)
    count = int(supports.sum())
    ratio = count / max(1, visible.sum())
    if count < max(7, 0.045 * len(reference)) or ratio < 0.36:
        raise TrackingLost("anchor_tracking_lost")
    return float(ratio)


def _crossview_fit(frame, mask, points, canonical, predicted, same_tick):
    """Geometrically hand off between calibrated views sharing visible material.

    A wrist view can show the reverse face of a part. Only the mutually visible patch
    supports cross-camera alignment; the centroid of that patch is not the part centre.
    """
    world = _transform(predicted, canonical)
    uv, z = frame.project(world)
    x, y = np.floor(np.nan_to_num(uv, nan=-1.0)).astype(int).T
    h, w = frame.depth.shape
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h) & (z > 0.02)
    idx = np.flatnonzero(inside)
    x, y, z = x[inside], y[inside], z[inside]
    tolerance = 0.005 + 1.5 * z / frame.K[0, 0]
    supported = mask[y, x] & ~_excluded(frame)[y, x] & (abs(frame.depth[y, x] - z) < tolerance)
    if supported.sum() < max(9, 0.06 * len(world)):
        raise TrackingLost("anchor_tracking_lost")
    source = canonical[idx[supported]]
    fraction = float(supported.sum() / max(1, len(idx)))
    ds = abs(frame.depth[y[supported], x[supported]] - z[supported])
    if same_tick:
        return predicted, fraction, float(np.median(ds))
    tree = cKDTree(points)
    T = predicted.copy()
    # Overlap is often a single face. Translation is measured on that face. Maintain
    # the predicted rotation until independent normals are observed in the new view.
    for _ in range(6):
        observed = _transform(T, source)
        dist, ind = tree.query(observed)
        inlier = dist < max(0.003, np.quantile(dist, 0.88))
        delta = np.median(points[ind[inlier]] - observed[inlier], axis=0)
        T[:3, 3] += delta
        if np.linalg.norm(delta) < 0.0001:
            break
    return T, fraction, float(np.median(dist))


def _same_material_pose(anchor, frame):
    """Verify a stationary hypothesis against visible material *and its boundaries*.

    Keep the confirming image fixed across consecutive holds so slow subpixel motion
    accumulates relative to that image. Occlusion by the measured robot does not erase
    observations of the rest of the object.
    """
    import cv2

    source, base_mask = anchor._static_observation
    if frame.name != source.name or not np.allclose(source.T_wc, frame.T_wc, atol=1.0e-7):
        return None
    h, w = frame.depth.shape
    sh, sw = source.depth.shape
    if not np.allclose(
        frame.K[:2] / np.array([[w], [h]]), source.K[:2] / np.array([[sw], [sh]]), atol=1.0e-7
    ):
        return None
    # Compare at the coarser observed raster, including the camera's native 256/512 mode changes.
    size = (min(w, sw), min(h, sh))

    def resample(a, method=cv2.INTER_NEAREST):
        return a if a.shape[:2] == size[::-1] else cv2.resize(a, size, interpolation=method)

    region = resample(base_mask.astype(np.uint8)).astype(bool)
    robot = resample(_excluded(source).astype(np.uint8)) | resample(_excluded(frame).astype(np.uint8))
    robot = cv2.dilate(robot, np.ones((3, 3), np.uint8)).astype(bool)
    ring = cv2.morphologyEx(region.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8)).astype(
        bool
    )
    valid = (region | ring) & ~robot
    rim = ring & valid
    inside = region & valid
    if rim.sum() < max(8, 0.12 * ring.sum()) or inside.sum() < max(10, 0.10 * region.sum()):
        return None
    r, c = np.where(valid)
    z0, z1 = resample(source.depth)[r, c], resample(frame.depth)[r, c]
    rgb0 = resample(source.rgb, cv2.INTER_AREA)[r, c].astype(float)
    rgb1 = resample(frame.rgb, cv2.INTER_AREA)[r, c].astype(float)
    # Common illumination shifts are harmless only if both colour and depth agree.
    response = np.clip(np.median((rgb1[inside[r, c]] + 20) / (rgb0[inside[r, c]] + 20)), 0.73, 1.32)
    agreement = (np.max(abs((rgb0 + 20) * response - rgb1 - 20), axis=1) < 15) & (abs(z1 - z0) < 0.0035)
    if agreement[rim[r, c]].mean() < 0.93 or agreement[inside[r, c]].mean() < 0.95:
        return None
    # Return only material supported by depth. Excluded robot/background pixels cannot
    # be used to cut a dynamic shadow in the map or to certify a collision surface.
    keep = np.zeros_like(region)
    keep[r, c] = region[r, c] & agreement
    if keep.shape != (h, w):
        keep = cv2.resize(keep.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    return keep & ~_excluded(frame)


def _color_index(rgb):
    q = np.asarray(rgb, np.uint16) >> 3
    return (q[..., 0] << 10) | (q[..., 1] << 5) | q[..., 2]


def _appearance(frame, mask):
    # Only colours inside the click-confirmed SAM silhouette enter this vocabulary.
    inner = ndimage.binary_erosion(mask)
    if inner.sum() < 8:
        inner = mask
    ring = ndimage.binary_dilation(mask, iterations=3) & ~mask & ~_excluded(frame)
    ids = _color_index(frame.rgb)
    material = np.bincount(ids[inner], minlength=32768)
    surround = np.bincount(ids[ring], minlength=32768)
    good = (material > 0) & (material / max(1, inner.sum()) >= 0.85 * surround / max(1, ring.sum()))
    if not good.any():
        return None
    # The lookup tolerates shading/quantisation by at most one RGB bin per channel.
    return ndimage.binary_dilation(good.reshape(32, 32, 32), structure=np.ones((3, 3, 3))).ravel()


def _propagate_mask(anchor, frame, seed):
    import cv2

    old = anchor._frame
    if old.name != frame.name or anchor._appearance is None:
        return None
    old_rc = np.argwhere(anchor.mask)
    if not len(old_rc):
        return None
    h, w = frame.depth.shape
    scale = np.array([h / old.depth.shape[0], w / old.depth.shape[1]])
    dims = (np.ptp(old_rc, axis=0) + 1) * scale
    radius = np.ceil(1.35 * dims + 4).astype(int)
    cy, cx = seed[::-1]
    y0, x0 = np.maximum(0, [cy, cx] - radius)
    y1, x1 = np.minimum([h, w], [cy, cx] + radius + 1)
    rgb = frame.rgb[y0:y1, x0:x1]
    valid = anchor._appearance[_color_index(rgb)] & ~_excluded(frame)[y0:y1, x0:x1]
    depth = frame.depth[y0:y1, x0:x1]
    scale_z = np.linalg.norm(np.ptp(anchor._reference, axis=0)) + 0.012
    valid &= np.abs(depth - frame.depth[cy, cx]) < scale_z
    _n, labels, stats, _ = cv2.connectedComponentsWithStats(valid.astype(np.uint8), connectivity=8)
    idx = labels[cy - y0, cx - x0]
    if not idx:
        return None
    area = stats[idx, cv2.CC_STAT_AREA]
    prev_area = anchor.mask.sum() * np.prod(scale)
    if not 0.64 * prev_area < area < 1.48 * prev_area:
        return None
    # Reject material merges exiting the search crop. A camera border is a true visibility boundary.
    part = labels == idx
    if (
        (x0 and part[:, 0].any())
        or (x1 < w and part[:, -1].any())
        or (y0 and part[0].any())
        or (y1 < h and part[-1].any())
    ):
        return None
    mask = np.zeros((h, w), bool)
    mask[y0:y1, x0:x1] = part
    return mask


def _seed_for_frame(anchor, frame, predicted):
    """Local/world reprojection followed by masked image-patch registration.

    A unique global appearance match can reacquire a discontinuously displaced object.
    Geometric registration and visibility still have to pass on the selected component.
    """
    import cv2

    old = anchor._frame
    if frame.name != old.name:
        warped = _transform(predicted @ np.linalg.inv(anchor.measured_transform), anchor.points)
        support = _project_mask(frame, warped)
        if support.sum() < 12:
            raise TrackingLost("anchor_tracking_lost")
        v, u = np.unravel_index(np.argmax(ndimage.distance_transform_edt(support)), support.shape)
        return (u, v)
    h, w = frame.depth.shape
    h0, w0 = old.depth.shape
    # Match at the coarser observed resolution to avoid aliasing 256 <-> 512.
    ww, hh = min(w, w0), min(h, h0)
    resize = lambda image: cv2.resize(image, (ww, hh), interpolation=cv2.INTER_AREA)
    before, now = resize(old.rgb), resize(frame.rgb)
    mask = resize(anchor.mask.astype(np.float32)) > 0.45
    rows, cols = mask.nonzero()
    if len(rows) < 7:
        raise TrackingLost("anchor_tracking_lost")
    x0, y0 = max(0, cols.min() - 2), max(0, rows.min() - 2)
    x1, y1 = min(ww, cols.max() + 3), min(hh, rows.max() + 3)
    roi = np.s_[y0:y1, x0:x1]
    shape = mask[roi].astype(np.uint8)
    inner_v, inner_u = np.unravel_index(cv2.distanceTransform(shape, cv2.DIST_L2, 3).argmax(), shape.shape)
    dil = cv2.dilate(shape, np.ones((3, 3), np.uint8))
    # SSD includes the material boundary and colour. A zero denominator is impossible.
    costs = cv2.matchTemplate(now, before[roi], cv2.TM_SQDIFF, mask=dil) / (3 * (255.0**2) * dil.sum())
    uv, _z = frame.project(_transform(predicted, anchor._origin)[None])
    uv0, _ = old.project(anchor.center[None])
    disp = uv[0] * [ww / w, hh / h] - uv0[0] * [ww / w0, hh / h0]
    preferred = np.array([x0, y0]) + np.nan_to_num(disp)
    yy, xx = np.ogrid[: costs.shape[0], : costs.shape[1]]
    dist2 = (xx - preferred[0]) ** 2 + (yy - preferred[1]) ** 2
    # Small capped motion prior allows full-field jumps while preferring the same object.
    adjusted = costs + 0.003 * np.minimum(1.0, dist2 / max(5.0, ww * 0.046) ** 2)
    r, c = np.unravel_index(np.argmin(adjusted), adjusted.shape)
    if costs[r, c] > 0.075:
        # During wrist motion a projective view change can spoil a patch; visible depth gives a new prompt.
        support = _project_mask(frame, _transform(predicted, anchor._reference))
        if support.sum() < 12:
            raise TrackingLost("anchor_tracking_lost")
        v, u = np.unravel_index(np.argmax(ndimage.distance_transform_edt(support)), support.shape)
        return (u, v)
    if dist2[r, c] > (ww * 0.09) ** 2:
        alternatives = adjusted.copy()
        alternatives[(xx - c) ** 2 + (yy - r) ** 2 < max(6.0, max(x1 - x0, y1 - y0) * 0.6) ** 2] = np.inf
        if np.min(alternatives) < adjusted[r, c] + 0.003:
            raise TrackingLost("anchor_tracking_lost")
    u = int(np.clip((c + inner_u + 0.5) * w / ww, 0, w - 1))
    v = int(np.clip((r + inner_v + 0.5) * h / hh, 0, h - 1))
    return u, v


class AnchorTracker:
    """Online policy-side tracker. No environment/model, geometry IDs or evaluator inputs."""

    def __init__(self, segmenter, *, point_masks=None):
        from reham.perception.sam_video import Sam3VideoSession

        self.segmenter = segmenter
        self._point = point_masks if point_masks is not None else SamPointMasks(segmenter)
        self._video = Sam3VideoSession(segmenter) if (segmenter is not None and point_masks is None) else None
        self.anchors = {}
        self.tracks = self.anchors
        self.rigid_links: dict[tuple[str, str], np.ndarray] = {}
        self._sequence = 0
        self.registration_calls = 0
        self.propagated_masks = 0

    def remove_track(self, anchor_id: str):
        self.anchors.pop(anchor_id, None)
        for pair in [k for k in self.rigid_links if anchor_id in k]:
            self.rigid_links.pop(pair, None)
        if self._video is not None:
            self._video.remove(anchor_id)

    def rename_track(self, old_id: str, new_id: str):
        if old_id == new_id or old_id not in self.anchors:
            return
        track = self.anchors.pop(old_id)
        track.anchor_id = new_id
        self.anchors[new_id] = track
        for pair in [k for k in self.rigid_links if old_id in k]:
            T = self.rigid_links.pop(pair)
            new_pair = (new_id if pair[0] == old_id else pair[0], new_id if pair[1] == old_id else pair[1])
            if new_pair[0] != new_pair[1]:
                self.rigid_links[new_pair] = T
        if self._video is not None:
            self._video.rename(old_id, new_id)

    def _segment(self, frame, pixel, table_z, object_name=None):
        u, v = np.floor(np.asarray(pixel) + 0.5).astype(int)
        h, w = frame.depth.shape
        if not (0 <= u < w and 0 <= v < h) or _excluded(frame)[v, u]:
            raise TrackingLost("anchor_tracking_lost")
        if not 0.02 < frame.depth[v, u] < 5.0:
            raise TrackingLost("anchor_tracking_lost")
        options = [
            (mask, score)
            for mask, score in self._point.predict(frame.rgb, (u, v))
            if mask[v, u] and 12 <= mask.sum() < 0.65 * mask.size
        ]
        if object_name and self.segmenter:
            semantic = self.segmenter.detect(frame.rgb, object_name)
            if semantic:
                support = [m for m, _ in semantic if m[v, u]]
                if not support:
                    raise TrackingLost("anchor_semantic_mismatch")
                options = [
                    (m, q)
                    for m, q in options
                    if any(np.count_nonzero(m & s) >= 0.3 * np.count_nonzero(m | s) for s in support)
                ]
        for mask, _ in options:
            try:
                material, pts, colors = _cloud(frame, _material_component(frame, mask, (u, v)), table_z)
            except TrackingLost:
                continue
            if material[v, u]:
                return material, pts, colors
        raise TrackingLost("anchor_tracking_lost")

    def bind(
        self,
        anchor_id,
        pixel_uv,
        frames,
        *,
        object_name=None,
        table_z=None,
        observation_mask=None,
        enroll_video: bool = True,
    ):
        frames = iter(frames)
        first = next(frames)
        a = self.anchors[anchor_id] = TrackedAnchor(anchor_id)
        a._table_z = table_z
        try:
            a.mask, a.points, a._colors = (self._segment(first, pixel_uv, table_z, object_name)
                                           if observation_mask is None else _cloud(first, observation_mask, table_z))
            a.state, a.rotation_condition = _observability(a.points, a._colors)
            a._last_supported_state = a.state
            a.reason = None
            a._reference = a.points.copy()
            a.live_points = a.points
            a._appearance = _appearance(first, a.mask)
            a._edges = _features(first, a.mask, a.points)
            a.center = a._origin = a._reference.mean(0)
            a._static_observation = (first, a.mask)
            a._views[first.name] = (a._reference, a._colors, a._edges)
            certified = _supported_depth(first, a.mask, a._reference)
            if certified.sum() < 8:
                raise TrackingLost("anchor_tracking_lost")
            a._reference_surface = a._reference[certified]
            a._outline = _planar_outline(a._reference_surface)
            a.points = a.live_points = a._reference_surface
            a._geometry = np.c_[a._reference_surface, 0.024 * _chroma(a._colors[certified])]
            a.remember_static_surface(a.points, first.step)
            a._capture = first
            a.capture_mask = a.mask.copy()
            a.capture_mask.flags.writeable = False
            a._frame = first
            a.current_time = exposure(first)
            a.dt_s = getattr(first, "dt_s", None)
            a._times[first.step] = a.current_time
            a.inlier_fraction = 1.0
            a._poses = {first.step: a.measured_transform}
            a._history.append((a.current_time, a.measured_transform))
            if enroll_video and self._video is not None:
                self._video.enroll(first, anchor_id, a.mask)
            for fr in frames:
                self._update(a, fr)
        except TrackingLost as e:
            a.state, a.reason = UNTRACKED, str(e)
        return a

    def _update(self, a, frame, *, enroll_video: bool = True, allow_segment: bool = True):
        if frame.step < a._frame.step:
            raise ValueError("tracking observations must be chronological")
        if frame.step == a._frame.step and frame.name == a._frame.name:
            return
        t = exposure(frame, a.dt_s)
        if t < a.current_time - 1.e-8 or (frame.step == a._frame.step and abs(t - a.current_time) > 1.e-7):
            raise ValueError("nonchronological physical exposure")
        refining_jump = int(a.registration_evidence.get("refine_after_jump", 0)) > 0
        unchanged = None if refining_jump else _same_material_pose(a, frame)
        if unchanged is not None:
            mask, surface, colors = _cloud(frame, unchanged, a._table_z)
            published = _publish_surface(a, frame, surface, colors, a.measured_transform, mask)
            if a._history and abs(t - a._history[-1][0]) < 1.0e-8:
                a._history.pop()
            a._history.append((t, a.measured_transform))
            while len(a._history) > 1 and t - a._history[0][0] > 1.0 + 1.0e-6:
                a._history.popleft()
            if len(a._history) > 1 and any(T is not a.measured_transform for _, T in a._history):
                a.linear_velocity, a.angular_velocity = _twist(a._history, a._origin)
            else:
                a.linear_velocity = a.angular_velocity = np.zeros(3)
            a._poses[frame.step] = a.measured_transform
            a._times[frame.step] = t
            a._frame, a.current_time, a.mask = frame, t, mask
            a.points = published
            a.remember_static_surface(published, frame.step)
            return
        predicted = a.transform_at(t)

        def register(mask, surface, colors):
            self.registration_calls += 1
            if not refining_jump and _supports_static_world_pose(a, frame, mask):
                return a.measured_transform, 1.0, 0.0
            outline = _outline_registration(a, frame, mask, surface, colors, predicted)
            if outline is not None:
                return outline
            if frame.name not in a._views:
                return _crossview_fit(
                    frame, mask, surface, a._reference, predicted, abs(t - a.current_time) < 1.0e-8
                )
            reference, rgb, features = a._views[frame.name]
            result = _align(
                reference,
                rgb,
                surface,
                colors,
                predicted[:3, :3],
                allow_rotation=a.state == SE3_POSE,
                edges=(features, _features(frame, mask, surface)),
                frame=frame,
                initial_T=predicted,
                jump_refine=refining_jump,
            )
            fraction = _visible_coverage(frame, mask, reference, result[0])
            a.registration_evidence["visible_template_coverage"] = fraction
            return result

        fit = None
        mask = surface = colors = None
        # 1) Primary object-level temporal mask propagation via SAM 3.1 Multiplex Video Memory.
        if self._video is not None:
            prop = self._video.propagate_step(frame).get(a.anchor_id)
            if prop is not None:
                sam_mask, obj_score = prop
                clean_sam = sam_mask & ~_excluded(frame)
                if obj_score > -1.5 and clean_sam.sum() >= 12:
                    try:
                        comp_ids, n_comp = ndimage.label(clean_sam)
                        areas = np.bincount(comp_ids.ravel())[1:]
                        order = 1 + np.argsort(-areas)
                        refined = np.zeros_like(clean_sam)
                        for cid in order[:3]:
                            comp = comp_ids == cid
                            if comp.sum() < 12:
                                break
                            if a._appearance is not None:
                                app_frac = float(np.mean(a._appearance[_color_index(frame.rgb[comp])]))
                                if app_frac < 0.30 and refined.sum() >= 12:
                                    continue
                            vc, uc = np.unravel_index(
                                ndimage.distance_transform_edt(comp).argmax(), comp.shape
                            )
                            try:
                                refined |= _material_component(frame, comp, (uc, vc))
                            except TrackingLost:
                                continue
                        cand_mask = refined if refined.sum() >= 12 else None
                        if cand_mask is not None:
                            m_try, s_try, c_try = _cloud(frame, cand_mask, a._table_z)
                            t_try = register(m_try, s_try, c_try)
                            if a.registration_evidence.get("outline_step") == frame.step or (
                                t_try[1] >= 0.52 and t_try[2] <= 0.0055
                            ):
                                gap_s = max(a.dt_s or 1.e-6, t - a.current_time)
                                jump_m = float(
                                    np.linalg.norm(_transform(t_try[0], a._origin) - _transform(predicted, a._origin))
                                )
                                if jump_m > max(0.045, 0.22 * gap_s):
                                    # On a large discontinuous jump (e.g. mid-flight shove), re-prompt
                                    # the interactive high-res point head at the detected center so
                                    # clipped video-memory edges never bias the post-jump 3D pose.
                                    vj, uj = np.unravel_index(
                                        ndimage.distance_transform_edt(m_try).argmax(), m_try.shape
                                    )
                                    try:
                                        a.registration_evidence.pop("outline_step", None)
                                        m_seg, s_seg, c_seg = self._segment(frame, (uj, vj), a._table_z)
                                        t_seg = register(m_seg, s_seg, c_seg)
                                        if a.registration_evidence.get("outline_step") == frame.step or (
                                            t_seg[1] >= 0.52 and t_seg[2] <= 0.0055
                                        ):
                                            m_try, s_try, c_try, t_try = m_seg, s_seg, c_seg, t_seg
                                    except TrackingLost:
                                        pass
                                    if enroll_video:
                                        self._video.enroll(frame, a.anchor_id, m_try)
                                    a.registration_evidence["refine_after_jump"] = 2
                                elif refining_jump:
                                    a.registration_evidence["refine_after_jump"] = max(
                                        0, int(a.registration_evidence.get("refine_after_jump", 0)) - 1
                                    )
                                mask, surface, colors, fit = m_try, s_try, c_try, t_try
                                self.propagated_masks += 1
                                a.registration_evidence["sam3_video_score"] = obj_score
                    except TrackingLost:
                        fit = None

        # 2) Fallback for secondary camera view not yet enrolled or offline CPU tests.
        if fit is None:
            if not allow_segment:
                raise TrackingLost("anchor_tracking_lost")
            try:
                seed = _seed_for_frame(a, frame, predicted)
                local_mask = _propagate_mask(a, frame, seed)
                if local_mask is not None:
                    try:
                        m_try, s_try, c_try = _cloud(frame, local_mask, a._table_z)
                        t_try = register(m_try, s_try, c_try)
                        if a.registration_evidence.get("outline_step") == frame.step or (
                            t_try[1] >= 0.65 and t_try[2] <= 0.004
                        ):
                            mask, surface, colors, fit = m_try, s_try, c_try, t_try
                            self.propagated_masks += 1
                    except TrackingLost:
                        fit = None
                if fit is None:
                    a.registration_evidence.pop("outline_step", None)
                    mask, surface, colors = self._segment(frame, seed, a._table_z)
                    fit = register(mask, surface, colors)
                    if self._video is not None and enroll_video:
                        self._video.enroll(frame, a.anchor_id, mask)
            except TrackingLost:
                mask, surface, colors, fit = _observed_walls(a, frame, predicted)
            if self._video is not None and enroll_video and not self._video.is_enrolled(frame.name, a.anchor_id):
                self._video.enroll(frame, a.anchor_id, mask)
        T, ratio, residual = fit
        if a.state == SE3_POSE and a.registration_evidence.get("outline_step") != frame.step:
            # Compare rigid and translation-only explanations in the current image.
            # Retain the last measured orientation when a small new angle brings no
            # observable RGB-D improvement; a clipped plane otherwise induces yaw.
            prior_R = a.measured_transform[:3, :3]
            delta_angle = Rotation.from_matrix(T[:3, :3] @ prior_R.T).magnitude()
            if 1.0e-5 < delta_angle < 0.12:
                constant = T.copy()
                constant[:3, :3] = prior_R
                constant[:3, 3] = _transform(T, a._origin) - prior_R @ a._origin
                rows = np.flatnonzero(a._edges[0])[::2]
                if len(rows) > 8:
                    rigid_cost = _appearance_cost(frame, _transform(T, a._reference[rows]), a._colors[rows])
                    prior_cost = _appearance_cost(
                        frame, _transform(constant, a._reference[rows]), a._colors[rows]
                    )
                    comparable = np.isfinite(rigid_cost) & np.isfinite(prior_cost)
                    if comparable.sum() >= 8:
                        E = np.minimum(rigid_cost[comparable], 0.3).mean()
                        E0 = np.minimum(prior_cost[comparable], 0.3).mean()
                        if E + 0.0012 >= E0 * 0.96:
                            T = constant
        self._finish_measurement(
            a, frame, mask, surface, colors, T, ratio, residual, predicted, enroll_video=enroll_video
        )

    def _finish_measurement(
        self, a, frame, mask, surface, colors, T, ratio, residual, predicted, *, enroll_video: bool = True
    ):
        t = exposure(frame, a.dt_s)
        if frame.name not in a._views:
            canonical = _transform(np.linalg.inv(T), surface)
            confirmed = cKDTree(a._reference).query(canonical)[0] < 0.008
            if confirmed.sum() < 10:
                raise TrackingLost("anchor_tracking_lost")
            edge, normals = _features(frame, mask, surface[confirmed])
            a._views[frame.name] = (canonical[confirmed], colors[confirmed], (edge, normals @ T[:3, :3]))
            a._appearance = _appearance(frame, mask)
            if self._video is not None and enroll_video:
                self._video.enroll(frame, a.anchor_id, mask)
        # Re-estimate confidence per view. Partial occlusion cannot upgrade a symmetric template.
        cen = _transform(T, a._origin)
        a.max_excursion = max(a.max_excursion, float(np.linalg.norm(cen - a._origin)))
        angle = Rotation.from_matrix(T[:3, :3]).magnitude()
        if a.max_excursion < 0.004 and np.linalg.norm(cen - a._origin) < 0.003 and angle < np.deg2rad(1):
            T = np.eye(4)
            cen = a._origin.copy()
        published = _publish_surface(a, frame, surface, colors, T, mask)
        if a.max_excursion > 0.004 or angle > np.deg2rad(1):
            a.ever_moved = True
        else:
            a.remember_static_surface(published, frame.step)
        # A discontinuous push changes the observed transform instantly. Starting a
        # new velocity window prevents that displacement from becoming a fictitious
        # persistent velocity during the very next handoff or camera change.
        predicted_center = _transform(predicted, a._origin)
        prediction_rotation_error = Rotation.from_matrix(T[:3, :3] @ predicted[:3, :3].T).magnitude()
        gap = t - a.current_time
        if np.linalg.norm(cen - predicted_center) > max(0.025, 0.15 * gap) or prediction_rotation_error > max(
            np.deg2rad(8), 1.5 * gap
        ):
            a._history.clear()
        if a._history and abs(t - a._history[-1][0]) < 1.0e-8:
            a._history.pop()
        a._history.append((t, T))
        while len(a._history) > 1 and t - a._history[0][0] > 1.0 + 1.0e-6:
            a._history.popleft()
        a.linear_velocity, a.angular_velocity = _twist(a._history, a._origin)
        a.current_time, a.measured_transform = t, T
        a._poses[frame.step] = T
        a._times[frame.step] = t
        a._frame, a.mask, a.center = frame, mask, cen
        a.points = published
        a._static_observation = frame, mask
        a.inlier_fraction, a.position_sigma = ratio, residual

    def _recover_stereo(self, a, frame, other):
        from reham.world.stereo import two_view_pose

        predicted = a.transform_at(exposure(frame, a.dt_s))
        result = two_view_pose(a, frame, other, predicted)
        if result is None:
            return False
        try:
            self._finish_measurement(a, frame, *result, predicted)
        except TrackingLost:
            return False
        a.registration_evidence["stereo_step"] = frame.step
        return True

    def _update_rigid_links(self, a, step: int):
        """Discover or invalidate pairwise rigid-body links from multi-phase 3D motion."""
        if a.state != SE3_POSE or not a.ever_moved or len(a._poses) < 3:
            return
        for oid, other in self.anchors.items():
            if oid == a.anchor_id or other.state == UNTRACKED or not other.ever_moved:
                continue
            pair = (a.anchor_id, oid)
            rev_pair = (oid, a.anchor_id)
            # If already linked and both were directly observed at `step`, check for separation (e.g. grasp lift!).
            if pair in self.rigid_links and step in other._poses and not other.registration_evidence.get("hosted_step") == step:
                rel = self.rigid_links[pair]
                pred_T = a._poses[step] @ rel
                pred_pts = _transform(pred_T, other._reference_surface)
                obs_pts = _transform(other._poses[step], other._reference_surface)
                if float(np.quantile(np.linalg.norm(pred_pts - obs_pts, axis=1), 0.90)) > 0.012:
                    self.rigid_links.pop(pair, None)
                    self.rigid_links.pop(rev_pair, None)
                continue
            if pair in self.rigid_links or other.state != SE3_POSE:
                continue
            common = sorted(
                k for k in (a._poses.keys() & other._poses.keys())
                if a.registration_evidence.get("hosted_step") != k
                and other.registration_evidence.get("hosted_step") != k
            )
            if len(common) < 3:
                continue
            k0, k1 = common[0], common[-1]
            dT_a = a._poses[k1] @ np.linalg.inv(a._poses[k0])
            travel = float(np.linalg.norm(_transform(dT_a, a._origin) - a._origin))
            spin = float(Rotation.from_matrix(dT_a[:3, :3]).magnitude())
            if travel < 0.012 and spin < np.deg2rad(3.5):
                continue
            # Also require spatial proximity (< 0.32 m) so separate distant conveyors never link.
            if float(np.linalg.norm(a.center - other.center)) > 0.32:
                continue
            rel_candidates = [np.linalg.inv(a._poses[k]) @ other._poses[k] for k in common[-6:]]
            rel = rel_candidates[-1]
            errs = []
            sample_ref = other._reference_surface[:: max(1, len(other._reference_surface) // 48)]
            for k in common[-6:]:
                pred_pts = _transform(a._poses[k] @ rel, sample_ref)
                true_pts = _transform(other._poses[k], sample_ref)
                errs.append(float(np.quantile(np.linalg.norm(pred_pts - true_pts, axis=1), 0.90)))
            if max(errs) <= 0.006:
                self.rigid_links[pair] = rel
                self.rigid_links[rev_pair] = np.linalg.inv(rel)

    def _try_rigid_host(self, a, frame) -> bool:
        """Host a momentarily occluded part using a visible co-rigid SE3_POSE peer on the same step."""
        step = frame.step
        t = exposure(frame, a.dt_s)
        for (host_id, target_id), rel in list(self.rigid_links.items()):
            if target_id != a.anchor_id:
                continue
            host = self.anchors.get(host_id)
            if (
                host is None
                or host.state != SE3_POSE
                or abs(host.current_time - t) > 1.0e-8
                or host.registration_evidence.get("hosted_step") == step
            ):
                continue
            T = host.measured_transform @ rel
            cen = _transform(T, a._origin)
            if a._history and abs(t - a._history[-1][0]) < 1.0e-8:
                a._history.pop()
            a._history.append((t, T))
            while len(a._history) > 1 and t - a._history[0][0] > 1.0 + 1.0e-6:
                a._history.popleft()
            a.linear_velocity = host.linear_velocity + np.cross(host.angular_velocity, cen - host.center)
            a.angular_velocity = host.angular_velocity.copy()
            a.current_time, a.measured_transform = t, T
            a._poses[step] = T
            a._times[step] = t
            a._frame, a.center = frame, cen
            base_pts = a._geometry[:, :3] if a._geometry is not None else a._reference_surface
            a.points = _transform(T, base_pts)
            a.mask = _project_mask(frame, a.points)
            a.state = a._last_supported_state if a._last_supported_state != UNTRACKED else SE3_POSE
            a.reason = None
            a.registration_evidence["hosted_step"] = step
            a.registration_evidence["hosted_by"] = host_id
            return True
        return False

    def update(self, anchor_id, frame, fallback=None):
        a = self.anchors[anchor_id]
        if a.state != UNTRACKED:
            try:
                self._update(a, frame)
                a.registration_evidence.pop("hosted_step", None)
                self._update_rigid_links(a, frame.step)
            except TrackingLost as e:
                if fallback is None:
                    if not self._try_rigid_host(a, frame):
                        a.state, a.reason = UNTRACKED, str(e)
                else:
                    other = fallback() if callable(fallback) else fallback
                    if other.step != frame.step:
                        raise ValueError("fallback camera must be from the same control step")
                    try:
                        self._update(a, other)
                        a.registration_evidence.pop("hosted_step", None)
                        self._update_rigid_links(a, frame.step)
                    except TrackingLost as e2:
                        if not self._recover_stereo(a, frame, other):
                            if not self._try_rigid_host(a, frame):
                                a.state, a.reason = UNTRACKED, str(e2)
                        else:
                            self._update_rigid_links(a, frame.step)
        return a

    def reacquire(self, anchor_id, frame, fallback=None):
        """Try to restore a lost material track with fresh RGB-D evidence.

        The previous pose is a seed for registration. A previously unobserved click
        has no verified template and cannot be recovered by extrapolation.
        """
        from copy import copy

        anchor = self.anchors[anchor_id]
        if anchor.state != UNTRACKED:
            return self.update(anchor_id, frame, fallback=fallback)
        if (
            anchor._frame is None
            or frame.step <= anchor._frame.step
            or anchor._last_supported_state == UNTRACKED
        ):
            return anchor
        # Keep the published track invalid throughout the attempt. Only publish the
        # successful measurements after all the usual registration gates have passed.
        candidate = copy(anchor)
        candidate.state = anchor._last_supported_state
        candidate._history = deque(anchor._history)
        candidate._poses = dict(anchor._poses)
        candidate._times = dict(anchor._times)
        candidate._views = dict(anchor._views)
        candidate.registration_evidence = dict(anchor.registration_evidence)
        candidates = [frame]
        for i in range(2 if fallback is not None else 1):
            if i:
                other = fallback() if callable(fallback) else fallback
                if other.step != frame.step:
                    raise ValueError("fallback camera must be from the same control step")
                candidates.append(other)
            try:
                self._update(candidate, candidates[i])
            except TrackingLost:
                continue
            candidate.reason = None
            candidate.registration_evidence["reacquired_step"] = frame.step
            anchor.__dict__.update(candidate.__dict__)
            return anchor
        if len(candidates) == 2 and self._recover_stereo(candidate, *candidates):
            candidate.reason = None
            candidate.registration_evidence["reacquired_step"] = frame.step
            anchor.__dict__.update(candidate.__dict__)
            return anchor
        # If an SE3_POSE rigid body rotated outside the local ICP basin while occluded,
        # evaluate 60-degree yaw seeds on the ALREADY-CACHED video mask (CPU-only, zero ViT passes).
        if (
            self._video is not None
            and anchor._last_supported_state == SE3_POSE
            and exposure(frame, anchor.dt_s) - anchor.current_time > 0.25
        ):
            prop = self._video.propagate_step(frame).get(anchor.anchor_id)
            if prop is not None and prop[1] > -1.0 and int(np.count_nonzero(prop[0] & ~_excluded(frame))) >= 20:
                best = None
                best_score = None
                p0 = _transform(anchor.measured_transform, anchor._origin)
                R_prev = anchor.measured_transform[:3, :3]
                for dyaw in (np.pi / 3, -np.pi / 3, 2 * np.pi / 3, -2 * np.pi / 3, np.pi):
                    Rz = Rotation.from_rotvec([0.0, 0.0, float(dyaw)]).as_matrix()
                    R0 = Rz @ R_prev
                    T_seed = np.eye(4)
                    T_seed[:3, :3] = R0
                    T_seed[:3, 3] = p0 - R0 @ anchor._origin
                    cand_yaw = copy(anchor)
                    cand_yaw.state = SE3_POSE
                    cand_yaw.measured_transform = T_seed
                    cand_yaw.linear_velocity = np.zeros(3)
                    cand_yaw.angular_velocity = np.zeros(3)
                    cand_yaw._history = deque()
                    cand_yaw._poses = dict(anchor._poses)
                    cand_yaw._times = dict(anchor._times)
                    cand_yaw._views = dict(anchor._views)
                    cand_yaw.registration_evidence = dict(anchor.registration_evidence)
                    try:
                        self._update(cand_yaw, frame, enroll_video=False, allow_segment=False)
                    except TrackingLost:
                        continue
                    score = (round(float(cand_yaw.inlier_fraction), 4), -float(cand_yaw.position_sigma))
                    if best_score is None or score > best_score:
                        best_score = score
                        best = cand_yaw
                if best is not None:
                    best.reason = None
                    best.registration_evidence["reacquired_step"] = frame.step
                    anchor.__dict__.update(best.__dict__)
                    if anchor.mask is not None:
                        self._video.enroll(anchor._frame, anchor.anchor_id, anchor.mask)
        return anchor

    def rotation_evidence(self, anchor_id, *, own_history_only=False):
        """Find visually measured support rotation affecting an unobservable material yaw."""
        anchor = self.anchors[anchor_id]
        if anchor.state != R3_POSITION:
            return None
        evidence = anchor.registration_evidence
        if "carrier_rotation" in evidence:
            return evidence["carrier_rotation"]
        peers = () if own_history_only else self.anchors.values()
        token = (anchor.current_time, tuple((a.anchor_id, a.current_time, a.state) for a in peers))
        if evidence.get("rotation_check") == token:
            return None
        evidence["rotation_check"] = token
        steps = list(anchor._poses)[-61:]
        if len(steps) < 4:
            return None
        for other in peers:
            if other is anchor or other.state == UNTRACKED or not len(other.points):
                continue
            common = [k for k in steps if k in other._poses]
            if len(common) < 4 or common[-1] - common[0] < 12:
                continue
            common = [common[i] for i in np.linspace(0, len(common) - 1, min(25, len(common)), dtype=int)]
            centers = np.array([_transform(anchor._poses[k], anchor._origin) for k in common])
            other_centers = np.array([_transform(other._poses[k], other._origin) for k in common])
            offsets = other_centers[:, :2] - centers[:, :2]
            radii = np.linalg.norm(offsets, axis=1)
            radius = np.median(radii)
            if radius > 0.30:
                continue
            basis = other._poses[common[0]][:3, :3]
            rotations = np.array(
                [Rotation.from_matrix(other._poses[k][:3, :3] @ basis.T).as_rotvec() for k in common]
            )
            sweep = float(np.ptp(rotations[:, 2]))
            support_distance = cKDTree(other.points).query(anchor.points[::4])[0].min()
            if other.state == SE3_POSE and sweep > 0.08 and support_distance < 0.030:
                local = np.array(
                    [_transform(np.linalg.inv(other._poses[k]), p) for k, p in zip(common, centers)]
                )
                residual = np.linalg.norm(local - np.median(local, axis=0), axis=1)
                if np.quantile(residual, 0.85) < 0.008:
                    evidence["carrier_rotation"] = dict(
                        source="co_moving_surface_pose",
                        anchor=other.anchor_id,
                        angle_rad=sweep,
                        residual_m=float(np.median(residual)),
                    )
                    return evidence["carrier_rotation"]
            # A circular marker can lack a yaw of its own. Its measured bearing
            # relative to the target still reveals the common support's rotation.
            if radius > 0.018 and np.ptp(radii) < max(0.0035, 0.055 * radius):
                angles = np.unwrap(np.arctan2(offsets[:, 1], offsets[:, 0]))
                arc = float(np.ptp(angles))
                if arc > 0.18 and abs(angles[-1] - angles[0]) > 0.70 * np.sum(abs(np.diff(angles))):
                    evidence["carrier_rotation"] = dict(
                        source="rotating_material_pair",
                        anchor=other.anchor_id,
                        angle_rad=arc,
                        radial_spread_m=float(np.ptp(radii)),
                    )
                    return evidence["carrier_rotation"]
        if len(steps) >= 7:
            # A material centre on an eccentric support itself traces an arc. A
            # resolved circumferential path provides evidence of a changing carrier
            # frame even when its rotating fiducial is momentarily occluded.
            xy = np.array([_transform(anchor._poses[k], anchor._origin)[:2] for k in steps])
            xy -= np.mean(xy, axis=0)
            singular = np.linalg.svd(xy, compute_uv=False)
            if singular[1] > max(0.005, 0.055 * singular[0]):
                center = np.linalg.lstsq(np.c_[2 * xy, np.ones(len(xy))], (xy * xy).sum(1), rcond=None)[0][:2]
                radial = xy - center
                radii = np.linalg.norm(radial, axis=1)
                angles = np.unwrap(np.arctan2(radial[:, 1], radial[:, 0]))
                spread = np.quantile(radii, 0.9) - np.quantile(radii, 0.1)
                sweep = float(np.ptp(angles))
                if (
                    0.015 < np.median(radii) < 0.4
                    and sweep > 0.45
                    and spread < 0.0035
                    and abs(angles[-1] - angles[0]) > 0.8 * np.sum(abs(np.diff(angles)))
                ):
                    evidence["carrier_rotation"] = dict(
                        source="curved_material_trajectory", angle_rad=sweep, radial_spread_m=float(spread)
                    )
                    return evidence["carrier_rotation"]
        return None

    def dynamic_mask(self, frame, *, stationary=()):
        mask = np.zeros_like(frame.robot_mask)
        for a in self.anchors.values():
            if a.state == UNTRACKED or not a.ever_moved or a.anchor_id in stationary:
                continue
            if (
                frame.step == a._frame.step
                and frame.name == a._frame.name
                and frame.depth.shape == a.mask.shape
            ):
                mask |= a.mask
                continue
            if frame.step == a._frame.step and frame.name != a._frame.name:
                previous = a._crossview_masks.get(frame.name)
                if previous is not None and previous[0] == frame.step and previous[1].shape == mask.shape:
                    mask |= previous[1]
                    continue
                primary = a._frame
                cloud, rc = primary.backproject(a.mask & ~_excluded(primary))
                seed = _project_mask(frame, np.vstack([a.collision_points, cloud]))
                matched, extra = _other_view_surface(frame, seed, cloud, primary.rgb[tuple(rc.T)] / 255.0)
                if len(extra):
                    # Keep the independently observed reverse face in the rigid
                    # collision template across ticks. The ordinary free-ray test
                    # on each update will clear measurements contradicted later.
                    canonical = _transform(np.linalg.inv(a.measured_transform), extra)
                    cells = np.floor(canonical / 0.0015).astype(int)
                    _, keep = np.unique(cells, axis=0, return_index=True)
                    extra, canonical = extra[keep], canonical[keep]
                    fresh = cKDTree(a._geometry[:, :3]).query(canonical)[0] > 0.0015
                    if a._capture is not None:
                        fresh &= ~_contradicts_depth(a._capture, canonical)
                    if fresh.any():
                        samples = extra[fresh]
                        uv = np.floor(frame.project(samples)[0]).astype(int)
                        rgb = frame.rgb[uv[:, 1], uv[:, 0]] / 255.0
                        a._geometry = np.vstack([a._geometry, np.c_[canonical[fresh], 0.024 * _chroma(rgb)]])
                    a.points = np.vstack([a.points, extra])
                a._crossview_masks[frame.name] = frame.step, matched
                mask |= ndimage.binary_dilation(matched, iterations=2)
                continue
            T = a._poses.get(frame.step)
            if T is None:
                if exposure(frame, a.dt_s) < a.current_time:
                    continue
                T = a.transform_at(exposure(frame, a.dt_s))
            proj = _project_mask(frame, _transform(T, a._reference))
            mask |= ndimage.binary_dilation(proj, iterations=2)
        return mask

    def discover(self, previous_head, current_head, *, table_z=None, grasp_poses=None):
        """Find newly moving surfaces from calibrated exposures of a single camera."""
        from reham.perception.residual import motion_residual
        old, new = previous_head, current_head
        if new.step <= old.step:
            return []
        h, w = new.depth.shape
        foreground = motion_residual(old, new)
        if not foreground.any():
            return []
        # Height and existing known surfaces suppress static shadows, the ground and rediscovery.
        if table_z is not None:
            pts, rc = new.backproject(foreground)
            foreground[:] = False
            foreground[tuple(rc[pts[:, 2] > table_z + 0.002].T)] = True
        known = np.zeros_like(foreground)
        known_clouds = []
        for a in self.anchors.values():
            if a.state != UNTRACKED:
                delta = a.transform_at(exposure(new, a.dt_s)) @ np.linalg.inv(a.measured_transform)
                full_pts = a.collision_points if len(a.collision_points) else a.points
                cloud = _transform(delta, full_pts)
                known_clouds.append(cloud)
                if (
                    a._frame.step == new.step
                    and a._frame.name == new.name
                    and a.mask.shape == new.depth.shape
                ):
                    known |= a.mask | _project_mask(new, cloud)
                else:
                    known |= _project_mask(new, cloud)
        foreground &= ~ndimage.binary_dilation(known, iterations=max(3, w // 80))
        # Cap incidental unclicked motion tracks to whole objects (max 4 active) to avoid fragment sprawl.
        active_incidental = sum(
            1 for k, tr in self.anchors.items() if k.startswith("__motion_") and tr.state != UNTRACKED
        )
        if active_incidental >= 4:
            return []
        created = []
        remaining = ndimage.binary_closing(foreground)
        if grasp_poses is not None:
            previous, current = grasp_poses
            remaining &= ~current.seed_exclusion(old, new, remaining, previous)
        max_proposals = min(2, 4 - active_incidental)
        for _ in range(max_proposals):
            ids, count = ndimage.label(remaining & ~known)
            if not count:
                break
            part = ids == (1 + np.argmax(np.bincount(ids.ravel())[1:]))
            if part.sum() < max(16, w * h // 6500):
                break
            v, u = np.unravel_index(ndimage.distance_transform_edt(part).argmax(), part.shape)
            tmp_id = f"__motion_{self._sequence}"
            self._sequence += 1
            probe = self.bind(tmp_id, (u, v), [new], table_z=table_z, enroll_video=False)
            try:
                if probe.state == UNTRACKED:
                    remaining &= ~part
                    continue
                # Two attached objects may produce one contiguous motion residual.
                # Mask the first component only, then probe remaining evidence again.
                explained = ndimage.binary_dilation(probe.mask, iterations=2)
                remaining &= ~explained
                if not (part & explained).any():
                    remaining &= ~part
                seed = _seed_for_frame(probe, old, np.eye(4))
                entity = self.bind(tmp_id, seed, [old, new], table_z=table_z, enroll_video=False)
                if entity.state == UNTRACKED or not entity.ever_moved or not _motion_evidence(new, entity):
                    continue
                if np.count_nonzero(known & entity.mask) > 0.55 * entity.mask.sum():
                    continue
                entity.registration_evidence.update(
                    seed_uv=[int(u), int(v)],
                    previous_seed_uv=list(map(int, seed)),
                    source="RGBD_motion_component",
                    foreground_pixels=int(part.sum()),
                    old_frame_step=old.step,
                    new_frame_step=new.step,
                )
                if known_clouds:
                    known_tree = cKDTree(np.vstack(known_clouds))
                    prior_points = entity._geometry[:, :3]
                    prior_now = _transform(entity.measured_transform, prior_points)
                    unmatched = known_tree.query(prior_now)[0] > 0.016
                    residual = entity.live_points[known_tree.query(entity.live_points)[0] > 0.016]
                    entity.registration_evidence["independent_fraction"] = float(unmatched.mean())
                    if unmatched.mean() < 0.60 or len(residual) < 24:
                        continue
                if self._video is not None:
                    self._video.enroll(new, entity.anchor_id, entity.mask)
                known |= entity.mask
                known_clouds.append(entity.points)
                created.append(entity)
            except TrackingLost:
                pass
            finally:
                if not created or created[-1].anchor_id != tmp_id:
                    self.remove_track(tmp_id)
        return created
