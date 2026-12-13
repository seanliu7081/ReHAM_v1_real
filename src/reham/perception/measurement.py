"""Scoped measurements on the calibrated named RGB-D views submitted to the agent."""
from __future__ import annotations

from dataclasses import replace
from time import monotonic

import numpy as np

from collections.abc import Mapping
from reham.world.scene import grow_region
from reham.perception.evidence import independent_pair


class MeasurementUnavailable(ValueError):
    """The requested visible support or depth evidence is missing from this frame."""


# ------------------------------------------------------------------ Local geometry and ranging
_TIMESTAMP_KEYS = frozenset({"captured_at_s", "measured_at_s", "generated_at_s", "served_at_s", "age_s", "elapsed_s"})
_NO_RGB = np.zeros((0, 0, 3), np.uint8)  # grow_region reads depth, K, T_wc, robot_mask and edge_mask only


def _round_p1(value, decimals, key=None):
    """P1 (A4): every float rounded to `decimals` (timestamps to 3), recursively through dicts and lists. Ints, bools,
    strings, None and arrays are left as they are. -0.0 becomes 0.0."""
    if isinstance(value, dict):
        return {k: _round_p1(item, decimals, k) for k, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_round_p1(item, decimals, key) for item in value]
    if isinstance(value, (float, np.floating)):
        return round(float(value), 3 if key in _TIMESTAMP_KEYS else decimals) + 0.0
    return value


def _native_ranging(frame, u, v):
    """Range along a display pixel centre using measured samples in its native footprint."""
    native = frame.meta.get("native")
    if native is None:
        return None
    depth = native["depth"]
    h, w = frame.depth.shape
    sy, sx = depth.shape[0] / h, depth.shape[1] / w
    if sy < 1 or sx < 1 or not np.allclose(np.diag((sx, sy, 1.)) @ frame.K, native["K"]):
        raise MeasurementUnavailable("inconsistent_native_calibration")
    y0, y1 = int(np.ceil(v * sy - .5)), int(np.ceil((v + 1) * sy - .5))
    x0, x1 = int(np.ceil(u * sx - .5)), int(np.ceil((u + 1) * sx - .5))
    block = depth[y0:y1, x0:x1]
    rows, cols = np.nonzero(np.isfinite(block) & (block > 0.02) & (block < 5.0))
    if not len(rows):
        return None
    z = block[rows, cols].astype(float)
    k = np.argsort(z, kind="stable")[(len(z) - 1) // 2]
    d = float(z[k])
    ray = np.linalg.solve(native["K"], np.array([(u + .5) * sx, (v + .5) * sy, 1.]))
    point = frame.T_wc[:3, :3] @ (ray * d) + frame.T_wc[:3, 3]
    return d, point, (y0 + int(rows[k]), x0 + int(cols[k]))


def _grow_window(frame, seed_rc, radius):
    """The sub-frame holding every pixel whose back-projected point can lie within `radius` of the seed pixel's point,
    and the seed's (row, col) in it; None if the seed pixel has no back-projected point.

    grow_region keeps only pixels with |P - seed| < radius, so running it on this window gives the same region with
    the O(H*W) back-projection limited to the window. Bound: camera x/z (y/z) over the box seed +- radius with camera
    z in (max(0.02, z_seed - radius), z_seed + radius] (Frame.backproject keeps depths in (0.02, 5)), plus a pixel."""
    H, W = frame.depth.shape
    r, c = seed_rc
    z = float(frame.depth[r, c])
    edge = frame.meta.get("edge_mask")
    if not (np.isfinite(z) and 0.02 < z < 5.0) or (edge is not None and edge[r, c]):
        return None
    K = frame.K
    z_lo, z_hi = max(0.02, z - radius), z + radius

    def window(center, f, principal, n):
        lo, hi = center - radius, center + radius
        t_lo = lo / (z_lo if lo < 0 else z_hi)
        t_hi = hi / (z_lo if hi >= 0 else z_hi)
        # pixel i has its centre i + 0.5 at f * t + principal
        return (max(0, int(np.floor(f * t_lo + principal - 0.5)) - 1),
                min(n, int(np.ceil(f * t_hi + principal - 0.5)) + 2))

    c0, c1 = window((c + 0.5 - K[0, 2]) / K[0, 0] * z, K[0, 0], K[0, 2], W)
    r0, r1 = window((r + 0.5 - K[1, 2]) / K[1, 1] * z, K[1, 1], K[1, 2], H)
    K_sub = np.array(K, dtype=float)
    K_sub[0, 2] -= c0
    K_sub[1, 2] -= r0
    sub = replace(frame, rgb=_NO_RGB, depth=frame.depth[r0:r1, c0:c1], K=K_sub,
                  robot_mask=frame.robot_mask[r0:r1, c0:c1],
                  meta={} if edge is None else {"edge_mask": edge[r0:r1, c0:c1]})
    return sub, (r - r0, c - c0)


def _visible_patch(frame, seed_rc, table_z):
    """P1 (A3): world points of perception.grow_region's depth-continuous region seeded at seed_rc, (0, 3) if empty.

    grow_region snaps an invalid seed (on the robot mask, or at or below table_z + min_height) to the nearest valid
    pixel, which may belong to another surface; such a region does not contain the measured point: empty."""
    radius = 0.12
    window = _grow_window(frame, seed_rc, radius)
    if window is None:
        return np.zeros((0, 3))
    sub, seed = window
    region = grow_region(sub, seed, table_z, radius=radius, min_height=.004)
    if not region[seed]:
        return np.zeros((0, 3))
    return sub.backproject(region)[0]


def _local_geometry(points, grip_site_xyz):
    """P1 (A3): horizontal extent along the principal axes of the patch's world xy (major >= minor) and the major
    axis yaw in (-pi/2, pi/2], robust top (95th percentile z), the patch point nearest the grip site."""
    xy = points[:, :2] - points[:, :2].mean(0)
    _, axes = np.linalg.eigh(xy.T @ xy)
    extent = np.ptp(xy @ axes, axis=0)
    i = 1 if extent[1] >= extent[0] else 0
    yaw = float(np.arctan2(axes[1, i], axes[0, i]))
    if yaw > np.pi / 2:
        yaw -= np.pi
    elif yaw <= -np.pi / 2:
        yaw += np.pi
    geometry = {
        "horizontal_span_m": [float(extent[i]), float(extent[1 - i])],
        "major_axis_yaw_rad": yaw,
        "top_z_m": float(np.percentile(points[:, 2], 95)),
    }
    if grip_site_xyz is not None:
        grip = np.asarray(grip_site_xyz, dtype=float).reshape(3)
        geometry["nearest_point_to_grip_site_m"] = points[np.argmin(np.linalg.norm(points - grip, axis=1))].tolist()
    geometry.update(samples=len(points), is_visible_patch_only=True)
    return geometry


def _point_p1_fields(frame, u, v, ranged, table_z, grip_site_xyz):
    """P1 (A2, A3): depth_source and local_geometry for an ok point measurement."""
    if ranged is not None:
        native = frame.meta["native"]
        H, W = native["depth"].shape
        source = f"native_{W}x{H}"
        seed_frame = replace(frame, rgb=_NO_RGB, depth=native["depth"], K=native["K"],
                             robot_mask=native["robot_mask"], meta={})
        seed_rc = ranged[2]
    else:
        h, w = frame.depth.shape
        source = f"processed_{w}x{h}"
        seed_frame, seed_rc = frame, (v, u)
    geometry = None
    if table_z is not None:
        points = _visible_patch(seed_frame, seed_rc, float(table_z))
        if len(points):
            geometry = _local_geometry(points, grip_site_xyz)
    return {"depth_source": source, "local_geometry": geometry}


def _crossview(points, view, frames, segmenter=None, query=None):
    others = [v for v in frames if v != view]
    observations = []
    supporting = [view]
    conflicting = []
    for other in others:
        frame = frames[other]
        uv, z = frame.project(points)
        uv -= 0.5  # Frame.project uses edge coordinates; V3 contract uses integer pixel centers.
        h, w = frame.depth.shape
        inside = np.isfinite(uv).all(1) & (z > 0) & (uv >= 0).all(1) & (uv <= [w - 1, h - 1]).all(1)
        cols, rows = np.floor(np.where(inside[:, None], uv, 0) + 0.5).astype(int).T
        observed = frame.depth[rows, cols]
        comparable = inside & np.isfinite(observed) & (observed > 0.02) & (observed < 5.0)
        comparable &= ~frame.robot_mask[rows, cols]
        if "edge_mask" in frame.meta:
            comparable &= ~frame.meta["edge_mask"][rows, cols]
        delta = z - observed
        tolerance = 0.003 + 2.0 * z / min(frame.K[0, 0], frame.K[1, 1])
        agreed = comparable & (np.abs(delta) <= tolerance)
        conflict = comparable & (delta < -tolerance)
        occluded = comparable & (delta > tolerance)
        independent = bool(independent_pair(frames[view], frame))
        obs = {
            "view": other,
            "independent": independent,
            "status": "not_comparable",
            "surface_agreement": int(agreed.sum()),
            "front_conflict": int(conflict.sum()),
            "occluded": int(occluded.sum()),
            "not_comparable": int((~comparable).sum()),
        }
        if conflict.any():
            obs["status"] = "front_conflict"
        elif agreed.any():
            obs["status"] = "surface_agreement"
        elif occluded.any():
            obs["status"] = "occluded"
        if len(points) == 1 and comparable[0]:
            obs.update(
                pixel=uv[0].tolist(),
                projected_depth_m=float(z[0]),
                measured_depth_m=float(observed[0]),
                difference_m=float(delta[0]),
                tolerance_m=float(tolerance[0]),
            )
            if segmenter is not None and query is not None:
                try:
                    dets = segmenter.detect(frame.rgb, query)
                    obs["requested_mask_support"] = any(mask[rows[0], cols[0]].item() for mask, _ in dets)
                except (RuntimeError, ValueError) as exc:
                    obs["mask_error"] = str(exc)[:240]
        if independent and conflict.any():
            conflicting.append(other)
        elif independent and agreed.any():
            supporting.append(other)
        observations.append(obs)

    status = (
        "conflicting" if conflicting else
        "consistent" if len(supporting) > 1 else
        "single_view_unverified"
    )
    return {
        "status": status,
        "supporting_views": supporting,
        "conflicting_views": conflicting,
        "observations": observations,
        "agreement_is_accuracy_certificate": False,
    }


def _normal(points):
    if len(points) < 6:
        return None
    _, s, axes = np.linalg.svd(points - points.mean(0), full_matrices=False)
    if s[1] < 1e-8 or s[2] > 0.2 * s[1]:
        return None
    return {
        "normal_world": axes[-1].tolist(),
        "sign": "unoriented",
        "fit": "measured_points_plane",
        "flatness_ratio": float(s[2] / s[1]),
    }


def _measure_one(request, frames, segmenter, table_z=None, grip_site_xyz=None):
    view, kind, query = (request[k] for k in ("view", "kind", "query"))
    pixel, region = request["pixel"], request["region"]
    frame = frames[view]
    h, w = frame.depth.shape
    scope = np.ones((h, w), bool)
    if region is not None:
        x0, y0 = np.floor(region[:2]).astype(int)
        x1, y1 = np.ceil(region[2:]).astype(int)
        scope[:] = False
        scope[y0:y1, x0:x1] = True
    if pixel is not None:
        u, v = np.floor(np.asarray(pixel) + 0.5).astype(int)
    if kind == "surface" and region is None and pixel is not None:
        scope[:] = False
        scope[max(0, v - 3):v + 4, max(0, u - 3):u + 4] = True

    summaries = []
    selected = scope.copy() if query is None else np.zeros_like(scope)
    matches = 0
    if query is not None:
        if segmenter is None:
            raise MeasurementUnavailable("mask_sensor_unavailable")
        for mask, score in segmenter.detect(frame.rgb, query):
            scoped = mask & scope
            rows, cols = np.nonzero(scoped)
            if len(rows):
                selected |= scoped
                summaries.append(
                    {
                        "bbox_pixels": [int(cols.min()), int(rows.min()), int(cols.max() + 1), int(rows.max() + 1)],
                        "area_pixels": len(rows),
                        "score": float(score),
                        "score_calibrated": False,
                    }
                )
                if kind == "point":
                    matches += int(scoped[v, u])
        if not summaries:
            raise MeasurementUnavailable("requested_mask_unobserved")
    result = {
        "source": "SAM3.1_query_masks" if kind == "segment" else "calibrated_RGBD_on_requested_rays",
        "view": view,
        "query": query,
        "region": region,
        "status": "ok",
        "mask_candidates": summaries,
        "mask_candidate_count": len(summaries),
        "uncertainty_calibrated": False,
        "identity_verified": False,
        "complete_object_extent": False,
    }
    if kind == "segment":
        return result
    if kind == "point":
        if not selected[v, u]:
            raise MeasurementUnavailable("selected_pixel_outside_requested_material")
        depth = float(frame.depth[v, u])
        if not 0.02 < depth < 5.0:
            raise MeasurementUnavailable("selected_pixel_depth_unavailable")
        patch = np.zeros_like(scope)
        patch[max(0, v - 2):v + 3, max(0, u - 2):u + 3] = True
        selected &= patch
        selected &= np.abs(frame.depth - depth) <= 0.003 + 4.0 * depth / frame.K[0, 0]
    points, rc = frame.backproject(selected)
    if not len(points):
        raise MeasurementUnavailable("requested_depth_unobserved")
    depths = frame.depth[rc[:, 0], rc[:, 1]]
    sample = points if len(points) <= 2048 else points[np.linspace(0, len(points) - 1, 2048, dtype=int)]
    result.update(
        observed_samples=len(points),
        local_normal=_normal(sample),
        verified=False,
        depth_range_m=[float(depths.min()), float(depths.max())],
        geometry_is_prediction=False,
        depth_q10_q90_m=np.quantile(depths, [0.1, 0.9]).tolist(),
        action_authorized_by_measurement=False,
    )
    if kind == "point":
        ranged = _native_ranging(frame, u, v)
        if ranged is None:
            ray = np.linalg.solve(frame.K, np.r_[np.asarray(pixel) + 0.5, 1.0])
            point = frame.T_wc[:3, :3] @ (ray * depth) + frame.T_wc[:3, 3]
        else:
            depth, point = ranged[0], ranged[1]
        result.update(
            pixel=pixel,
            point_world_m=point.tolist(),
            depth_m=depth,
            mask_matches_at_pixel=matches if query is not None else None,
            position_source="selected_material_pixel",
            whole_object_centroid_used=False,
            crossview=_crossview(point[None], view, frames, segmenter=segmenter, query=query),
        )
        result.update(_point_p1_fields(frame, u, v, ranged, table_z, grip_site_xyz))
    else:
        result.update(
            visible_bounds_m=[points.min(0).tolist(), points.max(0).tolist()],
            identity_ambiguous=len(summaries) > 1,
            crossview=_crossview(sample, view, frames),
            scope_identity="union_of_requested_visible_masks" if query is not None else "requested_image_region",
        )
    return result


def measure(frames, requests, frame_id, segmenter, *, captured_at_s=None, table_z=None, grip_site_xyz=None,
            compact=True):
    """Return geometric observations. Pass compact=False for full-precision registration."""
    started = monotonic()
    frame_map = frames if isinstance(frames, Mapping) else {f.name: f for f in frames}
    steps = {f.step for f in frame_map.values()}
    results = []
    for request in requests:
        result = {key: request.get(key) for key in ("id", "kind", "view", "frame_id")}
        try:
            if request["frame_id"] != frame_id or len(steps) != 1 or next(iter(steps)) != frame_id:
                raise MeasurementUnavailable("measurement_source_frame_mismatch")
            if request["view"] not in frame_map:
                raise MeasurementUnavailable("measurement_source_view_unavailable")
            result.update(_measure_one(request, frame_map, segmenter, table_z, grip_site_xyz))
        except (MeasurementUnavailable, RuntimeError) as exc:
            result.update(status="unavailable", reason=str(exc)[:240], error_type=type(exc).__name__)
        result.update(captured_at_s=captured_at_s, measured_at_s=monotonic())
        results.append(result)
    available = sum(item["status"] == "ok" for item in results)
    now = monotonic()
    age = None if captured_at_s is None else now - captured_at_s
    for item in results:
        item.update(generated_at_s=item["measured_at_s"], served_at_s=now, age_s=age)
    output = {
        "frame_id": frame_id,
        "captured_at_s": captured_at_s,
        "generated_at_s": now,
        "age_s": age,
        "mode": "on-demand",
        "source": {
            "depth": "calibrated RGB-D",
            "sam": "Sam3Segmenter 3.1",
            "raster": "upright RGB",
            "coordinate_convention": "world metres",
        },
        "status": "ok" if results and available == len(results) else "partial" if available else "unavailable",
        "results": results,
        "elapsed_s": now - started,
        "measurement_is_control_gate": False,
        "unknown_space_is_free": False,
    }
    # P1 (A4): rounded numbers; timestamps to the millisecond
    return _round_p1(output, 4) if compact else output


def material_appearance(frame, pixel):
    """Preserve a small textured patch from an unobscured, depth-consistent measured surface."""
    u, v = np.floor(np.asarray(pixel) + .5).astype(int)
    h, w = frame.depth.shape
    if not 3 <= u < w-3 or not 3 <= v < h-3:
        return None
    roi = np.s_[v-3:v+4, u-3:u+4]
    d = frame.depth[roi]
    held = frame.meta.get("held_mask")
    if (frame.robot_mask[roi].any() or (held is not None and held[roi].any())
            or not np.isfinite(d).all() or np.ptp(d) > .006):
        return None
    rgb = frame.rgb[roi].astype(float)
    dy, dx = np.gradient(rgb.mean(axis=2))
    grad = np.column_stack((dx.ravel(), dy.ravel()))
    if np.linalg.eigvalsh(grad.T @ grad / len(grad))[0] < 32.:
        return None
    return rgb


def _center_rejection(frame, u, v):
    held = frame.meta.get("held_mask")
    if held is not None and held[v, u]:
        return "selected_pixel_held_occluded"
    if frame.robot_mask[v, u]:
        return "selected_pixel_robot_occluded"
    if not .02 < frame.depth[v, u] < 5.:
        return "selected_pixel_depth_unavailable"


def _surface_tolerance(frame, depth):
    return .003 + 4 * depth / frame.K[0, 0]


def _point_rejection(frame, request, item):
    u, v = np.floor(np.asarray(request["pixel"]) + .5).astype(int)
    reason = _center_rejection(frame, u, v)
    if reason is not None:
        return reason
    if item["status"] != "ok":
        return item["reason"]
    if item["crossview"]["status"] == "conflicting":
        return "crossview_conflicting"
    if item["observed_samples"] < 4:
        return "insufficient_local_surface_samples"
    # Native point fitting counts all measured rays in the patch. Count support
    # on the scene side of the silhouette as well, so an arm edge cannot supply it.
    h, w = frame.depth.shape
    x0, y0, x1, y1 = max(u - 2, 0), max(v - 2, 0), min(u + 3, w), min(v + 3, h)
    if request["region"] is not None:
        rx0, ry0 = np.floor(request["region"][:2]).astype(int)
        rx1, ry1 = np.ceil(request["region"][2:]).astype(int)
        x0, y0, x1, y1 = max(x0, rx0), max(y0, ry0), min(x1, rx1), min(y1, ry1)
    patch = np.s_[y0:y1, x0:x1]
    depths = frame.depth[patch]
    center = frame.depth[v, u]
    scene = ((depths > .02) & (depths < 5.) &
             (np.abs(depths - center) <= _surface_tolerance(frame, center)) & ~frame.robot_mask[patch])
    held = frame.meta.get("held_mask")
    if held is not None:
        scene &= ~held[patch]
    if np.count_nonzero(scene) < 4:
        return "insufficient_local_scene_samples"


def _point_result(frames, frame, request, item, frame_id, segmenter, captured, **kwargs):
    reason = _point_rejection(frame, request, item)
    if reason is None:
        return item
    pixel = request["pixel"]
    failure = {"id": item["id"], "frame_id": frame_id, "kind": "point", "view": request["view"],
               "query": request["query"], "pixel": pixel, "status": "unavailable", "reason": reason}
    if "crossview" in item:
        failure["crossview"] = item["crossview"]
    if "observed_samples" in item:
        failure["observed_samples"] = item["observed_samples"]
    # Never relocate a valid conflicting direct observation, a held-object
    # selection, or a query tied to a particular material mask.
    u, v = np.floor(np.asarray(pixel) + .5).astype(int)
    h, w = frame.depth.shape
    xs = range(max(u - 2, 0), min(u + 3, w))
    ys = range(max(v - 2, 0), min(v + 3, h))
    clipped_support = (reason in ("insufficient_local_surface_samples", "insufficient_local_scene_samples")
                       and frame.robot_mask[ys.start:ys.stop, xs.start:xs.stop].any())
    if request["query"] is not None or not (
            clipped_support or reason in ("selected_pixel_robot_occluded", "selected_pixel_depth_unavailable")):
        return failure
    region = request["region"]
    center = frame.depth[v, u]
    tolerance = _surface_tolerance(frame, center) if clipped_support else None
    candidates = sorted(((x, y) for y in ys for x in xs if (x, y) != (u, v)),
                        key=lambda xy: ((xy[0] - pixel[0])**2 + (xy[1] - pixel[1])**2, xy[1], xy[0]))
    for x, y in candidates:
        if region is not None and not (region[0] <= x < region[2] and region[1] <= y < region[3]):
            continue
        if _center_rejection(frame, x, y):
            continue
        if tolerance is not None and abs(frame.depth[y, x] - center) > tolerance:
            continue
        alt = dict(request, pixel=[x, y])
        result = measure(frames, [alt], frame_id, segmenter, compact=False, captured_at_s=captured, **kwargs)["results"][0]
        if _point_rejection(frame, alt, result) is None:
            return dict(result, pixel_adjusted_from=pixel)
    failure["neighborhood"] = "no_eligible_scene_pixel_in_5x5"
    return failure


def measure_and_register(frames, requests, frame_id, segmenter, active_anchors, *, captured_at_s=None,
                         table_z=None, grip_site_xyz=None):
    """Refresh referenced ids at full precision. Inspect-only evidence cannot grant motion authority."""
    started = monotonic()
    kwargs = dict(table_z=table_z, grip_site_xyz=grip_site_xyz)
    result = measure(frames, requests, frame_id, segmenter, compact=False, captured_at_s=captured_at_s, **kwargs)
    for index, (request, item) in enumerate(zip(requests, result["results"])):
        ident = request["id"]
        active_anchors.pop(ident, None)
        if request.get("read_only"):
            item["read_only"] = True
            continue
        if request["kind"] != "point":
            continue
        frame = frames.get(request["view"])
        if frame is None or item.get("reason") == "measurement_source_frame_mismatch":
            continue
        item = _point_result(frames, frame, request, item, frame_id, segmenter, captured_at_s, **kwargs)
        if item["status"] == "ok":
            active_anchors[ident] = {"xyz_m": item["point_world_m"], "frame_id": frame_id,
                                     "view": request["view"], "pixel": item["pixel"],
                                     "spatial_kind": "MATERIAL_POINT", "query": request.get("query")}
            rgb = material_appearance(frame, item["pixel"])
            if rgb is not None:
                active_anchors[ident]["appearance"] = dict(camera=frame.name, pose=frame.T_wc.copy(), rgb=rgb)
        result["results"][index] = item
    now = monotonic()
    available = sum(item["status"] == "ok" for item in result["results"])
    age = None if captured_at_s is None else now - captured_at_s
    for item in result["results"]:
        item.setdefault("measured_at_s", now)
        item.update(captured_at_s=captured_at_s, generated_at_s=item["measured_at_s"], served_at_s=now, age_s=age)
    result.update(status="ok" if available and available == len(requests) else "partial" if available else "unavailable",
                  generated_at_s=now, elapsed_s=now - started, age_s=age)
    return result
