"""Compact fingerprints of the effective physical calibration at session start."""
from hashlib import sha256

import numpy as np

from .policy import fingerprint


def _compact(value):
    """Preserve array rank, precision and sample order, without logging raw meshes."""
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "biuf":
            raise TypeError(f"expected a numeric calibration array, got {value.dtype}")
        data = np.ascontiguousarray(value, dtype=value.dtype.newbyteorder("<"))
        return dict(shape=value.shape, dtype=data.dtype.str, sha256=sha256(data).hexdigest())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: _compact(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_compact(v) for v in value]
    return value


def _samples(points):
    return {key: getattr(points, key) for key in ("local", "radius", "group", "body")
            if hasattr(points, key)}


def session_geometry(session, frames):
    """Hash only calibration declared by each component, never its transient state."""
    h, protocol = session.h, session.protocol
    calibration = protocol.calibration
    model = h.rm
    sections = dict(joint_limits=model.limits, gripper=getattr(h, "gripper_geom", None))
    if hasattr(model, "points"):
        sections["collision"] = _samples(model.points)
    contact = getattr(session.motion, "_contact_model", None)
    if contact is not None:
        sections["contact_collision"] = _samples(contact.points)
    for key, component in (("model", model), ("controller", getattr(h, "cm", None)), ("drive", h.rb)):
        declare = getattr(component, "calibration_values", None)
        if declare is not None:
            sections[key] = declare()
    return dict(protocol.metadata(frames), tracking_views=calibration.tracking_views,
                sensors=dict(calibration.views), dt_s=float(calibration.dt_s),
                driver_dt_s=float(h.rb.dt_s), world_dt_s=float(session.world.dt_s),
                components_sha256={key: fingerprint(_compact(value)) for key, value in sections.items()})
