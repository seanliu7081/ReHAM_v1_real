"""Exact voxel distances for any scene implementing the SceneMap obstacle contract."""
from collections import deque
from functools import lru_cache
import warnings
import threading

import numpy as np
import torch


class DeviceESDF:
    """Gather the native exact EDT by voxel; Checker still refines close samples with its exact NearField."""

    def __init__(self, device, gpu_transform=True):
        self.device = torch.device(device)
        self.gpu_transform = gpu_transform
        self.recent = deque(maxlen=4)
        self.lock = threading.RLock()

    def field(self, scene, exclude, include_unknown):
        with self.lock:
            field = self._field(scene, exclude, include_unknown)
            ready = getattr(field, "_edt_ready", None)
            if ready is not None:
                stream = torch.cuda.current_stream(self.device)
                if stream != ready[0]:
                    stream.wait_event(ready[1])
                    field.record_stream(stream)
            return field

    def _field(self, scene, exclude, include_unknown):
        # SceneMap._touch clears both the native and device entries together, including
        # after the temporary target labelling used inside V3Motion._transit.
        key = ("turbo_device_esdf", self.device, tuple(sorted(exclude)), bool(include_unknown))
        if key not in scene._cache:
            occupied = scene.obstacles(exclude, include_unknown)
            # V3 temporarily changes target labels, then restores them. Even a
            # no-op carve bumps the map version. Reuse only bit-identical solids;
            # holding a bounded set avoids paying another exact EDT in that case.
            for res, mask, device_field in self.recent:
                if res == scene.res and np.array_equal(mask, occupied):
                    break
            else:
                if self.gpu_transform and self.device.type == "cuda":
                    from traceplan.gpu_edt import edt_tensor
                    mask = torch.as_tensor(occupied, device=self.device)
                    device_field = edt_tensor(mask, scene.res, empty=not occupied.any())
                    stream = torch.cuda.current_stream(self.device)
                    device_field._edt_ready = (stream, stream.record_event())
                else:
                    device_field = torch.as_tensor(scene.esdf_from(occupied), device=self.device)
                self.recent.appendleft((scene.res, occupied, device_field))
            scene._cache[key] = device_field
        return scene._cache[key]

    def lookup(self, scene, pts, exclude, include_unknown):
        field = self.field(scene, exclude, include_unknown)
        shape = pts.shape[:-1]
        points = pts.reshape(-1, 3)
        # Use the native double-precision floor on the CPU inputs. This preserves
        # the choice of voxel even for coordinates one ULP from a grid boundary.
        idx = scene.index(points)
        inside = scene.inside(idx)
        out = np.zeros(len(points), dtype=np.float32)
        if inside.any():
            ix, iy, iz = idx[inside].T
            stride_y, stride_z = scene.shape[1:]
            linear = (ix * stride_y + iy) * stride_z + iz
            ids = torch.as_tensor(linear, device=self.device)
            # The subtraction deliberately uses the same float32 rounding as the
            # native bound. Interpolation across a wall could raise that bound.
            out[inside] = field.reshape(-1).index_select(0, ids).cpu().numpy() - scene.res
        out[(~inside) & (points[:, 2] >= scene.hi[2])] = 1.
        return out.reshape(shape)


@lru_cache(maxsize=1)
def near_backend():
    """Numba is optional. A broken optional compiler must not disable the EDT."""
    try:
        from .gpu_near import GPUNearField
    except (ImportError, AttributeError) as error:
        warnings.warn(f"CUDA near-field unavailable ({error}). Using the reference near-field.",
                      RuntimeWarning, stacklevel=2)
        return None
    return GPUNearField


def accelerate_geometry(checker, device):
    """Attach only numerical scene queries. Planner order and robot callbacks stay intact."""
    device = torch.device(device)
    if device.type != "cuda":
        return False
    scene, near = checker.scene, checker.near
    if scene.device_esdf is None or scene.device_esdf.device != device:
        scene.device_esdf = DeviceESDF(device)
    backend = near_backend()
    if backend is None:
        return False
    if getattr(near, "gpu", None) is None or near.gpu.device != device:
        near.gpu = backend(device)
    return True
