"""Visibility priors and object shadows on the common occupancy grid."""
import numpy as np
from scipy import ndimage

OFF_TABLE_HEIGHT = .02
FREE_RAY_HEIGHT = .15
MOUNT_RADIUS = .40
UNKNOWN, FREE, OCC = -1, 0, 1
HIGH_DZ = 0.25                          # OCC this far above the table protects a column anywhere
TABLE_MARGIN = 0.03                     # a column is off-table this far outside table_xy
BUFFER = 0.10                           # the prior keeps this horizontal distance from protected columns


def offtable_protected(occ, free, zc, table_z, base_dist):
    """Off-table columns: (nx, ny) bool, True where the column protects the out-of-view prior.

    occ, free: (nx, ny, nz) bool; zc: (nz,) voxel-centre heights; base_dist: (nx, ny) horizontal distance of each
    column centre from the robot base axis (np.inf disables the mount exemption)."""
    tall = occ[:, :, zc > table_z + OFF_TABLE_HEIGHT].any(axis=2)
    crossed = free[:, :, zc > table_z + FREE_RAY_HEIGHT].any(axis=2)
    return tall | (occ.any(axis=2) & ~crossed & (base_dist > MOUNT_RADIUS))


def protected_columns(occ, free, zc, xy, table_z, table_xy, base_xy):
    """(nx, ny) bool: the columns the out-of-view prior keeps BUFFER away from, around measured obstructions. xy: (nx, ny, 2) column centres; base_xy: (2,) or None."""
    protected = occ[:, :, zc > table_z + HIGH_DZ].any(axis=2)
    if table_xy is None:
        return protected
    xmin, xmax, ymin, ymax = table_xy
    x, y = xy[..., 0], xy[..., 1]
    off_table = ((x < xmin - TABLE_MARGIN) | (x > xmax + TABLE_MARGIN)
                 | (y < ymin - TABLE_MARGIN) | (y > ymax + TABLE_MARGIN))
    if base_xy is None:
        base_dist = np.full(x.shape, np.inf)
    else:
        base_dist = np.sqrt((x - base_xy[0]) ** 2 + (y - base_xy[1]) ** 2)
    return protected | (off_table & offtable_protected(occ, free, zc, table_z, base_dist))


def object_shadow(state, label):
    """Per voxel, the label of the object hiding it from above, 0 if none: SceneMap.finalize's shadow rule (an UNKNOWN
    voxel below a labelled OCC voxel of its column, with no FREE or unlabelled OCC voxel between them)."""
    shadow = np.zeros(state.shape, label.dtype)
    cur = np.zeros(state.shape[:2], label.dtype)
    for k in range(state.shape[2] - 1, -1, -1):
        s, lab = state[:, :, k], label[:, :, k]
        cur = np.where((s == OCC) & (lab > 0), lab, cur)
        cur = np.where((s == FREE) | ((s == OCC) & (lab == 0)), 0, cur)
        shadow[:, :, k] = np.where(s == UNKNOWN, cur, 0)
    return shadow


def out_of_view_prior(state, label, unknown, seen, seen_clear, zc, xy, table_z, table_xy, base_xy, z_min, res):
    """A reversible prior for high, unseen space beyond unoccluded image rays.

    A column with a nearby obstruction, or a labelled occluder over a voxel,
    invalidates the prior. A subsequent view can always replace it.
    """
    occ = state == OCC
    protected = protected_columns(occ, state == FREE, zc, xy, table_z, table_xy, base_xy)
    far = ~protected
    if protected.any():
        far = ndimage.distance_transform_edt(~protected, sampling=res) > BUFFER + 1e-9
    no_shadow = (object_shadow(state, label) == 0) if (label > 0).any() else True
    unseen = (~seen | ~seen_clear) & no_shadow
    return unknown & unseen & far[..., None] & (zc >= z_min)
