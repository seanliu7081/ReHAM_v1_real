"""Physical observation window shared by both drives, independent of the model budget."""
from dataclasses import dataclass
import math

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from reham.geometry import mat_to_quat_wxyz
from reham.world.scene import voxel_down

@dataclass(frozen=True)
class FinishReviewParams:
    """Parameters for `finish_review` (P2: whole-object held height, clear-view retract before the settle review,
    structured finish checklist, lift clearance for lifted / held end states). Analysis: analysis/reham_p1p2_20261211
    (premature finishes of the T1 full run; Stage-1 verification fixes B2-B4 in stage1/verify/VERIFY.md)."""
    lift_clear_m: float = 0.12          # protocol guidance: a lifted object's whole lowest point above its support
    cluster_link_m: float = 0.012       # whole-object RGB-D cluster: linking distance (pad component: 8 mm)
    cluster_seed_margin_m: float = 0.012  # ... and seed margin around the pads (pad component: 8 mm)
    retract_m: float = 0.11             # clear-view rise of an open hand on a tentative finish (straight up)
    retract_low_m: float = 0.20         # the hand counts as low below this grip-site height above the visual table
    retract_near_m: float = 0.06        # ... and as near when observed non-robot surface is this close to the fingers
    retract_open_min_m: float = 0.075   # rise only with the fingers at least this open (nothing wedged between them)
    retract_steps_left: int = 90        # rise only when this many steps remain beyond the settle hold (Stage-1b
                                        # verification P2-2: the live rise took 65 steps; 60 could cut the hold)
    slab_margin_m: float = 0.004        # no rise while observed surface lies between the open pads: the slab between
    slab_face_inset_m: float = 0.003    # the pads' inner faces (inset), widened by the margin across and along the
    slab_min_points: int = 5            # pads, holding at least this many 4 mm voxels (a wedged object would rise)
    closed_empty_gap_m: float = 0.002   # held_object_lowest only for a real hold: fingers stopped above v8's shut gap


REVIEW = FinishReviewParams()


def _round(x, places):
    return round(float(x), places) + 0.


class ReviewMotion:
    """Calibrated visibility, safe clearance and checked hold of a tentative finish."""

    @staticmethod
    def _support_planes(points, not_table, hand):
        """Identify broad connected horizontal surfaces below the hand in the full fused view."""
        support = np.zeros(len(points), bool)
        indices = np.flatnonzero(not_table & (points[:, 2] < hand[2] - 0.006))
        if len(indices) < 600:
            return support
        indices = indices[np.argsort(points[indices, 2])]
        z = points[indices, 2]
        band = 0.006
        heights = np.arange(np.floor(z[0] / band), np.ceil(z[-1] / band) + 1) * band
        left, right = np.searchsorted(z, heights - band), np.searchsorted(z, heights + band, side="right")
        counts = right - left
        peaks = np.flatnonzero((counts >= 600) & (counts == ndimage.maximum_filter1d(counts, 3)))
        for k in peaks:
            z_plane = float(np.median(z[left[k]:right[k]]))
            if z_plane >= hand[2] - 0.012:
                continue
            lo = np.searchsorted(z, z_plane - band)
            hi = np.searchsorted(z, z_plane + band, side="right")
            coplanar = points[indices[lo:hi], :2]
            if len(coplanar) < 600 or np.ptp(coplanar, axis=0).max() < 0.35:
                continue
            # Two remote objects at the same height do not make one support plane.
            pitch = 0.012
            cells = np.floor(coplanar / pitch).astype(int)
            origin = cells.min(0) - 1
            cells -= origin
            raster = np.zeros(cells.max(0) + 2, bool)
            raster[tuple(cells.T)] = True
            neighbors = np.ones((3, 3), bool)
            components, _ = ndimage.label(ndimage.binary_dilation(raster, structure=neighbors), structure=neighbors)
            labels = components[tuple(cells.T)]
            enough = np.bincount(labels) >= 600
            far = np.linalg.norm(coplanar - hand[:2], axis=1) >= 0.18
            enough &= np.bincount(labels[far], minlength=len(enough)) >= 200
            for label in np.flatnonzero(enough):
                if np.ptp(coplanar[labels == label], axis=0).max() < 0.35:
                    continue
                sheet = components == label
                slab_idx = np.flatnonzero(not_table & (abs(points[:, 2] - z_plane) <= 0.007))
                slab_xy = np.floor(points[slab_idx, :2] / pitch).astype(int) - origin
                inside = np.all((slab_xy >= 0) & (slab_xy < sheet.shape), axis=1)
                support[slab_idx[inside]] |= sheet[tuple(slab_xy[inside].T)]
        return support

    def wait_checks(self, predicted):
        """Check the held world command against the measured static map and wrist."""
        from .finger import encoder_slides
        rb = self.rb
        q = rb.q()
        ck = self._contact_checker()
        exclude = (self.h.held,) if self.h.held is not None else ()
        finger = encoder_slides(q)
        gate = rb.step_gate
        if gate.wait_baseline is None:
            measured = self._contact_clearances(ck, exclude, q[:7], finger)
            gate.wait_baseline = measured, measured
        initial, previous = gate.wait_baseline

        def clearance(q_arm, finger):
            current = self._contact_clearances(ck, exclude, q_arm, finger)
            hit = self._contact_obstacle(ck, exclude, current, initial, previous, rb.eef_pose()[1])
            return (("obstacle_clearance", hit) if hit else None), current

        pre, _ = clearance(predicted, finger)
        if pre:
            return pre, None
        force = rb.wrench()[0]
        def post():
            # Passive self clearance has already passed the common measured gate.
            q_now = rb.q()
            aperture = encoder_slides(q_now)
            hit, measured = clearance(q_now[:7], aperture)
            gate.wait_baseline = initial, measured
            if hit:
                return hit
            jump = np.linalg.norm(rb.wrench()[0] - force)
            if jump > 25.:
                return "wrist_force_jump", {"delta_force_N": float(jump)}
            # Thin-object readings are consumed once by the review hold itself.
            reviewing = getattr(rb, "_active_admission", None) or {}
            if reviewing.get("phase") == "review_hold" and getattr(self, "_thin_attached", False):
                return None
            if self.gap_floor is not None:
                if reason := self._gap_event(rb.finger_opening()):
                    return reason, {}
        return None, post

    def held_heights(self):
        """P1 finish_settle_review (spec B3): grip-site height and the lowest point of the measured RGB-D cluster between
        the pads (_pad_component on the current frames, at the current pose and opening) above the harness's visual
        table estimate. Run-time signals only."""
        R, p = self.rb.eef_pose()
        table_z = float(self.h.visual_table_z)
        pts = self._pad_component(R, p, self.rb.finger_opening()) if self.frames else np.empty((0, 3))
        return {"grip_site": _round(p[2] - table_z, 3),
                "lowest_point_between_pads": _round(pts[:, 2].min() - table_z, 3) if len(pts) else None}

    # ------------------------------------------------- v9 P2 finish_review
    def held_object_lowest(self):
        """P2: the lowest measured point of the whole held object above the visual table estimate: the attached payload
        model at the current pose together with the RGB-D cluster connected to the pads, grown with P2's wider link
        and seed margin (a part the fingers hide from one camera, or a body below a handle, stays connected). Only
        run-time signals (encoders, calibrated RGB-D, the harness's own robot mask). None when neither has points.
        The underside of a hanging object is mostly hidden from the cameras, so the true lowest point can be lower."""
        P = REVIEW
        R, p = self.rb.eef_pose()
        lows = []
        att = self.h.checker.attached
        if att is not None and len(att.pts_site):
            lows.append(float((p + att.pts_site @ R.T)[:, 2].min()))
        if self.frames:
            pts = self._pad_component(R, p, self.rb.finger_opening(), link=P.cluster_link_m,
                                      seed_margin=P.cluster_seed_margin_m)
            if len(pts):
                lows.append(float(pts[:, 2].min()))
        return _round(min(lows) - float(self.h.visual_table_z), 3) if lows else None

    def holds_object(self):
        """P2: a closed hand that holds something: an attached payload, a certified thin hold (F4), or fingers stopped
        above v8's shut gap (not back at the closed stop, as after grip_lost or an empty close)."""
        if self.h.held is not None or self.rb.finger_opening() > REVIEW.closed_empty_gap_m:
            return True
        run = getattr(self, "_thin_run", None)
        return bool(getattr(self, "_thin_attached", False)) or (run is not None and bool(run.certified))

    def settle_hold(self, steps):
        """P2 (Stage-1b verification P2-3): the finish settle hold, one latched step at a time (rb.step_hold(1) n times
        drives the same latched target as rb.step_hold(n)), with each finger reading, the last being the post-hold
        reading, fed to F4's thin release rule as _gap_event feeds contact steps. A certified thin hold that slips during
        the hold is released (detached) before the settled review, so held_object_lowest cannot report a lost object
        at the hand. Encoder readings only. Returns (steps held, None or the release: measured gap and hold step)."""
        rb, held, lost = self.rb, 0, None
        for _ in range(max(0, int(steps))):
            if not rb.step_hold(1):
                break
            held += 1
            if (lost is None and self.gap_floor is not None
                    and getattr(self, "_thin_attached", False)):
                gap = rb.finger_opening()
                if self._thin_release_read(gap, during="finish_settle_hold"):
                    self._detach()
                    lost = {"measured_gap_mm": round(1e3 * gap, 2), "hold_step": held}
        return held, lost

    def _pad_slab_points(self, R, p, opening):
        """P2 (Stage-1 verification B3): observed surface inside the slab between the open pads: the space between
        the pads' inner faces (inset by slab_face_inset_m) over the pads' extent across and along the hand, widened by
        slab_margin_m. Calibrated RGB-D without the harness's robot mask, the table plane and broad support planes (the
        filters of _pad_component). Rising with the hand open would drag an object wedged there."""
        P = REVIEW
        if not self.frames:
            return np.empty((0, 3))
        geom = self.h.gripper_geom
        pts = voxel_down(np.concatenate([fr.backproject(~fr.robot_mask, 2)[0] for fr in self.frames]), 0.004)
        if len(pts) == 0:
            return np.empty((0, 3))
        txy = getattr(self.h, "table_xy", None)
        if txy is None:
            txy = (-np.inf, np.inf, -np.inf, np.inf)
        vtz = self.h.visual_table_z
        not_table = ~((pts[:, 0] >= txy[0] - 0.02) & (pts[:, 0] <= txy[1] + 0.02) & (pts[:, 1] >= txy[2] - 0.02)
                      & (pts[:, 1] <= txy[3] + 0.02) & (pts[:, 2] <= vtz + 0.006))
        keep = not_table & ~self._support_planes(pts, not_table, p) & (self.h.scene.plane_distance(pts) > 0.005)
        local = (pts - p) @ R
        inside = (keep
                  & (np.abs(local[:, 0]) <= 0.5 * opening - P.slab_face_inset_m)
                  & (np.abs(local[:, 1]) <= geom["pad_y"] + P.slab_margin_m)
                  & (local[:, 2] >= geom["pad_z"][0] - P.slab_margin_m)
                  & (local[:, 2] <= geom["pad_z"][1] + P.slab_margin_m))
        return pts[inside]

    def _hand_scene_distance(self, R, p):
        """P2: distance from the grip site and the fingertips to the nearest observed surface that is not the robot
        (harness robot mask) and not the table plane, in the current views; inf when there is none."""
        if not self.frames:
            return float("inf")
        pts = voxel_down(np.concatenate([fr.backproject(~fr.robot_mask, 2)[0] for fr in self.frames]), 0.004)
        if len(pts):
            pts = pts[self.h.scene.plane_distance(pts) > 0.005]
        if not len(pts):
            return float("inf")
        geom, opening = self.h.gripper_geom, self.rb.finger_opening()
        tip = float(geom["pad_z"][1])
        refs = np.array([p, p + tip * R[:, 2], p + tip * R[:, 2] + 0.5 * opening * R[:, 0],
                         p + tip * R[:, 2] - 0.5 * opening * R[:, 0]])
        return float(cKDTree(pts).query(refs)[0].min())

    def clear_view_retract(self, steps_left, release_settled=True):
        """P2: on a tentative finish with the gripper open and empty, raise the hand straight up by retract_m when it is
        low (grip site below retract_low_m above the table) or near observed surfaces (retract_near_m), so the settle
        review sees the scene clear of the hand and the hand clear of what it released. One contact move_relative with
        the current orientation held fixed: the contact guards bound
        it (joint limits, reach, arm/palm obstacles, self-collision, force jump). None when the hand is not open and
        empty or is already high and clear; {"skipped": why} when it stays because rising could drag a released object
        (the release did not settle, the fingers are not fully open, observed surface lies between the open pads) or
        the step budget is short; else rise_m, steps and the contact result. Every decision is logged."""
        P = REVIEW
        if self.gripper_command != "open" or self.h.held is not None:
            self.h.log("v9_p2_clear_view_retract", skipped="not_open_empty", gripper=self.gripper_command,
                       holding=self.h.held is not None)
            return None
        R, p = self.rb.eef_pose()
        height = float(p[2] - self.h.visual_table_z)
        distance = self._hand_scene_distance(R, p)
        if height >= P.retract_low_m and distance >= P.retract_near_m:
            self.h.log("v9_p2_clear_view_retract", skipped="high_clear", height_m=round(height, 4),
                       surface_distance_m=round(distance, 4))
            return None
        opening = self.rb.finger_opening()
        dt = self.rb.dt_s if hasattr(self.rb, "dt_s") else self.control_period_s
        # The clearance reserve and the review hold denote physical time.
        reserve = math.ceil((2. + P.retract_steps_left / 15.) / dt - 1.e-9)
        release_settled = release_settled and not self.release_machine.unconfirmed
        slab = None
        if release_settled and opening >= P.retract_open_min_m:
            slab = len(self._pad_slab_points(R, p, opening))
        why = ("release_unsettled" if not release_settled
               else "fingers_not_open" if opening < P.retract_open_min_m
               else "object_between_pads" if slab >= P.slab_min_points
               else "step_budget" if steps_left < reserve else None)
        if why is not None:
            self.h.log("v9_p2_clear_view_retract", skipped=why, height_m=round(height, 4),
                       surface_distance_m=round(distance, 4), slab_points=slab)
            return {"skipped": why}
        start = self.rb.steps
        self.h.log("v9_p2_retract_start", height_m=round(height, 4), surface_distance_m=round(distance, 4),
                   requested_m=P.retract_m, slab_points=slab)
        hand_q = mat_to_quat_wxyz(R @ self.bridge.hand_to_site.T)    # the bridge's site_rotation, inverted
        candidate = {"skill": "move_relative", "profile": "contact", "gripper": "keep",
                     "xyz_m": [0.0, 0.0, P.retract_m], "quaternion_wxyz": [float(x) for x in hand_q]}
        self._review_retract = True
        try:
            ok, reason, _ = self._contact(candidate, R, p + np.array([0.0, 0.0, P.retract_m]), None)
        finally:
            self._review_retract = False
        self._standoff_relay = None  # the hand left any certified standoff
        rise = float(self.rb.eef_pose()[1][2] - p[2])
        out = {"rise_m": _round(rise, 3), "steps": int(self.rb.steps - start), "result": reason}
        self.h.log("v9_p2_clear_view_retract", **out, ok=bool(ok), height_m=round(height, 4),
                   surface_distance_m=round(distance, 4))
        return out
