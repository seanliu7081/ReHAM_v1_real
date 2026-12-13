"""Compile ranked world goals into joint postures, approach windows and a checked handoff."""
from contextlib import contextmanager
from dataclasses import replace
from time import perf_counter

import numpy as np

from reham.geometry import rot_err
from reham.world.scene import ObjectModel, OCC, UNKNOWN
from traceplan.contract import EndCandidate
from traceplan.diagnose import auto_standoff

from .handoff import Handoff
from .steps import acknowledged_steps
from .targets import envelope, measured_entry, resolve_target, standoff_grid, standoff_intervals
from .trace import JOINT_SLACK, unique_goals


PIN_KEYS = ("pin", "pinned_joint", "pinned_limit", "pinned_margin_rad", "pin_escape", "joint",
            "pinned_start", "start_margin_rad", "pin_reason")


@contextmanager
def contact_target(h, name, points):
    """Scope the terminal finger exemption to just the observed target material."""
    if not len(points):
        yield None
        return
    scene = h.scene
    oid = 2
    while oid in h.objects:
        oid += 1
    obj = ObjectModel(oid, name, name, "target", float(points[:, 2].min()), voxel_labels=True)
    obj.set_points(points)
    labels, shadow = scene.label.copy(), scene.shadow.copy()
    previous = h.id_map.get(name)
    h.objects[oid], h.id_map[name] = obj, oid
    try:
        scene.propagate_label(obj, radius_vox=1)
        solid = (scene.state == OCC) | scene.inferred
        within = np.zeros(scene.shape, bool)
        within[solid] = obj.inside(scene.centers[solid.ravel()], tol=.01)
        # Never clobber an independent observed obstacle's label.
        within &= (labels == 0) | (labels == obj.oid)
        scene.label[within] = obj.oid
        below = np.zeros(scene.shape[:2], bool)
        for k in reversed(range(scene.shape[2])):
            unknown = scene.state[:, :, k] == UNKNOWN
            below = within[:, :, k] | (below & unknown)
            scene.shadow[:, :, k][below & unknown] = obj.oid
        scene.label[scene.inferred & (scene.shadow == obj.oid)] = obj.oid
        scene.label[labels != 0] = labels[labels != 0]
        scene.shadow[shadow != 0] = shadow[shadow != 0]
        scene._touch()
        yield name
    finally:
        h.objects.pop(oid, None)
        if previous is None:
            h.id_map.pop(name, None)
        else:
            h.id_map[name] = previous
        # Observations during a timed flight can add *new* labels. Roll
        # back only the temporary object and its shadow in the same map.
        for field, prior in ((scene.label, labels), (scene.shadow, shadow)):
            mask = field == oid
            field[mask] = prior[mask]
        scene._touch()


def postures(model, R, p, start, finger, deadline=None):
    """Prefer the native nearest safe solution and its most separated alternative."""
    limits = model.limits[:7]
    best = None
    margin = None
    options = {} if deadline is None else {"deadline": deadline}
    for n in (12, 32):
        solutions = model.solve_ik(R, p, start, n_random=n, finger=finger, **options)
        if not len(solutions):
            continue
        slack = np.minimum(solutions - limits[:, 0], limits[:, 1] - solutions).min(1)
        if margin is None or slack.max() > margin:
            margin, best = float(slack.max()), solutions[int(np.argmax(slack))]
        safe = solutions[slack >= JOINT_SLACK]
        if len(safe):
            seeds = [safe[0]]
            if len(safe) > 1:
                seeds.append(safe[np.argmax(np.linalg.norm(safe - safe[0], axis=1))])
            return seeds, margin, True
    return ([] if best is None else [best]), margin, False


def slide_layers(motion, successor, R, p, entity, snap):
    """Preferred contact window, hard envelope, then the unused fallback positions."""
    if successor is None:
        return (), (), (0., (0., .030))
    if successor.get("_local_standoff_recert"):
        return (0.,), (), ()
    grid = standoff_grid(auto_standoff(R[:,2], entity, snap, motion.trace_ladder))
    tried = set()
    slides = [[], [], []]
    for level, preferred in enumerate((True, False)):
        ranges = [standoff_intervals(motion, c, R, p, preferred=preferred) for c in successor["candidates"]]
        for s in grid:
            if s not in tried and any(r and r[0] <= s <= r[1] for r in ranges):
                slides[level].append((s, s) if s else 0.)
                tried.add(s)
    slides[2] = [(s, s) if s else 0. for s in grid if s not in tried]
    return slides


def flip_fallback(held, command, safe):
    """Only an empty open hand without a safe upright posture may flip its wrist."""
    return held is None and command == "open" and not safe


def compile_ends(motion, goals, successor, q, finger, entity):
    h = motion.h
    local = bool(successor and successor.get("_local_standoff_recert"))
    snap = h.tm._snapshot("v3_transit") if successor is not None and not local else None
    # All requested orientations precede any symmetric wrist fallback.
    layers, flips = [[] for _ in range(6)], []
    deadline = perf_counter() + h.tm.remaining_ms() / 1000. if hasattr(h.tm, "remaining_ms") else None
    for index, R, p in unique_goals(goals):
        original = None
        for flipped in (False, True):
            if flipped:
                R = R @ np.diag([-1., -1., 1.])
            if deadline is not None and perf_counter() >= deadline:
                raise motion.transit_failure("certificate_deadline", require_reobserve=True)
            seeds, margin, safe = postures(h.rm, R, p, q[:7], finger, deadline)
            if flipped:
                flips.append(dict(candidate=index, original_ik_margin_rad=original, R=R,
                                  flipped_ik_margin_rad=margin, flipped_safe_ik=safe, flipped_ik=bool(seeds)))
            offsets = slide_layers(motion, successor, R, p, entity, snap)
            for rank, slides in enumerate(offsets):
                for seed in seeds or [None]:
                    for s in slides:
                        end = EndCandidate(R, p, q=seed, approach=R[:,2], standoff=s, entity=entity)
                        end.v3_index = index
                        layers[rank + 3*int(flipped)].append(end)
            if flipped or local or not flip_fallback(h.held, motion.gripper_command, safe):
                break
            original = margin
    for offer in flips:
        offer["upright_ends_before"] = sum(map(len, layers[:3]))
    return [layer for layer in layers if layer], flips


class TransitPolicy:
    """Shared world-goal planner. Robot-specific evidence and errors are inputs."""

    def _transit_grip(self, robot):
        gap = robot.finger_opening()
        if reason := self._gap_event(gap):
            raise self.transit_failure(reason, measured_gap_mm=1000. * gap)
        return False

    def _stabilize_grip(self):
        if self.gripper_command != "close" or self.h.held is not None or self.rb.finger_opening() <= .002:
            return None
        R, p = self.rb.eef_pose()
        for _ in range(4):
            if len(self.gaps) == 5 and min(self.gaps) > .002 and np.ptp(self.gaps) <= self.gap_tolerance_m:
                return None
            result = self._contact({"skill": "wait", "max_steps": 5}, R, p, self.grasp_name)
            if not result[0]:
                return result
        if not self.gaps or (min(self.gaps) > .002 and np.ptp(self.gaps) > self.gap_tolerance_m):
            return False, "gripper_unsettled", {"range_mm": 1000.*np.ptp(self.gaps) if self.gaps else None}

    def _transit(self, goals, name, *, next_segment=None):
        self._obstacle_stop = None
        if refusal := self._stabilize_grip():
            return refusal
        self._refresh()
        h = self.h
        if not self._attach(name):
            return False, "payload_not_visible", {}
        def observed_target():
            if name and h.held is None:
                return self._object_points(name, np.asarray([g[2] for g in goals]))
            return ()
        before = self.rb.steps
        points = observed_target()
        if hasattr(h.tm, "begin_search") and not h.tm.begin_search():
            return False, "certificate_deadline", {"require_reobserve": True}
        if self.rb.steps != before:
            # Perception consumed physical time. Never label the launch map
            # with a target surface from the earlier exposure.
            self._refresh()
            points = observed_target()
        q = self.rb.q()
        finger = float((q[7] - q[8]) / 2)
        local = bool(next_segment and next_segment.get("_local_standoff_recert"))
        tag = "local_standoff" if local else "v3_transit"
        offers = []
        try:
            with contact_target(h, name, points) as entity:
                layers, offers = compile_ends(self, goals, next_segment, q, finger, entity)
                for rank, ends in enumerate(layers):
                    before = self.rb.steps
                    try:
                        result = h.tm.move(ends, tag, grip=self.rb.grip_cmd, finger=finger,
                                           entity=entity, approach=ends[0].approach, goal_near=bool(name),
                                           keep_ends=len(ends), single_request=local)
                    except self.transit_failure as error:
                        if (error.reason == "trace_conflict" and rank+1 < len(layers)
                                and self.rb.steps == before):
                            continue
                        raise
                    if result is not None:
                        self._log_flips(offers, "arrived")
                        return self._arrival(next_segment)
                    if self.rb.steps != before:
                        break
                self._log_flips(offers, "no_path")
                return False, "no_path", {"detail": h.last_move}
        except self.transit_failure as exc:
            self._log_flips(offers, exc.reason)
            return False, exc.reason, self._failure_details(exc.info)
        except getattr(self, "interrupts", ()):
            try:
                self._log_flips(offers, "episode_end")
            except Exception:
                pass  # A reporting failure cannot replace a host interruption.
            raise

    @staticmethod
    def _failure_details(info):
        """Expose the same measured pin evidence to the agent for any interrupted transit."""
        details = info.get("detail") if isinstance(info, dict) else None
        if isinstance(details, dict):
            return {**info, **{k: details[k] for k in PIN_KEYS if k in details}}
        return info

    def _arrival(self, successor):
        tm = self.h.tm
        _, resp, end = tm.last_executed
        R, p = self.rb.eef_pose()
        s = float(resp.standoff or 0.)
        result = dict(candidate=end.v3_index, arrival_state="at_standoff" if s > 0 else "at_target",
                      target_xyz_m=end.p.tolist(), requested_pose_wxyz=self.bridge.pose_wxyz(end.R, end.p),
                      realized_pose_wxyz=self.bridge.pose_wxyz(R, p),
                      position_error_m=float(np.linalg.norm(p-end.p)),
                      orientation_error_rad=float(np.linalg.norm(rot_err(R,end.R))),
                      standoff_m=s, nominal_pose_m=end.p.tolist(),
                      standoff_rotation=end.R.tolist(), standoff_target_m=(end.p - s * end.approach).tolist())
        until = getattr(getattr(tm, "_flight", None), "horizon_s", np.inf)
        record = Handoff.capture(self, result, until=until)
        self._standoff_relay = record if s > 0 else None
        entry = result["next_entry"] = measured_entry(self, successor, R, p)
        if successor is not None:
            record = replace(record, eligible=tuple(entry["eligible_candidate_indices"]))
            self._standoff_relay = record if s > 0 else None
        self._last_handoff = record
        return True, "arrived", result

    def candidate_pose(self, candidate, R0, p0):
        R, p, limits, accepted = resolve_target(self, candidate, R0, p0)
        relay = getattr(self, "_standoff_relay", None)
        if (not accepted and relay is not None and relay.valid_for(self)
                and candidate["profile"] == "contact" and candidate["skill"] == "move_to_pose"
                and np.linalg.norm(rot_err(R,R0)) <= limits[1] + 1.e-9 and relay.accepts(p, p0)):
            accepted = True
        return (R, p) if accepted else None

    def _log_flips(self, flips, transit_result):
        """v9 F5 logging (events.jsonl only): each flipped-wrist offer of one transit with the best IK joint margin of
        the requested and of the flipped orientation, and whether TRACE certified a flipped end of that candidate
        (h.tm.last_end, set just before its execution, so certified == executed), and whether it arrived."""
        h = self.h
        end = getattr(getattr(h, "tm", None), "last_end", None)
        while flips:
            offer = flips.pop(0)
            R_flip = offer.pop("R")
            chosen = bool(end is not None and getattr(end, "v3_index", None) == offer["candidate"]
                          and np.allclose(np.asarray(end.R, float), R_flip))
            if hasattr(h, "log"):
                h.log("v9_f5_flip_fallback", **offer, certified=chosen, executed=chosen,
                      arrived=chosen and transit_result == "arrived", transit_result=transit_result)

    def _carry_relay(self, relay, segment):
        """v9 F3 (Rev 6.3): after a segment that does not move the hand (set_gripper, wait), the relay goes on to the
        next segment when the measured hand is still within v8's arrival tolerance (2 mm, 0.04 rad) of the certified
        standoff pose; otherwise (e.g. an F0 retreat moved it) it is dropped. Logged as v9_f3_relay_carry."""
        R1, p1 = self.rb.eef_pose()
        kept, position_error, rotation_error = relay.stays(R1, p1)
        kept = kept and relay.valid_for(self)
        if kept:
            self._standoff_relay = relay.carried_on()
        if hasattr(self.h, "log"):
            self.h.log("v9_f3_relay_carry", kept=bool(kept), carried_segments=relay.carried + int(kept),
                       position_error_m=round(position_error, 5),
                       rotation_error_rad=None if rotation_error is None else round(rotation_error, 4),
                       skills=[f'{c["profile"]}:{c["skill"]}' for c in segment["candidates"]])

    def _recert_standoff(self, segment, successor, receipt):
        """Try one short exact-end certificate when it can restore an absolute contact handoff."""
        rb = self.rb
        pose = receipt["requested_pose_wxyz"]
        target = np.asarray(pose[:3])
        rotation = self.bridge.site_rotation(pose[-4:])
        measured_R, measured_p = rb.eef_pose()
        length, angle = envelope("contact")
        if (np.linalg.norm(target - measured_p) > length or
                np.linalg.norm(rot_err(rotation, measured_R)) > angle):
            return True, "arrived", receipt
        if not any(c["skill"] == "move_to_pose" and c["profile"] == "contact"
                   and c.get("xyz_m") is not None and not c.get("_anchor_unavailable_reason")
                   and resolve_target(self, c, rotation, target)[3] for c in successor["candidates"]):
            return True, "arrived", receipt
        from time import monotonic
        started = monotonic()
        before = rb.steps
        prior_requests = getattr(self.h.tm, "n", 0)
        index = receipt["candidate"]
        ok, why, detail = self._transit([(index, rotation, target)], segment["object"],
                                        next_segment=dict(successor, _local_standoff_recert=True))
        rows = acknowledged_steps(rb, before)
        clock_wait = sum(row.phase == "clock_wait" for row in rows)
        motion_steps = rb.steps - before - clock_wait
        local = dict(triggered=True, attempts=getattr(self.h.tm, "n", prior_requests + 1) - prior_requests,
                     motion_steps=motion_steps, clock_wait_steps=clock_wait,
                     wall_s=monotonic() - started, reason=why, start_step=before, end_step=rb.steps)
        if (not ok and why in ("no_path", "trace_conflict") and not motion_steps
                and getattr(getattr(rb, "step_ledger", None), "pending", None) is None):
            # The original transit completed. Its infeasible handoff still suspends the queue.
            return True, "arrived", dict(receipt, local_standoff_recert=local)
        return ok, why, dict(detail, local_standoff_recert=local)
