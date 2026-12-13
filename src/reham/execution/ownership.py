"""Attribute semantic ownership without deciding whether a grasp is physically confirmed."""
import numpy as np


def _object_name(name):
    return " ".join((name or "").casefold().replace("_", " ").replace("-", " ").split())


class BatchGrasps:
    """Attribute a measured close to nearby targets; defer removals to the handoff."""
    def __init__(self):
        self.pending = set()
        self.last_target = None
        self.carrying = False

    def observe(self, result, segment, active_anchors, gap, position, *, held):
        if not result["ok"] or "candidate" not in result:
            if result.get("reason") in ("grip_lost", "gap_rise"):
                self.carrying = False
                self.last_target = None
            return
        action = segment["candidates"][result["candidate"]]
        ident = action.get("anchor_id")
        name = _object_name(segment["object"])
        if ident in active_anchors:
            self.last_target = ident
            if name and not self.carrying:
                active_anchors[ident]["target_object"] = name
        if action["skill"] != "set_gripper":
            return
        if action["gripper"] == "open":
            if self.carrying and self.last_target in active_anchors and self.last_target not in self.pending:
                active_anchors[self.last_target]["release_target"] = True
            self.carrying = False
            self.last_target = None
            return
        if not held:
            self.carrying = False
            self.last_target = None
            return
        self.carrying = True
        near = {key for key, anchor in active_anchors.items()
                if np.linalg.norm(np.asarray(anchor["xyz_m"]) - position) < .05
                and (not anchor.get("release_target") or name and
                     name in (_object_name(key), _object_name(anchor.get("query"))))}
        if not name and self.last_target in near:
            target = active_anchors[self.last_target]
            name = target.get("target_object") or _object_name(target.get("query"))
        matched = {key for key in near if name and name in {
            _object_name(key), _object_name(active_anchors[key].get("query")), active_anchors[key].get("target_object")}}
        if matched:
            self.pending.update(matched)
        elif self.last_target in near:
            anchor = active_anchors[self.last_target]
            source_name = _object_name(anchor.get("query")) or anchor.get("target_object")
            if not name or not source_name or name == source_name:
                self.pending.add(self.last_target)
        elif len(near) == 1:
            # An isolated unlabelled point can be associated by the measured grasp site.
            key = next(iter(near))
            source_name = _object_name(active_anchors[key].get("query")) or active_anchors[key].get("target_object")
            if not name or not source_name or name == source_name:
                self.pending.add(key)
        self.last_target = None

    def handoff(self, active_anchors):
        removed = sorted(self.pending.intersection(active_anchors))
        for ident in removed:
            del active_anchors[ident]
        self.pending.clear()
        return removed
