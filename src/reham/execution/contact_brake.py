"""Protect a stopped contact segment before a model or planning hold can reuse its OSC target."""
from .steps import acknowledged_steps


class _ContactBrakeGuard:
    def __init__(self, motion):
        self.motion = motion
        self.checker = motion._contact_checker()
        self.exclude = () if motion.h.held is None else (motion.h.held,)
        self.initial = self._clearances(motion.rb.q())

    def _clearances(self, q):
        # The brake model predicts arm joints. The two finger joints use their latest
        # measured aperture, including the actual post-step measurement.
        fingers = q[7:9] if len(q) >= 9 else self.motion.rb.q()[7:9]
        finger = float((fingers[0] - fingers[1]) / 2)
        return self.motion._contact_clearances(self.checker, self.exclude, q[:7], finger)

    def check(self, q):
        measured = self._clearances(q)
        detail = self.motion._contact_obstacle(self.checker, self.exclude, measured, self.initial,
                                               self.initial, self.motion.rb.eef_pose()[1])
        if detail:
            return detail
        # The P0 brake checks its complete 2 ms trace. A pre-existing contact-band
        # shortfall can persist during the stop, but cannot grow.
        for body, (clearance, _, threshold) in measured.items():
            entry = self.initial.get(body)
            minimum = threshold if entry is None else min(threshold, entry[0])
            if clearance < minimum - 1.e-9:
                return dict(body=body, clearance_m=float(clearance), need_m=float(minimum))
        return None


def finish_contact_motion(motion, candidate, result, start):
    if (result.get('reason') != 'obstacle_clearance' or candidate['profile'] != 'contact'
            or candidate['skill'] not in ('move_to_pose', 'move_relative')):
        return
    rb = motion.rb
    if rb.steps <= start or getattr(rb, 'latched_terminal', False):
        return
    receipts = acknowledged_steps(rb, rb.steps - 1)
    if not receipts or receipts[-1].phase != "contact":
        return
    result['brake'] = motion.h.ex._stop(motion.h.cm, _ContactBrakeGuard(motion))
