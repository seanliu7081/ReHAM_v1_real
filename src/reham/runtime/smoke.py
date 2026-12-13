"""Offline M1 session. No camera, arm, or network transports are available here."""
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

from reham.agent.client import FrozenReplies
from reham.agent.protocol import Calibration
from reham.agent.session import create_session
from reham.execution.payload import PayloadReleaseMachine
from reham.execution.servo import ServoStep, run_servo
from reham.execution.steps import StepCommitGate, StepLedger, issue_step
from reham.perception.frames import Frame


_VIEWS = ("external_left", "external_right", "wrist")
_DOWN = np.diag([1., -1., -1.])


class _HoldPort(StepCommitGate):
    def _wire(self, command):
        return command.q

    def _send(self, command, phase):
        if self.robot.steps or not np.array_equal(command.q, self.robot.posture):
            raise RuntimeError("The offline transport only accepts a single stationary hold")
        issue_step(self.robot, command.q, self.robot.hold, phase)


class _SyntheticRig:
    """The analytic fixture uses the inherited 7+2 layout, never PiPER-X encoder data."""
    dt_s = .05
    max_steps = 2  # Leave a step of budget for the finish decision.
    grip_cmd = -1.

    def __init__(self):
        self.steps = self.holds = 0
        self.posture = np.array([.35, 0., .32, 0., 0., 0., 0.])
        self.model = NS(limits=np.tile([-3., 3.], (9, 1)),
                        site_pose=lambda q: (np.tile(_DOWN, (len(q), 1, 1)), q[:, :3]))
        self.step_ledger = StepLedger()
        self.step_gate = _HoldPort(self)

    def hold(self):
        self.holds += 1

    def q(self):
        return np.r_[self.posture, .04, -.04]

    def joint_vel(self):
        return np.zeros(9)

    def finger_opening(self):
        return .08

    def eef_pose(self):
        return _DOWN, self.posture[:3].copy()

    def capture(self, name):
        rgb = np.full((96, 96, 3), 80, np.uint8)
        depth = np.full((96, 96), np.nan if name == "wrist" else 1., np.float32)
        K = np.array([[200., 0., 48.], [0., 200., 48.], [0., 0., 1.]])
        pose = np.eye(4)
        pose[:3, :3] = _DOWN
        pose[:3, 3] = [.35, (-.1, .1, 0.)[_VIEWS.index(name)], .44 if name == "wrist" else 1.]
        return Frame(name, rgb, depth, K, pose, np.zeros_like(depth, bool),
                     self.steps, self.q(), t_phys_s=self.steps * self.dt_s, dt_s=self.dt_s)


class _WaitOnly:
    gripper_command = "open"
    _obstacle_stop = None

    def __init__(self, harness, protocol):
        self.h, self.rb, self.bridge = harness, harness.rb, protocol
        self.release_machine = PayloadReleaseMachine()
        harness.motion = self

    def observe(self, *frames):
        self.frames = frames

    def set_obstacles(self, boxes):
        self.boxes = boxes

    def _contact(self, candidate, rotation, position, name):
        if candidate["skill"] != "wait" or candidate["max_steps"] != 1:
            raise RuntimeError("Only wait 1 is supported by this fixture")

        def stationary(tick):
            q = self.rb.posture.copy()
            return ServoStep(NS(q=q, grip=self.rb.grip_cmd), q, lambda: None)

        return run_servo(self, self.rb.step_gate, candidate, name, stationary)


def run(output: Path) -> dict:
    """Exercise the actual policy loop and checked step receipt with frozen replies."""
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {output}")
    client = FrozenReplies(Path(__file__).with_name("wait.jsonl"), log_dir=output / "replies")
    rig = _SyntheticRig()
    harness = NS(
        rb=rig, rm=rig.model, astra=client, run_dir=output, tm=NS(svc_cfg={"device": "cpu"}),
        checker=NS(attached=None), objects={}, id_map={}, held=None, seg=None,
        scene=NS(lo=np.array([.05, -.45, -.02]), hi=np.array([.85, .45, .62])),
        instruction="Wait for one tick and finish.", max_wall_s=None, finished=False,
        capture=rig.capture, elapsed=lambda: rig.steps * rig.dt_s, table_z=0., timing={}, ledger=[],
        save_img=lambda *args: None, log=lambda kind, **fields: None,
    )
    calibration = Calibration(np.eye(3), {"nominal_open_inner_gap_m": rig.finger_opening()},
                              {name: name for name in _VIEWS}, rig.dt_s, tracking_views=_VIEWS[:2])
    session = create_session(harness, calibration, _WaitOnly)
    result = session.run([rig.capture(name) for name in session.views])
    ledger = rig.step_ledger
    ledger.save(output / "step_receipts.jsonl")
    if not (result == "finished" and harness.finished and len(client.calls) == 2
            and len(harness.ledger) == 1 and harness.ledger[0]["reason"] == "wait_elapsed"
            and rig.holds == rig.steps == len(ledger.receipts) == 1 and ledger.pending is None):
        raise RuntimeError(f"Expected one hold followed by finish, got {result}, {harness.ledger}")
    receipt = ledger.receipts[0]
    if not (receipt.confirmed and receipt.post_status == "ok"
            and np.array_equal(receipt.measured, rig.q())):
        raise RuntimeError(f"Unexpected simulated receipt: {receipt}")
    return dict(result=result, transport="in_memory", views=list(session.views),
                steps=rig.steps, control_writes=0, receipt=asdict(receipt), **client.stats())
