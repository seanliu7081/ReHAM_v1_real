"""Record the three D455s on their native grids, without arm or model dependencies."""
from contextlib import ExitStack
import json
from pathlib import Path
from time import monotonic_ns


ROLES = ("external_left", "external_right", "wrist")


def _sdk():
    try:
        import pyrealsense2 as rs
    except ImportError as exc:
        raise RuntimeError("Camera acquisition requires pyrealsense2 on the capture host") from exc
    return rs


def _device_info(rs, dev):
    keys = {"name": rs.camera_info.name, "serial": rs.camera_info.serial_number,
            "firmware": rs.camera_info.firmware_version, "port": rs.camera_info.physical_port,
            "usb": rs.camera_info.usb_type_descriptor}
    return {key: dev.get_info(prop) for key, prop in keys.items() if dev.supports(prop)}


def list_devices() -> list[dict]:
    """Enumerate camera identities without starting any stream."""
    rs = _sdk()
    ctx = rs.context()
    return [_device_info(rs, dev) for dev in ctx.query_devices()]


def _settings(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    cams, fps = data.get("cameras"), data.get("fps")
    if not isinstance(cams, dict) or set(cams) != set(ROLES):
        raise ValueError(f"Set exactly these camera roles: {ROLES}")
    if type(fps) is not int or fps <= 0:
        raise ValueError("fps must be a positive integer")
    serials = set()
    for role, spec in cams.items():
        serial = spec.get("serial") if isinstance(spec, dict) else None
        if not isinstance(serial, str) or not serial.strip() or serial in serials:
            raise ValueError(f"{role} needs a distinct nonempty serial string")
        serials.add(serial)
        for key in ("color_size", "depth_size"):
            size = spec.get(key)
            if not (isinstance(size, list) and len(size) == 2 and
                    all(type(v) is int and v > 0 for v in size)):
                raise ValueError(f"Expected [width, height] for {role}.{key}")
    return cams, fps


def _intrinsics(stream):
    k = stream.as_video_stream_profile().get_intrinsics()
    return dict(width=k.width, height=k.height, fx=k.fx, fy=k.fy, ppx=k.ppx, ppy=k.ppy,
                distortion=str(k.model), coeffs=list(k.coeffs), fps=stream.fps(),
                format=str(stream.format()))


def _profile(rs, active):
    device = active.get_device()
    color = active.get_stream(rs.stream.color)
    depth = active.get_stream(rs.stream.depth)
    transform = depth.get_extrinsics_to(color)
    return dict(**_device_info(rs, device), color=_intrinsics(color), depth=_intrinsics(depth),
                depth_scale_m=device.first_depth_sensor().get_depth_scale(),
                depth_to_color=dict(rotation_column_major=list(transform.rotation),
                                    translation_m=list(transform.translation)))


def _stamp(frame):
    return dict(frame_number=frame.get_frame_number(), timestamp_ms=frame.get_timestamp(),
                domain=str(frame.get_frame_timestamp_domain()))


def record(config_path: Path, output: Path, frames: int) -> dict:
    """Save N native RGB8/Z16 framesets per role. Sequence numbers do not imply sync."""
    if type(frames) is not int or frames < 1:
        raise ValueError("frames must be a positive integer")
    cams, fps = _settings(config_path)
    if output.exists():
        raise FileExistsError(f"Use a new recording directory: {output}")
    rs = _sdk()
    import numpy as np

    ctx = rs.context()
    devices = [_device_info(rs, dev) for dev in ctx.query_devices()]
    available = {d.get("serial") for d in devices if "D455" in d.get("name", "")}
    for role, spec in cams.items():
        if spec["serial"] not in available:
            raise RuntimeError(f"{role}: D455 serial {spec['serial']} is unavailable")

    profiles, streams = {}, {}
    with ExitStack() as stack:
        for role in ROLES:
            spec = cams[role]
            cfg = rs.config()
            cfg.enable_device(spec["serial"])
            cfg.enable_stream(rs.stream.color, *spec["color_size"], rs.format.rgb8, fps)
            cfg.enable_stream(rs.stream.depth, *spec["depth_size"], rs.format.z16, fps)
            pipe = rs.pipeline(ctx)
            try:
                active = pipe.start(cfg)
            except RuntimeError as exc:
                raise RuntimeError(f"{role} start failed at {fps} fps with {spec}: {exc}") from exc
            stack.callback(pipe.stop)
            profiles[role] = _profile(rs, active)
            if profiles[role].get("serial") != spec["serial"]:
                raise RuntimeError(f"{role} started with a different camera")
            streams[role] = pipe

        output.mkdir(parents=True, exist_ok=False)
        for role, pipe in streams.items():
            (output / role).mkdir()
            pipe.poll_for_frames()  # Drop the queued frameset from sequential startup.
        manifest = dict(schema="reham.raw_rgbd.v1", cameras=profiles, requested_per_role=frames,
                        aligned=False, synchronized=False, index="frames.jsonl",
                        host_time="monotonic_ns immediately after wait_for_frames")
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        with (output / "frames.jsonl").open("x", encoding="utf-8") as index:
            for i in range(frames):
                batch = {}
                for role, pipe in streams.items():
                    try:
                        pair = pipe.wait_for_frames(5000)
                    except RuntimeError as exc:
                        raise RuntimeError(f"{role} acquisition failed at frame {i}: {exc}") from exc
                    received = monotonic_ns()
                    color, depth = pair.get_color_frame(), pair.get_depth_frame()
                    if not color or not depth:
                        raise RuntimeError(f"{role} incomplete frameset at frame {i}")
                    batch[role] = color, depth, received
                for role, (color, depth, received) in batch.items():
                    name = f"{role}/{i:06d}.npz"
                    np.savez(output / name, rgb=np.asanyarray(color.get_data()),
                             z16=np.asanyarray(depth.get_data()))
                    entry = dict(role=role, file=name, host_received_ns=received,
                                 color=_stamp(color), depth=_stamp(depth))
                    index.write(json.dumps(entry) + "\n")
                index.flush()
    summary = dict(output=str(output), frames_per_role=frames, roles=list(ROLES))
    (output / "complete.json").write_text(json.dumps(summary) + "\n", encoding="utf-8")
    return summary
