"""SAM 3.1 multiplex video-memory object tracking sharing Sam3Segmenter's backbone.

Tracks multiple rigid objects simultaneously in one shared ViT pass per camera frame,
maintaining conditioning-frame object memory across large displacements, rotations,
and temporary occlusions by the robot arm or held payload.
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np


class Sam3VideoSession:
    """Streaming per-camera multiplex mask tracker with O(1) sliding non-cond memory."""

    def __init__(self, segmenter, *, max_non_cond_mem: int = 8):
        self.segmenter = segmenter
        self.max_non_cond_mem = int(max_non_cond_mem)
        self._tracker = None
        self._views: dict[str, dict] = {}

    def _ensure_loaded(self):
        if self._tracker is not None or self.segmenter is None:
            return self._tracker is not None
        import torch
        from sam3 import model_builder as builder

        seg = self.segmenter
        seg.load()
        with seg._lock:
            if self._tracker is not None:
                return True
            model = builder.build_sam3_multiplex_video_model(
                checkpoint_path=None,
                load_from_HF=False,
                multiplex_count=16,
                use_fa3=False,
                use_rope_real=False,
                compile=False,
                strict_state_dict_loading=False,
            )
            # Share the already-loaded ViT-Tri backbone from Sam3Segmenter (0 duplicate trunk VRAM).
            model.backbone = seg._proc.model.backbone
            ckpt = torch.load(str(seg.checkpoint), map_location="cpu", weights_only=True, mmap=True)
            raw = ckpt.get("model", ckpt)
            sub = {}
            for k, v in raw.items():
                for pref in ("tracker.model.", "sam2_predictor.model."):
                    if k.startswith(pref):
                        sub[k[len(pref):]] = v
                        break
            missing, _ = model.load_state_dict(sub, strict=False)
            bad = [k for k in missing if not k.startswith("backbone.")]
            if bad:
                raise RuntimeError(f"Missing SAM 3.1 video tracker weights: {bad[:5]}")
            model.to(seg.device).eval()
            self._tracker = model
        return True

    def reset(self, view: str | None = None):
        if view is None:
            self._views.clear()
        else:
            self._views.pop(view, None)

    def _view_state(self, frame):
        import torch

        st = self._views.get(frame.name)
        if st is not None:
            return st
        h, w = frame.rgb.shape[:2]
        # Pin internal mask grid at >=512 resolution so 256x256 intermediate frames
        # during RequestFrames never reset the active video memory state.
        vh, vw = max(512, h), max(512, w)
        inf = self._tracker.init_state(video_height=vh, video_width=vw, num_frames=1_000_000)
        inf["images"] = {}
        st = {
            "h": vh,
            "w": vw,
            "inf": inf,
            "next_idx": 0,
            "max_step": -1,
            "step_to_idx": {},
            "step_cache": OrderedDict(),
            "id_to_num": {},
            "num_to_id": {},
            "next_obj_num": 1,
            "dirty_preflight": False,
            "device": torch.device(self.segmenter.device),
        }
        self._views[frame.name] = st
        return st

    def is_enrolled(self, view: str, anchor_id: str) -> bool:
        st = self._views.get(view)
        return bool(st is not None and anchor_id in st["id_to_num"])

    def rename(self, old_id: str, new_id: str):
        if old_id == new_id:
            return
        for st in self._views.values():
            if old_id in st["id_to_num"]:
                num = st["id_to_num"].pop(old_id)
                st["id_to_num"][new_id] = num
                st["num_to_id"][num] = new_id
                for cached in st["step_cache"].values():
                    if old_id in cached:
                        cached[new_id] = cached.pop(old_id)

    def _push_frame_features(self, st, frame):
        from PIL import Image
        from sam3.model.data_misc import NestedTensor
        from torchvision.transforms.v2.functional import to_image

        if frame.step in st["step_to_idx"]:
            f_idx = st["step_to_idx"][frame.step]
            if f_idx in st["inf"]["cached_features"]:
                return f_idx
        else:
            f_idx = st["next_idx"]
            st["next_idx"] += 1
            st["step_to_idx"][frame.step] = f_idx

        seg = self.segmenter
        img_t = seg._proc.transform(to_image(Image.fromarray(frame.rgb)).to(st["device"])).unsqueeze(0)
        b_out = self._tracker.forward_image(
            NestedTensor(tensors=img_t, mask=None),
            need_sam3_out=False,
            need_interactive_out=True,
            need_propagation_out=True,
        )
        st["inf"]["cached_features"] = {f_idx: (img_t, b_out)}
        return f_idx

    def _trim_memory(self, inf, current_idx: int):
        nc = inf["output_dict"]["non_cond_frame_outputs"]
        cutoff = current_idx - self.max_non_cond_mem
        if len(nc) <= self.max_non_cond_mem:
            return
        for old_k in [k for k in nc if k < cutoff]:
            nc.pop(old_k, None)
            inf["consolidated_frame_inds"]["non_cond_frame_outputs"].discard(old_k)
            for d in inf["output_dict_per_obj"].values():
                d["non_cond_frame_outputs"].pop(old_k, None)

        # Keep at most 4 conditioning frames so repeat re-conditioning stays O(1).
        cf = inf["output_dict"]["cond_frame_outputs"]
        if len(cf) > 4:
            ordered = sorted(cf.keys())
            # Always keep earliest anchor conditioning frame and the 3 most recent ones.
            drop = ordered[1:-3]
            for old_k in drop:
                cf.pop(old_k, None)
                inf["consolidated_frame_inds"]["cond_frame_outputs"].discard(old_k)
                for d in inf["output_dict_per_obj"].values():
                    d["cond_frame_outputs"].pop(old_k, None)

    def enroll(self, frame, anchor_id: str, mask: np.ndarray) -> bool:
        """Enroll or re-condition an object's clean binary mask on `frame`."""
        if not self._ensure_loaded():
            return False
        import cv2
        import torch

        mask_b = np.asarray(mask, dtype=bool)
        if mask_b.sum() < 12:
            return False
        st0 = self._views.get(frame.name)
        if st0 is not None and frame.step < st0["max_step"]:
            # Never inject out-of-order past frames into the causal video memory stream;
            # the track will auto-enroll as soon as replay reaches the live step frontier.
            return False
        if (
            st0 is not None
            and st0["id_to_num"]
            and anchor_id not in st0["id_to_num"]
            and frame.step not in st0["step_to_idx"]
        ):
            # Propagate existing objects onto `frame` first so its visual features
            # and multiplexed memory state exist at this frame_idx (zero extra ViT pass).
            self.propagate_step(frame)
        seg = self.segmenter
        with seg._lock, torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            st = self._view_state(frame)
            inf = st["inf"]
            if len(st["id_to_num"]) >= 15 and anchor_id not in st["id_to_num"]:
                return False
            if anchor_id in st["id_to_num"]:
                obj_num = st["id_to_num"][anchor_id]
            else:
                obj_num = st["next_obj_num"]
                st["next_obj_num"] += 1
                st["id_to_num"][anchor_id] = obj_num
                st["num_to_id"][obj_num] = anchor_id

            if mask_b.shape != (st["h"], st["w"]):
                mask_b = cv2.resize(
                    mask_b.astype(np.uint8), (st["w"], st["h"]), interpolation=cv2.INTER_NEAREST
                ).astype(bool)

            f_idx = self._push_frame_features(st, frame)
            st["max_step"] = max(st["max_step"], int(frame.step))
            mask_t = torch.as_tensor(mask_b[None], dtype=torch.float32, device=st["device"])
            is_recond = obj_num in inf["obj_id_to_idx"] and inf["tracking_has_started"]
            try:
                self._tracker.add_new_masks(
                    inf,
                    frame_idx=f_idx,
                    obj_ids=[obj_num],
                    masks=mask_t,
                    reconditioning=is_recond,
                )
                self._tracker.propagate_in_video_preflight(inf)
                st["dirty_preflight"] = False
                st["step_cache"].pop(frame.step, None)
                self._trim_memory(inf, f_idx)
                return True
            except Exception:
                return False

    def remove(self, anchor_id: str):
        if self._tracker is None:
            return
        import torch

        seg = self.segmenter
        with seg._lock, torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            for st in list(self._views.values()):
                obj_num = st["id_to_num"].pop(anchor_id, None)
                if obj_num is None:
                    continue
                st["num_to_id"].pop(obj_num, None)
                if not st["id_to_num"]:
                    self._views.pop(
                        next(k for k, v in self._views.items() if v is st), None
                    )
                    continue
                try:
                    if st["dirty_preflight"]:
                        self._tracker.propagate_in_video_preflight(st["inf"])
                        st["dirty_preflight"] = False
                    self._tracker.remove_object(st["inf"], obj_num, need_output=False)
                except Exception:
                    pass

    def propagate_step(self, frame) -> dict[str, tuple[np.ndarray, float]]:
        """Propagate all enrolled objects on `frame` in ONE shared GPU forward pass."""
        if not self._ensure_loaded():
            return {}
        st = self._views.get(frame.name)
        if st is None or not st["id_to_num"]:
            return {}
        fh, fw = frame.rgb.shape[:2]
        if frame.step in st["step_cache"]:
            cached = st["step_cache"][frame.step]
            if not cached:
                return cached
            sample = next(iter(cached.values()))[0]
            if sample.shape == (fh, fw):
                return cached
            import cv2

            return {
                aid: (
                    cv2.resize(m.astype(np.uint8), (fw, fh), interpolation=cv2.INTER_NEAREST).astype(bool),
                    sc,
                )
                for aid, (m, sc) in cached.items()
            }
        if frame.step < st["max_step"]:
            return {}

        import cv2
        import torch

        seg = self.segmenter
        with seg._lock, torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            inf = st["inf"]
            f_idx = self._push_frame_features(st, frame)
            st["max_step"] = max(st["max_step"], int(frame.step))
            if st["dirty_preflight"]:
                self._tracker.propagate_in_video_preflight(inf)
                st["dirty_preflight"] = False
            raw_map: dict[str, tuple[np.ndarray, float]] = {}
            try:
                gen = self._tracker.propagate_in_video(
                    inf,
                    start_frame_idx=f_idx,
                    max_frame_num_to_track=0,
                    reverse=False,
                    tqdm_disable=True,
                )
                for _, obj_nums, _, vid_masks, obj_scores in gen:
                    scores = obj_scores.detach().float().cpu().numpy().reshape(-1)
                    masks_np = (vid_masks[:, 0] > 0.0).detach().cpu().numpy()
                    for idx, num in enumerate(obj_nums):
                        aid = st["num_to_id"].get(int(num))
                        if aid is not None:
                            sc = float(scores[idx]) if idx < len(scores) else 1.0
                            raw_map[aid] = (masks_np[idx], sc)
                self._trim_memory(inf, f_idx)
            except Exception:
                return {}

            st["step_cache"][frame.step] = raw_map
            while len(st["step_cache"]) > 6:
                st["step_cache"].popitem(last=False)
            if (fh, fw) == (st["h"], st["w"]):
                return raw_map
            return {
                aid: (
                    cv2.resize(m.astype(np.uint8), (fw, fh), interpolation=cv2.INTER_NEAREST).astype(bool),
                    sc,
                )
                for aid, (m, sc) in raw_map.items()
            }
