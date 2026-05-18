from __future__ import annotations

from collections import OrderedDict
from typing import Any, Dict, Mapping, Sequence

import numpy as np

from BeingH.inference.beingh_policy import BeingHPolicy


class EgoVLACompatibleBeingHPolicy:
    """Expose BeingHPolicy with EgoVLA-style input/output keys.

    EgoVLA serving observations use:
        image / camera_intrinsics / instruction / states / action_rtc

    Being-H observations use:
        video.* / state.* / language.instruction / prev_chunk

    This adapter keeps the trained Being-H model and normalization path intact,
    while making the runtime payload look like EgoVLA.
    """

    def __init__(
        self,
        *,
        model_path: str,
        data_config_name: str,
        dataset_name: str,
        embodiment_tag: str,
        instruction_template: str,
        state_slices: Mapping[str, Sequence[int]] | None = None,
        image_key_map: Mapping[str, str] | None = None,
        action_slices: Mapping[str, Sequence[int]] | None = None,
        action_state_keys: Mapping[str, str] | None = None,
        output_key: str = "pred_actions",
        output_action_dim: int = 48,
        keep_batch_dim: bool = False,
        input_state_format: str = "egovla_48",
        fill_aux_state_from_hand: bool = False,
        wrist_side: str = "right",
        return_action_unified: bool = False,
        ego_image_key: str = "image",
        ego_instruction_key: str = "instruction",
        ego_states_key: str = "states",
        ego_prev_action_key: str = "action_rtc",
        **policy_kwargs: Any,
    ) -> None:
        self.policy = BeingHPolicy(
            model_path=model_path,
            data_config_name=data_config_name,
            dataset_name=dataset_name,
            embodiment_tag=embodiment_tag,
            instruction_template=instruction_template,
            **policy_kwargs,
        )
        self.output_key = output_key
        self.ego_image_key = ego_image_key
        self.ego_instruction_key = ego_instruction_key
        self.ego_states_key = ego_states_key
        self.ego_prev_action_key = ego_prev_action_key
        self.return_action_unified = return_action_unified
        self.output_action_dim = int(output_action_dim)
        self.keep_batch_dim = bool(keep_batch_dim)
        self.input_state_format = input_state_format
        self.fill_aux_state_from_hand = bool(fill_aux_state_from_hand)
        self.wrist_side = wrist_side.lower()
        if self.output_action_dim != 48:
            raise ValueError("EgoVLA-compatible output currently requires output_action_dim=48")
        if self.input_state_format not in {"egovla_48", "slices"}:
            raise ValueError("input_state_format must be 'egovla_48' or 'slices'")
        if self.wrist_side not in {"left", "right"}:
            raise ValueError("wrist_side must be 'left' or 'right'")

        self._custom_state_slices = state_slices is not None
        self.state_slices = self._normalize_slice_map(state_slices) or self._default_state_slices()
        self.action_slices = self._normalize_slice_map(action_slices) or self._default_action_slices()
        self.action_state_keys = dict(action_state_keys or self._default_action_state_keys())
        self.image_key_map = dict(image_key_map or self._default_image_key_map())
        self._last_state_by_key: dict[str, np.ndarray] = {}

        self.metadata = {
            "policy": "Being-H0.5",
            "compatibility": "egovla",
            "data_config_name": data_config_name,
            "dataset_name": dataset_name,
            "embodiment_tag": embodiment_tag,
            "action_horizon": self.policy.action_chunk_length,
            "model_action_horizon": self.policy.action_chunk_length,
            "state_keys": list(self.policy.data_config.STATE_KEYS),
            "action_keys": list(self.policy.data_config.ACTION_KEYS),
            "video_keys": list(self.policy.data_config.VIDEO_KEYS),
            "output_key": output_key,
            "input_state_format": self.input_state_format,
            "fill_aux_state_from_hand": self.fill_aux_state_from_hand,
            "input_state_shape": ["T", 48],
            "output_action_space": "relative_displacement",
            "output_shape": ["H", 48] if not self.keep_batch_dim else ["B", "H", 48],
            "output_layout": {
                "left_wrist_translation": [0, 3],
                "right_wrist_translation": [3, 6],
                "left_wrist_rotation_6d": [6, 12],
                "right_wrist_rotation_6d": [12, 18],
                "left_hand_fingertips": [18, 33],
                "right_hand_fingertips": [33, 48],
            },
            "default_wrist_side": self.wrist_side,
            "keep_batch_dim": self.keep_batch_dim,
            "return_action_unified": return_action_unified,
        }

    @staticmethod
    def _normalize_slice_map(
        value: Mapping[str, Sequence[int]] | None,
    ) -> dict[str, tuple[int, int]]:
        if value is None:
            return {}
        normalized = {}
        for key, slice_pair in value.items():
            if len(slice_pair) != 2:
                raise ValueError(f"Slice for {key!r} must be [start, end], got {slice_pair!r}")
            start, end = int(slice_pair[0]), int(slice_pair[1])
            if start < 0 or end <= start:
                raise ValueError(f"Invalid slice for {key!r}: {(start, end)}")
            normalized[key] = (start, end)
        return normalized

    def _default_state_slices(self) -> dict[str, tuple[int, int]]:
        slices = {}
        offset = 0
        for key in self.policy.data_config.STATE_KEYS:
            if key not in self.policy.unified_mapping:
                raise ValueError(f"State key {key!r} is missing from UNIFIED_MAPPING")
            start, end = self.policy.unified_mapping[key]
            dim = end - start
            slices[key] = (offset, offset + dim)
            offset += dim
        return slices

    def _default_action_slices(self) -> dict[str, tuple[int, int]]:
        slices = {}
        offset = 0
        for key in self.policy.data_config.ACTION_KEYS:
            if key not in self.policy.unified_mapping:
                raise ValueError(f"Action key {key!r} is missing from UNIFIED_MAPPING")
            start, end = self.policy.unified_mapping[key]
            dim = end - start
            slices[key] = (offset, offset + dim)
            offset += dim
        return slices

    def _default_action_state_keys(self) -> dict[str, str]:
        """Best-effort action->state pairing for relative output conversion.

        Being-H metadata marks some actions as already relative (`absolute=False`).
        Those are emitted directly. This mapping is only used when an action is
        absolute and has a same-size state counterpart.
        """
        state_suffix_to_key = {key.split(".", 1)[1]: key for key in self.policy.data_config.STATE_KEYS}
        pairs = {}
        aliases = {
            "gripper_position": "gripper_qpos",
            "base_motion": "base_position",
        }
        for action_key in self.policy.data_config.ACTION_KEYS:
            suffix = action_key.split(".", 1)[1]
            state_key = state_suffix_to_key.get(suffix)
            if state_key is None:
                state_key = state_suffix_to_key.get(aliases.get(suffix, ""))
            if state_key is not None:
                pairs[action_key] = state_key
        return pairs

    def _default_image_key_map(self) -> dict[str, str]:
        video_keys = list(self.policy.data_config.VIDEO_KEYS)
        if len(video_keys) == 1:
            return {"head": video_keys[0], "image": video_keys[0]}
        mapping = {"head": video_keys[0], "image": video_keys[0]}
        if len(video_keys) > 1:
            mapping["chest"] = video_keys[1]
            mapping["breast"] = video_keys[1]
            mapping["wrist"] = video_keys[-1]
        return mapping

    @staticmethod
    def _latest_frame(value: Any) -> np.ndarray:
        arr = np.asarray(value)
        if arr.ndim == 4:
            arr = arr[-1]
        if arr.ndim != 3 or arr.shape[-1] != 3:
            raise ValueError(f"Expected RGB image shape (H, W, 3) or (T, H, W, 3), got {arr.shape}")
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return arr

    @staticmethod
    def _latest_state(value: Any) -> np.ndarray:
        arr = np.asarray(value, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[-1]
        if arr.ndim != 1:
            raise ValueError(f"Expected state shape (D,) or (T, D), got {arr.shape}")
        return arr

    def _extract_images(self, obs: Mapping[str, Any]) -> dict[str, np.ndarray]:
        image_value = obs.get(self.ego_image_key)
        if image_value is None:
            raise ValueError(f"EgoVLA observation missing {self.ego_image_key!r}")

        videos: dict[str, np.ndarray] = {}
        if isinstance(image_value, Mapping):
            for ego_name, value in image_value.items():
                video_key = self.image_key_map.get(str(ego_name))
                if video_key is not None:
                    videos[video_key] = self._latest_frame(value)
        else:
            video_key = self.image_key_map.get("image") or self.policy.data_config.VIDEO_KEYS[0]
            videos[video_key] = self._latest_frame(image_value)

        if "chest_image" in obs:
            video_key = self.image_key_map.get("chest")
            if video_key is not None:
                videos[video_key] = self._latest_frame(obs["chest_image"])

        missing = [key for key in self.policy.data_config.VIDEO_KEYS if key not in videos]
        if missing:
            raise ValueError(
                f"Missing image(s) for Being-H video key(s): {missing}. "
                f"Configured image_key_map={self.image_key_map}"
            )
        return videos

    def _extract_states(self, obs: Mapping[str, Any]) -> dict[str, np.ndarray]:
        if self.ego_states_key not in obs:
            raise ValueError(f"EgoVLA observation missing {self.ego_states_key!r}")
        state_vec = self._latest_state(obs[self.ego_states_key])

        if self.input_state_format == "egovla_48" and state_vec.shape[0] == 48 and not self._custom_state_slices:
            states = self._extract_states_from_egovla_48(state_vec)
            self._validate_beingh_states(states)
            self._last_state_by_key = {key: value.copy() for key, value in states.items()}
            return states

        states = {}
        for key, (start, end) in self.state_slices.items():
            if end > state_vec.shape[0]:
                raise ValueError(
                    f"State slice for {key!r} is {(start, end)}, but state dim is {state_vec.shape[0]}"
                )
            states[key] = state_vec[start:end]
        self._validate_beingh_states(states)
        self._last_state_by_key = {key: value.copy() for key, value in states.items()}
        return states

    def _extract_states_from_egovla_48(self, state_vec: np.ndarray) -> dict[str, np.ndarray]:
        if self.wrist_side == "left":
            wrist_trans = state_vec[0:3]
            wrist_rot6 = state_vec[6:12]
            hand = state_vec[18:33]
        else:
            wrist_trans = state_vec[3:6]
            wrist_rot6 = state_vec[12:18]
            hand = state_vec[33:48]

        wrist_axis_angle = self._rotation_6d_to_axis_angle(wrist_rot6.reshape(1, 6))[0]
        states = {}
        for key in self.policy.data_config.STATE_KEYS:
            suffix = key.split(".", 1)[1]
            dim = self._unified_dim(key)
            if "eef_position" in suffix or suffix == "position":
                states[key] = self._fit_vector(wrist_trans, dim)
            elif "eef_rotation" in suffix or "rotation" in suffix:
                if dim == 3:
                    states[key] = self._fit_vector(wrist_axis_angle, dim)
                elif dim == 6:
                    states[key] = self._fit_vector(wrist_rot6, dim)
                else:
                    states[key] = np.zeros((dim,), dtype=np.float32)
            elif self.fill_aux_state_from_hand and ("gripper" in suffix or "hand" in suffix or "dexhand" in suffix):
                states[key] = self._fit_vector(hand, dim)
            else:
                states[key] = np.zeros((dim,), dtype=np.float32)
        return states

    def _validate_beingh_states(self, states: Mapping[str, np.ndarray]) -> None:
        missing = [key for key in self.policy.data_config.STATE_KEYS if key not in states]
        if missing:
            raise ValueError(f"Converted observation is missing Being-H state keys: {missing}")

        for key in self.policy.data_config.STATE_KEYS:
            value = np.asarray(states[key], dtype=np.float32)
            expected_dim = self._unified_dim(key)
            if value.shape != (expected_dim,):
                raise ValueError(
                    f"Converted {key!r} has shape {value.shape}, expected {(expected_dim,)} "
                    f"from DataConfig.UNIFIED_MAPPING"
                )
            if not np.isfinite(value).all():
                raise ValueError(f"Converted {key!r} contains non-finite values")

            state_meta = getattr(self.policy.metadata.modalities.state, key.split(".", 1)[1], None)
            if state_meta is not None and tuple(state_meta.shape) != (expected_dim,):
                raise ValueError(
                    f"Metadata shape for {key!r} is {tuple(state_meta.shape)}, "
                    f"but DataConfig expects {(expected_dim,)}"
                )

    def _unified_dim(self, key: str) -> int:
        start, end = self.policy.unified_mapping[key]
        return end - start

    @staticmethod
    def _fit_vector(value: np.ndarray, dim: int) -> np.ndarray:
        arr = np.asarray(value, dtype=np.float32).reshape(-1)
        if arr.shape[0] == dim:
            return arr
        out = np.zeros((dim,), dtype=np.float32)
        width = min(dim, arr.shape[0])
        out[:width] = arr[:width]
        return out

    def to_beingh_observation(self, obs: Mapping[str, Any]) -> OrderedDict[str, Any]:
        instruction = obs.get(self.ego_instruction_key)
        if instruction is None:
            raise ValueError(f"EgoVLA observation missing {self.ego_instruction_key!r}")

        beingh_obs: OrderedDict[str, Any] = OrderedDict()
        beingh_obs.update(self._extract_states(obs))
        beingh_obs.update(self._extract_images(obs))
        beingh_obs[self.policy.language_key] = str(instruction)

        prev_action = obs.get(self.ego_prev_action_key)
        if prev_action is not None:
            beingh_obs["prev_chunk"] = self._to_unified_prev_chunk(prev_action)
            beingh_obs["inference_delay"] = beingh_obs["prev_chunk"].shape[0]
        self._validate_beingh_observation(beingh_obs)
        return beingh_obs

    def _validate_beingh_observation(self, obs: Mapping[str, Any]) -> None:
        expected_keys = set(self.policy.data_config.STATE_KEYS) | set(self.policy.data_config.VIDEO_KEYS) | {self.policy.language_key}
        missing = [key for key in expected_keys if key not in obs]
        if missing:
            raise ValueError(f"Converted observation is missing Being-H keys: {missing}")

        for key in self.policy.data_config.VIDEO_KEYS:
            frame = np.asarray(obs[key])
            if frame.ndim != 3 or frame.shape[-1] != 3 or frame.dtype != np.uint8:
                raise ValueError(f"Converted {key!r} must be uint8 RGB image (H,W,3), got {frame.shape} {frame.dtype}")

        instruction = obs[self.policy.language_key]
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError(f"Converted {self.policy.language_key!r} must be a non-empty string")

    def _to_unified_prev_chunk(self, prev_action: Any) -> np.ndarray:
        arr = np.asarray(prev_action, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[0]
        if arr.ndim != 2:
            raise ValueError(f"Expected action_rtc shape (T, D) or (1, T, D), got {arr.shape}")

        # If the caller already passes Being-H unified actions, keep them. In
        # normal EgoVLA use, action_rtc is the same relative action vector as
        # pred_actions and is scattered into Being-H's unified action slots.
        if arr.shape[-1] == self.policy.model.unified_action_dim:
            if not np.isfinite(arr).all():
                raise ValueError("action_rtc unified prefix contains non-finite values")
            return arr

        unified = np.zeros((arr.shape[0], self.policy.model.unified_action_dim), dtype=np.float32)
        if arr.shape[-1] == 48:
            source_by_key = self._extract_beingh_actions_from_egovla_48(arr)
            for key, value in source_by_key.items():
                target_start, target_end = self.policy.unified_mapping[key]
                unified[:, target_start:target_end] = self._fit_last_dim(value, target_end - target_start)
        else:
            for key, (source_start, source_end) in self.action_slices.items():
                if source_end > arr.shape[-1]:
                    raise ValueError(
                        f"Action slice for {key!r} is {(source_start, source_end)}, "
                        f"but action_rtc dim is {arr.shape[-1]}"
                    )
                target_start, target_end = self.policy.unified_mapping[key]
                unified[:, target_start:target_end] = arr[:, source_start:source_end]
        if unified.shape[-1] != self.policy.model.unified_action_dim:
            raise ValueError(
                f"Converted action_rtc has dim {unified.shape[-1]}, "
                f"expected {self.policy.model.unified_action_dim}"
            )
        if not np.isfinite(unified).all():
            raise ValueError("Converted action_rtc contains non-finite values")
        return unified

    def _extract_beingh_actions_from_egovla_48(self, action_48: np.ndarray) -> dict[str, np.ndarray]:
        if self.wrist_side == "left":
            trans = action_48[:, 0:3]
            rot6 = action_48[:, 6:12]
            hand = action_48[:, 18:33]
        else:
            trans = action_48[:, 3:6]
            rot6 = action_48[:, 12:18]
            hand = action_48[:, 33:48]

        extracted = {}
        trans_key = self._find_first_action_key(("eef_position", "position"))
        rot_key = self._find_first_action_key(("eef_rotation", "rotation"))
        hand_key = self._find_first_action_key(("fingertips", "hand", "dexhand"))
        if trans_key is not None:
            extracted[trans_key] = trans
        if rot_key is not None:
            target_start, target_end = self.policy.unified_mapping[rot_key]
            target_dim = target_end - target_start
            extracted[rot_key] = self._rotation_6d_to_axis_angle(rot6) if target_dim == 3 else rot6
        if hand_key is not None:
            extracted[hand_key] = hand
        return extracted

    def from_beingh_action(self, result: Mapping[str, Any]) -> dict[str, Any]:
        first_action_key = self.policy.data_config.ACTION_KEYS[0]
        model_horizon = np.asarray(result[first_action_key]).shape[0]
        pred_actions = self._empty_egovla_action(model_horizon)
        self._fill_egovla_48_action(pred_actions, result)

        output = {self.output_key: pred_actions[None] if self.keep_batch_dim else pred_actions}
        if self.return_action_unified and "action_unified" in result:
            action_unified = np.asarray(result["action_unified"], dtype=np.float32)
            output["action_unified"] = action_unified[None] if self.keep_batch_dim else action_unified
        return output

    @staticmethod
    def _empty_egovla_action(horizon: int) -> np.ndarray:
        action = np.zeros((horizon, 48), dtype=np.float32)
        identity_6d = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)
        action[:, 6:12] = identity_6d
        action[:, 12:18] = identity_6d
        return action

    def _fill_egovla_48_action(self, target: np.ndarray, result: Mapping[str, Any]) -> None:
        trans_key = self._find_first_action_key(("eef_position", "position"))
        rot_key = self._find_first_action_key(("eef_rotation", "rotation"))

        if self.wrist_side == "left":
            trans_slice = slice(0, 3)
            rot_slice = slice(6, 12)
            hand_slice = slice(18, 33)
        else:
            trans_slice = slice(3, 6)
            rot_slice = slice(12, 18)
            hand_slice = slice(33, 48)

        if trans_key is not None and trans_key in result:
            trans = self._as_relative_action(trans_key, result[trans_key])
            target[:, trans_slice] = self._fit_last_dim(trans, 3)

        if rot_key is not None and rot_key in result:
            rot = self._as_relative_action(rot_key, result[rot_key])
            target[:, rot_slice] = self._rotation_to_6d(rot)

        hand_key = self._find_first_action_key(("fingertips", "hand", "dexhand"))
        if hand_key is not None and hand_key in result:
            hand = self._as_relative_action(hand_key, result[hand_key])
            target[:, hand_slice] = self._fit_last_dim(hand, 15)

    def _find_first_action_key(self, suffix_candidates: Sequence[str]) -> str | None:
        for key in self.policy.data_config.ACTION_KEYS:
            suffix = key.split(".", 1)[1]
            if any(candidate in suffix for candidate in suffix_candidates):
                return key
        return None

    @staticmethod
    def _fit_last_dim(value: np.ndarray, dim: int) -> np.ndarray:
        arr = np.asarray(value, dtype=np.float32)
        if arr.shape[-1] == dim:
            return arr
        out = np.zeros((arr.shape[0], dim), dtype=np.float32)
        width = min(dim, arr.shape[-1])
        out[:, :width] = arr[:, :width]
        return out

    @classmethod
    def _rotation_to_6d(cls, value: np.ndarray) -> np.ndarray:
        arr = np.asarray(value, dtype=np.float32)
        if arr.shape[-1] == 6:
            return arr
        if arr.shape[-1] == 3:
            matrices = cls._axis_angle_to_matrix(arr)
            first_col = matrices[:, :, 0]
            second_col = matrices[:, :, 1]
            return np.concatenate([first_col, second_col], axis=-1).astype(np.float32)
        return cls._fit_last_dim(arr, 6)

    @staticmethod
    def _axis_angle_to_matrix(axis_angle: np.ndarray) -> np.ndarray:
        vectors = np.asarray(axis_angle, dtype=np.float32).reshape(-1, 3)
        angles = np.linalg.norm(vectors, axis=1, keepdims=True)
        axes = np.divide(vectors, angles, out=np.zeros_like(vectors), where=angles > 1e-8)
        x, y, z = axes[:, 0], axes[:, 1], axes[:, 2]
        zeros = np.zeros_like(x)
        k = np.stack(
            [
                zeros, -z, y,
                z, zeros, -x,
                -y, x, zeros,
            ],
            axis=1,
        ).reshape(-1, 3, 3)
        eye = np.broadcast_to(np.eye(3, dtype=np.float32), k.shape)
        sin = np.sin(angles).reshape(-1, 1, 1)
        cos = np.cos(angles).reshape(-1, 1, 1)
        return eye + sin * k + (1.0 - cos) * (k @ k)

    @staticmethod
    def _rotation_6d_to_axis_angle(rot6: np.ndarray) -> np.ndarray:
        arr = np.asarray(rot6, dtype=np.float32).reshape(-1, 6)
        a1 = arr[:, 0:3]
        a2 = arr[:, 3:6]
        b1 = a1 / np.maximum(np.linalg.norm(a1, axis=1, keepdims=True), 1e-8)
        a2_proj = a2 - np.sum(b1 * a2, axis=1, keepdims=True) * b1
        b2 = a2_proj / np.maximum(np.linalg.norm(a2_proj, axis=1, keepdims=True), 1e-8)
        b3 = np.cross(b1, b2)
        matrices = np.stack([b1, b2, b3], axis=-1)

        trace = np.trace(matrices, axis1=1, axis2=2)
        cos_angle = np.clip((trace - 1.0) * 0.5, -1.0, 1.0)
        angle = np.arccos(cos_angle)
        axis = np.stack(
            [
                matrices[:, 2, 1] - matrices[:, 1, 2],
                matrices[:, 0, 2] - matrices[:, 2, 0],
                matrices[:, 1, 0] - matrices[:, 0, 1],
            ],
            axis=1,
        )
        denom = 2.0 * np.sin(angle).reshape(-1, 1)
        axis = np.divide(axis, denom, out=np.zeros_like(axis), where=np.abs(denom) > 1e-8)
        return (axis * angle.reshape(-1, 1)).astype(np.float32)

    def _as_relative_action(self, action_key: str, value: Any) -> np.ndarray:
        action = np.asarray(value, dtype=np.float32)
        action_meta = getattr(self.policy.metadata.modalities.action, action_key.split(".", 1)[1], None)
        if action_meta is None:
            raise ValueError(f"Cannot verify whether {action_key!r} is relative: missing action metadata")
        if not bool(action_meta.absolute):
            return action

        state_key = self.action_state_keys.get(action_key)
        if state_key is None:
            raise ValueError(
                f"{action_key!r} is marked absolute in metadata, but no action_state_keys mapping "
                "is available to convert it to a relative delta"
            )
        if state_key not in self._last_state_by_key:
            raise ValueError(
                f"{action_key!r} is marked absolute and maps to {state_key!r}, "
                "but the current converted observation does not contain that state"
            )
        state = self._last_state_by_key[state_key]
        if state.shape[-1] != action.shape[-1]:
            raise ValueError(
                f"Cannot convert absolute {action_key!r} to relative delta: "
                f"action dim {action.shape[-1]} != state dim {state.shape[-1]} for {state_key!r}"
            )
        return action - state.reshape(1, -1)

    def infer(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        result = self.policy.get_action(self.to_beingh_observation(obs))
        return self.from_beingh_action(result)

    def get_action(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        return self.infer(obs)

    def get_modality_config(self) -> Dict[str, Any]:
        return self.policy.get_modality_config()
