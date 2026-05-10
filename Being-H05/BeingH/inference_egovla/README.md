# EgoVLA-Compatible Being-H Inference

This folder adds an EgoVLA-style inference API on top of the existing
`BeingH.inference.beingh_policy.BeingHPolicy`.

The original Being-H inference code is unchanged. This adapter accepts EgoVLA
runtime observations from the robot:

```python
obs = {
    "image": {"head": head_rgb, "chest": chest_rgb},  # RGB, (T,H,W,3) or (H,W,3)
    "camera_intrinsics": {"head": head_K, "chest": chest_K},  # accepted but unused
    "instruction": "pick up the object",
    "states": states,       # (T,D) or (D,)
    "action_rtc": actions,  # optional, (K,D) or unified (K,200)
}
```

The incoming `states` tensor is expected to be EgoVLA 48D by default:

```text
[0:3]    left wrist translation
[3:6]    right wrist translation
[6:12]   left wrist rotation (6D)
[12:18]  right wrist rotation (6D)
[18:33]  left hand / fingertips (15D)
[33:48]  right hand / fingertips (15D)
```

Before calling Being-H, the adapter converts this to Being-H modalities:

- selected wrist translation -> `state.eef_position`
- selected wrist 6D rotation -> axis-angle -> `state.eef_rotation`
- non-EEF Being-H-specific state keys, such as gripper/base state, are zero-filled by default
- use `--state-slices` with `--input-state-format slices` when the robot can provide exact Being-H state fields
- use `--fill-aux-state-from-hand` only if you intentionally want gripper/hand-like state keys filled from EgoVLA hand slots

Single-arm mapping uses the right wrist by default. Use `--wrist-side left`
to use the left wrist instead.

and returns EgoVLA-style output:

```python
{
    "pred_actions": np.ndarray,   # (chunk_length, 48), relative action/displacement
    "server_timing": {...},       # WebSocket server only
}
```

`pred_actions` is the runtime action output. It is intentionally aligned with
EgoVLA's relative-action contract and fixed 48D hand layout:

```text
[0:3]    left wrist translation
[3:6]    right wrist translation
[6:12]   left wrist rotation (6D)
[12:18]  right wrist rotation (6D)
[18:33]  left hand / fingertips (15D)
[33:48]  right hand / fingertips (15D)
```

6D rotation is stored as the first two columns of a 3x3 rotation matrix.
Single-arm Being-H actions are mapped to the right wrist slots by default; use
`--wrist-side left` to map them to the left wrist slots. Missing hand/fingertip
slots are filled with zeros. Being-H's 200D unified action can be returned only
when explicitly requested with `--return-action-unified`.

This matches EgoVLA's WebSocket server output, which removes the batch
dimension before sending actions to the robot. If a caller needs `[1,H,48]`,
start the server with `--keep-batch-dim`.

## Run Server

```bash
python -m BeingH.inference_egovla.run_server \
  --model-path /path/to/checkpoint \
  --data-config-name libero_nonorm \
  --dataset-name <dataset_name> \
  --embodiment-tag <embodiment_tag> \
  --port 8765
```

The WebSocket protocol matches EgoVLA's msgpack-numpy style:

1. Server sends metadata after connection.
2. Client sends one observation dict per request.
3. Server responds with `pred_actions`.

## Raw Slice Mode

By default, incoming `states` uses semantic EgoVLA 48D conversion. If you do not
want semantic conversion, run with `--input-state-format slices`. In that mode,
`states` is split in the order of the selected Being-H `DataConfig.STATE_KEYS`,
using each key's size in `UNIFIED_MAPPING`, unless `--state-slices` is provided.

For `libero_nonorm`, the default state layout is:

```json
{
  "state.eef_position": [0, 3],
  "state.eef_rotation": [3, 6],
  "state.libero_gripper_position": [6, 8]
}
```

and the default action layout is:

```json
{
  "action.eef_position": [0, 3],
  "action.eef_rotation": [3, 6],
  "action.gripper_position": [6, 7]
}
```

If your raw sliced state/action vector uses a different layout, pass JSON
directly or a JSON file path:

```bash
--state-slices '{"state.eef_position":[0,3],"state.eef_rotation":[3,6],"state.libero_gripper_position":[6,8]}'
--action-slices '{"action.eef_position":[0,3],"action.eef_rotation":[3,6],"action.gripper_position":[6,7]}'
```

Being-H action modalities marked as relative in metadata are emitted directly.
If an absolute action modality must be converted to a relative displacement,
provide an action-to-state mapping:

```bash
--action-state-keys '{"action.some_absolute_key":"state.same_size_key"}'
```

Camera names can also be remapped:

```bash
--image-key-map '{"head":"video.top_view","chest":"video.wrist_view"}'
```

Use raw slicing only when the robot payload is not the standard EgoVLA 48D hand
state/action layout.
