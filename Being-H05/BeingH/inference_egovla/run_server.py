from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

def _load_json_arg(value: str | None) -> dict[str, Any] | None:
    if value is None:
        return None
    path = Path(value)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return json.loads(value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Being-H0.5 with an EgoVLA-compatible inference API.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--data-config-name", required=True, choices=["libero_nonorm", "robocasa_human"])
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--embodiment-tag", required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--prompt-template", choices=["short", "long"], default="long")
    parser.add_argument("--state-slices", help="JSON/file mapping Being-H state keys to EgoVLA state vector slices.")
    parser.add_argument("--action-slices", help="JSON/file mapping Being-H action keys to EgoVLA action vector slices.")
    parser.add_argument("--action-state-keys", help="JSON/file mapping absolute action keys to state keys for relative output conversion.")
    parser.add_argument("--image-key-map", help="JSON/file mapping EgoVLA camera names to Being-H video keys.")
    parser.add_argument("--input-state-format", choices=["egovla_48", "slices"], default="egovla_48", help="How to convert incoming EgoVLA states before Being-H inference.")
    parser.add_argument("--fill-aux-state-from-hand", action="store_true", help="Fill non-EEF gripper/hand-like Being-H state keys from EgoVLA hand slots instead of zeros.")
    parser.add_argument("--keep-batch-dim", action="store_true", help="Return pred_actions as [1,H,48] instead of EgoVLA server default [H,48].")
    parser.add_argument("--wrist-side", choices=["left", "right"], default="right", help="Which EgoVLA wrist slot receives single-arm Being-H actions.")
    parser.add_argument("--return-action-unified", action="store_true", help="Also return Being-H 200D unified actions for debugging/RTC cache.")
    parser.add_argument("--metadata-variant")
    parser.add_argument("--stats-selection-mode", default="auto")
    parser.add_argument("--disable-rtc", action="store_true")
    parser.add_argument("--log-obs-details", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from BeingH.inference_egovla.egovla_policy import EgoVLACompatibleBeingHPolicy
    from BeingH.inference_egovla.websocket_server import EgoVLAWebsocketPolicyServer

    instruction_template = (
        "{task_description}"
        if args.prompt_template == "short"
        else "According to the instruction '{task_description}', what's the micro-step actions in the next {k} steps?"
    )

    policy = EgoVLACompatibleBeingHPolicy(
        model_path=args.model_path,
        data_config_name=args.data_config_name,
        dataset_name=args.dataset_name,
        embodiment_tag=args.embodiment_tag,
        instruction_template=instruction_template,
        device=args.device,
        enable_rtc=not args.disable_rtc,
        metadata_variant=args.metadata_variant,
        stats_selection_mode=args.stats_selection_mode,
        state_slices=_load_json_arg(args.state_slices),
        action_slices=_load_json_arg(args.action_slices),
        action_state_keys=_load_json_arg(args.action_state_keys),
        image_key_map=_load_json_arg(args.image_key_map),
        input_state_format=args.input_state_format,
        fill_aux_state_from_hand=args.fill_aux_state_from_hand,
        keep_batch_dim=args.keep_batch_dim,
        wrist_side=args.wrist_side,
        return_action_unified=args.return_action_unified,
    )

    server = EgoVLAWebsocketPolicyServer(
        policy=policy,
        host=args.host,
        port=args.port,
        metadata=policy.metadata,
        log_obs_details=args.log_obs_details,
    )
    server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main()
