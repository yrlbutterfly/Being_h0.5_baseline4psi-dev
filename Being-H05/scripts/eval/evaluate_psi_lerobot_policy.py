#!/usr/bin/env python3
"""Evaluate a Being-H0.5 checkpoint on converted PsiRobot LeRobot episodes.

The script samples frames from a converted Being-H LeRobot dataset, feeds the
current observation into a Being-H policy, and compares predicted action chunks
against the dataset action labels. Both prediction and labels are reconstructed
into:

  - left/right EEF target position in the training camera frame
  - left/right EEF target axis-angle rotation in the training camera frame
  - left/right Ruiyan fingertip points, anchored at the EEF frame

Example:
    python3 Being_h0.5_baseline4psi/Being-H05/scripts/eval/evaluate_psi_lerobot_policy.py \
        --dataset /share_data/yeyuyao/beingh0.5_data/Place_object_into_box \
        --model-path /share_data/yanruilin/Being_h0.5_baseline4psi/Being-H05/outputs/debug/post-psi_debug_Being-H05-2B_chunk-16_20260512_163049/0070000 \
        --beingh-source-path /share_data/yanruilin/Being_h0.5_baseline4psi/Being-H05 \
        --infer-source-path /share_data/yanruilin/Being_h0.5_infer4psi/src/beingh_model_interface \
        --teleop-convert-dir /share_data/yanruilin/teleop-data-convert \
        --data-config-name psi_robot \
        --dataset-name psi_robot_posttrain \
        --embodiment-tag new_embodiment \
        --device cuda \
        --max-samples 20 \
        --stride 30 \
        --horizon 16 \
        --output-dir /tmp/beingh_eval
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import matplotlib
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


RAW_VIDEO_KEYS = ("observation.images.image", "observation.images.breast_image")
POLICY_VIDEO_KEYS = ("video.head_view", "video.chest_view")
POLICY_STATE_KEYS = (
    "state.eef_position",
    "state.eef_rotation",
    "state.dexhand_position",
    "state.left_eef_position",
    "state.left_eef_rotation",
    "state.left_dexhand_position",
)
POLICY_ACTION_KEYS = (
    "action.eef_position",
    "action.eef_rotation",
    "action.dexhand_position",
    "action.left_eef_position",
    "action.left_eef_rotation",
    "action.left_dexhand_position",
)
FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")


@dataclass
class Geometry:
    left_pos: np.ndarray
    right_pos: np.ndarray
    left_rotvec: np.ndarray
    right_rotvec: np.ndarray
    left_tips: np.ndarray
    right_tips: np.ndarray


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def stack_column(df: pd.DataFrame, key: str) -> np.ndarray:
    return np.stack([np.asarray(v, dtype=np.float32) for v in df[key].to_numpy()]).astype(np.float32)


def read_video_frame(path: Path, frame_index: int) -> np.ndarray | None:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("OpenCV is required to read dataset mp4 files. Install python package 'opencv-python'.") from exc

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
    ok, frame_bgr = cap.read()
    cap.release()
    if not ok:
        return None
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)


def raw_state_to_policy_obs(state: np.ndarray, head: np.ndarray, chest: np.ndarray, instruction: str) -> dict[str, Any]:
    return {
        "state.eef_position": state[3:6].astype(np.float32),
        "state.eef_rotation": state[9:12].astype(np.float32),
        "state.dexhand_position": state[18:24].astype(np.float32),
        "state.left_eef_position": state[0:3].astype(np.float32),
        "state.left_eef_rotation": state[6:9].astype(np.float32),
        "state.left_dexhand_position": state[12:18].astype(np.float32),
        "video.head_view": np.asarray(head, dtype=np.uint8),
        "video.chest_view": np.asarray(chest, dtype=np.uint8),
        "language.instruction": instruction,
    }


def raw_action_to_policy_action(action: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "action.eef_position": action[3:6].astype(np.float32),
        "action.eef_rotation": action[9:12].astype(np.float32),
        "action.dexhand_position": action[18:24].astype(np.float32),
        "action.left_eef_position": action[0:3].astype(np.float32),
        "action.left_eef_rotation": action[6:9].astype(np.float32),
        "action.left_dexhand_position": action[12:18].astype(np.float32),
    }


def normalize_action_result(result: Mapping[str, Any], horizon: int) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for key in POLICY_ACTION_KEYS:
        if key not in result:
            raise KeyError(f"Policy result is missing {key}; got keys={sorted(result.keys())}")
        arr = np.asarray(result[key], dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        out[key] = arr[:horizon]
    return out


class HandTipProjector:
    """Project Ruiyan joint targets to fingertip points in an EEF frame."""

    def __init__(self, teleop_convert_dir: Path) -> None:
        sys.path.insert(0, str(teleop_convert_dir / "ruiyan_hand"))
        from hand_fk import HandFK

        with contextlib.redirect_stdout(io.StringIO()):
            self.left_fk = HandFK(hand_type="left", enable_viewer=False)
            self.right_fk = HandFK(hand_type="right", enable_viewer=False)

    @staticmethod
    def _tips_local(hand_fk: Any, joints: np.ndarray, hand_units: str) -> np.ndarray:
        normalized = hand_units.lower() in {"normalized", "normalize", "norm"}
        result = hand_fk.compute_fk(np.asarray(joints, dtype=np.float32), use_normalized=normalized)
        return np.stack([np.asarray(result[name]["pos"], dtype=np.float32) for name in FINGER_NAMES], axis=0)

    def tips_in_camera(
        self,
        side: str,
        eef_pos: np.ndarray,
        eef_rotvec: np.ndarray,
        joints: np.ndarray,
        hand_units: str,
    ) -> np.ndarray:
        fk = self.left_fk if side == "left" else self.right_fk
        local = self._tips_local(fk, joints, hand_units)
        rot = R.from_rotvec(np.asarray(eef_rotvec, dtype=np.float32)).as_matrix().astype(np.float32)
        return np.asarray(eef_pos, dtype=np.float32).reshape(1, 3) + local @ rot.T


def action_to_geometry(
    base_state: np.ndarray,
    action: Mapping[str, np.ndarray],
    tips: HandTipProjector,
    hand_units: str,
) -> Geometry:
    left_pos = base_state[0:3] + action["action.left_eef_position"]
    right_pos = base_state[3:6] + action["action.eef_position"]

    left_current = R.from_rotvec(base_state[6:9])
    right_current = R.from_rotvec(base_state[9:12])
    left_rot = (left_current * R.from_rotvec(action["action.left_eef_rotation"])).as_rotvec().astype(np.float32)
    right_rot = (right_current * R.from_rotvec(action["action.eef_rotation"])).as_rotvec().astype(np.float32)

    left_joints = action["action.left_dexhand_position"]
    right_joints = action["action.dexhand_position"]
    return Geometry(
        left_pos=left_pos.astype(np.float32),
        right_pos=right_pos.astype(np.float32),
        left_rotvec=left_rot,
        right_rotvec=right_rot,
        left_tips=tips.tips_in_camera("left", left_pos, left_rot, left_joints, hand_units),
        right_tips=tips.tips_in_camera("right", right_pos, right_rot, right_joints, hand_units),
    )


def geometry_errors(pred: Geometry, gt: Geometry) -> dict[str, float]:
    left_rot_err = (R.from_rotvec(gt.left_rotvec).inv() * R.from_rotvec(pred.left_rotvec)).magnitude()
    right_rot_err = (R.from_rotvec(gt.right_rotvec).inv() * R.from_rotvec(pred.right_rotvec)).magnitude()
    left_tip_dist = np.linalg.norm(pred.left_tips - gt.left_tips, axis=1)
    right_tip_dist = np.linalg.norm(pred.right_tips - gt.right_tips, axis=1)
    return {
        "left_pos_err_m": float(np.linalg.norm(pred.left_pos - gt.left_pos)),
        "right_pos_err_m": float(np.linalg.norm(pred.right_pos - gt.right_pos)),
        "left_rot_err_rad": float(left_rot_err),
        "right_rot_err_rad": float(right_rot_err),
        "left_tip_mean_err_m": float(left_tip_dist.mean()),
        "right_tip_mean_err_m": float(right_tip_dist.mean()),
        "left_tip_max_err_m": float(left_tip_dist.max()),
        "right_tip_max_err_m": float(right_tip_dist.max()),
    }


class LeRobotDataset:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.info = load_json(self.root / "meta" / "info.json")
        self.episodes = load_jsonl(self.root / "meta" / "episodes.jsonl")
        self.tasks = {int(t["task_index"]): t.get("task", "") for t in load_jsonl(self.root / "meta" / "tasks.jsonl")}
        self.ep_by_idx = {int(ep["episode_index"]): ep for ep in self.episodes}

    def parquet_path(self, episode_index: int) -> Path:
        chunk = episode_index // int(self.info.get("chunks_size", 1000))
        return self.root / self.info["data_path"].format(episode_chunk=chunk, episode_index=episode_index)

    def video_path(self, episode_index: int, video_key: str) -> Path:
        chunk = episode_index // int(self.info.get("chunks_size", 1000))
        return self.root / self.info["video_path"].format(
            episode_chunk=chunk,
            episode_index=episode_index,
            video_key=video_key,
        )

    def instruction_for_episode(self, episode_index: int) -> str:
        ep = self.ep_by_idx[episode_index]
        tasks = ep.get("tasks", [])
        if tasks:
            return self.tasks.get(int(tasks[0]), str(tasks[0]))
        return str(ep.get("task_name") or ep.get("episode_name") or "unknown task").replace("_", " ")


def load_policy(args: argparse.Namespace):
    sys.path.insert(0, str(args.infer_source_path))
    from beingh_model_interface.policy_client import LocalBeingHPolicyClient

    return LocalBeingHPolicyClient(
        model_path=str(args.model_path),
        beingh_source_path=str(args.beingh_source_path),
        data_config_name=args.data_config_name,
        dataset_name=args.dataset_name,
        embodiment_tag=args.embodiment_tag,
        prompt_template=args.prompt_template,
        device=args.device,
        metadata_variant=args.metadata_variant or None,
        stats_selection_mode=args.stats_selection_mode,
        enable_rtc=args.enable_rtc,
        use_fixed_view=args.use_fixed_view,
        max_view_num=args.max_view_num,
        allow_synthetic_metadata=args.allow_synthetic_metadata,
    )


def select_samples(dataset: LeRobotDataset, args: argparse.Namespace) -> list[tuple[int, int]]:
    if args.episode_indices:
        episode_indices = [int(x) for x in args.episode_indices.split(",") if x.strip()]
    else:
        episode_indices = [int(ep["episode_index"]) for ep in dataset.episodes[: args.num_episodes]]

    samples: list[tuple[int, int]] = []
    for episode_index in episode_indices:
        df = pd.read_parquet(dataset.parquet_path(episode_index), columns=["frame_index"])
        last_start = max(0, len(df) - args.horizon)
        frame = min(args.start_frame, last_start)
        while frame <= last_start:
            samples.append((episode_index, frame))
            if args.max_samples and len(samples) >= args.max_samples:
                return samples
            frame += args.stride
    return samples


def plot_sample(
    out_path: Path,
    head_frame: np.ndarray | None,
    episode_index: int,
    frame_index: int,
    pred_geoms: list[Geometry],
    gt_geoms: list[Geometry],
    rows: list[dict[str, float]],
) -> None:
    fig = plt.figure(figsize=(14, 7))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.2, 1.2, 1.0])

    ax_img = fig.add_subplot(gs[:, 0])
    if head_frame is not None:
        ax_img.imshow(head_frame)
    ax_img.set_title(f"episode {episode_index}, frame {frame_index}")
    ax_img.axis("off")

    ax3d = fig.add_subplot(gs[:, 1], projection="3d")
    for side, color in (("left", "tab:blue"), ("right", "tab:red")):
        gt_pos = np.stack([getattr(g, f"{side}_pos") for g in gt_geoms], axis=0)
        pr_pos = np.stack([getattr(g, f"{side}_pos") for g in pred_geoms], axis=0)
        ax3d.plot(gt_pos[:, 0], gt_pos[:, 1], gt_pos[:, 2], color=color, linestyle="-", label=f"GT {side}")
        ax3d.plot(pr_pos[:, 0], pr_pos[:, 1], pr_pos[:, 2], color=color, linestyle="--", label=f"Pred {side}")
        ax3d.scatter(gt_pos[0, 0], gt_pos[0, 1], gt_pos[0, 2], color=color, marker="o")
        ax3d.scatter(pr_pos[0, 0], pr_pos[0, 1], pr_pos[0, 2], color=color, marker="x")
        gt_tips = getattr(gt_geoms[0], f"{side}_tips")
        pr_tips = getattr(pred_geoms[0], f"{side}_tips")
        ax3d.scatter(gt_tips[:, 0], gt_tips[:, 1], gt_tips[:, 2], color=color, alpha=0.45, s=18)
        ax3d.scatter(pr_tips[:, 0], pr_tips[:, 1], pr_tips[:, 2], color=color, alpha=0.9, s=18, marker="x")
    ax3d.set_xlabel("x")
    ax3d.set_ylabel("y")
    ax3d.set_zlabel("z")
    ax3d.set_title("EEF targets and first-step fingertips")
    ax3d.legend(loc="upper left", fontsize=8)

    horizons = [int(r["horizon_index"]) for r in rows]
    ax_pos = fig.add_subplot(gs[0, 2])
    ax_pos.plot(horizons, [r["left_pos_err_m"] * 1000 for r in rows], label="left")
    ax_pos.plot(horizons, [r["right_pos_err_m"] * 1000 for r in rows], label="right")
    ax_pos.set_title("wrist position error")
    ax_pos.set_xlabel("horizon")
    ax_pos.set_ylabel("mm")
    ax_pos.grid(True, alpha=0.3)
    ax_pos.legend(fontsize=8)

    ax_tip = fig.add_subplot(gs[1, 2])
    ax_tip.plot(horizons, [r["left_tip_mean_err_m"] * 1000 for r in rows], label="left")
    ax_tip.plot(horizons, [r["right_tip_mean_err_m"] * 1000 for r in rows], label="right")
    ax_tip.set_title("mean fingertip error")
    ax_tip.set_xlabel("horizon")
    ax_tip.set_ylabel("mm")
    ax_tip.grid(True, alpha=0.3)
    ax_tip.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def summarize(rows: list[dict[str, float]]) -> dict[str, Any]:
    numeric_keys = [
        "left_pos_err_m",
        "right_pos_err_m",
        "left_rot_err_rad",
        "right_rot_err_rad",
        "left_tip_mean_err_m",
        "right_tip_mean_err_m",
        "left_tip_max_err_m",
        "right_tip_max_err_m",
    ]
    summary: dict[str, Any] = {"num_rows": len(rows)}
    if not rows:
        return summary
    for key in numeric_keys:
        arr = np.asarray([float(r[key]) for r in rows], dtype=np.float64)
        summary[key] = {
            "mean": float(arr.mean()),
            "median": float(np.median(arr)),
            "p90": float(np.quantile(arr, 0.90)),
            "max": float(arr.max()),
        }
    return summary


def run(args: argparse.Namespace) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset = LeRobotDataset(args.dataset)
    tips = HandTipProjector(args.teleop_convert_dir)
    policy = load_policy(args)
    samples = select_samples(dataset, args)
    if not samples:
        raise SystemExit("No evaluation samples selected.")

    rows: list[dict[str, float]] = []
    for sample_idx, (episode_index, frame_index) in enumerate(samples):
        df = pd.read_parquet(dataset.parquet_path(episode_index))
        states = stack_column(df, "observation.state")
        actions = stack_column(df, "action")
        instruction = dataset.instruction_for_episode(episode_index)
        hand_units = str(dataset.ep_by_idx[episode_index].get("hand_joint_units", "radian"))

        head = read_video_frame(dataset.video_path(episode_index, RAW_VIDEO_KEYS[0]), frame_index)
        chest = read_video_frame(dataset.video_path(episode_index, RAW_VIDEO_KEYS[1]), frame_index)
        if head is None or chest is None:
            raise RuntimeError(f"Failed to read videos for episode={episode_index}, frame={frame_index}")

        obs = raw_state_to_policy_obs(states[frame_index], head, chest, instruction)
        result = policy.get_action(obs)
        pred = normalize_action_result(result, args.horizon)

        sample_rows: list[dict[str, float]] = []
        pred_geoms: list[Geometry] = []
        gt_geoms: list[Geometry] = []
        pred_horizon = min(arr.shape[0] for arr in pred.values())
        max_h = min(args.horizon, pred_horizon, len(states) - frame_index)
        for h in range(max_h):
            base_index = frame_index + h if args.compare_mode == "label_step" else frame_index
            gt_index = frame_index + h
            gt_action = raw_action_to_policy_action(actions[gt_index])
            pred_action = {key: pred[key][h] for key in POLICY_ACTION_KEYS}
            gt_geom = action_to_geometry(states[base_index], gt_action, tips, hand_units)
            pred_geom = action_to_geometry(states[base_index], pred_action, tips, hand_units)
            err = geometry_errors(pred_geom, gt_geom)
            row = {
                "sample_index": sample_idx,
                "episode_index": episode_index,
                "frame_index": frame_index,
                "horizon_index": h,
                "gt_frame_index": gt_index,
                **err,
            }
            rows.append(row)
            sample_rows.append(row)
            gt_geoms.append(gt_geom)
            pred_geoms.append(pred_geom)

        if sample_idx < args.num_visualizations:
            plot_sample(
                args.output_dir / f"sample_{sample_idx:04d}_ep{episode_index}_f{frame_index}.png",
                head,
                episode_index,
                frame_index,
                pred_geoms,
                gt_geoms,
                sample_rows,
            )
        print(
            f"[{sample_idx + 1}/{len(samples)}] ep={episode_index} frame={frame_index} "
            f"left_pos={np.mean([r['left_pos_err_m'] for r in sample_rows]) * 1000:.1f}mm "
            f"right_pos={np.mean([r['right_pos_err_m'] for r in sample_rows]) * 1000:.1f}mm "
            f"left_tip={np.mean([r['left_tip_mean_err_m'] for r in sample_rows]) * 1000:.1f}mm "
            f"right_tip={np.mean([r['right_tip_mean_err_m'] for r in sample_rows]) * 1000:.1f}mm"
        )

    csv_path = args.output_dir / "metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = summarize(rows)
    summary.update(
        {
            "dataset": str(dataset.root),
            "model_path": str(args.model_path),
            "compare_mode": args.compare_mode,
            "num_samples": len(samples),
            "horizon": args.horizon,
        }
    )
    with (args.output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nWrote {csv_path}")
    print(f"Wrote {args.output_dir / 'summary.json'}")
    print(f"Visualizations: {args.output_dir / 'sample_*.png'}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Converted Being-H LeRobot dataset root.")
    parser.add_argument("--model-path", type=Path, required=True, help="Being-H checkpoint directory.")
    parser.add_argument("--beingh-source-path", type=Path, required=True, help="Being-H source repo root.")
    parser.add_argument(
        "--infer-source-path",
        type=Path,
        default=Path("/share_data/yanruilin/Being_h0.5_infer4psi/src/beingh_model_interface"),
        help="Path containing the beingh_model_interface Python package.",
    )
    parser.add_argument(
        "--teleop-convert-dir",
        type=Path,
        default=Path("/share_data/yanruilin/teleop-data-convert"),
        help="teleop-data-convert root, used for Ruiyan HandFK.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-config-name", default="psi_robot")
    parser.add_argument("--dataset-name", default="psi_robot_posttrain")
    parser.add_argument("--embodiment-tag", default="new_embodiment")
    parser.add_argument("--prompt-template", choices=["short", "long"], default="long")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--metadata-variant", default="")
    parser.add_argument("--stats-selection-mode", default="auto")
    parser.add_argument("--enable-rtc", action="store_true", help="Enable RTC in the policy wrapper. No prev_chunk is sent.")
    parser.add_argument("--use-fixed-view", action="store_true")
    parser.add_argument("--max-view-num", type=int, default=-1)
    parser.add_argument("--allow-synthetic-metadata", action="store_true")
    parser.add_argument("--episode-indices", default="", help="Comma-separated episode indices. Defaults to first --num-episodes.")
    parser.add_argument("--num-episodes", type=int, default=1)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--stride", type=int, default=30)
    parser.add_argument("--max-samples", type=int, default=20)
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--num-visualizations", type=int, default=12)
    parser.add_argument(
        "--compare-mode",
        choices=["label_step", "current_state"],
        default="label_step",
        help=(
            "label_step compares pred[k] with dataset action[t+k] using state[t+k] as the "
            "relative-action base, matching the training label sampling. current_state uses "
            "state[t] as the base for all k, closer to the current robot action mapper."
        ),
    )
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
