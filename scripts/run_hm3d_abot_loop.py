from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPLORE_AGENT_ROOT = PROJECT_ROOT / "explore_agent"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(EXPLORE_AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXPLORE_AGENT_ROOT))


DEFAULT_CONFIG = EXPLORE_AGENT_ROOT / "config" / "infer_habitat.yaml"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "hm3d_abot_loop_debug"
DEFAULT_MANUAL_ROUTE = PROJECT_ROOT / "hm3d_memory_pipeline" / "routes" / "manual_route.json"
DEFAULT_PROMPT = (
    "You are an embodied navigation agent. Given the current RGB observation, "
    "decide the next exploration action from: forward, turn_left, turn_right, stop. "
    "Output only one action."
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Minimal HM3D/Habitat RGB -> ABot model -> action -> step closed-loop demo."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Path to explore_agent/config/infer_habitat.yaml",
    )
    parser.add_argument("--max_steps", type=int, default=20)
    parser.add_argument(
        "--scene",
        type=str,
        default=None,
        help="Optional scene filter. Matches full scene path, basename, or stem within the Habitat dataset episodes.",
    )
    parser.add_argument("--save_every", type=int, default=1)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max_new_tokens", type=int, default=32)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    return parser


def load_yaml_config(config_path: Path) -> Dict[str, Any]:
    import yaml

    if not config_path.exists():
        raise FileNotFoundError(f"config does not exist: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def validate_model_path(config: Dict[str, Any]) -> Path:
    model_path_value = config.get("model_path")
    if not model_path_value:
        raise ValueError("model_path is missing in infer_habitat.yaml")
    model_path = Path(str(model_path_value)).expanduser()
    if not model_path.is_absolute():
        model_path = (PROJECT_ROOT / model_path).resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"model_path does not exist: {model_path}")
    return model_path


def resolve_device(device_arg: str) -> Optional[str]:
    if device_arg == "auto":
        return None
    return device_arg


def build_habitat_config() -> Any:
    from habitat_utils.vlnce_baselines.config.default import get_config

    habitat_yaml = EXPLORE_AGENT_ROOT / "config" / "habitat.yaml"
    habitat_ext_yaml = EXPLORE_AGENT_ROOT / "config" / "habitat_ext.yaml"
    return get_config(
        str(habitat_yaml),
        opts=["BASE_TASK_CONFIG_PATH", str(habitat_ext_yaml)],
    )


def validate_habitat_dataset_config(habitat_cfg: Any) -> List[str]:
    missing: List[str] = []
    data_path = str(habitat_cfg.TASK_CONFIG.DATASET.DATA_PATH)
    scenes_dir = str(habitat_cfg.TASK_CONFIG.DATASET.SCENES_DIR)
    if not data_path or "YOUR_START_POSE_GZ" in data_path:
        missing.append("explore_agent/config/habitat_ext.yaml -> DATASET.DATA_PATH")
    if not scenes_dir or "YOUR_SCENE_DIR" in scenes_dir:
        missing.append("explore_agent/config/habitat_ext.yaml -> DATASET.SCENES_DIR")
    return missing


def scene_matches(scene_filter: str, scene_id: str) -> bool:
    scene_path = Path(scene_id)
    scene_name = scene_path.name
    scene_stem = scene_path.stem
    return (
        scene_filter == scene_id
        or scene_filter == scene_name
        or scene_filter == scene_stem
        or scene_filter in scene_id
    )


def init_env(scene_filter: Optional[str]) -> Tuple[Any, Any]:
    try:
        from habitat import Env
        from habitat.datasets import make_dataset
    except ImportError as exc:
        raise ImportError(
            "habitat package is required for dataset-backed mode. "
            "Either install habitat in the current environment or pass "
            "--scene /path/to/scene.glb to use direct habitat_sim mode."
        ) from exc

    habitat_cfg = build_habitat_config()
    missing = validate_habitat_dataset_config(habitat_cfg)
    if missing:
        missing_text = "\n".join(f"- {item}" for item in missing)
        raise ValueError(
            "Habitat dataset config is incomplete for run_hm3d_abot_loop.py.\n"
            f"{missing_text}"
        )

    dataset = make_dataset(
        id_dataset=habitat_cfg.TASK_CONFIG.DATASET.TYPE,
        config=habitat_cfg.TASK_CONFIG.DATASET,
    )
    dataset.episodes.sort(key=lambda ep: ep.episode_id)
    if scene_filter:
        filtered_episodes = [
            episode for episode in dataset.episodes if scene_matches(scene_filter, episode.scene_id)
        ]
        if not filtered_episodes:
            raise ValueError(
                f"No Habitat episodes matched --scene {scene_filter!r}. "
                "Pass a scene basename/stem present in the dataset episodes."
            )
        dataset.episodes = filtered_episodes
    env = Env(habitat_cfg.TASK_CONFIG, dataset)
    return env, habitat_cfg


def load_default_direct_start_pose() -> Tuple[List[float], float, Optional[Path]]:
    if DEFAULT_MANUAL_ROUTE.exists():
        with DEFAULT_MANUAL_ROUTE.open("r", encoding="utf-8") as handle:
            route = json.load(handle)
        start_pose = route.get("start_pose", {})
        position = start_pose.get("position", [0.0, 0.0, 0.0])
        yaw = float(start_pose.get("yaw", 0.0))
        return [float(v) for v in position], yaw, DEFAULT_MANUAL_ROUTE
    return [0.0, 0.0, 0.0], 0.0, None


def init_direct_scene_runner(scene_path: str) -> Tuple[Any, Dict[str, Any]]:
    try:
        from hm3d_memory_pipeline.hm3d_memory.habitat_runner import HabitatFixedRouteRunner
    except ImportError as exc:
        raise ImportError(
            "habitat_sim is required for direct-scene mode. "
            "Install Habitat-Sim in the current environment first."
        ) from exc

    scene_file = Path(scene_path).expanduser().resolve()
    if not scene_file.exists():
        raise FileNotFoundError(f"--scene path does not exist: {scene_file}")

    camera_cfg = {
        "width": 720,
        "height": 640,
        "hfov": 110,
        "sensor_height": 0.5,
        "use_fisheye": False,
    }
    sensors_cfg = {"rgb": True, "depth": True, "semantic": False}
    runner_cfg = {
        "scene_path": str(scene_file),
        "camera": camera_cfg,
        "sensors": sensors_cfg,
    }
    runner = HabitatFixedRouteRunner(runner_cfg)
    start_position, start_yaw, route_source = load_default_direct_start_pose()
    runner.set_agent_pose(start_position, start_yaw)
    meta = {
        "scene_path": str(scene_file),
        "start_position": start_position,
        "start_yaw": start_yaw,
        "start_pose_source": str(route_source) if route_source else None,
    }
    return runner, meta


def sanitize_rgb(array: Any) -> Any:
    import numpy as np

    rgb = np.asarray(array)
    if rgb.ndim == 3 and rgb.shape[-1] >= 3:
        return rgb[..., :3].astype(np.uint8)
    raise ValueError(f"Expected RGB observation with shape HxWx3+, got {rgb.shape}")


def sanitize_depth(array: Any) -> Any:
    import numpy as np

    depth = np.asarray(array).astype("float32")
    if depth.ndim == 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    return depth


def get_pose_record_from_state(state: Any) -> Dict[str, Any]:
    import math

    rotation = state.rotation
    x = float(rotation.x)
    y = float(rotation.y)
    z = float(rotation.z)
    w = float(rotation.w)
    yaw = math.atan2(2.0 * (w * y + x * z), 1.0 - 2.0 * (y * y + z * z))
    return {
        "habitat_position": [float(v) for v in state.position.tolist()],
        "habitat_rotation_xyzw": [x, y, z, w],
        "yaw_rad": float(yaw),
    }


def get_pose_record(env: Any) -> Dict[str, Any]:
    return get_pose_record_from_state(env._sim.get_agent_state())


def gather_view_images(obs: Dict[str, Any]) -> Tuple[List[Any], Dict[str, Any]]:
    from PIL import Image

    ordered_keys = ["left", "front", "right", "back"]
    available_images: Dict[str, Any] = {}
    pil_images: List[Any] = []
    for key in ordered_keys:
        if key in obs:
            rgb = sanitize_rgb(obs[key])
            available_images[key] = rgb
            pil_images.append(Image.fromarray(rgb))
    if not pil_images and "rgb" in obs:
        rgb = sanitize_rgb(obs["rgb"])
        available_images["front"] = rgb
        pil_images.append(Image.fromarray(rgb))
    if not pil_images:
        raise KeyError("No RGB observations found. Expected one of: front/left/right/back or rgb.")
    return pil_images, available_images


def normalize_direct_obs(obs: Dict[str, Any]) -> Dict[str, Any]:
    normalized: Dict[str, Any] = {}
    for key, value in obs.items():
        if key == "collided":
            normalized[key] = value
        elif key.startswith("rgb_"):
            normalized[key.replace("rgb_", "", 1)] = value
        else:
            normalized[key] = value
    return normalized


def parse_action(model_output: str) -> str:
    text = model_output.strip().lower()
    patterns = [
        ("turn_left", [r"\bturn[_ ]left\b", r"\bleft\b"]),
        ("turn_right", [r"\bturn[_ ]right\b", r"\bright\b"]),
        ("stop", [r"\bstop\b"]),
        ("forward", [r"\bmove[_ ]forward\b", r"\bforward\b"]),
    ]
    for action_name, regex_list in patterns:
        if any(re.search(regex, text) for regex in regex_list):
            return action_name
    return "forward"


def maybe_override_action_with_depth(action: str, obs: Dict[str, Any], min_clearance: float = 0.40) -> Tuple[str, Optional[str]]:
    import numpy as np

    if action != "forward" or "depth_front" not in obs:
        return action, None
    depth = sanitize_depth(obs["depth_front"])
    valid = depth[np.isfinite(depth)]
    if valid.size == 0:
        return action, None
    front_distance = float(np.nanpercentile(valid, 20))
    if front_distance < min_clearance:
        return "turn_left", f"depth_front_blocked:{front_distance:.3f}"
    return action, None


def habitat_action_name(action: str) -> str:
    mapping = {
        "forward": "MOVE_FORWARD",
        "turn_left": "TURN_LEFT",
        "turn_right": "TURN_RIGHT",
        "stop": "STOP",
    }
    return mapping[action]


def habitat_sim_action_name(action: str) -> str:
    mapping = {
        "forward": "move_forward",
        "turn_left": "turn_left",
        "turn_right": "turn_right",
        "stop": "stop",
    }
    return mapping[action]


def save_step_images(step_dir: Path, view_arrays: Dict[str, Any]) -> Dict[str, str]:
    from PIL import Image

    image_paths: Dict[str, str] = {}
    for key, array in view_arrays.items():
        image_path = step_dir / f"{key}.png"
        Image.fromarray(array).save(image_path)
        image_paths[key] = str(image_path)
    return image_paths


def run_loop(args: argparse.Namespace) -> Dict[str, Any]:
    try:
        from modules.model_qwen2_5 import QwenModel2_5
    except ImportError as exc:
        raise ImportError(
            "ABot model dependencies are missing. Ensure the current environment has "
            "torch, transformers, and qwen_vl_utils installed."
        ) from exc

    config = load_yaml_config(args.config)
    model_path = validate_model_path(config)

    output_dir = args.output_dir.resolve()
    images_root = output_dir / "images"
    output_dir.mkdir(parents=True, exist_ok=True)
    images_root.mkdir(parents=True, exist_ok=True)

    model = QwenModel2_5(str(model_path), device=resolve_device(args.device))

    trajectory: List[Dict[str, Any]] = []
    action_counts = {"forward": 0, "turn_left": 0, "turn_right": 0, "stop": 0}
    habitat_cfg = None
    dataset_meta: Dict[str, Any] = {}
    direct_runner = None
    env = None

    use_direct_scene = bool(args.scene and Path(args.scene).expanduser().exists())
    try:
        if use_direct_scene:
            direct_runner, dataset_meta = init_direct_scene_runner(args.scene)
            obs = normalize_direct_obs(direct_runner.get_observations())
            scene_id = dataset_meta["scene_path"]
            episode_id = "direct_scene_loop"
        else:
            env, habitat_cfg = init_env(args.scene)
            obs = env.reset()
            scene_id = env.current_episode.scene_id
            episode_id = env.current_episode.episode_id

        for step_idx in range(args.max_steps):
            if direct_runner is not None:
                pose_record = get_pose_record_from_state(direct_runner.agent.get_state())
            else:
                pose_record = get_pose_record(env)
            pil_images, view_arrays = gather_view_images(obs)
            messages, _, _ = model.qwen_data_pack(pil_images, DEFAULT_PROMPT)
            raw_output = model.qwen_infer(messages, max_new_tokens=args.max_new_tokens)[0]
            parsed_action = parse_action(raw_output)
            executed_action, override_reason = maybe_override_action_with_depth(parsed_action, obs)
            action_counts[executed_action] += 1

            step_dir = images_root / f"step_{step_idx:06d}"
            image_paths: Dict[str, str] = {}
            if step_idx % max(1, args.save_every) == 0:
                step_dir.mkdir(parents=True, exist_ok=True)
                image_paths = save_step_images(step_dir, view_arrays)

            pre_position = pose_record["habitat_position"]
            record = {
                "step_id": step_idx,
                "scene_id": scene_id,
                "episode_id": episode_id,
                "pose": pose_record,
                "model_raw_output": raw_output,
                "parsed_action": parsed_action,
                "executed_action": executed_action,
                "action_override_reason": override_reason,
                "image_paths": image_paths,
            }

            trajectory.append(record)
            if executed_action == "stop":
                break

            if direct_runner is not None:
                raw_next_obs = direct_runner.sim.step(habitat_sim_action_name(executed_action))
                obs = normalize_direct_obs(raw_next_obs)
                post_position = get_pose_record_from_state(direct_runner.agent.get_state())["habitat_position"]
                collided = bool(obs.get("collided", False))
                episode_over = False
            else:
                obs = env.step({"action": habitat_action_name(executed_action)})
                post_position = get_pose_record(env)["habitat_position"]
                collided = False
                if executed_action == "forward":
                    delta = sum((float(a) - float(b)) ** 2 for a, b in zip(pre_position, post_position)) ** 0.5
                    collided = delta < 1e-4
                episode_over = bool(env.episode_over)
            record["post_step_habitat_position"] = post_position
            record["collision_detected"] = collided
            record["episode_over"] = episode_over
            if episode_over:
                break
    finally:
        if env is not None:
            env.close()
        if direct_runner is not None:
            direct_runner.close()

    trajectory_path = output_dir / "trajectory.json"
    with trajectory_path.open("w", encoding="utf-8") as handle:
        json.dump(trajectory, handle, indent=2)

    summary = {
        "scene_filter": args.scene,
        "scene_id": trajectory[0]["scene_id"] if trajectory else None,
        "episode_id": trajectory[0]["episode_id"] if trajectory else None,
        "total_steps": len(trajectory),
        "mode": "direct_scene" if use_direct_scene else "habitat_env",
        "output_dir": str(output_dir),
        "trajectory_json": str(trajectory_path),
        "model_path": str(model_path),
        "config_path": str(args.config.resolve()),
        "dataset_data_path": str(habitat_cfg.TASK_CONFIG.DATASET.DATA_PATH) if habitat_cfg is not None else None,
        "scenes_dir": str(habitat_cfg.TASK_CONFIG.DATASET.SCENES_DIR) if habitat_cfg is not None else None,
        "direct_scene_meta": dataset_meta if use_direct_scene else None,
        "action_counts": action_counts,
    }
    summary_path = output_dir / "run_meta.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    return summary


def main() -> None:
    args = build_parser().parse_args()
    summary = run_loop(args)
    print(f"total_steps: {summary['total_steps']}")
    print(f"scene_id: {summary['scene_id']}")
    print(f"episode_id: {summary['episode_id']}")
    print(f"trajectory_json: {summary['trajectory_json']}")
    print(f"output_dir: {summary['output_dir']}")
    print(f"action_counts: {summary['action_counts']}")


if __name__ == "__main__":
    main()
