from __future__ import annotations

import argparse
import json
import math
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
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "hm3d_abot_memory_debug"
DEFAULT_MANUAL_ROUTE = PROJECT_ROOT / "hm3d_memory_pipeline" / "routes" / "manual_route.json"
DEFAULT_ACTION_SEQUENCE = ["forward", "turn_left", "forward", "turn_right"]

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Minimal HM3D direct-scene ABot memory-node builder with fixed actions."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--scene", type=str, required=True)
    parser.add_argument("--max_steps", type=int, default=20)
    parser.add_argument("--save_every", type=int, default=1)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument(
        "--action_sequence",
        type=str,
        default=",".join(DEFAULT_ACTION_SEQUENCE),
        help="Comma-separated fixed action sequence, e.g. forward,turn_left,forward,turn_right",
    )
    parser.add_argument("--direction_offset_m", type=float, default=1.0)
    parser.add_argument("--min_node_dist", type=float, default=1.0)
    parser.add_argument("--force_node_every", type=int, default=0)
    parser.add_argument("--strict_node_gate", action="store_true")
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
    from hm3d_memory_pipeline.hm3d_memory.habitat_runner import HabitatFixedRouteRunner

    scene_file = Path(scene_path).expanduser().resolve()
    if not scene_file.exists():
        raise FileNotFoundError(f"--scene path does not exist: {scene_file}")

    runner_cfg = {
        "scene_path": str(scene_file),
        "camera": {
            "width": 720,
            "height": 640,
            "hfov": 110,
            "sensor_height": 0.5,
            "use_fisheye": False,
        },
        "sensors": {"rgb": True, "depth": False, "semantic": False},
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


def sanitize_rgb(array: Any) -> Any:
    import numpy as np

    rgb = np.asarray(array)
    if rgb.ndim == 3 and rgb.shape[-1] >= 3:
        return rgb[..., :3].astype(np.uint8)
    raise ValueError(f"Expected RGB observation with shape HxWx3+, got {rgb.shape}")


def get_pose_record_from_state(state: Any) -> Dict[str, Any]:
    rotation = state.rotation
    x = float(rotation.x)
    y = float(rotation.y)
    z = float(rotation.z)
    w = float(rotation.w)
    yaw = math.atan2(2.0 * (w * y + x * z), 1.0 - 2.0 * (y * y + z * z))
    return {
        "position": [float(v) for v in state.position.tolist()],
        "rotation_xyzw": [x, y, z, w],
        "yaw": float(yaw),
    }


def gather_view_images(obs: Dict[str, Any]) -> Tuple[List[Any], Dict[str, Any]]:
    from PIL import Image

    save_order = ["front", "left", "right", "back"]
    qwen_order = ["left", "front", "right", "back"]
    available: Dict[str, Any] = {}
    for key in save_order:
        if key not in obs:
            raise KeyError(f"Missing expected RGB view: {key}")
        available[key] = sanitize_rgb(obs[key])
    pil_images = [Image.fromarray(available[key]) for key in qwen_order]
    return pil_images, available


def save_step_images(step_dir: Path, view_arrays: Dict[str, Any]) -> Dict[str, str]:
    from PIL import Image

    image_paths: Dict[str, str] = {}
    for key, array in view_arrays.items():
        image_path = step_dir / f"{key}.png"
        Image.fromarray(array).save(image_path)
        image_paths[key] = str(image_path)
    return image_paths


def parse_scene_output(
    raw_output: str,
    pose: Dict[str, Any],
    image_height: int,
    image_width: int,
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    from utils.prompt import parse_scene_answer

    cur_position = pose["position"]
    cur_pos_2d = [float(cur_position[0]), float(cur_position[2])]
    cur_yaw = float(pose["yaw"])
    scale_height = 400.0 / float(image_height)
    scale_width = 450.0 / float(image_width)
    parsed_scene = parse_scene_answer(raw_output, cur_pos_2d, cur_yaw, scale_height, scale_width)

    candidate = {
        "should_create_node": False,
        "node_type": "normal",
        "room_type": "unknown",
        "direction": "current",
        "objects": [],
        "reason": "",
        "source": "fallback",
    }

    if parsed_scene is not None:
        scene_type = str(parsed_scene.get("type", "normal")).strip().lower()
        room_type = str(parsed_scene.get("room type", "unknown")).strip().lower()
        pixel_nodes = parsed_scene.get("pixel nodes", {})
        edges = parsed_scene.get("edges", [])
        candidate.update(
            {
                "should_create_node": True,
                "node_type": map_scene_type(scene_type),
                "room_type": room_type,
                "direction": infer_direction_from_pixel_nodes(pixel_nodes),
                "objects": [],
                "reason": f"parsed_scene:type={scene_type},room={room_type},edges={len(edges)}",
                "source": "parse_scene_answer",
            }
        )
        return parsed_scene, candidate

    lowered = raw_output.lower()
    node_type = extract_node_type_from_text(lowered)
    direction = extract_direction_from_text(lowered)
    room_type = extract_room_type_from_text(lowered)
    objects = extract_objects_from_text(lowered)
    should_create = any(
        token in lowered
        for token in ["room", "normal", "door", "intersection", "front", "left", "right", "back", "object"]
    )
    candidate.update(
        {
            "should_create_node": should_create,
            "node_type": node_type,
            "room_type": room_type,
            "direction": direction,
            "objects": objects,
            "reason": "fallback_keyword_match" if should_create else "no_candidate_keywords",
        }
    )
    return None, candidate


def map_scene_type(scene_type: str) -> str:
    if "intersection" in scene_type or "cross" in scene_type:
        return "intersection"
    if "room" in scene_type:
        return "room"
    if "door" in scene_type or "entry" in scene_type:
        return "door"
    if "object" in scene_type:
        return "object_area"
    return "normal"


def infer_direction_from_pixel_nodes(pixel_nodes: Dict[str, List[List[int]]]) -> str:
    counts = {
        view: len(nodes)
        for view, nodes in pixel_nodes.items()
        if view in {"front", "left", "right", "back"}
    }
    if not counts:
        return "current"
    best_view = max(counts.items(), key=lambda item: item[1])[0]
    return best_view if counts[best_view] > 0 else "current"


def extract_node_type_from_text(text: str) -> str:
    if "intersection" in text:
        return "intersection"
    if "door" in text or "entry" in text:
        return "door"
    if "object" in text:
        return "object_area"
    if "room" in text:
        return "room"
    if "normal" in text:
        return "normal"
    return "normal"


def extract_direction_from_text(text: str) -> str:
    for direction in ["front", "left", "right", "back"]:
        if direction in text:
            return direction
    return "current"


def extract_room_type_from_text(text: str) -> str:
    room_types = [
        "living room",
        "bedroom",
        "kitchen",
        "bathroom",
        "dining room",
        "corridor",
        "hallway",
        "office",
    ]
    for room_type in room_types:
        if room_type in text:
            return room_type
    return "unknown"


def extract_objects_from_text(text: str) -> List[str]:
    object_keywords = [
        "table",
        "chair",
        "sofa",
        "bed",
        "door",
        "tv",
        "cabinet",
        "desk",
        "sink",
        "toilet",
    ]
    return [keyword for keyword in object_keywords if keyword in text]


def get_dist_3d(p1: List[float], p2: List[float]) -> float:
    return math.sqrt(sum((float(a) - float(b)) ** 2 for a, b in zip(p1, p2)))


def evaluate_node_gate(
    candidate: Dict[str, Any],
    pose: Dict[str, Any],
    accepted_nodes: List[Dict[str, Any]],
    step_idx: int,
    min_node_dist: float,
    force_node_every: int,
    strict_node_gate: bool,
) -> Tuple[bool, Optional[str], Dict[str, Any]]:
    enriched_candidate = dict(candidate)
    enriched_candidate["step"] = step_idx
    enriched_candidate["position"] = pose["position"]

    if force_node_every > 0 and step_idx > 0 and step_idx % force_node_every == 0:
        enriched_candidate["reason"] = f"{candidate['reason']};force_node_every={force_node_every}"
        return True, None, enriched_candidate

    if not candidate["should_create_node"]:
        return False, "no_candidate_signal", enriched_candidate

    has_semantic_signal = (
        candidate["node_type"] != "normal"
        or candidate["room_type"] != "unknown"
        or len(candidate["objects"]) > 0
    )
    if strict_node_gate and candidate["source"] == "fallback" and not has_semantic_signal:
        return False, "strict_fallback_direction_only", enriched_candidate

    if accepted_nodes:
        prev_node = accepted_nodes[-1]
        prev_position = prev_node["position"]
        prev_type = prev_node["node_type"]
        prev_direction = prev_node["direction"]
        dist = get_dist_3d(pose["position"], prev_position)
        same_signature = candidate["node_type"] == prev_type and candidate["direction"] == prev_direction

        if same_signature:
            return False, "duplicate_type_direction", enriched_candidate
        if dist < min_node_dist and candidate["node_type"] == prev_type:
            return False, "too_close_same_type", enriched_candidate

    return True, None, enriched_candidate


def habitat_sim_action_name(action: str) -> str:
    mapping = {
        "forward": "move_forward",
        "turn_left": "turn_left",
        "turn_right": "turn_right",
        "stop": "stop",
    }
    return mapping[action]


def parse_action_sequence(text: str) -> List[str]:
    actions = [item.strip().lower() for item in text.split(",") if item.strip()]
    valid = {"forward", "turn_left", "turn_right", "stop"}
    if not actions:
        raise ValueError("action_sequence must contain at least one action")
    invalid = [action for action in actions if action not in valid]
    if invalid:
        raise ValueError(f"Unsupported actions in action_sequence: {invalid}")
    return actions


def offset_node_position(position: List[float], yaw: float, direction: str, distance: float) -> List[float]:
    if direction == "current" or distance <= 0:
        return [float(v) for v in position]
    yaw_offset = {
        "front": 0.0,
        "left": math.pi / 2.0,
        "right": -math.pi / 2.0,
        "back": math.pi,
    }[direction]
    target_yaw = yaw + yaw_offset
    dx = distance * math.sin(target_yaw)
    dz = distance * math.cos(target_yaw)
    return [float(position[0] + dx), float(position[1]), float(position[2] + dz)]


def build_topo_graph(nodes: List[Dict[str, Any]]) -> Dict[str, Any]:
    edges = []
    for source, target in zip(nodes, nodes[1:]):
        edges.append(
            {
                "source": source["node_id"],
                "target": target["node_id"],
                "type": "temporal",
            }
        )
    return {"nodes": nodes, "edges": edges}


def run_memory_build(args: argparse.Namespace) -> Dict[str, Any]:
    from modules.model_qwen2_5 import QwenModel2_5
    from hm3d_memory_pipeline.hm3d_memory.bev_visualizer import render_bev
    from utils.prompt import generate_scene_question

    config = load_yaml_config(args.config)
    model_path = validate_model_path(config)
    action_sequence = parse_action_sequence(args.action_sequence)

    output_dir = args.output_dir.resolve()
    images_root = output_dir / "images"
    output_dir.mkdir(parents=True, exist_ok=True)
    images_root.mkdir(parents=True, exist_ok=True)

    model = QwenModel2_5(str(model_path), device=resolve_device(args.device))
    runner, scene_meta = init_direct_scene_runner(args.scene)

    trajectory: List[Dict[str, Any]] = []
    memory_nodes: List[Dict[str, Any]] = []
    candidate_nodes = 0
    reject_reason_counts: Dict[str, int] = {}
    parser_source_counts: Dict[str, int] = {}

    try:
        obs = normalize_direct_obs(runner.get_observations())
        for step_idx in range(args.max_steps):
            pose = get_pose_record_from_state(runner.agent.get_state())
            pil_images, view_arrays = gather_view_images(obs)
            scene_prompt = generate_scene_question()
            messages, _, _ = model.qwen_data_pack(pil_images, scene_prompt)
            raw_output = model.qwen_infer(messages, max_new_tokens=args.max_new_tokens)[0]
            parsed_scene, candidate = parse_scene_output(
                raw_output,
                pose,
                image_height=int(view_arrays["front"].shape[0]),
                image_width=int(view_arrays["front"].shape[1]),
            )
            parser_source = str(candidate["source"])
            parser_source_counts[parser_source] = parser_source_counts.get(parser_source, 0) + 1

            step_dir = images_root / f"step_{step_idx:06d}"
            image_paths: Dict[str, str] = {}
            if step_idx % max(1, args.save_every) == 0:
                step_dir.mkdir(parents=True, exist_ok=True)
                image_paths = save_step_images(step_dir, view_arrays)

            should_create = bool(candidate["should_create_node"])
            if should_create:
                candidate_nodes += 1
            accepted, reject_reason, gated_candidate = evaluate_node_gate(
                candidate,
                pose,
                memory_nodes,
                step_idx,
                float(args.min_node_dist),
                int(args.force_node_every),
                bool(args.strict_node_gate),
            )
            if reject_reason is not None:
                reject_reason_counts[reject_reason] = reject_reason_counts.get(reject_reason, 0) + 1
            node_record: Optional[Dict[str, Any]] = None
            if accepted:
                node_position = offset_node_position(
                    pose["position"],
                    float(pose["yaw"]),
                    str(gated_candidate["direction"]),
                    float(args.direction_offset_m),
                )
                node_record = {
                    "node_id": len(memory_nodes),
                    "step": step_idx,
                    "frame_id": step_idx,
                    "position": pose["position"],
                    "projected_position": node_position,
                    "agent_position": pose["position"],
                    "yaw": pose["yaw"],
                    "node_type": gated_candidate["node_type"],
                    "room_type": gated_candidate["room_type"],
                    "direction": gated_candidate["direction"],
                    "objects": gated_candidate["objects"],
                    "reason": gated_candidate["reason"],
                    "parser_source": gated_candidate["source"],
                    "model_raw_output": raw_output,
                    "parsed_scene": parsed_scene,
                    "image_paths": image_paths,
                    "views": image_paths,
                    "neighbors": [],
                }
                memory_nodes.append(node_record)

            trajectory.append(
                {
                    "step": step_idx,
                    "agent_pose": pose,
                    "image_paths": image_paths,
                    "model_raw_output": raw_output,
                    "parsed_scene": parsed_scene,
                    "candidate_memory_node": candidate,
                    "accepted_memory_node": None if node_record is None else {
                        "node_id": node_record["node_id"],
                        "node_type": node_record["node_type"],
                        "room_type": node_record["room_type"],
                        "direction": node_record["direction"],
                        "position": node_record["position"],
                        "projected_position": node_record["projected_position"],
                    },
                    "reject_reason": reject_reason,
                    "parser_source": parser_source,
                    "whether_create_node": accepted,
                    "node_type": candidate["node_type"],
                    "room_type": candidate["room_type"],
                    "direction": candidate["direction"],
                    "objects": candidate["objects"],
                    "reason": candidate["reason"],
                    "created_node_id": None if node_record is None else node_record["node_id"],
                }
            )

            action = action_sequence[step_idx % len(action_sequence)]
            if action == "stop":
                break
            obs = normalize_direct_obs(runner.sim.step(habitat_sim_action_name(action)))
    finally:
        runner.close()

    for index, node in enumerate(memory_nodes):
        neighbors: List[int] = []
        if index > 0:
            neighbors.append(memory_nodes[index - 1]["node_id"])
        if index + 1 < len(memory_nodes):
            neighbors.append(memory_nodes[index + 1]["node_id"])
        node["neighbors"] = neighbors

    topo_graph = build_topo_graph(memory_nodes)
    trajectory_for_bev = [
        {
            "frame_id": item["step"],
            "position": item["agent_pose"]["position"],
            "yaw": item["agent_pose"]["yaw"],
        }
        for item in trajectory
    ]
    bev_path = output_dir / "bev_map.png"
    node_bev_path = output_dir / "node_bev_vis.png"
    render_bev(trajectory_for_bev, memory_nodes, bev_path, node_bev_path)

    trajectory_path = output_dir / "trajectory.json"
    memory_nodes_path = output_dir / "memory_nodes.json"
    topo_graph_path = output_dir / "topo_graph.json"
    with trajectory_path.open("w", encoding="utf-8") as handle:
        json.dump(trajectory, handle, indent=2)
    with memory_nodes_path.open("w", encoding="utf-8") as handle:
        json.dump(memory_nodes, handle, indent=2)
    with topo_graph_path.open("w", encoding="utf-8") as handle:
        json.dump(topo_graph, handle, indent=2)

    summary = {
        "scene_path": scene_meta["scene_path"],
        "model_path": str(model_path),
        "total_steps": len(trajectory),
        "candidate_nodes": candidate_nodes,
        "accepted_nodes": len(memory_nodes),
        "output_dir": str(output_dir),
        "trajectory_json": str(trajectory_path),
        "memory_nodes_json": str(memory_nodes_path),
        "topo_graph_json": str(topo_graph_path),
        "node_bev_vis": str(node_bev_path),
        "reject_reason_counts": reject_reason_counts,
        "parser_source_counts": parser_source_counts,
    }
    with (output_dir / "run_meta.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    return summary


def main() -> None:
    args = build_parser().parse_args()
    summary = run_memory_build(args)
    print(f"total_steps: {summary['total_steps']}")
    print(f"candidate_nodes: {summary['candidate_nodes']}")
    print(f"accepted_nodes: {summary['accepted_nodes']}")
    print(f"reject_reason_counts: {summary['reject_reason_counts']}")
    print(f"parser_source_counts: {summary['parser_source_counts']}")
    print(f"trajectory_json: {summary['trajectory_json']}")
    print(f"memory_nodes_json: {summary['memory_nodes_json']}")
    print(f"topo_graph_json: {summary['topo_graph_json']}")
    print(f"node_bev_vis: {summary['node_bev_vis']}")
    print(f"output_dir: {summary['output_dir']}")


if __name__ == "__main__":
    main()
