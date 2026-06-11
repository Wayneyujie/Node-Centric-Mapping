from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPLORE_AGENT_ROOT = PROJECT_ROOT / "explore_agent"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(EXPLORE_AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXPLORE_AGENT_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_hm3d_abot_memory_build import (  # noqa: E402
    evaluate_node_gate,
    gather_view_images,
    get_pose_record_from_state,
    habitat_sim_action_name,
    init_direct_scene_runner,
    load_yaml_config,
    normalize_direct_obs,
    offset_node_position,
    parse_scene_output,
    resolve_device,
    save_step_images,
    validate_model_path,
)


DEFAULT_CONFIG = EXPLORE_AGENT_ROOT / "config" / "infer_habitat.yaml"
DEFAULT_ROUTE = PROJECT_ROOT / "hm3d_memory_pipeline" / "routes" / "manual_route.json"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "hm3d_abot_waypoint_memory_debug"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run HM3D direct-scene waypoint following with ABot memory-node recall."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--waypoint_file", type=Path, default=DEFAULT_ROUTE)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--max_steps", type=int, default=400)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--sample_every_steps", type=int, default=4)
    parser.add_argument("--sample_every_dist", type=float, default=1.0)
    parser.add_argument("--save_every", type=int, default=1)
    parser.add_argument("--min_node_dist", type=float, default=1.0)
    parser.add_argument("--force_node_every", type=int, default=0)
    parser.add_argument("--strict_node_gate", action="store_true")
    parser.add_argument("--direction_offset_m", type=float, default=1.0)
    parser.add_argument("--waypoint_tolerance", type=float, default=0.35)
    parser.add_argument("--turn_threshold_deg", type=float, default=20.0)
    return parser


def load_route(route_path: Path) -> Dict[str, Any]:
    if not route_path.exists():
        raise FileNotFoundError(f"waypoint file does not exist: {route_path}")
    with route_path.open("r", encoding="utf-8") as handle:
        route = json.load(handle)
    if "start_pose" not in route or "waypoints" not in route:
        raise ValueError(f"waypoint file missing start_pose/waypoints: {route_path}")
    return route


def extract_follow_points(route: Dict[str, Any]) -> List[List[float]]:
    planned_path_points = route.get("planned_path_points")
    if isinstance(planned_path_points, list) and planned_path_points:
        return [[float(v) for v in point] for point in planned_path_points]
    return [route["start_pose"]["position"]] + [wp["position"] for wp in route.get("waypoints", [])]


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def heading_to_target(cur_position: Sequence[float], target_position: Sequence[float]) -> float:
    dx = float(target_position[0]) - float(cur_position[0])
    dz = float(target_position[2]) - float(cur_position[2])
    # In this Habitat-Sim setup, the extracted yaw is pi-shifted relative to
    # the actual MOVE_FORWARD direction. Compensate here so the controller
    # turns toward the target before moving.
    return wrap_angle(float(math.atan2(dx, dz)) + math.pi)


def distance_3d(p1: Sequence[float], p2: Sequence[float]) -> float:
    return math.sqrt(sum((float(a) - float(b)) ** 2 for a, b in zip(p1, p2)))


def choose_follower_action(
    cur_position: Sequence[float],
    cur_yaw: float,
    target_position: Sequence[float],
    turn_threshold_rad: float,
) -> Tuple[str, float, float]:
    target_yaw = heading_to_target(cur_position, target_position)
    yaw_error = wrap_angle(target_yaw - cur_yaw)
    if abs(yaw_error) > turn_threshold_rad:
        return ("turn_left" if yaw_error > 0 else "turn_right"), target_yaw, yaw_error
    return "forward", target_yaw, yaw_error


def should_sample(
    step_idx: int,
    current_position: Sequence[float],
    last_sample_step: int,
    last_sample_position: Optional[Sequence[float]],
    sample_every_steps: int,
    sample_every_dist: float,
) -> bool:
    if step_idx == 0:
        return True
    if sample_every_steps > 0 and step_idx - last_sample_step >= sample_every_steps:
        return True
    if last_sample_position is not None and sample_every_dist > 0:
        if distance_3d(current_position, last_sample_position) >= sample_every_dist:
            return True
    return False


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


def draw_waypoint_memory_bev(
    scene_path: Path,
    waypoints_world: List[Sequence[float]],
    planned_path_world: List[Sequence[float]],
    trajectory_world: List[Sequence[float]],
    memory_nodes: List[Dict[str, Any]],
    output_path: Path,
) -> None:
    from PIL import Image, ImageDraw

    from hm3d_memory_pipeline.hm3d_memory.topdown_route_builder import (
        generate_topdown_map,
        world_to_pixel,
    )

    map_data = generate_topdown_map(scene_path=scene_path, meters_per_pixel=0.05, height=None)
    image = Image.fromarray(map_data.image.copy())
    draw = ImageDraw.Draw(image)

    waypoint_pixels = [
        world_to_pixel(point_xyz=point, bounds_lower=map_data.bounds_lower, meters_per_pixel=map_data.meters_per_pixel)
        for point in waypoints_world
    ]
    traj_pixels = [
        world_to_pixel(point_xyz=point, bounds_lower=map_data.bounds_lower, meters_per_pixel=map_data.meters_per_pixel)
        for point in trajectory_world
    ]
    planned_pixels = [
        world_to_pixel(point_xyz=point, bounds_lower=map_data.bounds_lower, meters_per_pixel=map_data.meters_per_pixel)
        for point in planned_path_world
    ]
    node_pixels = [
        world_to_pixel(point_xyz=node["position"], bounds_lower=map_data.bounds_lower, meters_per_pixel=map_data.meters_per_pixel)
        for node in memory_nodes
    ]

    for idx in range(1, len(planned_pixels)):
        draw.line((planned_pixels[idx - 1][0], planned_pixels[idx - 1][1], planned_pixels[idx][0], planned_pixels[idx][1]), fill=(80, 80, 255), width=2)
    for idx in range(1, len(waypoint_pixels)):
        draw.line((waypoint_pixels[idx - 1][0], waypoint_pixels[idx - 1][1], waypoint_pixels[idx][0], waypoint_pixels[idx][1]), fill=(0, 200, 255), width=3)
    for idx, (x, y) in enumerate(waypoint_pixels):
        radius = 5 if idx > 0 else 7
        color = (255, 80, 80) if idx == 0 else (255, 200, 0)
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color, outline=(255, 255, 255))
        draw.text((x + 6, y - 10), f"W{idx}", fill=(255, 255, 255))

    for idx in range(1, len(traj_pixels)):
        draw.line((traj_pixels[idx - 1][0], traj_pixels[idx - 1][1], traj_pixels[idx][0], traj_pixels[idx][1]), fill=(0, 255, 0), width=2)

    for node, (x, y) in zip(memory_nodes, node_pixels):
        radius = 6
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=(255, 0, 255), outline=(255, 255, 255))
        draw.text((x + 6, y - 10), f"N{node['node_id']}", fill=(255, 255, 0))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def run_waypoint_memory(args: argparse.Namespace) -> Dict[str, Any]:
    from modules.model_qwen2_5 import QwenModel2_5

    config = load_yaml_config(args.config)
    model_path = validate_model_path(config)
    route = load_route(args.waypoint_file)
    waypoints_world = [route["start_pose"]["position"]] + [wp["position"] for wp in route.get("waypoints", [])]
    follow_points_world = extract_follow_points(route)

    output_dir = args.output_dir.resolve()
    images_root = output_dir / "images"
    output_dir.mkdir(parents=True, exist_ok=True)
    images_root.mkdir(parents=True, exist_ok=True)

    model = QwenModel2_5(str(model_path), device=resolve_device(args.device))
    runner, scene_meta = init_direct_scene_runner(str(args.scene))
    start_pose = route["start_pose"]
    runner.set_agent_pose(list(map(float, start_pose["position"])), float(start_pose["yaw"]))
    print(f"[route] control_waypoints={len(waypoints_world)} planned_path_points={len(follow_points_world)}")
    print(f"[route] start_pose={start_pose['position']} yaw={float(start_pose['yaw']):.3f}")

    trajectory: List[Dict[str, Any]] = []
    sampled_observations: List[Dict[str, Any]] = []
    memory_nodes: List[Dict[str, Any]] = []
    candidate_nodes = 0
    reject_reason_counts: Dict[str, int] = {}
    parser_source_counts: Dict[str, int] = {}

    last_sample_step = -1
    last_sample_position: Optional[List[float]] = None
    waypoint_index = 1
    turn_threshold_rad = math.radians(float(args.turn_threshold_deg))

    try:
        obs = normalize_direct_obs(runner.get_observations())
        for step_idx in range(args.max_steps):
            pose = get_pose_record_from_state(runner.agent.get_state())
            current_position = pose["position"]

            if waypoint_index >= len(follow_points_world):
                break
            target_position = follow_points_world[waypoint_index]
            dist_to_target = distance_3d(current_position, target_position)
            if dist_to_target <= float(args.waypoint_tolerance):
                print(
                    f"[waypoint] reached idx={waypoint_index} dist={dist_to_target:.3f} "
                    f"pos={[round(v, 3) for v in current_position]}"
                )
                waypoint_index += 1
                if waypoint_index >= len(follow_points_world):
                    trajectory.append(
                        {
                            "step": step_idx,
                            "agent_pose": pose,
                            "target_waypoint_index": waypoint_index - 1,
                            "target_waypoint": target_position,
                            "distance_to_target": dist_to_target,
                            "action": "arrived",
                        }
                    )
                    print("[done] reached final planned path point")
                    break
                target_position = follow_points_world[waypoint_index]
                dist_to_target = distance_3d(current_position, target_position)

            sample_now = should_sample(
                step_idx=step_idx,
                current_position=current_position,
                last_sample_step=last_sample_step,
                last_sample_position=last_sample_position,
                sample_every_steps=int(args.sample_every_steps),
                sample_every_dist=float(args.sample_every_dist),
            )

            sample_record: Optional[Dict[str, Any]] = None
            if sample_now:
                pil_images, view_arrays = gather_view_images(obs)
                from utils.prompt import generate_scene_question

                messages, _, _ = model.qwen_data_pack(pil_images, generate_scene_question())
                raw_output = model.qwen_infer(messages, max_new_tokens=args.max_new_tokens)[0]
                parsed_scene, candidate = parse_scene_output(
                    raw_output,
                    pose,
                    image_height=int(view_arrays["front"].shape[0]),
                    image_width=int(view_arrays["front"].shape[1]),
                )
                parser_source = str(candidate["source"])
                parser_source_counts[parser_source] = parser_source_counts.get(parser_source, 0) + 1
                if candidate["should_create_node"]:
                    candidate_nodes += 1

                sample_dir = images_root / f"sample_{len(sampled_observations):06d}"
                image_paths: Dict[str, str] = {}
                if len(sampled_observations) % max(1, args.save_every) == 0:
                    sample_dir.mkdir(parents=True, exist_ok=True)
                    image_paths = save_step_images(sample_dir, view_arrays)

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

                accepted_memory_node = None
                if accepted:
                    projected_position = offset_node_position(
                        pose["position"],
                        float(pose["yaw"]),
                        str(gated_candidate["direction"]),
                        float(args.direction_offset_m),
                    )
                    node_record = {
                        "node_id": len(memory_nodes),
                        "step": step_idx,
                        "sample_id": len(sampled_observations),
                        "position": pose["position"],
                        "projected_position": projected_position,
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
                    accepted_memory_node = {
                        "node_id": node_record["node_id"],
                        "node_type": node_record["node_type"],
                        "room_type": node_record["room_type"],
                        "direction": node_record["direction"],
                        "position": node_record["position"],
                        "projected_position": node_record["projected_position"],
                    }
                    print(
                        f"[node] accepted step={step_idx} node_id={node_record['node_id']} "
                        f"type={node_record['node_type']} room={node_record['room_type']} "
                        f"dir={node_record['direction']} parser={node_record['parser_source']}"
                    )
                elif sample_now:
                    print(
                        f"[sample] step={step_idx} candidate rejected "
                        f"parser={parser_source} reason={reject_reason} "
                        f"type={candidate['node_type']} dir={candidate['direction']}"
                    )

                sample_record = {
                    "sample_id": len(sampled_observations),
                    "step": step_idx,
                    "agent_pose": pose,
                    "current_pos": current_position,
                    "target_pos": target_position,
                    "current_yaw": float(pose["yaw"]),
                    "target_bearing": float(heading_to_target(current_position, target_position)),
                    "angle_error": float(
                        wrap_angle(
                            heading_to_target(current_position, target_position) - float(pose["yaw"])
                        )
                    ),
                    "target_waypoint_index": waypoint_index,
                    "target_waypoint": target_position,
                    "distance_to_target": dist_to_target,
                    "image_paths": image_paths,
                    "model_raw_output": raw_output,
                    "parsed_scene": parsed_scene,
                    "candidate_memory_node": candidate,
                    "accepted_memory_node": accepted_memory_node,
                    "reject_reason": reject_reason,
                    "parser_source": parser_source,
                }
                sampled_observations.append(sample_record)
                last_sample_step = step_idx
                last_sample_position = list(current_position)

            action, target_bearing, angle_error = choose_follower_action(
                cur_position=current_position,
                cur_yaw=float(pose["yaw"]),
                target_position=target_position,
                turn_threshold_rad=turn_threshold_rad,
            )
            if step_idx < 10 or step_idx % 20 == 0:
                print(
                    f"[step {step_idx}] target_idx={waypoint_index}/{len(follow_points_world)-1} "
                    f"dist={dist_to_target:.3f} yaw={float(pose['yaw']):.3f} "
                    f"bearing={float(target_bearing):.3f} err={float(angle_error):.3f} "
                    f"action={action} sampled={sample_now}"
                )
            trajectory.append(
                {
                    "step": step_idx,
                    "agent_pose": pose,
                    "current_pos": current_position,
                    "target_pos": target_position,
                    "current_yaw": float(pose["yaw"]),
                    "target_bearing": float(target_bearing),
                    "angle_error": float(angle_error),
                    "target_waypoint_index": waypoint_index,
                    "target_waypoint": target_position,
                    "distance_to_target": dist_to_target,
                    "action": action,
                    "sampled": sample_now,
                    "sample_id": None if sample_record is None else sample_record["sample_id"],
                }
            )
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
    traj_positions = [item["agent_pose"]["position"] for item in trajectory if "agent_pose" in item]
    bev_output = output_dir / "waypoint_memory_bev_vis.png"
    draw_waypoint_memory_bev(
        scene_path=args.scene.resolve(),
        waypoints_world=waypoints_world,
        planned_path_world=follow_points_world,
        trajectory_world=traj_positions,
        memory_nodes=memory_nodes,
        output_path=bev_output,
    )

    copied_waypoints_path = output_dir / "waypoints.json"
    trajectory_path = output_dir / "trajectory.json"
    sampled_path = output_dir / "sampled_observations.json"
    memory_nodes_path = output_dir / "memory_nodes.json"
    topo_graph_path = output_dir / "topo_graph.json"
    copied_waypoints_path.write_text(json.dumps(route, indent=2), encoding="utf-8")
    trajectory_path.write_text(json.dumps(trajectory, indent=2), encoding="utf-8")
    sampled_path.write_text(json.dumps(sampled_observations, indent=2), encoding="utf-8")
    memory_nodes_path.write_text(json.dumps(memory_nodes, indent=2), encoding="utf-8")
    topo_graph_path.write_text(json.dumps(topo_graph, indent=2), encoding="utf-8")

    summary = {
        "scene_path": str(args.scene.resolve()),
        "waypoint_tool": "hm3d_memory_pipeline/scripts/make_topdown_route_map.py",
        "waypoint_file": str(args.waypoint_file.resolve()),
        "waypoint_count": len(waypoints_world),
        "planned_path_point_count": len(follow_points_world),
        "total_steps": len(trajectory),
        "sampled_frames": len(sampled_observations),
        "candidate_nodes": candidate_nodes,
        "accepted_nodes": len(memory_nodes),
        "reject_reason_counts": reject_reason_counts,
        "parser_source_counts": parser_source_counts,
        "output_dir": str(output_dir),
        "waypoints_json": str(copied_waypoints_path),
        "trajectory_json": str(trajectory_path),
        "sampled_observations_json": str(sampled_path),
        "memory_nodes_json": str(memory_nodes_path),
        "topo_graph_json": str(topo_graph_path),
        "waypoint_memory_bev_vis": str(bev_output),
    }
    (output_dir / "run_meta.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    args = build_parser().parse_args()
    summary = run_waypoint_memory(args)
    print(f"waypoint_tool: {summary['waypoint_tool']}")
    print(f"waypoint_file: {summary['waypoint_file']}")
    print(f"waypoint_count: {summary['waypoint_count']}")
    print(f"planned_path_point_count: {summary['planned_path_point_count']}")
    print(f"total_steps: {summary['total_steps']}")
    print(f"sampled_frames: {summary['sampled_frames']}")
    print(f"candidate_nodes: {summary['candidate_nodes']}")
    print(f"accepted_nodes: {summary['accepted_nodes']}")
    print(f"reject_reason_counts: {summary['reject_reason_counts']}")
    print(f"parser_source_counts: {summary['parser_source_counts']}")
    print(f"waypoints_json: {summary['waypoints_json']}")
    print(f"trajectory_json: {summary['trajectory_json']}")
    print(f"sampled_observations_json: {summary['sampled_observations_json']}")
    print(f"memory_nodes_json: {summary['memory_nodes_json']}")
    print(f"topo_graph_json: {summary['topo_graph_json']}")
    print(f"waypoint_memory_bev_vis: {summary['waypoint_memory_bev_vis']}")


if __name__ == "__main__":
    main()
