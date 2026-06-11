from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hm3d_memory_pipeline.hm3d_memory.bev_visualizer import create_node_contact_sheet, render_bev
from hm3d_memory_pipeline.hm3d_memory.habitat_runner import HabitatFixedRouteRunner
from hm3d_memory_pipeline.hm3d_memory.io_utils import ensure_dir, load_yaml, path_to_str, save_depth_image, save_json, save_rgb_image
from hm3d_memory_pipeline.hm3d_memory.node_generator import NodeGeneratorConfig, SimpleMemoryNodeGenerator, build_temporal_topology, strip_internal_node_fields
from hm3d_memory_pipeline.hm3d_memory.route_loader import interpolate_waypoints, load_route


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a minimal fixed-route HM3D/Habitat visual memory pipeline.")
    parser.add_argument("--config", type=Path, default=Path("hm3d_memory_pipeline/configs/hm3d_memory_minimal.yaml"))
    parser.add_argument("--scene_path", type=Path, default=None)
    parser.add_argument("--route_path", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=None)
    return parser


def _merge_cli_into_config(config: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    merged = dict(config)
    if args.scene_path is not None:
        merged["scene_path"] = str(args.scene_path)
    if args.route_path is not None:
        merged["route_path"] = str(args.route_path)
    if args.output_dir is not None:
        merged["output_dir"] = str(args.output_dir)
    return merged


def _save_frame_observations(
    output_dir: Path,
    frame_id: int,
    observations: Dict[str, Any],
) -> Dict[str, str]:
    image_dir = ensure_dir(output_dir / "images" / f"frame_{frame_id:06d}")
    image_paths: Dict[str, str] = {}
    rgb_map = {
        "front": "rgb_front",
        "left": "rgb_left",
        "right": "rgb_right",
        "back": "rgb_back",
    }
    for short_name, obs_key in rgb_map.items():
        if obs_key in observations:
            image_path = image_dir / f"{short_name}.png"
            save_rgb_image(image_path, observations[obs_key])
            image_paths[short_name] = str(image_path)

    depth_dir = output_dir / "depth" / f"frame_{frame_id:06d}"
    for short_name in ("front", "left", "right", "back"):
        obs_key = f"depth_{short_name}"
        if obs_key in observations:
            save_depth_image(depth_dir / f"{short_name}.png", observations[obs_key])
    return image_paths


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    config = load_yaml(args.config)
    config = _merge_cli_into_config(config, args)

    route_path = Path(str(config["route_path"])).expanduser()
    output_dir = ensure_dir(Path(str(config["output_dir"])).expanduser())
    route = load_route(route_path)
    frame_poses = interpolate_waypoints(route, step_size=float(config["motion"]["step_size"]))

    runner = HabitatFixedRouteRunner(config)
    node_generator = SimpleMemoryNodeGenerator(
        NodeGeneratorConfig(
            min_dist_between_nodes=float(config["node_generation"]["min_dist_between_nodes"]),
            min_yaw_change_deg=float(config["node_generation"]["min_yaw_change_deg"]),
            enable_distance_trigger=bool(config["node_generation"]["enable_distance_trigger"]),
            enable_turn_trigger=bool(config["node_generation"]["enable_turn_trigger"]),
            enable_visual_change_trigger=bool(config["node_generation"]["enable_visual_change_trigger"]),
            visual_change_threshold=float(config["node_generation"]["visual_change_threshold"]),
            visual_feature_method=str(config["node_generation"]["visual_feature_method"]),
        ),
        floor_id=int(route.get("floor_id", 0)),
    )

    trajectory: List[Dict[str, Any]] = []
    trigger_counts: Counter[str] = Counter()

    try:
        max_steps = int(config["motion"]["max_steps"])
        for frame in frame_poses[:max_steps]:
            frame_id = int(frame["frame_id"])
            position = [float(v) for v in frame["position"]]
            yaw = float(frame["yaw"])

            runner.set_agent_pose(position, yaw)
            observations = runner.get_observations()
            image_paths = _save_frame_observations(output_dir, frame_id, observations)

            trajectory.append(
                {
                    "frame_id": frame_id,
                    "position": position,
                    "yaw": yaw,
                    "image_paths": image_paths,
                }
            )

            node = node_generator.update(
                frame_id=frame_id,
                position=position,
                yaw=yaw,
                image_paths=image_paths,
                semantic_summary=None,
            )
            if node is not None:
                for trigger in node["trigger"]:
                    trigger_counts[trigger] += 1
    finally:
        runner.close()

    public_nodes = strip_internal_node_fields(node_generator.nodes)
    topology = build_temporal_topology(public_nodes)
    save_json(output_dir / "trajectory.json", trajectory)
    save_json(output_dir / "memory_nodes.json", public_nodes)
    save_json(output_dir / "topo_graph.json", topology)

    render_bev(
        trajectory=trajectory,
        nodes=public_nodes,
        bev_map_path=output_dir / "bev_map.png",
        node_bev_vis_path=output_dir / "node_bev_vis.png",
    )
    contact_sheet_path = output_dir / "node_contact_sheet.png"
    create_node_contact_sheet(public_nodes, contact_sheet_path)

    visual_change_nodes = sum(1 for node in public_nodes if node.get("node_type") == "visual_change")

    run_meta = {
        "scene_path": str(config.get("scene_path")),
        "route_path": str(route_path),
        "output_dir": str(output_dir),
        "total_frames": len(trajectory),
        "total_nodes": len(public_nodes),
        "trigger_counts": dict(trigger_counts),
        "visual_change_nodes": visual_change_nodes,
        "node_contact_sheet": str(contact_sheet_path),
        "config": config,
    }
    save_json(output_dir / "run_meta.json", run_meta)

    print(f"total_frames: {len(trajectory)}")
    print(f"total_nodes: {len(public_nodes)}")
    print(f"output_dir: {output_dir}")
    print(f"trigger_counts: {dict(trigger_counts)}")
    print(f"visual_change_nodes: {visual_change_nodes}")
    print(f"node_contact_sheet: {contact_sheet_path}")


if __name__ == "__main__":
    main()
