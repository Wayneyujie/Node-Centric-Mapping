from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

from .io_utils import save_json


@dataclass
class TopdownMapData:
    image: np.ndarray
    bounds_lower: List[float]
    bounds_upper: List[float]
    meters_per_pixel: float
    height: float


def import_habitat_sim():  # type: ignore[no-untyped-def]
    try:
        import habitat_sim
    except ImportError as exc:
        raise ImportError(
            "habitat_sim is required for topdown route tools. Install Habitat-Sim in the current environment first."
        ) from exc
    return habitat_sim


def create_headless_sim(scene_path: Path):  # type: ignore[no-untyped-def]
    habitat_sim = import_habitat_sim()
    backend_cfg = habitat_sim.SimulatorConfiguration()
    backend_cfg.scene_id = str(scene_path)
    backend_cfg.enable_physics = False

    agent_cfg = habitat_sim.agent.AgentConfiguration()
    cfg = habitat_sim.Configuration(backend_cfg, [agent_cfg])
    return habitat_sim.Simulator(cfg)


def compute_shortest_path_points(
    scene_path: Path,
    world_points: List[Sequence[float]],
) -> List[List[float]]:
    if not world_points:
        raise ValueError("At least one world point is required to build a planned path.")

    habitat_sim = import_habitat_sim()
    sim = create_headless_sim(scene_path)
    try:
        if not sim.pathfinder.is_loaded:
            raise RuntimeError("Habitat-Sim pathfinder is not loaded for this scene. A planned path cannot be generated.")

        snapped_points: List[np.ndarray] = []
        for point in world_points:
            snapped = np.array(sim.pathfinder.snap_point(np.asarray(point, dtype=np.float32)))
            if np.any(np.isnan(snapped)):
                raise RuntimeError(f"Failed to snap clicked point onto navmesh: {point}")
            snapped_points.append(snapped.astype(np.float32))

        planned_points: List[List[float]] = [[float(v) for v in snapped_points[0].tolist()]]
        for start, goal in zip(snapped_points[:-1], snapped_points[1:]):
            path = habitat_sim.ShortestPath()
            path.requested_start = start
            path.requested_end = goal
            found_path = sim.pathfinder.find_path(path)
            if not found_path or not getattr(path, "points", None):
                raise RuntimeError(
                    f"PathFinder could not find a navigable path between control points {start.tolist()} and {goal.tolist()}."
                )
            segment_points = [[float(v) for v in np.asarray(p).tolist()] for p in path.points]
            if planned_points and segment_points:
                segment_points = segment_points[1:]
            planned_points.extend(segment_points)
        return planned_points
    finally:
        sim.close()


def generate_topdown_map(
    scene_path: Path,
    meters_per_pixel: float = 0.05,
    height: Optional[float] = None,
    recolor: bool = True,
) -> TopdownMapData:
    if not scene_path.exists():
        raise FileNotFoundError(f"scene_path does not exist: {scene_path}")

    sim = create_headless_sim(scene_path)
    try:
        if not sim.pathfinder.is_loaded:
            raise RuntimeError("Habitat-Sim pathfinder is not loaded for this scene. A navmesh/topdown view cannot be generated.")

        bounds = sim.pathfinder.get_bounds()
        if height is None:
            height = float(bounds[0][1] + 0.1)

        topdown = sim.pathfinder.get_topdown_view(float(meters_per_pixel), float(height))
        image = (topdown.astype(np.uint8) * 255)
        if recolor:
            rgb = np.full((image.shape[0], image.shape[1], 3), 255, dtype=np.uint8)
            rgb[image > 0] = np.array([40, 40, 40], dtype=np.uint8)
        else:
            rgb = np.repeat(image[:, :, None], 3, axis=2)

        return TopdownMapData(
            image=rgb,
            bounds_lower=[float(v) for v in bounds[0]],
            bounds_upper=[float(v) for v in bounds[1]],
            meters_per_pixel=float(meters_per_pixel),
            height=float(height),
        )
    finally:
        sim.close()


def world_to_pixel(
    point_xyz: Sequence[float],
    bounds_lower: Sequence[float],
    meters_per_pixel: float,
) -> Tuple[int, int]:
    px = int(round((float(point_xyz[0]) - float(bounds_lower[0])) / meters_per_pixel))
    py = int(round((float(point_xyz[2]) - float(bounds_lower[2])) / meters_per_pixel))
    return px, py


def pixel_to_world(
    pixel_xy: Sequence[float],
    bounds_lower: Sequence[float],
    height: float,
    meters_per_pixel: float,
) -> List[float]:
    world_x = float(bounds_lower[0]) + float(pixel_xy[0]) * meters_per_pixel
    world_z = float(bounds_lower[2]) + float(pixel_xy[1]) * meters_per_pixel
    return [world_x, float(height), world_z]


def _heading(from_xyz: Sequence[float], to_xyz: Sequence[float]) -> float:
    dx = float(to_xyz[0]) - float(from_xyz[0])
    dz = float(to_xyz[2]) - float(from_xyz[2])
    if abs(dx) < 1e-8 and abs(dz) < 1e-8:
        return 0.0
    return float(math.atan2(dx, dz))


def build_route_from_points(
    world_points: List[Sequence[float]],
    scene_path: Optional[Path] = None,
    scene_id: str = "debug_scene",
    floor_id: int = 0,
) -> Dict[str, Any]:
    if not world_points:
        raise ValueError("At least one clicked point is required to build a route.")

    if len(world_points) == 1:
        start_pose = {
            "position": [float(v) for v in world_points[0]],
            "yaw": 0.0,
        }
        waypoints: List[Dict[str, Any]] = []
    else:
        start_yaw = _heading(world_points[0], world_points[1])
        start_pose = {
            "position": [float(v) for v in world_points[0]],
            "yaw": start_yaw,
        }
        waypoints = []
        for index in range(1, len(world_points)):
            current = world_points[index]
            if index < len(world_points) - 1:
                yaw = _heading(current, world_points[index + 1])
            else:
                yaw = _heading(world_points[index - 1], current)
            waypoints.append(
                {
                    "position": [float(v) for v in current],
                    "yaw": float(yaw),
                }
            )

    route = {
        "scene_id": scene_id,
        "floor_id": floor_id,
        "route_type": "waypoints",
        "start_pose": start_pose,
        "waypoints": waypoints,
        "control_waypoints": {
            "start_pose": start_pose,
            "waypoints": waypoints,
        },
    }
    if scene_path is not None:
        planned_path_points = compute_shortest_path_points(scene_path=scene_path, world_points=world_points)
        route["planned_path_points"] = planned_path_points
    return route


def draw_route_overlay(base_image: np.ndarray, pixel_points: List[Tuple[int, int]]) -> np.ndarray:
    image = Image.fromarray(base_image.copy())
    draw = ImageDraw.Draw(image)

    for index, point in enumerate(pixel_points):
        x, y = point
        radius = 5
        color = (255, 0, 0) if index == 0 else (0, 170, 255)
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color, outline=(255, 255, 255))
        draw.text((x + 8, y - 8), str(index), fill=(255, 255, 0))
        if index > 0:
            draw.line((pixel_points[index - 1][0], pixel_points[index - 1][1], x, y), fill=(0, 255, 0), width=2)
    return np.asarray(image)


def save_route_json(route: Dict[str, Any], output_path: Path) -> None:
    save_json(output_path, route)
