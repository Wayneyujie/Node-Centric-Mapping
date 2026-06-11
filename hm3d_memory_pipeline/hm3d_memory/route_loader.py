from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from .io_utils import load_json


def load_route(route_path: Path) -> Dict[str, Any]:
    route = load_json(route_path)
    if not isinstance(route, dict):
        raise ValueError(f"Route file must contain a JSON object: {route_path}")
    if "start_pose" not in route:
        raise ValueError(f"Route file missing 'start_pose': {route_path}")
    return route


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def interpolate_waypoints(route: Dict[str, Any], step_size: float = 0.25) -> List[Dict[str, Any]]:
    poses: List[Dict[str, Any]] = []
    start = route["start_pose"]
    all_points = [start] + list(route.get("waypoints", []))
    yaw_step = math.radians(15.0)

    frame_id = 0
    poses.append({"frame_id": frame_id, "position": list(map(float, start["position"])), "yaw": float(start["yaw"])})
    frame_id += 1

    for prev, cur in zip(all_points[:-1], all_points[1:]):
        p0 = np.asarray(prev["position"], dtype=np.float32)
        p1 = np.asarray(cur["position"], dtype=np.float32)
        y0 = float(prev["yaw"])
        y1 = float(cur["yaw"])
        distance = float(np.linalg.norm(p1 - p0))
        yaw_delta = _wrap_angle(y1 - y0)
        steps = max(1, int(math.ceil(distance / max(step_size, 1e-6))), int(math.ceil(abs(yaw_delta) / yaw_step)))
        for step in range(1, steps + 1):
            alpha = step / steps
            position = (1.0 - alpha) * p0 + alpha * p1
            yaw = y0 + alpha * yaw_delta
            poses.append({"frame_id": frame_id, "position": position.tolist(), "yaw": float(yaw)})
            frame_id += 1
    return poses
