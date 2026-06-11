from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


@dataclass
class NodeGeneratorConfig:
    min_dist_between_nodes: float
    min_yaw_change_deg: float
    enable_distance_trigger: bool
    enable_turn_trigger: bool
    enable_visual_change_trigger: bool
    visual_change_threshold: float
    visual_feature_method: str


class SimpleMemoryNodeGenerator:
    def __init__(self, config: NodeGeneratorConfig, floor_id: int = 0) -> None:
        self.config = config
        self.floor_id = floor_id
        self._nodes: List[Dict[str, Any]] = []

    @property
    def nodes(self) -> List[Dict[str, Any]]:
        return self._nodes

    def _compute_visual_feature(self, image_paths: Dict[str, str]) -> tuple[Optional[np.ndarray], Optional[Dict[str, Any]]]:
        features: List[np.ndarray] = []
        summary: Dict[str, Any] = {
            "method": self.config.visual_feature_method,
            "views": {},
        }
        view_order = ("front", "left", "right", "back")
        for view_name in view_order:
            image_path = image_paths.get(view_name)
            if not image_path:
                warnings.warn(f"Missing image path for view '{view_name}' while computing visual features.")
                return None, None
            try:
                image = Image.open(image_path).convert("RGB").resize((64, 64))
            except Exception as exc:
                warnings.warn(f"Failed to read image for view '{view_name}' at {image_path}: {exc}")
                return None, None
            image_np = np.asarray(image, dtype=np.float32) / 255.0
            mean_rgb = image_np.mean(axis=(0, 1))
            hist_parts: List[np.ndarray] = []
            for channel in range(3):
                hist, _ = np.histogram(image_np[:, :, channel], bins=8, range=(0.0, 1.0))
                hist = hist.astype(np.float32)
                hist /= max(float(hist.sum()), 1.0)
                hist_parts.append(hist)
            feature = np.concatenate([mean_rgb.astype(np.float32)] + hist_parts, axis=0)
            features.append(feature)
            summary["views"][view_name] = {
                "mean_rgb": [round(float(v), 4) for v in mean_rgb.tolist()],
            }

        full_feature = np.concatenate(features, axis=0).astype(np.float32)
        return full_feature, summary

    @staticmethod
    def _cosine_distance(feature_a: np.ndarray, feature_b: np.ndarray) -> float:
        denom = float(np.linalg.norm(feature_a) * np.linalg.norm(feature_b))
        if denom <= 1e-8:
            return 0.0
        similarity = float(np.dot(feature_a, feature_b) / denom)
        return 1.0 - similarity

    def _compute_triggers(
        self,
        position: np.ndarray,
        yaw: float,
        visual_feature: Optional[np.ndarray],
    ) -> tuple[List[str], Optional[float]]:
        if not self._nodes:
            return ["bootstrap"], None

        last_node = self._nodes[-1]
        triggers: List[str] = []
        last_position = np.asarray(last_node["position"], dtype=np.float32)
        last_yaw = float(last_node["yaw"])
        visual_change_score: Optional[float] = None

        if self.config.enable_distance_trigger:
            distance = float(np.linalg.norm(position - last_position))
            if distance >= self.config.min_dist_between_nodes:
                triggers.append("distance")

        if self.config.enable_turn_trigger:
            yaw_delta_deg = abs(math.degrees(_wrap_angle(yaw - last_yaw)))
            if yaw_delta_deg >= self.config.min_yaw_change_deg:
                triggers.append("turn")

        if self.config.enable_visual_change_trigger and visual_feature is not None:
            last_feature = last_node.get("_visual_feature")
            if isinstance(last_feature, np.ndarray):
                visual_change_score = self._cosine_distance(visual_feature, last_feature)
                if visual_change_score > self.config.visual_change_threshold:
                    triggers.append("visual_change")

        return triggers, visual_change_score

    def update(
        self,
        frame_id: int,
        position: List[float],
        yaw: float,
        image_paths: Dict[str, str],
        semantic_summary: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        position_np = np.asarray(position, dtype=np.float32)
        visual_feature, feature_summary = self._compute_visual_feature(image_paths)
        triggers, visual_change_score = self._compute_triggers(position_np, yaw, visual_feature)
        if not triggers:
            return None

        if "bootstrap" in triggers:
            node_type = "bootstrap"
        elif "visual_change" in triggers:
            node_type = "visual_change"
        else:
            node_type = "geometric"

        node = {
            "node_id": len(self._nodes),
            "frame_id": int(frame_id),
            "floor_id": int(self.floor_id),
            "position": [float(v) for v in position],
            "yaw": float(yaw),
            "trigger": triggers,
            "node_type": node_type,
            "views": image_paths,
            "image_paths": image_paths,
            "visual_feature": feature_summary,
            "visual_change_score": visual_change_score,
            "place_type": None,
            "visible_objects": [],
            "semantic_summary": semantic_summary,
            "notes": "",
            "neighbors": [],
            "_visual_feature": visual_feature,
        }
        self._nodes.append(node)
        public_node = {k: v for k, v in node.items() if not k.startswith("_")}
        return public_node


def build_temporal_topology(nodes: List[Dict[str, Any]]) -> Dict[str, Any]:
    edges: List[Dict[str, Any]] = []
    for index in range(len(nodes) - 1):
        source_id = int(nodes[index]["node_id"])
        target_id = int(nodes[index + 1]["node_id"])
        nodes[index]["neighbors"].append(target_id)
        nodes[index + 1]["neighbors"].append(source_id)
        edges.append({"source": source_id, "target": target_id, "type": "temporal"})
    return {"nodes": nodes, "edges": edges}


def strip_internal_node_fields(nodes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [{k: v for k, v in node.items() if not k.startswith("_")} for node in nodes]
