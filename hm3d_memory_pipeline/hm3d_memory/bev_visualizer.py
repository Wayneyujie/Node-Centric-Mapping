from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _trajectory_array(trajectory: List[Dict[str, Any]]) -> np.ndarray:
    return np.asarray([[frame["position"][0], frame["position"][2]] for frame in trajectory], dtype=np.float32)


def _node_array(nodes: List[Dict[str, Any]]) -> np.ndarray:
    if not nodes:
        return np.zeros((0, 2), dtype=np.float32)
    return np.asarray([[node["position"][0], node["position"][2]] for node in nodes], dtype=np.float32)


def _compute_bounds(points: np.ndarray, padding: float = 1.0) -> Tuple[float, float, float, float]:
    if len(points) == 0:
        return -1.0, 1.0, -1.0, 1.0
    min_x = float(np.min(points[:, 0]) - padding)
    max_x = float(np.max(points[:, 0]) + padding)
    min_z = float(np.min(points[:, 1]) - padding)
    max_z = float(np.max(points[:, 1]) + padding)
    return min_x, max_x, min_z, max_z


def _draw_yaw_arrow(ax: plt.Axes, x: float, z: float, yaw: float, color: str = "tab:red") -> None:
    dx = 0.35 * math.sin(yaw)
    dz = 0.35 * math.cos(yaw)
    ax.arrow(x, z, dx, dz, head_width=0.12, head_length=0.16, fc=color, ec=color, length_includes_head=True)


def render_bev(
    trajectory: List[Dict[str, Any]],
    nodes: List[Dict[str, Any]],
    bev_map_path: Path,
    node_bev_vis_path: Path,
) -> None:
    traj_xy = _trajectory_array(trajectory)
    node_xy = _node_array(nodes)
    bounds_source = traj_xy if len(node_xy) == 0 else np.vstack([traj_xy, node_xy])
    min_x, max_x, min_z, max_z = _compute_bounds(bounds_source)

    def _base_axes(title: str) -> tuple[plt.Figure, plt.Axes]:
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("z")
        ax.set_xlim(min_x, max_x)
        ax.set_ylim(min_z, max_z)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.3)
        return fig, ax

    fig, ax = _base_axes("BEV Trajectory")
    if len(traj_xy) > 0:
        ax.plot(traj_xy[:, 0], traj_xy[:, 1], color="tab:blue", linewidth=2)
        ax.scatter(traj_xy[0, 0], traj_xy[0, 1], color="tab:green", s=50, label="start")
        ax.scatter(traj_xy[-1, 0], traj_xy[-1, 1], color="tab:orange", s=50, label="end")
        ax.legend(loc="best")
    bev_map_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(bev_map_path, dpi=160)
    plt.close(fig)

    fig, ax = _base_axes("Memory Nodes on BEV")
    if len(traj_xy) > 0:
        ax.plot(traj_xy[:, 0], traj_xy[:, 1], color="lightgray", linewidth=1.5, linestyle="--")
    if len(node_xy) > 0:
        ax.scatter(node_xy[:, 0], node_xy[:, 1], color="tab:red", s=60)
        for node in nodes:
            x = float(node["position"][0])
            z = float(node["position"][2])
            yaw = float(node["yaw"])
            ax.text(x + 0.08, z + 0.08, str(node["node_id"]), fontsize=9)
            _draw_yaw_arrow(ax, x, z, yaw)
    node_bev_vis_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(node_bev_vis_path, dpi=160)
    plt.close(fig)


def create_node_contact_sheet(nodes: List[Dict[str, Any]], output_path: Path) -> None:
    thumb_size = (128, 96)
    label_width = 340
    row_height = thumb_size[1] + 16
    view_order = ("front", "left", "right", "back")
    font = ImageFont.load_default()

    if not nodes:
        sheet = Image.new("RGB", (label_width + len(view_order) * thumb_size[0], row_height), color="white")
        draw = ImageDraw.Draw(sheet)
        draw.text((10, 10), "No memory nodes generated.", fill="black", font=font)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(output_path)
        return

    total_width = label_width + len(view_order) * thumb_size[0]
    total_height = row_height * len(nodes)
    canvas = Image.new("RGB", (total_width, total_height), color="white")
    draw = ImageDraw.Draw(canvas)

    for row_index, node in enumerate(nodes):
        y0 = row_index * row_height
        trigger_text = ",".join(node.get("trigger", []))
        score = node.get("visual_change_score")
        score_text = "null" if score is None else f"{float(score):.3f}"
        label = (
            f"node {node['node_id']}  frame {node['frame_id']}\n"
            f"type: {node.get('node_type', 'unknown')}\n"
            f"trigger: {trigger_text}\n"
            f"visual_change: {score_text}"
        )
        draw.rectangle((0, y0, total_width, y0 + row_height), outline="lightgray")
        draw.text((10, y0 + 10), label, fill="black", font=font)

        views = node.get("views", {})
        for view_index, view_name in enumerate(view_order):
            x0 = label_width + view_index * thumb_size[0]
            image_path = views.get(view_name)
            tile = Image.new("RGB", thumb_size, color=(240, 240, 240))
            if image_path:
                try:
                    image = Image.open(image_path).convert("RGB")
                    image.thumbnail(thumb_size)
                    paste_x = x0 + (thumb_size[0] - image.width) // 2
                    paste_y = y0 + (thumb_size[1] - image.height) // 2
                    canvas.paste(image, (paste_x, paste_y))
                except Exception:
                    pass
            else:
                canvas.paste(tile, (x0, y0))
            draw.rectangle((x0, y0, x0 + thumb_size[0], y0 + thumb_size[1]), outline="black")
            draw.text((x0 + 4, y0 + thumb_size[1] - 12), view_name, fill="yellow", font=font)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)
