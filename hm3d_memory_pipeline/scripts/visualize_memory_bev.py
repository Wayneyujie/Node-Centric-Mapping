from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hm3d_memory_pipeline.hm3d_memory.bev_visualizer import render_bev
from hm3d_memory_pipeline.hm3d_memory.io_utils import load_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Visualize trajectory and memory nodes as a simple BEV plot.")
    parser.add_argument("--trajectory_json", type=Path, required=True)
    parser.add_argument("--memory_nodes_json", type=Path, required=True)
    parser.add_argument("--bev_map_path", type=Path, required=True)
    parser.add_argument("--node_bev_vis_path", type=Path, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    trajectory = load_json(args.trajectory_json)
    nodes = load_json(args.memory_nodes_json)
    render_bev(trajectory, nodes, args.bev_map_path, args.node_bev_vis_path)


if __name__ == "__main__":
    main()
