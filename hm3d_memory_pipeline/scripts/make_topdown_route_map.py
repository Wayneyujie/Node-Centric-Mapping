from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PIL import Image

from hm3d_memory_pipeline.hm3d_memory.topdown_route_builder import (
    build_route_from_points,
    draw_route_overlay,
    generate_topdown_map,
    pixel_to_world,
    save_route_json,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate an HM3D topdown map and optionally click waypoints to save a route JSON.")
    parser.add_argument("--scene_path", type=Path, required=True)
    parser.add_argument("--output_png", type=Path, default=Path("outputs/hm3d_topdown_map.png"))
    parser.add_argument("--route_json_out", type=Path, default=Path("hm3d_memory_pipeline/routes/manual_route.json"))
    parser.add_argument("--meters_per_pixel", type=float, default=0.05)
    parser.add_argument("--height", type=float, default=None)
    parser.add_argument("--scene_id", type=str, default="manual_scene")
    parser.add_argument("--floor_id", type=int, default=0)
    parser.add_argument("--no_interactive", action="store_true")
    return parser


def run_interactive(args: argparse.Namespace) -> None:
    import matplotlib.pyplot as plt

    map_data = generate_topdown_map(
        scene_path=args.scene_path,
        meters_per_pixel=args.meters_per_pixel,
        height=args.height,
    )

    output_png = args.output_png
    output_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(map_data.image).save(output_png)

    if args.no_interactive:
        print(f"topdown_map: {output_png}")
        print("interactive_mode: disabled")
        print(f"map_height: {map_data.height}")
        print(f"bounds_lower: {map_data.bounds_lower}")
        print(f"bounds_upper: {map_data.bounds_upper}")
        return

    clicked_pixels: List[Tuple[int, int]] = []
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(map_data.image)
    ax.set_title(
        "Left click: add point | Backspace: undo | c: clear | s: save route | q: quit"
    )

    image_artist = ax.images[0]

    def refresh() -> None:
        image_artist.set_data(draw_route_overlay(map_data.image, clicked_pixels))
        fig.canvas.draw_idle()

    def on_click(event) -> None:  # type: ignore[no-untyped-def]
        if event.inaxes != ax or event.xdata is None or event.ydata is None:
            return
        clicked_pixels.append((int(round(event.xdata)), int(round(event.ydata))))
        refresh()

    def on_key(event) -> None:  # type: ignore[no-untyped-def]
        if event.key == "backspace" and clicked_pixels:
            clicked_pixels.pop()
            refresh()
        elif event.key == "c":
            clicked_pixels.clear()
            refresh()
        elif event.key == "s":
            world_points = [
                pixel_to_world(
                    pixel_xy=point,
                    bounds_lower=map_data.bounds_lower,
                    height=map_data.height,
                    meters_per_pixel=map_data.meters_per_pixel,
                )
                for point in clicked_pixels
            ]
            route = build_route_from_points(
                world_points=world_points,
                scene_path=args.scene_path,
                scene_id=args.scene_id,
                floor_id=args.floor_id,
            )
            save_route_json(route, args.route_json_out)
            overlay = draw_route_overlay(map_data.image, clicked_pixels)
            Image.fromarray(overlay).save(output_png)
            print(f"topdown_map: {output_png}")
            print(f"route_json: {args.route_json_out}")
            print(f"clicked_points: {len(clicked_pixels)}")
            print(f"planned_path_points: {len(route.get('planned_path_points', []))}")
        elif event.key == "q":
            plt.close(fig)

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
    plt.show()


def main() -> None:
    args = build_parser().parse_args()
    run_interactive(args)


if __name__ == "__main__":
    main()
