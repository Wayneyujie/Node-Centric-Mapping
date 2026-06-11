# HM3D Memory Pipeline

This is a minimal fixed-route visual memory pipeline for HM3D/Habitat scenes.

It validates one narrow question:

- can an agent follow a predefined route,
- render four RGB views at each sampled pose,
- generate simple rule-based memory nodes,
- and visualize those nodes in a lightweight BEV/top-down plot.

This is not:

- a full ABot-Explorer reproduction,
- an exploration policy,
- a planner,
- an RL pipeline,
- or a VLM training pipeline.

## Minimal run

```bash
python hm3d_memory_pipeline/scripts/run_fixed_route_memory_pipeline.py \
  --config hm3d_memory_pipeline/configs/hm3d_memory_minimal.yaml \
  --scene_path /path/to/scene.basis.glb \
  --route_path hm3d_memory_pipeline/routes/example_route.json \
  --output_dir outputs/one_hm3d_scene_debug
```

## Topdown route helper

If you want to manually mark route waypoints on an HM3D topdown map:

```bash
python hm3d_memory_pipeline/scripts/make_topdown_route_map.py \
  --scene_path /path/to/scene.basis.glb \
  --output_png outputs/hm3d_topdown_map.png \
  --route_json_out hm3d_memory_pipeline/routes/manual_route.json
```

Interactive controls:

- left click: add route point
- backspace: undo last point
- `c`: clear all points
- `s`: save route JSON
- `q`: quit

## Outputs

The pipeline writes:

- `images/frame_000000/front.png`, `left.png`, `right.png`, `back.png`
- `depth/frame_000000/*.png` when depth is enabled
- `trajectory.json`
- `memory_nodes.json`
- `topo_graph.json`
- `bev_map.png`
- `node_bev_vis.png`
- `node_contact_sheet.png`
- `run_meta.json`

## Notes

- First version uses four pinhole RGB cameras with `hfov=120`.
- Semantic sensors are optional and disabled by default.
- The route is waypoint-based and expanded by linear interpolation.
- The agent is teleported to sampled poses with `set_agent_state`.
- BEV is generated from trajectory bounds only. No occupancy map is required.
- Memory nodes can also be triggered by a lightweight visual-change detector built from four-view RGB histogram features.
- `node_contact_sheet.png` is intended for manual inspection of what each memory node actually saw.

## Future extensions

- pinhole -> fisheye
- fixed route -> planner/generated route
- rule-based node -> VLM node
- no semantic -> HM3DSEM oracle semantic
- simple BEV -> occupancy/semantic BEV
