from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


class HabitatFixedRouteRunner:
    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self.scene_path = Path(str(config.get("scene_path") or "")).expanduser()
        if not config.get("scene_path"):
            raise ValueError("scene_path is required. Pass --scene_path /path/to/scene.glb or set it in the YAML config.")
        if not self.scene_path.exists():
            raise FileNotFoundError(f"scene_path does not exist: {self.scene_path}")

        self._habitat_sim = self._import_habitat_sim()
        self.sensor_height = float(config["camera"]["sensor_height"])
        self.sim = self._create_simulator()
        self.agent = self.sim.initialize_agent(0)

    def _import_habitat_sim(self):  # type: ignore[no-untyped-def]
        try:
            import habitat_sim
        except ImportError as exc:
            raise ImportError(
                "habitat_sim is required for hm3d_memory_pipeline. Install Habitat-Sim in the current environment first."
            ) from exc
        return habitat_sim

    def _sensor_spec(
        self,
        uuid: str,
        sensor_type: Any,
        yaw_rad: float,
    ):  # type: ignore[no-untyped-def]
        habitat_sim = self._habitat_sim
        sensor_cfg = self.config["camera"]
        use_fisheye = bool(sensor_cfg.get("use_fisheye", False))
        spec = None

        if use_fisheye:
            try:
                spec = habitat_sim.FisheyeSensorSpec()
            except AttributeError:
                warnings.warn("Fisheye sensor is not supported in this Habitat-Sim build. Falling back to pinhole.")

        if spec is None:
            spec = habitat_sim.CameraSensorSpec()

        spec.uuid = uuid
        spec.sensor_type = sensor_type
        spec.resolution = [int(sensor_cfg["height"]), int(sensor_cfg["width"])]
        spec.position = np.array([0.0, self.sensor_height, 0.0], dtype=np.float32)
        spec.orientation = np.array([0.0, float(yaw_rad), 0.0], dtype=np.float32)
        if hasattr(spec, "hfov"):
            spec.hfov = float(sensor_cfg["hfov"])
        return spec

    def _create_simulator(self):  # type: ignore[no-untyped-def]
        habitat_sim = self._habitat_sim

        backend_cfg = habitat_sim.SimulatorConfiguration()
        backend_cfg.scene_id = str(self.scene_path)
        backend_cfg.enable_physics = False

        sensor_specs: List[Any] = []
        yaw_map = {
            "front": 0.0,
            "left": np.pi / 2.0,
            "right": -np.pi / 2.0,
            "back": np.pi,
        }
        sensors_cfg = self.config["sensors"]

        if bool(sensors_cfg.get("rgb", True)):
            for name, yaw in yaw_map.items():
                sensor_specs.append(self._sensor_spec(f"rgb_{name}", habitat_sim.SensorType.COLOR, yaw))

        if bool(sensors_cfg.get("depth", False)):
            for name, yaw in yaw_map.items():
                sensor_specs.append(self._sensor_spec(f"depth_{name}", habitat_sim.SensorType.DEPTH, yaw))

        if bool(sensors_cfg.get("semantic", False)):
            try:
                for name, yaw in yaw_map.items():
                    sensor_specs.append(self._sensor_spec(f"semantic_{name}", habitat_sim.SensorType.SEMANTIC, yaw))
            except Exception as exc:
                warnings.warn(f"Semantic sensors are unavailable in this Habitat-Sim build. Continuing without semantic. ({exc})")

        agent_cfg = habitat_sim.agent.AgentConfiguration()
        agent_cfg.sensor_specifications = sensor_specs

        sim_cfg = habitat_sim.Configuration(backend_cfg, [agent_cfg])
        return habitat_sim.Simulator(sim_cfg)

    def set_agent_pose(self, position: List[float], yaw: float) -> None:
        habitat_sim = self._habitat_sim
        state = habitat_sim.AgentState()
        state.position = np.asarray(position, dtype=np.float32)
        up_axis = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        state.rotation = habitat_sim.utils.quat_from_angle_axis(float(yaw), up_axis)
        self.agent.set_state(state)

    def get_observations(self) -> Dict[str, np.ndarray]:
        obs = self.sim.get_sensor_observations()
        output: Dict[str, np.ndarray] = {}
        for key, value in obs.items():
            arr = np.asarray(value)
            if key.startswith("rgb_") and arr.ndim == 3 and arr.shape[-1] >= 3:
                output[key] = arr[..., :3].astype(np.uint8)
            else:
                output[key] = arr
        return output

    def close(self) -> None:
        if hasattr(self, "sim") and self.sim is not None:
            self.sim.close()
