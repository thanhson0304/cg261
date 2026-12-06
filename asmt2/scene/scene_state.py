import hashlib
import json
from dataclasses import asdict, dataclass


@dataclass
class camera_state:
    eye: list
    target: list
    field_of_view_degrees: float


@dataclass
class light_state:
    position: list
    color: list
    ambient: float
    diffuse: float
    specular: float
    shininess: float
    shadows: bool


@dataclass
class stage_state:
    floor_texture: str
    floor_tint: list
    wall_texture: str
    wall_tint: list
    wall_z: float
    background_color: list


@dataclass
class material_choice:
    color: list
    texture: str


@dataclass
class object_state:
    class_name: str
    position_x: float
    position_z: float
    yaw_degrees: float
    scale: float
    materials: dict


@dataclass
class scene_state:
    scene_index: int
    scene_attempt: int
    camera: camera_state
    light: light_state
    stage: stage_state
    objects: list

    def to_dict(self):
        return asdict(self)

    def signature(self):
        content = self.to_dict()
        del content["scene_index"]
        del content["scene_attempt"]
        return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()
