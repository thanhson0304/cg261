from dataclasses import asdict, dataclass


@dataclass
class scene_settings:
    image_width: int = 640
    image_height: int = 480
    min_objects: int = 3
    max_objects: int = 5
    world_scale: float = 3.4
    scale_jitter: tuple = (0.85, 1.15)
    region_half_width: float = 3.8
    region_half_depth: float = 2.6
    footprint_gap: float = 0.3
    placement_attempts: int = 60
    layout_attempts: int = 40
    camera_azimuth_degrees: tuple = (-20.0, 20.0)
    camera_elevation_degrees: tuple = (16.0, 30.0)
    camera_field_of_view_degrees: tuple = (36.0, 44.0)
    camera_looseness: tuple = (1.05, 1.35)
    edge_margin_pixels: int = 16
    max_box_overlap: float = 0.5
    wall_gap: tuple = (1.5, 4.0)
    light_azimuth_degrees: tuple = (-60.0, 60.0)
    light_elevation_degrees: tuple = (50.0, 72.0)
    light_distance: tuple = (9.0, 12.0)
    ambient: tuple = (0.30, 0.42)
    diffuse: tuple = (0.60, 0.85)
    specular: tuple = (0.10, 0.30)
    shininess: tuple = (16.0, 64.0)
    light_tint: float = 0.08
    min_visible_pixels: int = 600
    min_visibility_ratio: float = 0.6
    scene_retries: int = 20

    def to_dict(self):
        return asdict(self)
