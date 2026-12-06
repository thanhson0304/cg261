import math

import numpy as np

from render.scene_camera import scene_camera
from scene.placement import (
    box_corners,
    box_inside_margin,
    box_overlap_fraction,
    matrix_to_numpy,
    object_matrix,
    projected_pixel_box,
    transformed_points,
)
from scene.random_source import scene_random
from scene.scene_state import camera_state, light_state, material_choice, object_state, scene_state, stage_state


class scene_error(RuntimeError):
    pass


def footprint_radius(model, scale):
    extent = model.extent()
    return 0.45 * math.hypot(float(extent[0]), float(extent[2])) * scale


def sample_materials(random_generator, asset, catalog):
    choices = {}
    for material_name in asset.model.meshes:
        style = catalog.style_of(material_name, asset.model.material_colors[material_name])
        brightness = random_generator.uniform(0.92, 1.08)
        color = [min(1.0, value * brightness) for value in random_generator.choice(style["colors"])]
        texture = random_generator.choice(style["textures"]) if style["textures"] else ""
        choices[material_name] = material_choice(color=color, texture=texture)
    return choices


def sample_layout(random_generator, settings, catalog, count):
    class_ids = random_generator.sample(range(len(catalog.models)), count)
    class_ids.sort(key=lambda class_id: -float(catalog.models[class_id].model.extent()[[0, 2]].max()))
    circles = []
    items = []
    for class_id in class_ids:
        asset = catalog.models[class_id]
        for attempt in range(settings.placement_attempts):
            scale = settings.world_scale * random_generator.uniform(*settings.scale_jitter)
            position_x = random_generator.uniform(-settings.region_half_width, settings.region_half_width)
            position_z = random_generator.uniform(-settings.region_half_depth, settings.region_half_depth)
            radius = footprint_radius(asset.model, scale)
            crowded = any(
                math.hypot(position_x - other_x, position_z - other_z) < radius + other_radius + settings.footprint_gap
                for other_x, other_z, other_radius in circles
            )
            if crowded:
                continue
            circles.append((position_x, position_z, radius))
            yaw_degrees = random_generator.uniform(-180.0, 180.0)
            materials = sample_materials(random_generator, asset, catalog)
            items.append(object_state(asset.class_name, position_x, position_z, yaw_degrees, scale, materials))
            break
        else:
            return None
    return items, circles


def object_world_corners(item, catalog):
    model = catalog.model_by_name(item.class_name).model
    matrix = matrix_to_numpy(object_matrix(model.low_corner, model.high_corner, item.position_x, item.position_z, item.yaw_degrees, item.scale))
    return transformed_points(matrix, box_corners(model.low_corner, model.high_corner))


def camera_view_projection(camera, aspect_ratio):
    return matrix_to_numpy(camera.projection_matrix(aspect_ratio) * camera.view_matrix())


def fit_camera(random_generator, corner_sets, settings):
    azimuth = math.radians(random_generator.uniform(*settings.camera_azimuth_degrees))
    elevation = math.radians(random_generator.uniform(*settings.camera_elevation_degrees))
    field_of_view = random_generator.uniform(*settings.camera_field_of_view_degrees)
    looseness = random_generator.uniform(*settings.camera_looseness)
    all_corners = np.concatenate(corner_sets)
    low = all_corners.min(axis=0)
    high = all_corners.max(axis=0)
    target = np.array([
        (low[0] + high[0]) / 2.0 + random_generator.uniform(-0.25, 0.25),
        0.4 * high[1] + random_generator.uniform(-0.15, 0.15),
        (low[2] + high[2]) / 2.0 + random_generator.uniform(-0.25, 0.25),
    ])
    direction = np.array([
        math.sin(azimuth) * math.cos(elevation),
        math.sin(elevation),
        math.cos(azimuth) * math.cos(elevation),
    ])
    aspect_ratio = settings.image_width / settings.image_height

    def fits(distance):
        camera = scene_camera(target + direction * distance, target, field_of_view)
        box = projected_pixel_box(
            all_corners, camera_view_projection(camera, aspect_ratio), settings.image_width, settings.image_height
        )
        return box is not None and box_inside_margin(box, settings.image_width, settings.image_height, settings.edge_margin_pixels)

    near_distance = 3.0
    far_distance = 90.0
    if not fits(far_distance):
        return None
    for iteration in range(40):
        middle = (near_distance + far_distance) / 2.0
        if fits(middle):
            far_distance = middle
        else:
            near_distance = middle
    distance = far_distance * looseness
    return camera_state(
        eye=[float(value) for value in target + direction * distance],
        target=[float(value) for value in target],
        field_of_view_degrees=float(field_of_view),
    )


def object_pixel_boxes(camera_description, corner_sets, settings):
    camera = scene_camera(camera_description.eye, camera_description.target, camera_description.field_of_view_degrees)
    view_projection = camera_view_projection(camera, settings.image_width / settings.image_height)
    return [projected_pixel_box(corners, view_projection, settings.image_width, settings.image_height) for corners in corner_sets]


def boxes_overlap_too_much(boxes, settings):
    for first in range(len(boxes)):
        for second in range(first + 1, len(boxes)):
            if box_overlap_fraction(boxes[first], boxes[second]) > settings.max_box_overlap:
                return True
    return False


def sample_light(random_generator, settings, target):
    azimuth = math.radians(random_generator.uniform(*settings.light_azimuth_degrees))
    elevation = math.radians(random_generator.uniform(*settings.light_elevation_degrees))
    distance = random_generator.uniform(*settings.light_distance)
    position = [
        target[0] + distance * math.sin(azimuth) * math.cos(elevation),
        target[1] + distance * math.sin(elevation),
        target[2] + distance * math.cos(azimuth) * math.cos(elevation),
    ]
    color = [1.0 - random_generator.uniform(0.0, settings.light_tint) for channel in range(3)]
    return light_state(
        position=position,
        color=color,
        ambient=random_generator.uniform(*settings.ambient),
        diffuse=random_generator.uniform(*settings.diffuse),
        specular=random_generator.uniform(*settings.specular),
        shininess=random_generator.uniform(*settings.shininess),
        shadows=True,
    )


def sample_tint(random_generator):
    brightness = random_generator.uniform(0.88, 1.08)
    return [brightness * (1.0 + random_generator.uniform(-0.03, 0.03)) for channel in range(3)]


def sample_stage(random_generator, catalog, wall_z):
    return stage_state(
        floor_texture=random_generator.choice(catalog.texture_names("floor")),
        floor_tint=sample_tint(random_generator),
        wall_texture=random_generator.choice(catalog.texture_names("wall")),
        wall_tint=sample_tint(random_generator),
        wall_z=wall_z,
        background_color=[random_generator.uniform(0.50, 0.65) for channel in range(3)],
    )


def sample_scene(scene_index, scene_attempt, settings, catalog):
    random_generator = scene_random(scene_index, scene_attempt)
    requested_count = random_generator.randint(settings.min_objects, settings.max_objects)
    for layout_attempt in range(settings.layout_attempts):
        patient = layout_attempt < settings.layout_attempts * 2 // 3
        layout = sample_layout(random_generator, settings, catalog, requested_count if patient else settings.min_objects)
        if layout is None:
            continue
        items, circles = layout
        corner_sets = [object_world_corners(item, catalog) for item in items]
        camera = fit_camera(random_generator, corner_sets, settings)
        if camera is None:
            continue
        boxes = object_pixel_boxes(camera, corner_sets, settings)
        if any(box is None for box in boxes) or boxes_overlap_too_much(boxes, settings):
            continue
        wall_z = min(circle_z - radius for (circle_x, circle_z, radius) in circles) - random_generator.uniform(*settings.wall_gap)
        light = sample_light(random_generator, settings, camera.target)
        stage = sample_stage(random_generator, catalog, wall_z)
        return scene_state(scene_index, scene_attempt, camera, light, stage, items)
    raise scene_error(f"no layout found for scene {scene_index} attempt {scene_attempt}")
