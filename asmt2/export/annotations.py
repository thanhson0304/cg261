import colorsys

import numpy as np

from scene.placement import matrix_to_numpy

invalid_depth_value = 0.0
background_color = (24, 24, 28)


def mask_box(mask):
    # rows/columns containing the object -> first/last give y_min,y_max,x_min,x_max
    rows = np.flatnonzero(mask.any(axis=1))
    columns = np.flatnonzero(mask.any(axis=0))
    return int(columns[0]), int(rows[0]), int(columns[-1]) + 1, int(rows[-1]) + 1


def run_length_counts(mask):
    flat = np.asarray(mask, dtype=np.uint8).ravel(order="F")
    changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    counts = np.diff(np.r_[0, changes, flat.size]).tolist()
    if flat.size and flat[0]:
        counts.insert(0, 0)
    return counts


def yolo_line(class_id, box, width, height):
    x_min, y_min, x_max, y_max = box
    # yolo = class cx cy w h normalized by image size
    return (
        f"{class_id} {(x_min + x_max) / (2 * width):.6f} {(y_min + y_max) / (2 * height):.6f} "
        f"{(x_max - x_min) / width:.6f} {(y_max - y_min) / height:.6f}"
    )


def distances_from_depth(depth_buffer, camera, width, height):
    projection = matrix_to_numpy(camera.projection_matrix(width / height))
    inverse_projection = np.linalg.inv(projection)
    rows, columns = np.indices((height, width), dtype=np.float64)
    clip = np.stack(
        (
            2.0 * (columns + 0.5) / width - 1.0,
            1.0 - 2.0 * (rows + 0.5) / height,
            depth_buffer.astype(np.float64) * 2.0 - 1.0,
            np.ones_like(columns),
        ),
        axis=-1,
    )
    view_points = clip @ inverse_projection.T
    view_points = view_points[:, :, :3] / view_points[:, :, 3:4]
    distances = np.linalg.norm(view_points, axis=2).astype(np.float32)
    distances[depth_buffer >= 0.999999] = invalid_depth_value
    return distances


def depth_preview_image(distances):
    valid = distances > invalid_depth_value
    preview = np.zeros(distances.shape, dtype=np.uint8)
    if np.any(valid):
        near, far = np.percentile(distances[valid], (2, 98))
        normalized = np.clip((distances[valid] - near) / max(far - near, 1e-8), 0.0, 1.0)
        preview[valid] = np.rint(255.0 - 215.0 * normalized).astype(np.uint8)
    return preview


def instance_color(instance_id):
    if instance_id == 0:
        return background_color
    red, green, blue = colorsys.hsv_to_rgb((instance_id * 0.618033988749895) % 1.0, 0.65, 0.95)
    return int(red * 255), int(green * 255), int(blue * 255)


def segmentation_preview_image(instance_ids):
    palette = np.array([instance_color(value) for value in range(int(instance_ids.max()) + 1)], dtype=np.uint8)
    return palette[instance_ids]


class instance_annotation:
    def __init__(self, instance_id, mask, silhouette):
        self.instance_id = instance_id
        self.mask = mask
        self.visible_pixels = int(mask.sum())
        self.silhouette_pixels = int(silhouette.sum())
        self.box = mask_box(mask) if self.visible_pixels else None
        self.silhouette_box = mask_box(silhouette) if self.silhouette_pixels else None
        self.visibility_ratio = self.visible_pixels / max(self.silhouette_pixels, 1)

    def truncated(self, width, height):
        if self.silhouette_box is None:
            return True
        x_min, y_min, x_max, y_max = self.silhouette_box
        return x_min <= 0 or y_min <= 0 or x_max >= width or y_max >= height


class frame_analysis:
    def __init__(self, frame, objects, camera, width, height, settings):
        self.width = width
        self.height = height
        self.distances = distances_from_depth(frame.depth_buffer, camera, width, height)
        self.instances = []
        for scene_item in objects:
            if scene_item.instance_id == 0:
                continue
            # mask = pixels whose id equals this object
            mask = frame.instance_ids == scene_item.instance_id
            self.instances.append(instance_annotation(scene_item.instance_id, mask, frame.silhouettes[scene_item.instance_id]))
        self.problems = self.find_problems(frame, objects, settings)

    def find_problems(self, frame, objects, settings):
        problems = []
        expected = {scene_item.instance_id for scene_item in objects}
        if not set(np.unique(frame.instance_ids).tolist()).issubset(expected):
            problems.append("invalid instance id colors")
        for annotation in self.instances:
            if annotation.visible_pixels < settings.min_visible_pixels:
                problems.append(f"instance {annotation.instance_id} has {annotation.visible_pixels} visible pixels")
            elif annotation.visibility_ratio < settings.min_visibility_ratio:
                problems.append(f"instance {annotation.instance_id} visibility {annotation.visibility_ratio:.2f}")
            if annotation.truncated(self.width, self.height):
                problems.append(f"instance {annotation.instance_id} touches the image border")
        invalid = (frame.instance_ids > 0) & (self.distances <= invalid_depth_value)
        if np.any(invalid):
            problems.append(f"{int(invalid.sum())} object pixels have no depth")
        return problems
