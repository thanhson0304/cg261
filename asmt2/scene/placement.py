import glm
import numpy as np


def object_matrix(low_corner, high_corner, position_x, position_z, yaw_degrees, scale):
    offset = glm.vec3(
        -float(low_corner[0] + high_corner[0]) / 2.0,
        -float(low_corner[1]),
        -float(low_corner[2] + high_corner[2]) / 2.0,
    )
    matrix = glm.translate(glm.mat4(1.0), glm.vec3(position_x, 0.0, position_z))
    matrix = glm.rotate(matrix, glm.radians(yaw_degrees), glm.vec3(0.0, 1.0, 0.0))
    matrix = glm.scale(matrix, glm.vec3(scale, scale, scale))
    return glm.translate(matrix, offset)


def matrix_rows(matrix):
    return [[float(matrix[column][row]) for column in range(4)] for row in range(4)]


def matrix_to_numpy(matrix):
    return np.array(matrix_rows(matrix), dtype=np.float64)


def box_corners(low_corner, high_corner):
    return np.array(
        [[corner_x, corner_y, corner_z] for corner_x in (low_corner[0], high_corner[0]) for corner_y in (low_corner[1], high_corner[1]) for corner_z in (low_corner[2], high_corner[2])],
        dtype=np.float64,
    )


def transformed_points(matrix_numpy, points):
    homogeneous = np.concatenate([points, np.ones((len(points), 1))], axis=1)
    return (homogeneous @ matrix_numpy.T)[:, :3]


def projected_pixel_box(world_points, view_projection, width, height):
    homogeneous = np.concatenate([world_points, np.ones((len(world_points), 1))], axis=1)
    clip = homogeneous @ view_projection.T
    if np.any(clip[:, 3] <= 1e-6):
        return None
    pixel_x = (clip[:, 0] / clip[:, 3] * 0.5 + 0.5) * width
    pixel_y = (0.5 - clip[:, 1] / clip[:, 3] * 0.5) * height
    return float(pixel_x.min()), float(pixel_y.min()), float(pixel_x.max()), float(pixel_y.max())


def box_inside_margin(box, width, height, margin):
    return box[0] >= margin and box[1] >= margin and box[2] <= width - margin and box[3] <= height - margin


def box_overlap_fraction(box_a, box_b):
    overlap_width = min(box_a[2], box_b[2]) - max(box_a[0], box_b[0])
    overlap_height = min(box_a[3], box_b[3]) - max(box_a[1], box_b[1])
    if overlap_width <= 0.0 or overlap_height <= 0.0:
        return 0.0
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    return overlap_width * overlap_height / max(min(area_a, area_b), 1e-9)
