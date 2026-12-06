import numpy as np

from shapes.mesh_data import flat_shaded_mesh


def rectangle_triangles(corner_a, corner_b, corner_c, corner_d):
    return np.array([[corner_a, corner_b, corner_c], [corner_a, corner_c, corner_d]], dtype=np.float64)


def make_floor_plane(width, depth):
    half_width = width / 2.0
    half_depth = depth / 2.0
    triangles = rectangle_triangles(
        (-half_width, 0.0, -half_depth),
        (-half_width, 0.0, half_depth),
        (half_width, 0.0, half_depth),
        (half_width, 0.0, -half_depth),
    )
    return flat_shaded_mesh(triangles)


def make_wall_plane(width, height):
    half_width = width / 2.0
    triangles = rectangle_triangles(
        (-half_width, 0.0, 0.0),
        (half_width, 0.0, 0.0),
        (half_width, height, 0.0),
        (-half_width, height, 0.0),
    )
    return flat_shaded_mesh(triangles)
