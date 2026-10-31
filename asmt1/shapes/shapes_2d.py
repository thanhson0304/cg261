import math

import numpy as np

from shapes.mesh_data import mesh_data


# 2d mesh on the z = 0 plane
def flat_mesh(points, triangles):
    point_array = np.asarray(points, dtype=np.float32)
    # positions and normals
    positions = np.column_stack([point_array, np.zeros(len(point_array), dtype=np.float32)])
    normals = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (len(point_array), 1))
    # texture coordinates
    lowest = point_array.min(axis=0)
    size = point_array.max(axis=0) - lowest
    texture_coordinates = (point_array - lowest) / size
    return mesh_data(positions, normals, texture_coordinates, triangles)


# fan from first vertex
def fan_from_first_point(point_count):
    return [[0, index, index + 1] for index in range(1, point_count - 1)]


# fan from center
def fan_from_center(outline_points):
    point_count = len(outline_points)
    points = [[0.0, 0.0]] + [list(point) for point in outline_points]
    triangles = [[0, index + 1, (index + 1) % point_count + 1] for index in range(point_count)]
    return points, triangles


# regular polygon points
def regular_polygon_points(side_count, radius_x, radius_y=None, start_degrees=90.0):
    if radius_y is None:
        radius_y = radius_x
    points = []
    for index in range(side_count):
        angle = math.radians(start_degrees + 360.0 * index / side_count)
        points.append([radius_x * math.cos(angle), radius_y * math.sin(angle)])
    return points


# triangle
def make_triangle():
    return flat_mesh(regular_polygon_points(3, 1.0), fan_from_first_point(3))


# rectangle
def make_rectangle():
    points = [[-1.0, -0.6], [1.0, -0.6], [1.0, 0.6], [-1.0, 0.6]]
    return flat_mesh(points, fan_from_first_point(4))


# pentagon
def make_pentagon():
    return flat_mesh(regular_polygon_points(5, 1.0), fan_from_first_point(5))


# hexagon
def make_regular_hexagon():
    return flat_mesh(regular_polygon_points(6, 1.0), fan_from_first_point(6))


# circle
def make_circle():
    points, triangles = fan_from_center(regular_polygon_points(64, 1.0))
    return flat_mesh(points, triangles)


# ellipse
def make_ellipse():
    points, triangles = fan_from_center(regular_polygon_points(64, 1.3, 0.75))
    return flat_mesh(points, triangles)


# trapezoid
def make_trapezoid():
    points = [[-1.0, -0.6], [1.0, -0.6], [0.55, 0.6], [-0.55, 0.6]]
    return flat_mesh(points, fan_from_first_point(4))


# star
def make_star():
    outer_radius = 1.0
    inner_radius = outer_radius * math.cos(math.radians(72.0)) / math.cos(math.radians(36.0))
    # outline points
    outline = []
    for index in range(10):
        radius = outer_radius if index % 2 == 0 else inner_radius
        angle = math.radians(90.0 + 36.0 * index)
        outline.append([radius * math.cos(angle), radius * math.sin(angle)])
    # center fan
    points, triangles = fan_from_center(outline)
    return flat_mesh(points, triangles)


# arrow
def make_arrow():
    points = [[-1.0, -0.25], [0.2, -0.25], [0.2, -0.6], [1.0, 0.0], [0.2, 0.6], [0.2, 0.25], [-1.0, 0.25]]
    # shaft and head triangles
    triangles = [[0, 1, 5], [0, 5, 6], [2, 3, 1], [1, 3, 5], [5, 3, 4]]
    return flat_mesh(points, triangles)


# 2d shape menu
shape_builders_2d = {
    "triangle": make_triangle,
    "rectangle": make_rectangle,
    "pentagon": make_pentagon,
    "regular hexagon": make_regular_hexagon,
    "circle": make_circle,
    "ellipse": make_ellipse,
    "trapezoid": make_trapezoid,
    "star": make_star,
    "arrow": make_arrow,
}
