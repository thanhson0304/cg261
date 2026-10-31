import math

import numpy as np

from shapes.mesh_data import combine_meshes, grid_triangle_indices, mesh_data


# flat-faced solid builder
def polyhedron_mesh(corners, faces):
    corner_array = np.asarray(corners, dtype=np.float64)
    solid_center = corner_array.mean(axis=0)
    positions = []
    normals = []
    texture_coordinates = []
    indices = []
    for face in faces:
        face_points = corner_array[face]
        # face normal
        normal = np.cross(face_points[1] - face_points[0], face_points[2] - face_points[0])
        normal = normal / np.linalg.norm(normal)
        # flip inward faces
        if np.dot(normal, face_points.mean(axis=0) - solid_center) < 0.0:
            face_points = face_points[::-1]
            normal = -normal
        # face texture coordinates
        u_axis = face_points[1] - face_points[0]
        u_axis = u_axis / np.linalg.norm(u_axis)
        v_axis = np.cross(normal, u_axis)
        u_values = (face_points - face_points[0]) @ u_axis
        v_values = (face_points - face_points[0]) @ v_axis
        u_values = (u_values - u_values.min()) / (u_values.max() - u_values.min())
        v_values = (v_values - v_values.min()) / (v_values.max() - v_values.min())
        # face vertices
        first_vertex = len(positions)
        for point_index, point in enumerate(face_points):
            positions.append(point)
            normals.append(normal)
            texture_coordinates.append([u_values[point_index], v_values[point_index]])
        # face fan triangles
        for corner_offset in range(1, len(face_points) - 1):
            indices.append([first_vertex, first_vertex + corner_offset, first_vertex + corner_offset + 1])
    return mesh_data(positions, normals, texture_coordinates, indices)


# cube
def make_cube(half_size=0.8):
    corners = [
        [-half_size, -half_size, -half_size], [half_size, -half_size, -half_size],
        [half_size, half_size, -half_size], [-half_size, half_size, -half_size],
        [-half_size, -half_size, half_size], [half_size, -half_size, half_size],
        [half_size, half_size, half_size], [-half_size, half_size, half_size],
    ]
    faces = [[4, 5, 6, 7], [1, 0, 3, 2], [0, 4, 7, 3], [5, 1, 2, 6], [3, 7, 6, 2], [0, 1, 5, 4]]
    return polyhedron_mesh(corners, faces)


# tetrahedron
def make_tetrahedron(radius=1.0):
    base_height = -radius / 3.0
    base_radius = radius * 2.0 * math.sqrt(2.0) / 3.0
    # apex and base corners
    corners = [[0.0, radius, 0.0]]
    for angle_degrees in (90.0, 210.0, 330.0):
        angle = math.radians(angle_degrees)
        corners.append([base_radius * math.cos(angle), base_height, base_radius * math.sin(angle)])
    faces = [[1, 3, 2], [0, 1, 2], [0, 2, 3], [0, 3, 1]]
    return polyhedron_mesh(corners, faces)


# square pyramid
def make_square_pyramid(half_size=0.8, height=1.5):
    bottom = -height / 2.0
    corners = [
        [-half_size, bottom, -half_size], [half_size, bottom, -half_size],
        [half_size, bottom, half_size], [-half_size, bottom, half_size],
        [0.0, height / 2.0, 0.0],
    ]
    faces = [[0, 1, 2, 3], [0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]]
    return polyhedron_mesh(corners, faces)


# prism
def make_prism(side_count=3, radius=0.9, height=1.4):
    # bottom and top corners
    corners = []
    for level in (-height / 2.0, height / 2.0):
        for index in range(side_count):
            angle = math.radians(90.0 + 360.0 * index / side_count)
            corners.append([radius * math.cos(angle), level, radius * math.sin(angle)])
    # cap and side faces
    faces = [list(range(side_count)), list(range(side_count, 2 * side_count))]
    for index in range(side_count):
        next_index = (index + 1) % side_count
        faces.append([index, next_index, side_count + next_index, side_count + index])
    return polyhedron_mesh(corners, faces)


# sphere
def make_sphere(radius=1.0, stack_count=32, slice_count=64):
    # latitude and longitude grid
    latitudes = np.linspace(-math.pi / 2.0, math.pi / 2.0, stack_count + 1)
    longitudes = np.linspace(0.0, 2.0 * math.pi, slice_count + 1)
    latitude_grid, longitude_grid = np.meshgrid(latitudes, longitudes, indexing="ij")
    # unit normals
    normals = np.stack([
        np.cos(latitude_grid) * np.sin(longitude_grid),
        np.sin(latitude_grid),
        np.cos(latitude_grid) * np.cos(longitude_grid),
    ], axis=-1).reshape(-1, 3)
    # texture coordinates
    v_grid, u_grid = np.meshgrid(np.linspace(0.0, 1.0, stack_count + 1), np.linspace(0.0, 1.0, slice_count + 1), indexing="ij")
    texture_coordinates = np.stack([u_grid, v_grid], axis=-1).reshape(-1, 2)
    # positions = radius * normals, grid triangles
    return mesh_data(normals * radius, normals, texture_coordinates, grid_triangle_indices(stack_count, slice_count))


# torus
def make_torus(ring_radius=0.8, tube_radius=0.3, ring_segments=64, tube_segments=32):
    # ring and tube angle grid
    tube_angles = np.linspace(0.0, 2.0 * math.pi, tube_segments + 1)
    ring_angles = np.linspace(0.0, 2.0 * math.pi, ring_segments + 1)
    tube_grid, ring_grid = np.meshgrid(tube_angles, ring_angles, indexing="ij")
    # tube normals
    normals = np.stack([np.cos(tube_grid) * np.sin(ring_grid), np.sin(tube_grid), np.cos(tube_grid) * np.cos(ring_grid)], axis=-1)
    # positions = ring center + tube radius * normal
    ring_centers = np.stack([ring_radius * np.sin(ring_grid), np.zeros_like(ring_grid), ring_radius * np.cos(ring_grid)], axis=-1)
    positions = ring_centers + tube_radius * normals
    # texture coordinates
    v_grid, u_grid = np.meshgrid(np.linspace(0.0, 1.0, tube_segments + 1), np.linspace(0.0, 1.0, ring_segments + 1), indexing="ij")
    texture_coordinates = np.stack([u_grid, v_grid], axis=-1).reshape(-1, 2)
    # grid triangles
    return mesh_data(positions.reshape(-1, 3), normals.reshape(-1, 3), texture_coordinates, grid_triangle_indices(tube_segments, ring_segments))


# disk cap
def cap_mesh(radius, height_level, slice_count, facing_up):
    # center and ring points
    angles = np.linspace(0.0, 2.0 * math.pi, slice_count, endpoint=False)
    ring = np.stack([radius * np.sin(angles), np.full(slice_count, height_level), radius * np.cos(angles)], axis=-1)
    positions = np.vstack([[0.0, height_level, 0.0], ring])
    # up or down normals
    normal_y = 1.0 if facing_up else -1.0
    normals = np.tile([0.0, normal_y, 0.0], (slice_count + 1, 1))
    # texture coordinates
    ring_texture = np.stack([0.5 + 0.5 * np.sin(angles), 0.5 + 0.5 * np.cos(angles)], axis=-1)
    texture_coordinates = np.vstack([[0.5, 0.5], ring_texture])
    # center fan triangles
    triangles = []
    for index in range(slice_count):
        current_point = index + 1
        next_point = (index + 1) % slice_count + 1
        if facing_up:
            triangles.append([0, current_point, next_point])
        else:
            triangles.append([0, next_point, current_point])
    return mesh_data(positions, normals, texture_coordinates, triangles)


# frustum (cylinder, cone, truncated cone)
def make_frustum(bottom_radius, top_radius, height, slice_count=64, add_bottom_cap=True, add_top_cap=True):
    # bottom and top rings
    angles = np.linspace(0.0, 2.0 * math.pi, slice_count + 1)
    radius_grid, angle_grid = np.meshgrid(np.array([bottom_radius, top_radius]), angles, indexing="ij")
    height_grid, _ = np.meshgrid(np.array([-height / 2.0, height / 2.0]), angles, indexing="ij")
    positions = np.stack([radius_grid * np.sin(angle_grid), height_grid, radius_grid * np.cos(angle_grid)], axis=-1).reshape(-1, 3)
    # sloped side normals
    side_normals = np.stack([
        height * np.sin(angle_grid),
        np.full_like(angle_grid, bottom_radius - top_radius),
        height * np.cos(angle_grid),
    ], axis=-1).reshape(-1, 3)
    side_normals = side_normals / np.linalg.norm(side_normals, axis=1, keepdims=True)
    # texture coordinates
    v_grid, u_grid = np.meshgrid(np.array([0.0, 1.0]), np.linspace(0.0, 1.0, slice_count + 1), indexing="ij")
    texture_coordinates = np.stack([u_grid, v_grid], axis=-1).reshape(-1, 2)
    # side triangles
    parts = [mesh_data(positions, side_normals, texture_coordinates, grid_triangle_indices(1, slice_count))]
    # caps
    if add_bottom_cap and bottom_radius > 0.0:
        parts.append(cap_mesh(bottom_radius, -height / 2.0, slice_count, False))
    if add_top_cap and top_radius > 0.0:
        parts.append(cap_mesh(top_radius, height / 2.0, slice_count, True))
    return combine_meshes(parts)


# cylinder
def make_cylinder():
    return make_frustum(0.7, 0.7, 1.6)


# cone
def make_cone():
    return make_frustum(0.8, 0.0, 1.6, 64, True, False)


# truncated cone
def make_truncated_cone():
    return make_frustum(0.8, 0.45, 1.4)


# 3d shape menu
shape_builders_3d = {
    "cube": make_cube,
    "sphere": make_sphere,
    "cylinder": make_cylinder,
    "cone": make_cone,
    "truncated cone": make_truncated_cone,
    "tetrahedron": make_tetrahedron,
    "square pyramid": make_square_pyramid,
    "torus": make_torus,
    "prism": make_prism,
}
