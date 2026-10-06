import numpy as np


class mesh_data:
    def __init__(self, positions, normals, texture_coordinates, indices, colors=None, primitive="triangles"):
        self.positions = np.asarray(positions, dtype=np.float32).reshape(-1, 3)
        self.normals = np.asarray(normals, dtype=np.float32).reshape(-1, 3)
        self.texture_coordinates = np.asarray(texture_coordinates, dtype=np.float32).reshape(-1, 2)
        self.indices = np.asarray(indices, dtype=np.uint32).reshape(-1)
        if colors is None:
            self.colors = colors_from_positions(self.positions)
        else:
            self.colors = np.asarray(colors, dtype=np.float32).reshape(-1, 3)
        self.primitive = primitive

    def vertex_count(self):
        return len(self.positions)

    def triangle_count(self):
        if self.primitive != "triangles":
            return 0
        return len(self.indices) // 3


def colors_from_positions(positions):
    lowest = positions.min(axis=0)
    extent = positions.max(axis=0) - lowest
    has_extent = extent > 1e-9
    safe_extent = np.where(has_extent, extent, 1.0)
    normalized = (positions - lowest) / safe_extent
    return np.where(has_extent, normalized, 0.5).astype(np.float32)


def grid_triangle_indices(row_count, column_count):
    row_numbers, column_numbers = np.meshgrid(np.arange(row_count), np.arange(column_count), indexing="ij")
    lower_left = row_numbers * (column_count + 1) + column_numbers
    lower_right = lower_left + 1
    upper_left = lower_left + column_count + 1
    upper_right = upper_left + 1
    first_triangles = np.stack([lower_left, lower_right, upper_right], axis=-1).reshape(-1, 3)
    second_triangles = np.stack([lower_left, upper_right, upper_left], axis=-1).reshape(-1, 3)
    return np.concatenate([first_triangles, second_triangles])


def vertex_normals_from_triangles(positions, triangles):
    positions = np.asarray(positions, dtype=np.float64)
    triangles = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    corner_a = positions[triangles[:, 0]]
    corner_b = positions[triangles[:, 1]]
    corner_c = positions[triangles[:, 2]]
    face_normals = np.cross(corner_b - corner_a, corner_c - corner_a)
    vertex_normals = np.zeros_like(positions)
    for corner in range(3):
        np.add.at(vertex_normals, triangles[:, corner], face_normals)
    lengths = np.linalg.norm(vertex_normals, axis=1, keepdims=True)
    upward = np.array([0.0, 1.0, 0.0])
    return np.where(lengths > 1e-12, vertex_normals / np.maximum(lengths, 1e-12), upward)


def combine_meshes(parts):
    positions = []
    normals = []
    texture_coordinates = []
    indices = []
    vertex_offset = 0
    for part in parts:
        positions.append(part.positions)
        normals.append(part.normals)
        texture_coordinates.append(part.texture_coordinates)
        indices.append(part.indices.astype(np.int64) + vertex_offset)
        vertex_offset += len(part.positions)
    return mesh_data(np.concatenate(positions), np.concatenate(normals), np.concatenate(texture_coordinates), np.concatenate(indices))


def translated_mesh(mesh, offset):
    moved_positions = mesh.positions + np.asarray(offset, dtype=np.float32)
    return mesh_data(moved_positions, mesh.normals, mesh.texture_coordinates, mesh.indices, mesh.colors, mesh.primitive)


def line_mesh(points, segment_indices):
    point_array = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    zeros = np.zeros_like(point_array)
    return mesh_data(point_array, zeros, np.zeros((len(point_array), 2)), segment_indices, zeros, "lines")
