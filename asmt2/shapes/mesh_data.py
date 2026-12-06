import numpy as np


class mesh_data:
    def __init__(self, positions, normals, indices):
        self.positions = np.asarray(positions, dtype=np.float32).reshape(-1, 3)
        self.normals = np.asarray(normals, dtype=np.float32).reshape(-1, 3)
        self.indices = np.asarray(indices, dtype=np.uint32).reshape(-1)

    def triangle_count(self):
        return len(self.indices) // 3


def face_normals_of_triangles(triangle_positions):
    corners = np.asarray(triangle_positions, dtype=np.float64).reshape(-1, 3, 3)
    raw_normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    lengths = np.linalg.norm(raw_normals, axis=1, keepdims=True)
    upward = np.array([0.0, 1.0, 0.0])
    return np.where(lengths > 1e-12, raw_normals / np.maximum(lengths, 1e-12), upward)


def flat_shaded_mesh(triangle_positions):
    corners = np.asarray(triangle_positions, dtype=np.float64).reshape(-1, 3, 3)
    face_normals = face_normals_of_triangles(corners)
    vertex_normals = np.repeat(face_normals, 3, axis=0)
    indices = np.arange(len(corners) * 3)
    return mesh_data(corners.reshape(-1, 3), vertex_normals, indices)
