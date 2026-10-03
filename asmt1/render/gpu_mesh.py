import ctypes

import numpy as np
import OpenGL.GL as gl


class gpu_mesh:
    def __init__(self, mesh):
        self.vertex_array = gl.glGenVertexArrays(1)
        gl.glBindVertexArray(self.vertex_array)
        self.vertex_buffers = []
        self.upload_attribute(0, mesh.positions, 3)
        self.upload_attribute(1, mesh.normals, 3)
        self.upload_attribute(2, mesh.colors, 3)
        self.upload_attribute(3, mesh.texture_coordinates, 2)
        index_values = np.ascontiguousarray(mesh.indices, dtype=np.uint32)
        self.index_buffer = gl.glGenBuffers(1)
        gl.glBindBuffer(gl.GL_ELEMENT_ARRAY_BUFFER, self.index_buffer)
        gl.glBufferData(gl.GL_ELEMENT_ARRAY_BUFFER, index_values.nbytes, index_values, gl.GL_STATIC_DRAW)
        gl.glBindVertexArray(0)
        self.index_count = int(index_values.size)
        self.is_lines = mesh.primitive == "lines"

    def upload_attribute(self, location, values, component_count):
        value_array = np.ascontiguousarray(values, dtype=np.float32)
        buffer_id = gl.glGenBuffers(1)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, buffer_id)
        gl.glBufferData(gl.GL_ARRAY_BUFFER, value_array.nbytes, value_array, gl.GL_STATIC_DRAW)
        gl.glVertexAttribPointer(location, component_count, gl.GL_FLOAT, gl.GL_FALSE, 0, ctypes.c_void_p(0))
        gl.glEnableVertexAttribArray(location)
        self.vertex_buffers.append(buffer_id)

    def draw(self):
        gl.glBindVertexArray(self.vertex_array)
        primitive = gl.GL_LINES if self.is_lines else gl.GL_TRIANGLES
        gl.glDrawElements(primitive, self.index_count, gl.GL_UNSIGNED_INT, ctypes.c_void_p(0))
        gl.glBindVertexArray(0)

    def release(self):
        gl.glDeleteBuffers(len(self.vertex_buffers), self.vertex_buffers)
        gl.glDeleteBuffers(1, [self.index_buffer])
        gl.glDeleteVertexArrays(1, [self.vertex_array])
