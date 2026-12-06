from pathlib import Path

import glm
import OpenGL.GL as gl

shader_folder = Path(__file__).resolve().parent / "shaders"


def compile_shader(shader_type, source_text, file_name):
    shader = gl.glCreateShader(shader_type)
    gl.glShaderSource(shader, source_text)
    gl.glCompileShader(shader)
    if not gl.glGetShaderiv(shader, gl.GL_COMPILE_STATUS):
        error_text = gl.glGetShaderInfoLog(shader).decode()
        raise RuntimeError(f"shader compile failed {file_name} {error_text}")
    return shader


class shader_program:
    def __init__(self, shader_name):
        vertex_path = shader_folder / f"{shader_name}.vert"
        fragment_path = shader_folder / f"{shader_name}.frag"
        vertex_shader = compile_shader(gl.GL_VERTEX_SHADER, vertex_path.read_text(), vertex_path.name)
        fragment_shader = compile_shader(gl.GL_FRAGMENT_SHADER, fragment_path.read_text(), fragment_path.name)
        self.program_id = gl.glCreateProgram()
        gl.glAttachShader(self.program_id, vertex_shader)
        gl.glAttachShader(self.program_id, fragment_shader)
        gl.glLinkProgram(self.program_id)
        if not gl.glGetProgramiv(self.program_id, gl.GL_LINK_STATUS):
            error_text = gl.glGetProgramInfoLog(self.program_id).decode()
            raise RuntimeError(f"shader link failed {shader_name} {error_text}")
        gl.glDeleteShader(vertex_shader)
        gl.glDeleteShader(fragment_shader)
        self.uniform_locations = {}

    def use(self):
        gl.glUseProgram(self.program_id)

    def location(self, uniform_name):
        if uniform_name not in self.uniform_locations:
            self.uniform_locations[uniform_name] = gl.glGetUniformLocation(self.program_id, uniform_name)
        return self.uniform_locations[uniform_name]

    def set_matrix4(self, uniform_name, matrix):
        gl.glUniformMatrix4fv(self.location(uniform_name), 1, gl.GL_FALSE, glm.value_ptr(matrix))

    def set_matrix3(self, uniform_name, matrix):
        gl.glUniformMatrix3fv(self.location(uniform_name), 1, gl.GL_FALSE, glm.value_ptr(matrix))

    def set_vector3(self, uniform_name, vector):
        gl.glUniform3f(self.location(uniform_name), float(vector[0]), float(vector[1]), float(vector[2]))

    def set_float(self, uniform_name, value):
        gl.glUniform1f(self.location(uniform_name), float(value))

    def set_int(self, uniform_name, value):
        gl.glUniform1i(self.location(uniform_name), int(value))

    def release(self):
        gl.glDeleteProgram(self.program_id)
