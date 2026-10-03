import glm
import OpenGL.GL as gl

from render.gpu_mesh import gpu_mesh
from render.shader_program import shader_program
from render.texture import checkerboard_texture
from scene.scene_node import material_settings
from shapes.mesh_data import line_mesh

render_mode_names = ["flat color", "gouraud", "phong", "texture", "wireframe"]


class light_settings:
    def __init__(self):
        self.position = [4.0, 6.0, 5.0]
        self.color = [1.0, 1.0, 1.0]
        self.ambient_strength = 0.2
        self.diffuse_strength = 0.8
        self.specular_strength = 0.5
        self.shininess = 32.0


def reference_grid_mesh(half_line_count=10, spacing=1.0):
    extent = half_line_count * spacing
    points = []
    segments = []
    for line_number in range(-half_line_count, half_line_count + 1):
        offset = line_number * spacing
        first_point = len(points)
        points.extend([[offset, 0.0, -extent], [offset, 0.0, extent], [-extent, 0.0, offset], [extent, 0.0, offset]])
        segments.extend([[first_point, first_point + 1], [first_point + 2, first_point + 3]])
    return line_mesh(points, segments)


class renderer:
    def __init__(self):
        self.flat_program = shader_program("flat_color")
        self.gouraud_program = shader_program("gouraud")
        self.phong_program = shader_program("phong")
        self.phong_program.use()
        self.phong_program.set_int("surface_texture", 0)
        self.default_texture = checkerboard_texture()
        self.light = light_settings()
        self.background_color = [0.13, 0.14, 0.17]
        self.show_grid = True
        self.show_axes = True
        self.grid_mesh = gpu_mesh(reference_grid_mesh())
        self.grid_material = material_settings("flat color", (0.32, 0.34, 0.4), False)
        self.axis_meshes = []
        axis_definitions = [((2.0, 0.0, 0.0), (0.95, 0.3, 0.3)), ((0.0, 2.0, 0.0), (0.3, 0.9, 0.3)), ((0.0, 0.0, 2.0), (0.35, 0.5, 1.0))]
        for axis_end, axis_color in axis_definitions:
            axis_line = gpu_mesh(line_mesh([[0.0, 0.0, 0.0], list(axis_end)], [[0, 1]]))
            self.axis_meshes.append((axis_line, material_settings("flat color", axis_color, False)))

    def begin_frame(self, framebuffer_width, framebuffer_height, camera):
        gl.glViewport(0, 0, framebuffer_width, framebuffer_height)
        gl.glClearColor(self.background_color[0], self.background_color[1], self.background_color[2], 1.0)
        gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)
        gl.glEnable(gl.GL_DEPTH_TEST)
        gl.glDepthFunc(gl.GL_LEQUAL)
        gl.glDisable(gl.GL_CULL_FACE)
        gl.glDisable(gl.GL_BLEND)
        gl.glPolygonMode(gl.GL_FRONT_AND_BACK, gl.GL_FILL)
        view_matrix = camera.view_matrix()
        projection_matrix = camera.projection_matrix(framebuffer_width / max(framebuffer_height, 1))
        camera_position = camera.position()
        for program in (self.flat_program, self.gouraud_program, self.phong_program):
            program.use()
            program.set_matrix4("view_matrix", view_matrix)
            program.set_matrix4("projection_matrix", projection_matrix)
            program.set_vector3("camera_position", camera_position)
            program.set_vector3("light_position", self.light.position)
            program.set_vector3("light_color", self.light.color)
            program.set_float("ambient_strength", self.light.ambient_strength)
            program.set_float("diffuse_strength", self.light.diffuse_strength)
            program.set_float("specular_strength", self.light.specular_strength)
            program.set_float("shininess", self.light.shininess)

    def draw_reference(self):
        identity = glm.mat4(1.0)
        if self.show_grid:
            self.draw_mesh(self.grid_mesh, identity, self.grid_material)
        if self.show_axes:
            for axis_line, axis_material in self.axis_meshes:
                self.draw_mesh(axis_line, identity, axis_material)

    def draw_node(self, node, parent_matrix=None):
        if not node.visible:
            return
        if parent_matrix is None:
            parent_matrix = glm.mat4(1.0)
        world_matrix = parent_matrix * node.local_matrix()
        if node.mesh is not None:
            self.draw_mesh(node.mesh, world_matrix, node.material)
        for child in node.children:
            self.draw_node(child, world_matrix)

    def draw_mesh(self, mesh, world_matrix, material):
        render_mode = material.render_mode
        if mesh.is_lines or render_mode in ("flat color", "wireframe"):
            self.flat_program.use()
            self.flat_program.set_matrix4("model_matrix", world_matrix)
            self.flat_program.set_vector3("object_color", material.color)
            if render_mode == "wireframe" and not mesh.is_lines:
                gl.glPolygonMode(gl.GL_FRONT_AND_BACK, gl.GL_LINE)
                mesh.draw()
                gl.glPolygonMode(gl.GL_FRONT_AND_BACK, gl.GL_FILL)
            else:
                mesh.draw()
            return
        program = self.gouraud_program if render_mode == "gouraud" else self.phong_program
        program.use()
        program.set_matrix4("model_matrix", world_matrix)
        program.set_matrix3("normal_matrix", glm.transpose(glm.inverse(glm.mat3(world_matrix))))
        program.set_vector3("object_color", material.color)
        program.set_int("use_vertex_colors", 1 if material.use_vertex_colors else 0)
        if program is self.phong_program:
            use_texture = render_mode == "texture"
            program.set_int("use_texture", 1 if use_texture else 0)
            if use_texture:
                texture = material.texture if material.texture is not None else self.default_texture
                texture.bind(0)
        mesh.draw()

    def release(self):
        for program in (self.flat_program, self.gouraud_program, self.phong_program):
            program.release()
        self.default_texture.release()
        self.grid_mesh.release()
        for axis_line, _ in self.axis_meshes:
            axis_line.release()
