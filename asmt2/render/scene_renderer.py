import glm
import OpenGL.GL as gl

from render.shader_program import shader_program
from render.shadow_map import light_space_matrix, shadow_map


def identifier_color(instance_id):
    return (
        (instance_id & 255) / 255.0,
        ((instance_id >> 8) & 255) / 255.0,
        ((instance_id >> 16) & 255) / 255.0,
    )


class scene_renderer:
    def __init__(self, shadow_size=2048):
        self.flat_program = shader_program("flat_color")
        self.phong_program = shader_program("phong")
        self.shadow_program = shader_program("shadow_depth")
        self.shadow_map = shadow_map(shadow_size)
        self.shadow_bias = 0.04
        self.shadow_filter_texels = 1.2
        self.light_field_of_view_degrees = 80.0
        self.light_near_plane = 1.0
        self.light_far_plane = 80.0
        self.light_matrix = glm.mat4(1.0)

    def prepare_state(self):
        gl.glEnable(gl.GL_DEPTH_TEST)
        gl.glDepthFunc(gl.GL_LEQUAL)
        gl.glDepthMask(gl.GL_TRUE)
        gl.glDisable(gl.GL_CULL_FACE)
        gl.glDisable(gl.GL_BLEND)
        gl.glPolygonMode(gl.GL_FRONT_AND_BACK, gl.GL_FILL)

    def clear(self, width, height, background_color):
        gl.glViewport(0, 0, width, height)
        gl.glClearColor(background_color[0], background_color[1], background_color[2], 1.0)
        gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)

    def render_shadow_map(self, objects, light, focus_point):
        self.light_matrix = light_space_matrix(
            light.position, focus_point, self.light_field_of_view_degrees,
            self.light_near_plane, self.light_far_plane,
        )
        self.shadow_map.begin()
        self.shadow_program.use()
        self.shadow_program.set_matrix4("light_space_matrix", self.light_matrix)
        for scene_item in objects:
            if not scene_item.casts_shadow:
                continue
            self.shadow_program.set_matrix4("model_matrix", scene_item.matrix)
            for mesh, material in scene_item.parts:
                mesh.draw()
        self.shadow_map.end()

    def draw_color_pass(self, objects, camera, light, background_color, width, height):
        self.render_shadow_map(objects, light, camera.target)
        self.clear(width, height, background_color)
        self.prepare_state()
        program = self.phong_program
        program.use()
        # camera view and projection matrices
        program.set_matrix4("view_matrix", camera.view_matrix())
        program.set_matrix4("projection_matrix", camera.projection_matrix(width / height))
        program.set_matrix4("light_space_matrix", self.light_matrix)
        program.set_vector3("camera_position", camera.position())
        # light parameters from gui sliders
        program.set_vector3("light_position", light.position)
        program.set_vector3("light_color", light.color)
        program.set_float("ambient_strength", light.ambient)
        program.set_float("diffuse_strength", light.diffuse)
        program.set_float("specular_strength", light.specular)
        program.set_float("shininess", light.shininess)
        program.set_int("use_shadows", 1 if light.shadows else 0)
        program.set_float("light_near", self.light_near_plane)
        program.set_float("light_far", self.light_far_plane)
        program.set_float("shadow_bias", self.shadow_bias)
        program.set_float("shadow_texel_size", self.shadow_filter_texels / self.shadow_map.size)
        program.set_int("surface_texture", 0)
        program.set_int("shadow_map", 1)
        self.shadow_map.bind_texture(1)
        for scene_item in objects:
            # per object model matrix and normal matrix
            program.set_matrix4("model_matrix", scene_item.matrix)
            program.set_matrix3("normal_matrix", glm.transpose(glm.inverse(glm.mat3(scene_item.matrix))))
            for mesh, material in scene_item.parts:
                program.set_vector3("base_color", material.color)
                program.set_int("use_texture", 0 if material.texture is None else 1)
                program.set_float("texture_scale", material.texture_scale)
                program.set_float("specular_scale", material.specular_scale)
                program.set_float("emission_strength", material.emission_strength)
                if material.texture is not None:
                    material.texture.bind(0)
                mesh.draw()
        gl.glActiveTexture(gl.GL_TEXTURE0)

    def draw_identifier_pass(self, objects, camera, width, height, only_instance=None):
        self.clear(width, height, (0.0, 0.0, 0.0))
        self.prepare_state()
        program = self.flat_program
        program.use()
        program.set_matrix4("view_matrix", camera.view_matrix())
        program.set_matrix4("projection_matrix", camera.projection_matrix(width / height))
        for scene_item in objects:
            if only_instance is not None and scene_item.instance_id != only_instance:
                continue
            program.set_matrix4("model_matrix", scene_item.matrix)
            program.set_vector3("base_color", identifier_color(scene_item.instance_id))
            for mesh, material in scene_item.parts:
                mesh.draw()

    def release(self):
        self.flat_program.release()
        self.phong_program.release()
        self.shadow_program.release()
        self.shadow_map.release()
