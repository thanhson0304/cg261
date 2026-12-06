import glm
import OpenGL.GL as gl


def light_space_matrix(light_position, focus_point, field_of_view_degrees, near_plane, far_plane):
    view = glm.lookAt(glm.vec3(*light_position), glm.vec3(*focus_point), glm.vec3(0.0, 1.0, 0.0))
    projection = glm.perspective(glm.radians(field_of_view_degrees), 1.0, near_plane, far_plane)
    return projection * view


class shadow_map:
    def __init__(self, size):
        self.size = size
        self.framebuffer = gl.glGenFramebuffers(1)
        self.depth_texture = gl.glGenTextures(1)
        previous_framebuffer = int(gl.glGetIntegerv(gl.GL_FRAMEBUFFER_BINDING))
        gl.glBindTexture(gl.GL_TEXTURE_2D, self.depth_texture)
        gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_DEPTH_COMPONENT24, size, size, 0, gl.GL_DEPTH_COMPONENT, gl.GL_FLOAT, None)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_NEAREST)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_NEAREST)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_S, gl.GL_CLAMP_TO_BORDER)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_BORDER)
        gl.glTexParameterfv(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_BORDER_COLOR, [1.0, 1.0, 1.0, 1.0])
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.framebuffer)
        gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_DEPTH_ATTACHMENT, gl.GL_TEXTURE_2D, self.depth_texture, 0)
        gl.glDrawBuffer(gl.GL_NONE)
        gl.glReadBuffer(gl.GL_NONE)
        status = gl.glCheckFramebufferStatus(gl.GL_FRAMEBUFFER)
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, previous_framebuffer)
        gl.glBindTexture(gl.GL_TEXTURE_2D, 0)
        if status != gl.GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError("shadow framebuffer incomplete")
        self.previous_framebuffer = previous_framebuffer
        self.previous_viewport = (0, 0, size, size)

    def begin(self):
        self.previous_framebuffer = int(gl.glGetIntegerv(gl.GL_FRAMEBUFFER_BINDING))
        self.previous_viewport = tuple(int(value) for value in gl.glGetIntegerv(gl.GL_VIEWPORT))
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.framebuffer)
        gl.glViewport(0, 0, self.size, self.size)
        gl.glDepthMask(gl.GL_TRUE)
        gl.glEnable(gl.GL_DEPTH_TEST)
        gl.glDepthFunc(gl.GL_LESS)
        gl.glDisable(gl.GL_CULL_FACE)
        gl.glDisable(gl.GL_SCISSOR_TEST)
        gl.glClear(gl.GL_DEPTH_BUFFER_BIT)
        gl.glEnable(gl.GL_POLYGON_OFFSET_FILL)
        gl.glPolygonOffset(2.0, 4.0)

    def end(self):
        gl.glDisable(gl.GL_POLYGON_OFFSET_FILL)
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.previous_framebuffer)
        gl.glViewport(*self.previous_viewport)

    def bind_texture(self, texture_unit):
        gl.glActiveTexture(gl.GL_TEXTURE0 + texture_unit)
        gl.glBindTexture(gl.GL_TEXTURE_2D, self.depth_texture)

    def release(self):
        gl.glDeleteFramebuffers(1, [int(self.framebuffer)])
        gl.glDeleteTextures(1, [int(self.depth_texture)])
