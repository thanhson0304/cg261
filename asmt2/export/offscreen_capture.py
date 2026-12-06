import numpy as np
import OpenGL.GL as gl


class capture_frame:
    def __init__(self, rgb, instance_ids, depth_buffer, silhouettes):
        self.rgb = rgb
        self.instance_ids = instance_ids
        self.depth_buffer = depth_buffer
        self.silhouettes = silhouettes


class offscreen_capture:
    def __init__(self, width, height):
        self.width = width
        self.height = height
        previous_framebuffer = int(gl.glGetIntegerv(gl.GL_FRAMEBUFFER_BINDING))
        self.framebuffer = gl.glGenFramebuffers(1)
        self.color_texture = gl.glGenTextures(1)
        self.depth_renderbuffer = gl.glGenRenderbuffers(1)
        try:
            gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.framebuffer)
            gl.glBindTexture(gl.GL_TEXTURE_2D, self.color_texture)
            gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGBA8, width, height, 0, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, None)
            gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_NEAREST)
            gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_NEAREST)
            gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0, gl.GL_TEXTURE_2D, self.color_texture, 0)
            gl.glBindRenderbuffer(gl.GL_RENDERBUFFER, self.depth_renderbuffer)
            gl.glRenderbufferStorage(gl.GL_RENDERBUFFER, gl.GL_DEPTH_COMPONENT24, width, height)
            gl.glFramebufferRenderbuffer(gl.GL_FRAMEBUFFER, gl.GL_DEPTH_ATTACHMENT, gl.GL_RENDERBUFFER, self.depth_renderbuffer)
            if gl.glCheckFramebufferStatus(gl.GL_FRAMEBUFFER) != gl.GL_FRAMEBUFFER_COMPLETE:
                raise RuntimeError("framebuffer incomplete")
        finally:
            gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, previous_framebuffer)
            gl.glBindTexture(gl.GL_TEXTURE_2D, 0)
            gl.glBindRenderbuffer(gl.GL_RENDERBUFFER, 0)

    def read_colors(self):
        raw_pixels = gl.glReadPixels(0, 0, self.width, self.height, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE)
        return np.frombuffer(raw_pixels, dtype=np.uint8).reshape(self.height, self.width, 4)[::-1].copy()

    def read_depth(self):
        raw_depth = gl.glReadPixels(0, 0, self.width, self.height, gl.GL_DEPTH_COMPONENT, gl.GL_FLOAT)
        return np.frombuffer(raw_depth, dtype=np.float32).reshape(self.height, self.width)[::-1].copy()

    def read_identifiers(self):
        colors = self.read_colors()
        return (
            colors[:, :, 0].astype(np.uint32)
            | (colors[:, :, 1].astype(np.uint32) << 8)
            | (colors[:, :, 2].astype(np.uint32) << 16)
        )

    def render(self, renderer, objects, camera, light, background_color):
        previous_framebuffer = int(gl.glGetIntegerv(gl.GL_FRAMEBUFFER_BINDING))
        previous_viewport = tuple(int(value) for value in gl.glGetIntegerv(gl.GL_VIEWPORT))
        capabilities = (gl.GL_FRAMEBUFFER_SRGB, gl.GL_DITHER, gl.GL_MULTISAMPLE, gl.GL_SCISSOR_TEST)
        previous_capabilities = [bool(gl.glIsEnabled(capability)) for capability in capabilities]
        try:
            gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.framebuffer)
            gl.glReadBuffer(gl.GL_COLOR_ATTACHMENT0)
            gl.glPixelStorei(gl.GL_PACK_ALIGNMENT, 1)
            for capability in capabilities:
                gl.glDisable(capability)
            renderer.draw_color_pass(objects, camera, light, background_color, self.width, self.height)
            rgb = self.read_colors()[:, :, :3]
            renderer.draw_identifier_pass(objects, camera, self.width, self.height)
            instance_ids = self.read_identifiers()
            depth_buffer = self.read_depth()
            silhouettes = {}
            for scene_item in objects:
                if scene_item.instance_id == 0:
                    continue
                renderer.draw_identifier_pass(objects, camera, self.width, self.height, only_instance=scene_item.instance_id)
                silhouettes[scene_item.instance_id] = self.read_identifiers() == scene_item.instance_id
        finally:
            gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, previous_framebuffer)
            gl.glViewport(*previous_viewport)
            for capability, was_enabled in zip(capabilities, previous_capabilities):
                if was_enabled:
                    gl.glEnable(capability)
                else:
                    gl.glDisable(capability)
        return capture_frame(rgb, instance_ids, depth_buffer, silhouettes)

    def release(self):
        gl.glDeleteRenderbuffers(1, [int(self.depth_renderbuffer)])
        gl.glDeleteTextures(1, [int(self.color_texture)])
        gl.glDeleteFramebuffers(1, [int(self.framebuffer)])
