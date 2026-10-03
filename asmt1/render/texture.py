import numpy as np
import OpenGL.GL as gl
from PIL import Image


class texture_2d:
    def __init__(self, pixels):
        pixel_array = np.ascontiguousarray(pixels, dtype=np.uint8)
        height, width = pixel_array.shape[:2]
        self.texture_id = gl.glGenTextures(1)
        gl.glBindTexture(gl.GL_TEXTURE_2D, self.texture_id)
        gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 1)
        gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGBA8, width, height, 0, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, pixel_array)
        gl.glGenerateMipmap(gl.GL_TEXTURE_2D)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_S, gl.GL_REPEAT)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_T, gl.GL_REPEAT)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR_MIPMAP_LINEAR)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR)
        gl.glBindTexture(gl.GL_TEXTURE_2D, 0)

    def bind(self, texture_unit):
        gl.glActiveTexture(gl.GL_TEXTURE0 + texture_unit)
        gl.glBindTexture(gl.GL_TEXTURE_2D, self.texture_id)

    def release(self):
        gl.glDeleteTextures(1, [self.texture_id])


def load_texture_file(file_path):
    image = Image.open(file_path).convert("RGBA").transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    return texture_2d(np.asarray(image, dtype=np.uint8))


def checkerboard_texture(size=512, cell_size=64):
    rows, columns = np.mgrid[0:size, 0:size]
    light_cells = ((rows // cell_size) + (columns // cell_size)) % 2 == 0
    pixels = np.zeros((size, size, 4), dtype=np.uint8)
    pixels[..., 0] = np.where(light_cells, 235, 40 + columns * 180 // size)
    pixels[..., 1] = np.where(light_cells, 235, 40 + rows * 180 // size)
    pixels[..., 2] = np.where(light_cells, 235, 160)
    pixels[..., 3] = 255
    return texture_2d(pixels)
