import OpenGL.GL as gl
from PIL import Image


def next_screenshot_path(folder, name_prefix):
    folder.mkdir(parents=True, exist_ok=True)
    number = 1
    while (folder / f"{name_prefix}_{number:03d}.png").exists():
        number += 1
    return folder / f"{name_prefix}_{number:03d}.png"


def save_framebuffer(file_path, width, height):
    gl.glPixelStorei(gl.GL_PACK_ALIGNMENT, 1)
    pixel_bytes = gl.glReadPixels(0, 0, width, height, gl.GL_RGB, gl.GL_UNSIGNED_BYTE)
    image = Image.frombytes("RGB", (width, height), pixel_bytes).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    image.save(file_path)
