import math

import glm


class scene_camera:
    def __init__(self, eye, target, field_of_view_degrees, near_plane=0.5, far_plane=120.0):
        self.eye = glm.vec3(*eye)
        self.target = glm.vec3(*target)
        self.field_of_view_degrees = float(field_of_view_degrees)
        self.near_plane = float(near_plane)
        self.far_plane = float(far_plane)

    def position(self):
        return self.eye

    def view_matrix(self):
        return glm.lookAt(self.eye, self.target, glm.vec3(0.0, 1.0, 0.0))

    def projection_matrix(self, aspect_ratio):
        return glm.perspective(glm.radians(self.field_of_view_degrees), aspect_ratio, self.near_plane, self.far_plane)

    def intrinsics(self, width, height):
        focal_length = (height / 2.0) / math.tan(math.radians(self.field_of_view_degrees) / 2.0)
        return {"fx": focal_length, "fy": focal_length, "cx": width / 2.0, "cy": height / 2.0}
