import math

import glm


class orbit_camera:
    def __init__(self):
        self.reset()

    def reset(self):
        self.target = glm.vec3(0.0, 0.0, 0.0)
        self.distance = 7.0
        self.yaw_degrees = 30.0
        self.pitch_degrees = 20.0
        self.field_of_view_degrees = 45.0
        self.use_orthographic = False

    def frame_radius(self, radius):
        self.target = glm.vec3(0.0, 0.0, 0.0)
        half_angle = math.radians(self.field_of_view_degrees) / 2.0
        self.distance = max(1.0, 1.15 * radius / math.sin(half_angle))

    def position(self):
        yaw = math.radians(self.yaw_degrees)
        pitch = math.radians(self.pitch_degrees)
        direction = glm.vec3(math.cos(pitch) * math.sin(yaw), math.sin(pitch), math.cos(pitch) * math.cos(yaw))
        return self.target + direction * self.distance

    def view_matrix(self):
        return glm.lookAt(self.position(), self.target, glm.vec3(0.0, 1.0, 0.0))

    def projection_matrix(self, aspect_ratio):
        far_plane = self.distance * 10.0 + 100.0
        if self.use_orthographic:
            half_height = self.distance * math.tan(math.radians(self.field_of_view_degrees) / 2.0)
            half_width = half_height * aspect_ratio
            return glm.ortho(-half_width, half_width, -half_height, half_height, -far_plane, far_plane)
        near_plane = max(0.01, self.distance * 0.01)
        return glm.perspective(math.radians(self.field_of_view_degrees), aspect_ratio, near_plane, far_plane)

    def rotate(self, delta_x, delta_y):
        self.yaw_degrees -= delta_x * 0.4
        self.pitch_degrees = min(89.0, max(-89.0, self.pitch_degrees + delta_y * 0.4))

    def pan(self, delta_x, delta_y):
        view = self.view_matrix()
        right_direction = glm.vec3(view[0][0], view[1][0], view[2][0])
        up_direction = glm.vec3(view[0][1], view[1][1], view[2][1])
        pan_scale = self.distance * 0.0015
        self.target = self.target + (up_direction * delta_y - right_direction * delta_x) * pan_scale

    def zoom(self, wheel_steps):
        self.distance = min(500.0, max(0.2, self.distance * math.pow(0.88, wheel_steps)))
