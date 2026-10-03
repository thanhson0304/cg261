import glm


class material_settings:
    def __init__(self, render_mode="phong", color=(0.95, 0.55, 0.2), use_vertex_colors=True):
        self.render_mode = render_mode
        self.color = list(color)
        self.use_vertex_colors = use_vertex_colors
        self.texture = None
        self.texture_name = "checkerboard"


class scene_node:
    def __init__(self, name, mesh=None, material=None):
        self.name = name
        self.mesh = mesh
        self.material = material if material is not None else material_settings()
        self.translation = [0.0, 0.0, 0.0]
        self.rotation_degrees = [0.0, 0.0, 0.0]
        self.scale = [1.0, 1.0, 1.0]
        self.custom_matrix = None
        self.visible = True
        self.children = []

    def add_child(self, child_node):
        self.children.append(child_node)
        return child_node

    def local_matrix(self):
        if self.custom_matrix is not None:
            return self.custom_matrix
        translation_matrix = glm.translate(glm.vec3(*self.translation))
        rotation_x = glm.rotate(glm.radians(self.rotation_degrees[0]), glm.vec3(1.0, 0.0, 0.0))
        rotation_y = glm.rotate(glm.radians(self.rotation_degrees[1]), glm.vec3(0.0, 1.0, 0.0))
        rotation_z = glm.rotate(glm.radians(self.rotation_degrees[2]), glm.vec3(0.0, 0.0, 1.0))
        scale_matrix = glm.scale(glm.vec3(*self.scale))
        return translation_matrix * rotation_z * rotation_y * rotation_x * scale_matrix
