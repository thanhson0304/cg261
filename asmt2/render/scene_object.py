class surface_material:
    def __init__(self, color, texture=None, texture_scale=1.0, specular_scale=0.3, emission_strength=0.0):
        self.color = list(color)
        self.texture = texture
        self.texture_scale = float(texture_scale)
        self.specular_scale = float(specular_scale)
        self.emission_strength = float(emission_strength)


class scene_object:
    def __init__(self, instance_id, parts, matrix, casts_shadow, description=None):
        self.instance_id = instance_id
        self.parts = parts
        self.matrix = matrix
        self.casts_shadow = casts_shadow
        self.description = description
