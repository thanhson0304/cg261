import math

import glm

from scene.scene_node import material_settings, scene_node


def rotation_from_y_axis(direction):
    y_axis = glm.vec3(0.0, 1.0, 0.0)
    cosine = glm.dot(y_axis, direction)
    if cosine > 0.999999:
        return glm.mat4(1.0)
    if cosine < -0.999999:
        return glm.rotate(math.pi, glm.vec3(1.0, 0.0, 0.0))
    axis = glm.normalize(glm.cross(y_axis, direction))
    return glm.rotate(math.acos(cosine), axis)


def perpendicular_direction(direction):
    reference = glm.vec3(0.0, 0.0, 1.0)
    if abs(glm.dot(reference, direction)) > 0.9:
        reference = glm.vec3(1.0, 0.0, 0.0)
    return glm.normalize(glm.cross(direction, reference))


class ball_and_stick_view:
    def __init__(self, elements, sphere_mesh, cylinder_mesh):
        self.elements = elements
        self.sphere_mesh = sphere_mesh
        self.cylinder_mesh = cylinder_mesh
        self.atom_scale = 0.5
        self.bond_radius = 0.08
        self.render_mode = "phong"
        self.root = scene_node("molecule")

    def material_for(self, symbol):
        return material_settings(self.render_mode, self.elements.color(symbol), False)

    def update(self, atom_symbols, atom_positions, bonds, spin_degrees):
        self.root = scene_node("molecule")
        self.root.rotation_degrees = [0.0, spin_degrees, 0.0]
        for symbol, position in zip(atom_symbols, atom_positions):
            atom_node = self.root.add_child(scene_node(symbol, self.sphere_mesh, self.material_for(symbol)))
            atom_node.translation = [float(value) for value in position]
            atom_node.scale = [self.elements.covalent_radius(symbol) * self.atom_scale] * 3
        for first, second, order in bonds:
            self.add_bond_sticks(atom_symbols, atom_positions, first, second, order)

    def add_bond_sticks(self, atom_symbols, atom_positions, first, second, order):
        start = glm.vec3(*[float(value) for value in atom_positions[first]])
        end = glm.vec3(*[float(value) for value in atom_positions[second]])
        length = glm.length(end - start)
        if length < 1e-6:
            return
        direction = (end - start) / length
        rotation = rotation_from_y_axis(direction)
        stick_radius = self.bond_radius if order == 1 else self.bond_radius * 0.6
        spacing = self.bond_radius * 1.6
        offset_direction = perpendicular_direction(direction)
        for stick_index in range(order):
            offset = offset_direction * (spacing * (stick_index - (order - 1) / 2.0))
            stick_start = start + offset
            stick_end = end + offset
            middle = (stick_start + stick_end) / 2.0
            halves = [(stick_start, middle, atom_symbols[first]), (middle, stick_end, atom_symbols[second])]
            for half_start, half_end, symbol in halves:
                half_length = glm.length(half_end - half_start)
                stick = self.root.add_child(scene_node("bond", self.cylinder_mesh, self.material_for(symbol)))
                stick.custom_matrix = glm.translate(half_start) * rotation * glm.scale(glm.vec3(stick_radius, half_length, stick_radius))
