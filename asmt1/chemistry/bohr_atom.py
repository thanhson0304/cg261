import math

from render.gpu_mesh import gpu_mesh
from scene.scene_node import material_settings, scene_node
from shapes.solids import make_torus

nucleus_color = (0.85, 0.3, 0.25)
electron_color = (0.25, 0.55, 1.0)
orbit_color = (0.75, 0.75, 0.8)
tilted_shell_angles = [(90.0, 0.0), (55.0, 40.0), (125.0, 80.0), (70.0, 150.0), (110.0, 200.0), (60.0, 260.0), (100.0, 320.0)]
orbit_models = ["evenly spaced, speed 1/n", "bohr: radius n^2, speed 1/n^3"]


class bohr_atom_view:
    def __init__(self, elements, sphere_mesh):
        self.elements = elements
        self.sphere_mesh = sphere_mesh
        self.atomic_number = 11
        self.orbit_model_index = 0
        self.use_tilted_shells = False
        self.show_orbits = True
        self.render_mode = "phong"
        self.nucleus_radius = 0.3
        self.electron_radius = 0.08
        self.root = scene_node("atom")
        self.ring_meshes = []
        self.spinner_nodes = []
        self.materials = []

    def shell_counts(self):
        return self.elements.electrons_per_shell(self.atomic_number)

    def shell_radius(self, shell_number):
        if self.orbit_model_index == 1:
            return 0.6 * shell_number * shell_number
        return 0.9 + 0.7 * (shell_number - 1)

    def angular_speed_degrees(self, shell_number):
        if self.orbit_model_index == 1:
            return 120.0 / shell_number ** 3
        return 120.0 / shell_number

    def outer_radius(self):
        return self.shell_radius(len(self.shell_counts()))

    def new_material(self, color):
        material = material_settings(self.render_mode, color, False)
        self.materials.append(material)
        return material

    def set_render_mode(self, render_mode):
        self.render_mode = render_mode
        for material in self.materials:
            material.render_mode = render_mode

    def rebuild(self):
        self.release_rings()
        self.root = scene_node("atom")
        self.spinner_nodes = []
        self.materials = []
        nucleus = self.root.add_child(scene_node("nucleus", self.sphere_mesh, self.new_material(nucleus_color)))
        nucleus.scale = [self.nucleus_radius] * 3
        orbit_material = self.new_material(orbit_color)
        electron_material = self.new_material(electron_color)
        size_scale = max(1.0, self.outer_radius() / 3.0)
        electron_radius = min(0.25, self.electron_radius * size_scale)
        ring_thickness = 0.012 * size_scale
        for shell_index, electron_count in enumerate(self.shell_counts()):
            shell_number = shell_index + 1
            radius = self.shell_radius(shell_number)
            shell_pivot = self.root.add_child(scene_node(f"shell {shell_number}"))
            if self.use_tilted_shells:
                tilt_x, turn_y = tilted_shell_angles[shell_index % len(tilted_shell_angles)]
            else:
                tilt_x, turn_y = 90.0, 0.0
            shell_pivot.rotation_degrees = [tilt_x, turn_y, 0.0]
            ring_mesh = gpu_mesh(make_torus(radius, ring_thickness, 128, 8))
            self.ring_meshes.append(ring_mesh)
            ring_node = shell_pivot.add_child(scene_node("orbit", ring_mesh, orbit_material))
            ring_node.visible = self.show_orbits
            spinner = shell_pivot.add_child(scene_node("electrons"))
            self.spinner_nodes.append((spinner, shell_number))
            for electron_index in range(electron_count):
                angle = 2.0 * math.pi * electron_index / electron_count
                electron = spinner.add_child(scene_node("electron", self.sphere_mesh, electron_material))
                electron.translation = [radius * math.cos(angle), 0.0, radius * math.sin(angle)]
                electron.scale = [electron_radius] * 3

    def update(self, animation_time):
        for spinner, shell_number in self.spinner_nodes:
            spinner.rotation_degrees = [0.0, self.angular_speed_degrees(shell_number) * animation_time, 0.0]

    def release_rings(self):
        for ring_mesh in self.ring_meshes:
            ring_mesh.release()
        self.ring_meshes = []
