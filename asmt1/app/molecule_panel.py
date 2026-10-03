import numpy as np
from imgui_bundle import imgui

from chemistry.ball_and_stick import ball_and_stick_view
from chemistry.molecule import center_of_mass, load_molecule, preset_files
from render.renderer import render_mode_names


class molecule_panel:
    def __init__(self, app):
        self.app = app
        self.view = ball_and_stick_view(app.elements, app.sphere_mesh, app.bond_mesh)
        self.preset_paths = preset_files()
        self.preset_names = [path.stem.replace("_", " ") for path in self.preset_paths]
        self.preset_index = self.preset_names.index("water") if "water" in self.preset_names else 0
        self.molecule = load_molecule(self.preset_paths[self.preset_index])
        self.rotate = False
        self.rotation_speed = 30.0
        self.rotation_angle = 0.0

    def root_node(self):
        return self.view.root

    def screenshot_name(self):
        return "molecule_" + self.molecule.name.strip().replace(" ", "_").lower()

    def centered_positions(self):
        positions = np.asarray(self.molecule.atom_positions, dtype=np.float64)
        return positions - center_of_mass(self.molecule, self.app.elements)

    def molecule_radius(self):
        positions = self.centered_positions()
        largest_atom = max(self.app.elements.covalent_radius(symbol) for symbol in self.molecule.atom_symbols) * self.view.atom_scale
        return float(np.linalg.norm(positions, axis=1).max()) + largest_atom

    def on_activate(self):
        self.app.camera.frame_radius(self.molecule_radius() + 0.3)

    def advance(self, frame_step):
        if self.rotate:
            self.rotation_angle += self.rotation_speed * frame_step
        self.view.update(self.molecule.atom_symbols, self.centered_positions(), self.molecule.bonds, self.rotation_angle)

    def show_panels(self):
        imgui.set_next_window_pos((10.0, 30.0), imgui.Cond_.first_use_ever)
        imgui.set_next_window_size((360.0, 260.0), imgui.Cond_.first_use_ever)
        imgui.begin("molecule")
        changed, self.preset_index = imgui.combo("molecule", self.preset_index, self.preset_names)
        if changed:
            self.molecule = load_molecule(self.preset_paths[self.preset_index])
            self.on_activate()
        imgui.text(f"atoms {len(self.molecule.atom_symbols)}  bonds {len(self.molecule.bonds)}")
        mode_index = render_mode_names.index(self.view.render_mode)
        changed, mode_index = imgui.combo("render mode", mode_index, render_mode_names)
        if changed:
            self.view.render_mode = render_mode_names[mode_index]
        _, self.view.atom_scale = imgui.slider_float("atom scale", self.view.atom_scale, 0.1, 1.5)
        _, self.view.bond_radius = imgui.slider_float("bond radius", self.view.bond_radius, 0.02, 0.3)
        _, self.rotate = imgui.checkbox("rotate", self.rotate)
        _, self.rotation_speed = imgui.slider_float("rotation (degrees/s)", self.rotation_speed, -180.0, 180.0)
        imgui.end()

    def release(self):
        pass
