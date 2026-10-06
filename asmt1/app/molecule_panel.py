import math
from pathlib import Path

import numpy as np
from imgui_bundle import imgui

from chemistry.ball_and_stick import ball_and_stick_view
from chemistry.molecule import center_of_mass, detect_bonds, load_molecule, molecule_model, molecules_folder, preset_files, save_molecule
from chemistry.vibration import normal_modes
from render.renderer import render_mode_names

molecule_filters = ["molecule json", "*.json", "all files", "*"]


class molecule_panel:
    def __init__(self, app):
        self.app = app
        self.view = ball_and_stick_view(app.elements, app.sphere_mesh, app.bond_mesh)
        self.preset_paths = preset_files()
        self.preset_names = [path.stem.replace("_", " ") for path in self.preset_paths]
        self.preset_index = self.preset_names.index("water") if "water" in self.preset_names else 0
        if self.preset_paths:
            self.molecule = load_molecule(self.preset_paths[self.preset_index])
        else:
            self.molecule = molecule_model("new molecule", [], [], [])
        self.rotate = False
        self.rotation_speed = 30.0
        self.rotation_angle = 0.0
        self.vibrate = False
        self.vibration_amplitude = 0.15
        self.vibration_speed = 1.0
        self.vibration_phase = 0.0
        self.mode_index = 0
        self.modes = []
        self.modes_are_stale = True
        self.bond_tolerance = 1.2

    def root_node(self):
        return self.view.root

    def screenshot_name(self):
        return "molecule_" + self.molecule.name.strip().replace(" ", "_").lower()

    def centered_positions(self):
        if not self.molecule.atom_symbols:
            return np.zeros((0, 3))
        positions = np.asarray(self.molecule.atom_positions, dtype=np.float64)
        return positions - center_of_mass(self.molecule, self.app.elements)

    def molecule_radius(self):
        positions = self.centered_positions()
        if len(positions) == 0:
            return 1.0
        largest_atom = max(self.app.elements.covalent_radius(symbol) for symbol in self.molecule.atom_symbols) * self.view.atom_scale
        return float(np.linalg.norm(positions, axis=1).max()) + largest_atom

    def on_activate(self):
        self.app.camera.frame_radius(self.molecule_radius() + 0.3)

    def set_molecule(self, molecule):
        self.molecule = molecule
        self.modes_are_stale = True
        self.mode_index = 0
        self.on_activate()

    def load_file(self, file_path):
        try:
            loaded_molecule = load_molecule(file_path)
        except Exception as error:
            self.app.set_status(f"molecule load failed {Path(file_path).name}: {error}")
            return
        self.set_molecule(loaded_molecule)
        self.app.set_status(f"loaded molecule {Path(file_path).name}")

    def save_file(self, file_path):
        save_molecule(self.molecule, file_path)
        self.app.set_status(f"saved molecule {Path(file_path).name}")

    def request_load(self):
        self.app.dialogs.open_file("open molecule json", molecules_folder, molecule_filters, self.load_file)

    def request_save(self):
        default_path = molecules_folder / (self.molecule.name.strip().replace(" ", "_").lower() + "_edited.json")
        self.app.dialogs.save_file("save molecule json", default_path, molecule_filters, self.save_file)

    def refresh_modes(self):
        if not self.modes_are_stale:
            return
        masses = [self.app.elements.atomic_weight(symbol) for symbol in self.molecule.atom_symbols]
        self.modes = normal_modes(self.centered_positions(), masses, self.molecule.bonds)
        self.mode_index = min(self.mode_index, max(len(self.modes) - 1, 0))
        self.modes_are_stale = False

    def displayed_positions(self):
        positions = self.centered_positions()
        if self.vibrate and len(positions) > 0:
            self.refresh_modes()
            if self.modes:
                mode = self.modes[self.mode_index]
                positions = positions + mode.displacements * self.vibration_amplitude * math.sin(2.0 * math.pi * self.vibration_phase)
        return positions

    def advance(self, frame_step):
        if self.rotate:
            self.rotation_angle += self.rotation_speed * frame_step
        if self.vibrate:
            self.vibration_phase += self.vibration_speed * frame_step
        self.view.update(self.molecule.atom_symbols, self.displayed_positions(), self.molecule.bonds, self.rotation_angle)

    def add_atom(self):
        if self.molecule.atom_positions:
            last_position = self.molecule.atom_positions[-1]
            new_position = [last_position[0] + 1.0, last_position[1], last_position[2]]
        else:
            new_position = [0.0, 0.0, 0.0]
        self.molecule.atom_symbols.append("H")
        self.molecule.atom_positions.append(new_position)
        self.modes_are_stale = True

    def show_panels(self):
        self.show_molecule_window()
        self.show_editor_window()

    def show_molecule_window(self):
        imgui.set_next_window_pos((10.0, 30.0), imgui.Cond_.first_use_ever)
        imgui.set_next_window_size((380.0, 430.0), imgui.Cond_.first_use_ever)
        imgui.begin("molecule")
        if self.preset_names:
            changed, self.preset_index = imgui.combo("preset", self.preset_index, self.preset_names)
            if changed:
                self.set_molecule(load_molecule(self.preset_paths[self.preset_index]))
        if imgui.button("open json..."):
            self.request_load()
        imgui.same_line()
        if imgui.button("save json..."):
            self.request_save()
        _, self.molecule.name = imgui.input_text("name", self.molecule.name)
        imgui.text(f"atoms {len(self.molecule.atom_symbols)}  bonds {len(self.molecule.bonds)}")
        mode_index = render_mode_names.index(self.view.render_mode)
        changed, mode_index = imgui.combo("render mode", mode_index, render_mode_names)
        if changed:
            self.view.render_mode = render_mode_names[mode_index]
        _, self.view.atom_scale = imgui.slider_float("atom scale", self.view.atom_scale, 0.1, 1.5)
        _, self.view.bond_radius = imgui.slider_float("bond radius", self.view.bond_radius, 0.02, 0.3)
        if imgui.collapsing_header("animation", imgui.TreeNodeFlags_.default_open):
            _, self.rotate = imgui.checkbox("rotate", self.rotate)
            _, self.rotation_speed = imgui.slider_float("rotation (degrees/s)", self.rotation_speed, -180.0, 180.0)
            _, self.vibrate = imgui.checkbox("vibrate (normal mode)", self.vibrate)
            if self.vibrate:
                self.refresh_modes()
                if self.modes:
                    mode_labels = [f"{index + 1}: {mode.label}, relative frequency {mode.relative_frequency:.2f}" for index, mode in enumerate(self.modes)]
                    _, self.mode_index = imgui.combo("mode", self.mode_index, mode_labels)
                else:
                    imgui.text("no vibration modes without bonds")
            _, self.vibration_amplitude = imgui.slider_float("amplitude (angstrom)", self.vibration_amplitude, 0.0, 0.5)
            _, self.vibration_speed = imgui.slider_float("vibrations per second", self.vibration_speed, 0.1, 4.0)
        imgui.end()

    def show_editor_window(self):
        display_width = imgui.get_io().display_size.x
        imgui.set_next_window_pos((display_width - 420.0, 30.0), imgui.Cond_.first_use_ever)
        imgui.set_next_window_size((410.0, 560.0), imgui.Cond_.first_use_ever)
        imgui.begin("atoms and bonds")
        self.show_atom_rows()
        self.show_bond_rows()
        imgui.end()

    def show_atom_rows(self):
        elements = self.app.elements
        remove_index = -1
        for atom_index, symbol in enumerate(self.molecule.atom_symbols):
            imgui.push_id(f"atom {atom_index}")
            imgui.text(f"atom {atom_index}")
            imgui.same_line()
            imgui.set_next_item_width(150.0)
            changed, element_index = imgui.combo("##element", elements.symbols.index(symbol), elements.labels)
            if changed:
                self.molecule.atom_symbols[atom_index] = elements.symbols[element_index]
                self.modes_are_stale = True
            imgui.same_line()
            if imgui.button("remove"):
                remove_index = atom_index
            changed, position = imgui.drag_float3("position (angstrom)", self.molecule.atom_positions[atom_index], 0.01)
            if changed:
                self.molecule.atom_positions[atom_index] = list(position)
                self.modes_are_stale = True
            imgui.pop_id()
        if remove_index >= 0:
            self.molecule.remove_atom(remove_index)
            self.modes_are_stale = True
        if imgui.button("add atom"):
            self.add_atom()

    def show_bond_rows(self):
        imgui.text("bonds: first atom, second atom, order")
        atom_labels = [f"{index} {symbol}" for index, symbol in enumerate(self.molecule.atom_symbols)]
        remove_index = -1
        for bond_index, bond in enumerate(self.molecule.bonds):
            imgui.push_id(f"bond {bond_index}")
            imgui.set_next_item_width(90.0)
            first_changed, bond[0] = imgui.combo("##first", bond[0], atom_labels)
            imgui.same_line()
            imgui.set_next_item_width(90.0)
            second_changed, bond[1] = imgui.combo("##second", bond[1], atom_labels)
            imgui.same_line()
            imgui.set_next_item_width(90.0)
            order_changed, bond[2] = imgui.slider_int("##order", bond[2], 1, 3)
            imgui.same_line()
            if imgui.button("remove"):
                remove_index = bond_index
            if first_changed or second_changed or order_changed:
                self.modes_are_stale = True
            imgui.pop_id()
        if remove_index >= 0:
            del self.molecule.bonds[remove_index]
            self.modes_are_stale = True
        if imgui.button("add bond") and len(self.molecule.atom_symbols) >= 2:
            self.molecule.bonds.append([0, 1, 1])
            self.modes_are_stale = True
        _, self.bond_tolerance = imgui.slider_float("bond tolerance", self.bond_tolerance, 1.0, 1.6)
        if imgui.button("detect bonds from distances"):
            self.molecule.bonds = detect_bonds(self.molecule, self.app.elements, self.bond_tolerance)
            self.modes_are_stale = True

    def release(self):
        pass
