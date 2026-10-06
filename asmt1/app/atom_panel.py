from imgui_bundle import imgui

from chemistry.bohr_atom import bohr_atom_view, orbit_models
from render.renderer import render_mode_names


class atom_panel:
    def __init__(self, app):
        self.app = app
        self.view = bohr_atom_view(app.elements, app.sphere_mesh)
        self.animate = True
        self.speed = 1.0
        self.animation_time = 0.0
        self.view.rebuild()

    def root_node(self):
        return self.view.root

    def screenshot_name(self):
        symbol = self.app.elements.by_number[self.view.atomic_number]["symbol"]
        return f"atom_{symbol.lower()}"

    def on_activate(self):
        self.app.camera.frame_radius(self.view.outer_radius() + 0.4)

    def advance(self, frame_step):
        if self.animate:
            self.animation_time += frame_step * self.speed
        self.view.update(self.animation_time)

    def rebuild_and_frame(self):
        self.view.rebuild()
        self.on_activate()

    def show_panels(self):
        imgui.set_next_window_pos((10.0, 30.0), imgui.Cond_.first_use_ever)
        imgui.set_next_window_size((360.0, 300.0), imgui.Cond_.first_use_ever)
        imgui.begin("bohr atom")
        elements = self.app.elements
        changed, element_index = imgui.combo("element", self.view.atomic_number - 1, elements.labels)
        if changed:
            self.view.atomic_number = element_index + 1
            self.rebuild_and_frame()
        element = elements.by_number[self.view.atomic_number]
        imgui.text("electrons per shell: " + ", ".join(str(count) for count in element["electrons_per_shell"]))
        if element["shells_predicted"]:
            imgui.text("predicted configuration")
        changed, self.view.orbit_model_index = imgui.combo("orbit model", self.view.orbit_model_index, orbit_models)
        if changed:
            self.rebuild_and_frame()
        changed, self.view.use_tilted_shells = imgui.checkbox("tilted 3d shells", self.view.use_tilted_shells)
        if changed:
            self.view.rebuild()
        changed, self.view.show_orbits = imgui.checkbox("show orbits", self.view.show_orbits)
        if changed:
            self.view.rebuild()
        _, self.animate = imgui.checkbox("animate electrons", self.animate)
        _, self.speed = imgui.slider_float("speed", self.speed, 0.0, 5.0)
        mode_index = render_mode_names.index(self.view.render_mode)
        changed, mode_index = imgui.combo("render mode", mode_index, render_mode_names)
        if changed:
            self.view.set_render_mode(render_mode_names[mode_index])
        imgui.end()

    def release(self):
        self.view.release_rings()
