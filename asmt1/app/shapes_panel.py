from pathlib import Path

import numpy as np
from imgui_bundle import imgui

from render.gpu_mesh import gpu_mesh
from render.renderer import render_mode_names
from render.texture import load_texture_file
from scene.scene_node import material_settings, scene_node
from shapes.model_import import load_model_file
from shapes.shapes_2d import shape_builders_2d
from shapes.solids import shape_builders_3d
from shapes.surface import make_surface

assets_folder = Path(__file__).resolve().parents[1] / "assets"
image_filters = ["image files", "*.png *.jpg *.jpeg *.bmp *.tga", "all files", "*"]
model_filters = ["3d models", "*.obj *.ply", "all files", "*"]
default_colors = [(0.95, 0.55, 0.2), (0.3, 0.7, 0.95), (0.55, 0.85, 0.35), (0.9, 0.4, 0.6), (0.95, 0.85, 0.3), (0.6, 0.5, 0.95)]
formula_help = "functions: sin cos tan asin acos atan atan2 sinh cosh tanh exp log log10 sqrt abs floor ceil sign min max; constants: pi e; power: ^ or **"
row_gap = 0.5
row_view_margin = 1.25


def mesh_radius(mesh):
    return float(np.linalg.norm(mesh.positions, axis=1).max())


class surface_settings:
    def __init__(self):
        self.formula = "sin(x) * cos(y)"
        self.x_range = [-3.0, 3.0]
        self.y_range = [-3.0, 3.0]
        self.resolution = 80
        self.error_text = ""

    def build_mesh(self):
        return make_surface(self.formula, self.x_range[0], self.x_range[1], self.y_range[0], self.y_range[1], self.resolution)


class shape_entry:
    def __init__(self, node, kind, mesh):
        self.node = node
        self.kind = kind
        self.vertex_count = mesh.vertex_count()
        self.triangle_count = mesh.triangle_count()
        self.bounding_radius = mesh_radius(mesh)
        self.surface = None
        self.uniform_scale = True


class shapes_panel:
    def __init__(self, app):
        self.app = app
        self.root = scene_node("shapes")
        self.entries = []
        self.selected_index = -1
        self.added_count = 0
        self.texture_cache = {}

    def root_node(self):
        return self.root

    def screenshot_name(self):
        return "shapes"

    def on_activate(self):
        pass

    def advance(self, frame_step):
        pass

    def selected_entry(self):
        if 0 <= self.selected_index < len(self.entries):
            return self.entries[self.selected_index]
        return None

    def add_mesh(self, kind, mesh):
        self.app.switch_workspace("shapes")
        self.added_count += 1
        color = default_colors[(self.added_count - 1) % len(default_colors)]
        node = scene_node(f"{kind} {self.added_count}", gpu_mesh(mesh), material_settings("phong", color, True))
        camera_target = self.app.camera.target
        node.translation = [camera_target.x, camera_target.y, camera_target.z]
        self.root.add_child(node)
        entry = shape_entry(node, kind, mesh)
        self.entries.append(entry)
        self.selected_index = len(self.entries) - 1
        self.app.set_status(f"added {node.name} vertices={entry.vertex_count} triangles={entry.triangle_count}")
        return entry

    def add_shape(self, kind):
        builder = shape_builders_2d.get(kind) or shape_builders_3d.get(kind)
        self.add_mesh(kind, builder())

    def add_surface(self):
        settings = surface_settings()
        entry = self.add_mesh("surface", settings.build_mesh())
        entry.surface = settings

    def import_model(self, file_path):
        try:
            mesh = load_model_file(file_path)
        except Exception as error:
            self.app.set_status(f"import failed {Path(file_path).name}: {error}")
            return
        self.add_mesh(Path(file_path).name, mesh)

    def rebuild_surface(self, entry):
        try:
            mesh = entry.surface.build_mesh()
        except Exception as error:
            entry.surface.error_text = str(error).lower()
            return
        entry.surface.error_text = ""
        entry.node.mesh.release()
        entry.node.mesh = gpu_mesh(mesh)
        entry.vertex_count = mesh.vertex_count()
        entry.triangle_count = mesh.triangle_count()
        entry.bounding_radius = mesh_radius(mesh)
        self.app.set_status(f"rebuilt {entry.node.name} vertices={entry.vertex_count} triangles={entry.triangle_count}")

    def delete_selected(self):
        entry = self.selected_entry()
        if entry is None:
            return
        entry.node.mesh.release()
        self.root.children.remove(entry.node)
        del self.entries[self.selected_index]
        self.selected_index = min(self.selected_index, len(self.entries) - 1)
        self.app.set_status(f"deleted {entry.node.name}")

    def arrange_in_row(self):
        if not self.entries:
            return
        footprints = [entry.bounding_radius * max(entry.node.scale) for entry in self.entries]
        row_width = sum(2.0 * footprint for footprint in footprints) + row_gap * (len(footprints) - 1)
        left_edge = -row_width / 2.0
        for entry, footprint in zip(self.entries, footprints):
            entry.node.translation = [left_edge + footprint, 0.0, 0.0]
            left_edge += 2.0 * footprint + row_gap
        self.app.camera.yaw_degrees = 0.0
        self.app.camera.pitch_degrees = 15.0
        self.app.camera.frame_radius(row_width / 2.0 * row_view_margin)
        self.app.set_status(f"arranged {len(self.entries)} objects in a row")

    def apply_texture_file(self, file_path):
        entry = self.selected_entry()
        if entry is None:
            self.app.set_status("select a shape before loading a texture")
            return
        if file_path not in self.texture_cache:
            try:
                self.texture_cache[file_path] = load_texture_file(file_path)
            except Exception as error:
                self.app.set_status(f"texture load failed {Path(file_path).name}: {error}")
                return
        entry.node.material.texture = self.texture_cache[file_path]
        entry.node.material.texture_name = Path(file_path).name
        entry.node.material.render_mode = "texture"
        self.app.set_status(f"texture {Path(file_path).name} on {entry.node.name}")

    def request_texture(self):
        self.app.dialogs.open_file("choose a texture image", assets_folder / "textures", image_filters, self.apply_texture_file)

    def request_model(self):
        self.app.dialogs.open_file("choose an .obj or .ply model", assets_folder / "models", model_filters, self.import_model)

    def show_add_menu(self):
        if imgui.begin_menu("2d shapes"):
            for kind in shape_builders_2d:
                if imgui.menu_item_simple(kind):
                    self.add_shape(kind)
            imgui.end_menu()
        if imgui.begin_menu("3d solids"):
            for kind in shape_builders_3d:
                if imgui.menu_item_simple(kind):
                    self.add_shape(kind)
            imgui.end_menu()
        if imgui.menu_item_simple("surface z = f(x, y)"):
            self.add_surface()
        if imgui.menu_item_simple("model from .obj / .ply file..."):
            self.request_model()

    def show_panels(self):
        self.show_object_list()
        self.show_object_properties()

    def show_object_list(self):
        imgui.set_next_window_pos((10.0, 30.0), imgui.Cond_.first_use_ever)
        imgui.set_next_window_size((270.0, 360.0), imgui.Cond_.first_use_ever)
        imgui.begin("scene objects")
        if imgui.button("add..."):
            imgui.open_popup("add shape")
        if imgui.begin_popup("add shape"):
            self.show_add_menu()
            imgui.end_popup()
        imgui.same_line()
        if imgui.button("delete selected"):
            self.delete_selected()
        if imgui.button("arrange in a row"):
            self.arrange_in_row()
        for index, entry in enumerate(self.entries):
            clicked, _ = imgui.selectable(f"{entry.node.name}##{index}", index == self.selected_index)
            if clicked:
                self.selected_index = index
        imgui.end()

    def show_object_properties(self):
        display_width = imgui.get_io().display_size.x
        imgui.set_next_window_pos((display_width - 380.0, 30.0), imgui.Cond_.first_use_ever)
        imgui.set_next_window_size((370.0, 640.0), imgui.Cond_.first_use_ever)
        imgui.begin("object properties")
        entry = self.selected_entry()
        if entry is None:
            imgui.text("no shape selected")
            imgui.end()
            return
        node = entry.node
        material = node.material
        imgui.text(node.name)
        imgui.text(f"vertices {entry.vertex_count}  triangles {entry.triangle_count}")
        mode_index = render_mode_names.index(material.render_mode)
        changed, mode_index = imgui.combo("render mode", mode_index, render_mode_names)
        if changed:
            material.render_mode = render_mode_names[mode_index]
        _, material.color = imgui.color_edit3("color", material.color)
        _, material.use_vertex_colors = imgui.checkbox("use vertex colors", material.use_vertex_colors)
        imgui.text(f"texture: {material.texture_name}")
        if imgui.button("load texture image..."):
            self.request_texture()
        imgui.same_line()
        if imgui.button("use checkerboard"):
            material.texture = None
            material.texture_name = "checkerboard"
        if imgui.collapsing_header("transform", imgui.TreeNodeFlags_.default_open):
            self.show_transform_controls(entry)
        if entry.surface is not None and imgui.collapsing_header("surface z = f(x, y)", imgui.TreeNodeFlags_.default_open):
            self.show_surface_controls(entry)
        imgui.end()

    def show_transform_controls(self, entry):
        node = entry.node
        _, node.translation = imgui.drag_float3("translate", node.translation, 0.01)
        _, node.rotation_degrees = imgui.drag_float3("rotate (degrees)", node.rotation_degrees, 0.5)
        _, entry.uniform_scale = imgui.checkbox("uniform scale", entry.uniform_scale)
        if entry.uniform_scale:
            changed, scale_value = imgui.drag_float("scale", node.scale[0], 0.01, 0.01, 100.0)
            if changed:
                scale_value = max(0.01, scale_value)
                node.scale = [scale_value, scale_value, scale_value]
        else:
            changed, scale_values = imgui.drag_float3("scale xyz", node.scale, 0.01, 0.01, 100.0)
            if changed:
                node.scale = [max(0.01, value) for value in scale_values]
        if imgui.button("reset transform"):
            node.translation = [0.0, 0.0, 0.0]
            node.rotation_degrees = [0.0, 0.0, 0.0]
            node.scale = [1.0, 1.0, 1.0]
        imgui.text("model matrix = t * rz * ry * rx * s")
        matrix = node.local_matrix()
        for row in range(4):
            imgui.text("  ".join(f"{matrix[column][row]:7.3f}" for column in range(4)))

    def show_surface_controls(self, entry):
        settings = entry.surface
        entered, settings.formula = imgui.input_text("z =", settings.formula, imgui.InputTextFlags_.enter_returns_true)
        _, settings.x_range = imgui.drag_float2("x range", settings.x_range, 0.05)
        _, settings.y_range = imgui.drag_float2("y range", settings.y_range, 0.05)
        _, settings.resolution = imgui.slider_int("resolution", settings.resolution, 4, 300)
        if imgui.button("rebuild surface") or entered:
            self.rebuild_surface(entry)
        if settings.error_text:
            imgui.text_colored((1.0, 0.45, 0.45, 1.0), settings.error_text)
        imgui.text_wrapped(formula_help)

    def release(self):
        for entry in self.entries:
            entry.node.mesh.release()
        for texture in self.texture_cache.values():
            texture.release()
