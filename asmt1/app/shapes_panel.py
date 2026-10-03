from pathlib import Path

from imgui_bundle import imgui

from render.gpu_mesh import gpu_mesh
from render.renderer import render_mode_names
from render.texture import load_texture_file
from scene.scene_node import material_settings, scene_node
from shapes.shapes_2d import shape_builders_2d
from shapes.solids import shape_builders_3d

assets_folder = Path(__file__).resolve().parents[1] / "assets"
image_filters = ["image files", "*.png *.jpg *.jpeg *.bmp *.tga", "all files", "*"]
default_colors = [(0.95, 0.55, 0.2), (0.3, 0.7, 0.95), (0.55, 0.85, 0.35), (0.9, 0.4, 0.6), (0.95, 0.85, 0.3), (0.6, 0.5, 0.95)]


class shape_entry:
    def __init__(self, node, kind, mesh):
        self.node = node
        self.kind = kind
        self.vertex_count = mesh.vertex_count()
        self.triangle_count = mesh.triangle_count()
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

    def delete_selected(self):
        entry = self.selected_entry()
        if entry is None:
            return
        entry.node.mesh.release()
        self.root.children.remove(entry.node)
        del self.entries[self.selected_index]
        self.selected_index = min(self.selected_index, len(self.entries) - 1)
        self.app.set_status(f"deleted {entry.node.name}")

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
        for index, entry in enumerate(self.entries):
            clicked, _ = imgui.selectable(f"{entry.node.name}##{index}", index == self.selected_index)
            if clicked:
                self.selected_index = index
        imgui.end()

    def show_object_properties(self):
        display_width = imgui.get_io().display_size.x
        imgui.set_next_window_pos((display_width - 380.0, 30.0), imgui.Cond_.first_use_ever)
        imgui.set_next_window_size((370.0, 520.0), imgui.Cond_.first_use_ever)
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

    def release(self):
        for entry in self.entries:
            entry.node.mesh.release()
        for texture in self.texture_cache.values():
            texture.release()
