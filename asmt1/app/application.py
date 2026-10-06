from pathlib import Path

from imgui_bundle import hello_imgui, imgui

from app.atom_panel import atom_panel
from app.camera_input import camera_input
from app.file_dialogs import file_dialogs
from app.molecule_panel import molecule_panel
from app.shapes_panel import shapes_panel
from chemistry.elements import element_table
from render.camera import orbit_camera
from render.gpu_mesh import gpu_mesh
from render.renderer import renderer
from render.screenshot import next_screenshot_path, save_framebuffer
from shapes.mesh_data import translated_mesh
from shapes.solids import make_frustum, make_sphere

project_folder = Path(__file__).resolve().parents[1]
screenshot_folder = project_folder / "screenshots"
frame_step = 1.0 / 60.0
workspace_names = ["shapes", "bohr atom", "molecule"]
workspace_backgrounds = {"shapes": [0.13, 0.14, 0.17], "bohr atom": [0.13, 0.14, 0.17], "molecule": [0.42, 0.45, 0.5]}
control_lines = [
    "left drag: rotate camera",
    "right drag or shift + left drag: pan",
    "scroll or + / -: zoom",
    "arrow keys: rotate, shift + arrows: pan",
    "r: reset camera",
    "p: save screenshot",
    "delete: remove selected shape",
]


class application:
    def __init__(self):
        self.camera = orbit_camera()
        self.camera_input = camera_input(self.camera)
        self.dialogs = file_dialogs()
        self.elements = element_table()
        self.workspace_name = "shapes"
        self.status_text = "ready"
        self.screenshot_requested = False
        self.show_view_window = False
        self.show_help_window = True
        self.renderer = None
        self.sphere_mesh = None
        self.bond_mesh = None
        self.panels = {}

    def run(self):
        runner_params = hello_imgui.RunnerParams()
        runner_params.app_window_params.window_title = "cg261 assignment 1"
        runner_params.app_window_params.window_geometry.size = (1360, 820)
        runner_params.imgui_window_params.default_imgui_window_type = hello_imgui.DefaultImGuiWindowType.no_default_window
        runner_params.imgui_window_params.show_menu_bar = False
        runner_params.fps_idling.enable_idling = False
        runner_params.ini_disable = True
        runner_params.callbacks.post_init = self.initialize_graphics
        runner_params.callbacks.before_exit = self.release_graphics
        runner_params.callbacks.show_gui = self.show_gui
        runner_params.callbacks.custom_background = self.render_scene
        hello_imgui.run(runner_params)

    def initialize_graphics(self):
        self.renderer = renderer()
        self.sphere_mesh = gpu_mesh(make_sphere(1.0, 24, 48))
        self.bond_mesh = gpu_mesh(translated_mesh(make_frustum(1.0, 1.0, 1.0, 24, False, False), (0.0, 0.5, 0.0)))
        self.panels = {
            "shapes": shapes_panel(self),
            "bohr atom": atom_panel(self),
            "molecule": molecule_panel(self),
        }
        self.panels["shapes"].add_shape("cube")

    def release_graphics(self):
        for panel in self.panels.values():
            panel.release()
        self.sphere_mesh.release()
        self.bond_mesh.release()
        self.renderer.release()

    def active_panel(self):
        return self.panels[self.workspace_name]

    def switch_workspace(self, workspace_name):
        if workspace_name == self.workspace_name:
            return
        self.workspace_name = workspace_name
        self.renderer.show_grid = workspace_name == "shapes"
        self.renderer.show_axes = workspace_name == "shapes"
        self.renderer.background_color = list(workspace_backgrounds[workspace_name])
        self.camera.reset()
        self.active_panel().on_activate()
        self.set_status(f"workspace {workspace_name}")

    def reset_camera(self):
        self.camera.reset()
        self.active_panel().on_activate()

    def set_status(self, text):
        self.status_text = text
        print(text)

    def show_gui(self):
        self.dialogs.poll()
        self.camera_input.update()
        self.handle_shortcuts()
        if imgui.begin_main_menu_bar():
            self.show_menus()
            imgui.end_main_menu_bar()
        panel = self.active_panel()
        panel.advance(frame_step)
        panel.show_panels()
        if self.show_view_window:
            self.show_view_panel()
        if self.show_help_window:
            self.show_help_panel()
        self.show_status_bar()

    def handle_shortcuts(self):
        if imgui.get_io().want_capture_keyboard:
            return
        if imgui.is_key_pressed(imgui.Key.p, False):
            self.screenshot_requested = True
        if imgui.is_key_pressed(imgui.Key.r, False):
            self.reset_camera()
        if imgui.is_key_pressed(imgui.Key.delete, False) and self.workspace_name == "shapes":
            self.panels["shapes"].delete_selected()

    def show_menus(self):
        shapes = self.panels["shapes"]
        molecule = self.panels["molecule"]
        if imgui.begin_menu("file"):
            if imgui.menu_item_simple("load texture for selected shape...", None, False, self.workspace_name == "shapes"):
                shapes.request_texture()
            if imgui.menu_item_simple("import model (.obj / .ply)..."):
                self.switch_workspace("shapes")
                shapes.request_model()
            if imgui.menu_item_simple("open molecule json...", None, False, self.workspace_name == "molecule"):
                molecule.request_load()
            if imgui.menu_item_simple("save molecule json...", None, False, self.workspace_name == "molecule"):
                molecule.request_save()
            if imgui.menu_item_simple("save screenshot", "p"):
                self.screenshot_requested = True
            if imgui.menu_item_simple("quit"):
                hello_imgui.get_runner_params().app_shall_exit = True
            imgui.end_menu()
        if imgui.begin_menu("add"):
            shapes.show_add_menu()
            imgui.end_menu()
        if imgui.begin_menu("workspace"):
            for workspace_name in workspace_names:
                if imgui.menu_item_simple(workspace_name, None, workspace_name == self.workspace_name):
                    self.switch_workspace(workspace_name)
            imgui.end_menu()
        if imgui.begin_menu("view"):
            if imgui.menu_item_simple("reset camera", "r"):
                self.reset_camera()
            if imgui.menu_item_simple("orthographic projection", None, self.camera.use_orthographic):
                self.camera.use_orthographic = not self.camera.use_orthographic
            if imgui.menu_item_simple("show grid", None, self.renderer.show_grid):
                self.renderer.show_grid = not self.renderer.show_grid
            if imgui.menu_item_simple("show axes", None, self.renderer.show_axes):
                self.renderer.show_axes = not self.renderer.show_axes
            if imgui.menu_item_simple("lighting and background", None, self.show_view_window):
                self.show_view_window = not self.show_view_window
            imgui.end_menu()
        if imgui.begin_menu("help"):
            if imgui.menu_item_simple("controls", None, self.show_help_window):
                self.show_help_window = not self.show_help_window
            imgui.end_menu()

    def show_view_panel(self):
        imgui.set_next_window_pos((300.0, 30.0), imgui.Cond_.first_use_ever)
        imgui.set_next_window_size((340.0, 250.0), imgui.Cond_.first_use_ever)
        _, self.show_view_window = imgui.begin("lighting and background", self.show_view_window)
        light = self.renderer.light
        _, light.position = imgui.drag_float3("light position", light.position, 0.05)
        _, light.color = imgui.color_edit3("light color", light.color)
        _, light.ambient_strength = imgui.slider_float("ambient", light.ambient_strength, 0.0, 1.0)
        _, light.diffuse_strength = imgui.slider_float("diffuse", light.diffuse_strength, 0.0, 1.0)
        _, light.specular_strength = imgui.slider_float("specular", light.specular_strength, 0.0, 1.0)
        _, light.shininess = imgui.slider_float("shininess", light.shininess, 1.0, 256.0)
        _, self.renderer.background_color = imgui.color_edit3("background", self.renderer.background_color)
        _, self.camera.field_of_view_degrees = imgui.slider_float("field of view", self.camera.field_of_view_degrees, 20.0, 90.0)
        imgui.end()

    def show_help_panel(self):
        display_height = imgui.get_io().display_size.y
        imgui.set_next_window_pos((10.0, display_height - 220.0), imgui.Cond_.first_use_ever)
        imgui.set_next_window_size((300.0, 180.0), imgui.Cond_.first_use_ever)
        _, self.show_help_window = imgui.begin("controls", self.show_help_window)
        for line in control_lines:
            imgui.text(line)
        imgui.end()

    def show_status_bar(self):
        io = imgui.get_io()
        imgui.set_next_window_pos((io.display_size.x - 10.0, io.display_size.y - 10.0), imgui.Cond_.always, (1.0, 1.0))
        window_flags = (
            imgui.WindowFlags_.no_decoration
            | imgui.WindowFlags_.always_auto_resize
            | imgui.WindowFlags_.no_saved_settings
            | imgui.WindowFlags_.no_focus_on_appearing
            | imgui.WindowFlags_.no_nav
        )
        imgui.begin("status", None, window_flags)
        imgui.text(self.status_text)
        imgui.end()

    def render_scene(self):
        if self.renderer is None:
            return
        io = imgui.get_io()
        framebuffer_width = int(io.display_size.x * io.display_framebuffer_scale.x)
        framebuffer_height = int(io.display_size.y * io.display_framebuffer_scale.y)
        if framebuffer_width <= 0 or framebuffer_height <= 0:
            return
        self.renderer.begin_frame(framebuffer_width, framebuffer_height, self.camera)
        self.renderer.draw_reference()
        self.renderer.draw_node(self.active_panel().root_node())
        if self.screenshot_requested:
            self.screenshot_requested = False
            file_path = next_screenshot_path(screenshot_folder, self.active_panel().screenshot_name())
            save_framebuffer(file_path, framebuffer_width, framebuffer_height)
            self.set_status(f"screenshot saved {file_path.relative_to(project_folder)}")
