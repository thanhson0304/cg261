from pathlib import Path

import numpy as np
import OpenGL.GL as gl
from imgui_bundle import hello_imgui, imgui

from app.control_panels import draw_controls
from app.preview_texture import preview_texture
from app.scene_session import scene_session
from export.annotations import depth_preview_image, instance_color, segmentation_preview_image
from export.dataset_writer import dataset_writer
from export.manifest import write_manifest
from render.screenshot import next_screenshot_path, save_framebuffer

project_folder = Path(__file__).resolve().parents[1]
screenshot_folder = project_folder / "screenshots"
controls_width = 430.0
view_labels = ("rgb", "segmentation", "depth")
panel_flags = imgui.WindowFlags_.no_move | imgui.WindowFlags_.no_resize | imgui.WindowFlags_.no_collapse
frames_before_screenshot = 8
window_clear_color = (0.07, 0.07, 0.08, 1.0)
label_text_color = imgui.color_convert_float4_to_u32(imgui.ImVec4(0.05, 0.05, 0.05, 1.0))


class synthetic_data_application:
    def __init__(self, settings, output_folder, command, batch_count, screenshot_path, view_name):
        self.settings = settings
        self.output_folder = Path(output_folder)
        self.command = command
        self.batch_count = batch_count
        self.screenshot_path = screenshot_path
        self.session = None
        self.writer = None
        self.previews = []
        self.scene_index = 1
        self.generation_index = 1
        self.selected_object = 0
        self.view_index = view_labels.index(view_name)
        self.pending_view = self.view_index
        self.show_boxes = True
        self.dirty = False
        self.remaining = 0
        self.generate_count = 20
        self.status = ""
        self.frame_count = 0
        self.screenshot_requested = False

    def run(self):
        runner_params = hello_imgui.RunnerParams()
        runner_params.app_window_params.window_title = "synthetic image generator"
        runner_params.app_window_params.window_geometry.size = (1500, 900)
        runner_params.app_window_params.hidden = self.batch_count > 0
        runner_params.imgui_window_params.default_imgui_window_type = hello_imgui.DefaultImGuiWindowType.no_default_window
        runner_params.imgui_window_params.show_menu_bar = False
        runner_params.fps_idling.enable_idling = False
        runner_params.ini_disable = True
        runner_params.callbacks.post_init = self.initialize_graphics
        runner_params.callbacks.before_exit = self.release_graphics
        runner_params.callbacks.custom_background = self.update_scene
        runner_params.callbacks.show_gui = self.show_gui
        runner_params.callbacks.before_swap = self.capture_screenshot
        hello_imgui.run(runner_params)

    def initialize_graphics(self):
        self.session = scene_session(self.settings)
        self.writer = dataset_writer(
            self.output_folder, self.session.catalog.class_names(), self.settings.image_width, self.settings.image_height
        )
        self.previews = [preview_texture(self.settings.image_width, self.settings.image_height) for label in view_labels]
        if self.batch_count == 0:
            self.scene_index = self.session.find_valid_scene(self.writer.next_number, self.writer)
            self.update_previews()

    def release_graphics(self):
        for preview in self.previews:
            preview.release()
        if self.session is not None:
            self.session.release()

    def mark_dirty(self):
        self.dirty = True

    def update_previews(self):
        frame = self.session.frame
        depth = depth_preview_image(self.session.analysis.distances)
        self.previews[0].update(frame.rgb)
        self.previews[1].update(segmentation_preview_image(frame.instance_ids))
        self.previews[2].update(np.repeat(depth[:, :, None], 3, axis=2))

    def next_scene(self):
        self.scene_index = self.session.find_valid_scene(self.scene_index + 1, self.writer)
        self.selected_object = 0
        self.update_previews()

    def load_scene(self, scene_index):
        self.scene_index = self.session.find_valid_scene(scene_index, None)
        self.selected_object = 0
        self.update_previews()

    def finish_export(self):
        self.writer.flush()
        write_manifest(self.output_folder, self.settings, self.command, self.writer)

    def refresh_if_dirty(self):
        if self.dirty:
            self.session.refresh()
            self.update_previews()
            self.dirty = False

    def save_current(self):
        self.refresh_if_dirty()
        if self.session.analysis.problems:
            self.status = "fix the problems before saving"
        elif self.writer.is_duplicate(self.session.state):
            self.status = "this scene is already saved"
        else:
            self.status = f"saved {self.session.save(self.writer)}"
            self.finish_export()

    def start_generation(self):
        self.generation_index = self.scene_index
        self.remaining = self.generate_count

    def generate_one(self):
        self.scene_index = self.session.find_valid_scene(self.generation_index, self.writer)
        self.status = f"saved {self.session.save(self.writer)}"
        self.generation_index = self.scene_index + 1
        self.remaining -= 1
        self.update_previews()
        if self.remaining == 0:
            self.finish_export()

    def run_batch(self):
        generation_index = self.writer.next_number
        for turn in range(self.batch_count):
            scene_index = self.session.find_valid_scene(generation_index, self.writer)
            name = self.session.save(self.writer)
            generation_index = scene_index + 1
            print(f"saved {name} scene {scene_index} objects {len(self.session.state.objects)}")
        self.finish_export()
        print(f"images {self.writer.image_count()} instances {self.writer.instance_count()}")

    def update_scene(self):
        if self.session is None:
            return
        gl.glClearColor(*window_clear_color)
        gl.glClear(gl.GL_COLOR_BUFFER_BIT)
        if self.batch_count:
            self.run_batch()
            self.batch_count = 0
            hello_imgui.get_runner_params().app_shall_exit = True
            return
        if self.remaining:
            self.generate_one()
        else:
            self.refresh_if_dirty()
        self.frame_count += 1
        if self.screenshot_path and self.frame_count == frames_before_screenshot:
            self.screenshot_requested = True

    def capture_screenshot(self):
        if not self.screenshot_requested:
            return
        self.screenshot_requested = False
        io = imgui.get_io()
        width = int(io.display_size.x * io.display_framebuffer_scale.x)
        height = int(io.display_size.y * io.display_framebuffer_scale.y)
        if self.screenshot_path:
            file_path = Path(self.screenshot_path)
            file_path.parent.mkdir(parents=True, exist_ok=True)
        else:
            file_path = next_screenshot_path(screenshot_folder, "interface")
        save_framebuffer(file_path, width, height)
        self.status = f"screenshot {file_path.name}"
        if self.screenshot_path:
            hello_imgui.get_runner_params().app_shall_exit = True

    def show_gui(self):
        if self.session is None or self.session.state is None:
            return
        io = imgui.get_io()
        imgui.set_next_window_pos((0.0, 0.0), imgui.Cond_.always)
        imgui.set_next_window_size((controls_width, io.display_size.y), imgui.Cond_.always)
        imgui.begin("controls", None, panel_flags)
        draw_controls(self)
        imgui.end()
        self.show_preview(io)

    def show_preview(self, io):
        imgui.set_next_window_pos((controls_width, 0.0), imgui.Cond_.always)
        imgui.set_next_window_size((io.display_size.x - controls_width, io.display_size.y), imgui.Cond_.always)
        imgui.begin("preview", None, panel_flags)
        if imgui.begin_tab_bar("views"):
            for index, label in enumerate(view_labels):
                tab_flags = imgui.TabItemFlags_.set_selected if index == self.pending_view else imgui.TabItemFlags_.none
                selected, _ = imgui.begin_tab_item(label, None, tab_flags)
                if selected:
                    self.view_index = index
                    imgui.end_tab_item()
            self.pending_view = None
            imgui.end_tab_bar()
        _, self.show_boxes = imgui.checkbox("boxes", self.show_boxes)
        available = imgui.get_content_region_avail()
        scale = min(available.x / self.settings.image_width, available.y / self.settings.image_height)
        image_size = imgui.ImVec2(self.settings.image_width * scale, self.settings.image_height * scale)
        origin = imgui.get_cursor_screen_pos()
        imgui.image(imgui.ImTextureRef(int(self.previews[self.view_index].texture_id)), image_size)
        if self.show_boxes:
            self.draw_boxes(origin, scale)
        imgui.end()

    def draw_boxes(self, origin, scale):
        draw_list = imgui.get_window_draw_list()
        class_names = {
            scene_item.instance_id: scene_item.description["class_name"]
            for scene_item in self.session.objects
            if scene_item.instance_id > 0
        }
        for annotation in self.session.analysis.instances:
            if annotation.box is None:
                continue
            x_min, y_min, x_max, y_max = annotation.box
            red, green, blue = instance_color(annotation.instance_id)
            color = imgui.color_convert_float4_to_u32(imgui.ImVec4(red / 255.0, green / 255.0, blue / 255.0, 1.0))
            top_left = imgui.ImVec2(origin.x + x_min * scale, origin.y + y_min * scale)
            bottom_right = imgui.ImVec2(origin.x + x_max * scale, origin.y + y_max * scale)
            draw_list.add_rect(top_left, bottom_right, color, 0.0, 2.0)
            label = f"{class_names[annotation.instance_id]} {annotation.instance_id}"
            label_size = imgui.calc_text_size(label)
            label_corner = imgui.ImVec2(top_left.x + label_size.x + 8.0, top_left.y + label_size.y + 4.0)
            draw_list.add_rect_filled(top_left, label_corner, color)
            draw_list.add_text(imgui.ImVec2(top_left.x + 4.0, top_left.y + 2.0), label_text_color, label)
