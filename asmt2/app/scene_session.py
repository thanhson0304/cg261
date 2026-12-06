from export.annotations import frame_analysis
from export.offscreen_capture import offscreen_capture
from render.scene_camera import scene_camera
from render.scene_renderer import scene_renderer
from scene.asset_catalog import asset_catalog
from scene.scene_builder import scene_builder
from scene.scene_generator import sample_scene, scene_error


class scene_session:
    def __init__(self, settings):
        self.settings = settings
        self.catalog = asset_catalog()
        self.builder = scene_builder(self.catalog)
        self.renderer = scene_renderer()
        self.capture = offscreen_capture(settings.image_width, settings.image_height)
        self.state = None
        self.objects = []
        self.camera = None
        self.frame = None
        self.analysis = None

    def refresh(self):
        self.objects = self.builder.build(self.state)
        camera_description = self.state.camera
        self.camera = scene_camera(camera_description.eye, camera_description.target, camera_description.field_of_view_degrees)
        self.frame = self.capture.render(self.renderer, self.objects, self.camera, self.state.light, self.state.stage.background_color)
        self.analysis = frame_analysis(
            self.frame, self.objects, self.camera, self.settings.image_width, self.settings.image_height, self.settings
        )

    def load_state(self, state):
        self.state = state
        self.refresh()

    def find_valid_scene(self, first_scene_index, writer):
        scene_index = first_scene_index
        while True:
            for scene_attempt in range(self.settings.scene_retries):
                try:
                    state = sample_scene(scene_index, scene_attempt, self.settings, self.catalog)
                except scene_error:
                    continue
                if writer is not None and writer.is_duplicate(state):
                    break
                self.load_state(state)
                if not self.analysis.problems:
                    return scene_index
            scene_index += 1

    def save(self, writer):
        if self.analysis.problems:
            raise RuntimeError("scene has problems " + "; ".join(self.analysis.problems))
        return writer.save(self.state, self.objects, self.camera, self.frame, self.analysis)

    def release(self):
        self.capture.release()
        self.renderer.release()
        self.builder.release()
