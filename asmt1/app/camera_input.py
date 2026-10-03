from imgui_bundle import imgui


class camera_input:
    def __init__(self, camera):
        self.camera = camera
        self.drag_button = None

    def update(self):
        io = imgui.get_io()
        if not io.want_capture_mouse:
            if imgui.is_mouse_clicked(imgui.MouseButton_.left):
                self.drag_button = imgui.MouseButton_.left
            elif imgui.is_mouse_clicked(imgui.MouseButton_.right):
                self.drag_button = imgui.MouseButton_.right
            if io.mouse_wheel != 0.0:
                self.camera.zoom(io.mouse_wheel)
        if self.drag_button is not None:
            if imgui.is_mouse_down(self.drag_button):
                if self.drag_button == imgui.MouseButton_.right or io.key_shift:
                    self.camera.pan(io.mouse_delta.x, io.mouse_delta.y)
                else:
                    self.camera.rotate(io.mouse_delta.x, io.mouse_delta.y)
            else:
                self.drag_button = None
        if not io.want_capture_keyboard:
            self.update_keyboard(io.key_shift)

    def update_keyboard(self, shift_down):
        horizontal = 0.0
        vertical = 0.0
        if imgui.is_key_down(imgui.Key.left_arrow):
            horizontal -= 4.0
        if imgui.is_key_down(imgui.Key.right_arrow):
            horizontal += 4.0
        if imgui.is_key_down(imgui.Key.up_arrow):
            vertical -= 4.0
        if imgui.is_key_down(imgui.Key.down_arrow):
            vertical += 4.0
        if horizontal != 0.0 or vertical != 0.0:
            if shift_down:
                self.camera.pan(horizontal, vertical)
            else:
                self.camera.rotate(horizontal, vertical)
        if imgui.is_key_down(imgui.Key.equal) or imgui.is_key_down(imgui.Key.keypad_add):
            self.camera.zoom(0.1)
        if imgui.is_key_down(imgui.Key.minus) or imgui.is_key_down(imgui.Key.keypad_subtract):
            self.camera.zoom(-0.1)
