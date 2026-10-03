from imgui_bundle import portable_file_dialogs


class file_dialogs:
    def __init__(self):
        self.pending_dialog = None
        self.pending_callback = None

    def is_busy(self):
        return self.pending_dialog is not None

    def open_file(self, title, default_folder, filters, on_chosen):
        if self.is_busy():
            return
        self.pending_dialog = portable_file_dialogs.open_file(title, str(default_folder), filters)
        self.pending_callback = on_chosen

    def save_file(self, title, default_path, filters, on_chosen):
        if self.is_busy():
            return
        self.pending_dialog = portable_file_dialogs.save_file(title, str(default_path), filters)
        self.pending_callback = on_chosen

    def poll(self):
        if not self.is_busy() or not self.pending_dialog.ready(0):
            return
        result = self.pending_dialog.result()
        callback = self.pending_callback
        self.pending_dialog = None
        self.pending_callback = None
        if isinstance(result, list):
            if len(result) > 0:
                callback(result[0])
        elif result:
            callback(result)
