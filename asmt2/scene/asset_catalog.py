import json
from pathlib import Path

from shapes.model_import import load_model_file

assets_folder = Path(__file__).resolve().parents[1] / "assets"
models_folder = assets_folder / "models" / "furniture"
textures_folder = assets_folder / "textures"
fallback_style = {"textures": [], "specular_scale": 0.2, "emission_strength": 0.0}


class model_asset:
    def __init__(self, class_id, class_name, file_name, model):
        self.class_id = class_id
        self.class_name = class_name
        self.file_name = file_name
        self.model = model


class asset_catalog:
    def __init__(self):
        model_records = json.loads((models_folder / "catalog.json").read_text())["models"]
        self.models = []
        for class_id, record in enumerate(model_records):
            model = load_model_file(models_folder / record["file"])
            self.models.append(model_asset(class_id, record["class_name"], record["file"], model))
        texture_records = json.loads((textures_folder / "catalog.json").read_text())["textures"]
        self.texture_records = {record["name"]: record for record in texture_records}
        self.material_styles = json.loads((assets_folder / "material_styles.json").read_text())

    def class_names(self):
        return [asset.class_name for asset in self.models]

    def model_by_name(self, class_name):
        for asset in self.models:
            if asset.class_name == class_name:
                return asset
        raise KeyError(class_name)

    def texture_names(self, kind):
        return [name for name, record in self.texture_records.items() if record["kind"] == kind]

    def style_of(self, material_name, kit_color):
        if material_name in self.material_styles:
            return self.material_styles[material_name]
        style = dict(fallback_style)
        style["colors"] = [list(kit_color)]
        return style
