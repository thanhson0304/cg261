import glm

from render.gpu_mesh import gpu_mesh
from render.scene_object import scene_object, surface_material
from render.texture import load_texture_file
from scene.asset_catalog import textures_folder
from scene.placement import matrix_rows, object_matrix
from shapes.plane_mesh import make_floor_plane, make_wall_plane

floor_size = 60.0
wall_width = 60.0
wall_height = 16.0
stage_specular_scale = 0.12


class scene_builder:
    def __init__(self, catalog):
        self.catalog = catalog
        self.model_parts = {}
        for asset in catalog.models:
            self.model_parts[asset.class_name] = [
                (material_name, gpu_mesh(mesh)) for material_name, mesh in asset.model.meshes.items()
            ]
        self.textures = {
            name: load_texture_file(textures_folder / record["file"]) for name, record in catalog.texture_records.items()
        }
        self.floor_mesh = gpu_mesh(make_floor_plane(floor_size, floor_size))
        self.wall_mesh = gpu_mesh(make_wall_plane(wall_width, wall_height))

    def stage_material(self, texture_name, tint):
        record = self.catalog.texture_records[texture_name]
        return surface_material(tint, self.textures[texture_name], 1.0 / record["tile_size"], stage_specular_scale, 0.0)

    def floor_object(self, stage):
        matrix = glm.translate(glm.mat4(1.0), glm.vec3(0.0, 0.0, stage.wall_z + floor_size / 2.0))
        parts = [(self.floor_mesh, self.stage_material(stage.floor_texture, stage.floor_tint))]
        return scene_object(0, parts, matrix, False)

    def wall_object(self, stage):
        matrix = glm.translate(glm.mat4(1.0), glm.vec3(0.0, 0.0, stage.wall_z))
        parts = [(self.wall_mesh, self.stage_material(stage.wall_texture, stage.wall_tint))]
        return scene_object(0, parts, matrix, False)

    def furniture_object(self, instance_id, item):
        asset = self.catalog.model_by_name(item.class_name)
        matrix = object_matrix(asset.model.low_corner, asset.model.high_corner, item.position_x, item.position_z, item.yaw_degrees, item.scale)
        parts = []
        for material_name, mesh in self.model_parts[item.class_name]:
            choice = item.materials[material_name]
            style = self.catalog.style_of(material_name, asset.model.material_colors[material_name])
            texture = None
            texture_scale = 1.0
            if choice.texture:
                texture = self.textures[choice.texture]
                texture_scale = item.scale / self.catalog.texture_records[choice.texture]["tile_size"]
            material = surface_material(choice.color, texture, texture_scale, style["specular_scale"], style["emission_strength"])
            parts.append((mesh, material))
        description = {
            "instance_id": instance_id,
            "class_id": asset.class_id,
            "class_name": asset.class_name,
            "model_file": f"assets/models/furniture/{asset.file_name}",
            "position": [item.position_x, 0.0, item.position_z],
            "yaw_degrees": item.yaw_degrees,
            "scale": item.scale,
            "model_matrix": matrix_rows(matrix),
            "materials": {name: {"color": choice.color, "texture": choice.texture} for name, choice in item.materials.items()},
        }
        return scene_object(instance_id, parts, matrix, True, description)

    def build(self, state):
        objects = [self.floor_object(state.stage), self.wall_object(state.stage)]
        for index, item in enumerate(state.objects, start=1):
            objects.append(self.furniture_object(index, item))
        return objects

    def release(self):
        for parts in self.model_parts.values():
            for material_name, mesh in parts:
                mesh.release()
        for texture in self.textures.values():
            texture.release()
        self.floor_mesh.release()
        self.wall_mesh.release()
