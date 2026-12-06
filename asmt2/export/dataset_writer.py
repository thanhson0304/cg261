import json
from pathlib import Path

import numpy as np
from PIL import Image

from export.annotations import depth_preview_image, invalid_depth_value, run_length_counts, segmentation_preview_image, yolo_line
from export.coco_file import coco_file
from scene.placement import matrix_rows
from scene.random_source import seed

subfolders = (
    "images",
    "depth",
    "depth_preview",
    "instance_ids",
    "instance_masks",
    "segmentation_preview",
    "labels",
    "metadata",
)


def write_png(array, path):
    Image.fromarray(array).save(path)


class dataset_writer:
    def __init__(self, folder, class_names, width, height):
        self.folder = Path(folder)
        self.class_names = class_names
        self.width = width
        self.height = height
        for name in subfolders:
            (self.folder / name).mkdir(parents=True, exist_ok=True)
        (self.folder / "classes.txt").write_text("\n".join(class_names) + "\n")
        (self.folder / "data.yaml").write_text(self.data_yaml_text())
        self.coco = coco_file(self.folder / "annotations_coco.json", class_names)
        self.signatures = set()
        numbers = []
        for path in sorted((self.folder / "metadata").glob("*.json")):
            self.signatures.add(json.loads(path.read_text())["scene_signature"])
            numbers.append(int(path.stem))
        self.next_number = max(numbers, default=0) + 1

    def data_yaml_text(self):
        lines = ["path: .", "train: images", "val: images", "names:"]
        lines.extend(f"  {class_id}: {name}" for class_id, name in enumerate(self.class_names))
        return "\n".join(lines) + "\n"

    def is_duplicate(self, state):
        return state.signature() in self.signatures

    def image_count(self):
        return len(self.coco.content["images"])

    def instance_count(self):
        return len(self.coco.content["annotations"])

    def camera_record(self, camera):
        return {
            "position": [float(value) for value in camera.eye],
            "target": [float(value) for value in camera.target],
            "up": [0.0, 1.0, 0.0],
            "field_of_view_y_degrees": camera.field_of_view_degrees,
            "near_plane": camera.near_plane,
            "far_plane": camera.far_plane,
            "view_matrix": matrix_rows(camera.view_matrix()),
            "projection_matrix": matrix_rows(camera.projection_matrix(self.width / self.height)),
            "intrinsics": camera.intrinsics(self.width, self.height),
        }

    def save(self, state, objects, camera, frame, analysis):
        number = self.next_number
        name = f"{number:06d}"
        write_png(frame.rgb, self.folder / "images" / f"{name}.png")
        np.save(self.folder / "depth" / f"{name}.npy", analysis.distances)
        write_png(depth_preview_image(analysis.distances), self.folder / "depth_preview" / f"{name}.png")
        write_png(frame.instance_ids.astype(np.uint16), self.folder / "instance_ids" / f"{name}.png")
        write_png(segmentation_preview_image(frame.instance_ids), self.folder / "segmentation_preview" / f"{name}.png")
        descriptions = {scene_item.instance_id: scene_item.description for scene_item in objects if scene_item.instance_id > 0}
        yolo_lines = []
        coco_annotations = []
        records = []
        for annotation in analysis.instances:
            description = descriptions[annotation.instance_id]
            mask_path = f"instance_masks/{name}_{annotation.instance_id:03d}.png"
            write_png(annotation.mask.astype(np.uint8) * 255, self.folder / mask_path)
            x_min, y_min, x_max, y_max = annotation.box
            yolo_lines.append(yolo_line(description["class_id"], annotation.box, self.width, self.height))
            coco_annotations.append({
                "category_id": description["class_id"] + 1,
                "segmentation": {"size": [self.height, self.width], "counts": run_length_counts(annotation.mask)},
                "area": annotation.visible_pixels,
                "bbox": [x_min, y_min, x_max - x_min, y_max - y_min],
                "iscrowd": 0,
            })
            record = dict(description)
            record.update({
                "bbox_xyxy": [x_min, y_min, x_max, y_max],
                "visible_pixels": annotation.visible_pixels,
                "silhouette_pixels": annotation.silhouette_pixels,
                "visibility_ratio": annotation.visibility_ratio,
                "truncated": annotation.truncated(self.width, self.height),
                "mask": mask_path,
            })
            records.append(record)
        (self.folder / "labels" / f"{name}.txt").write_text("\n".join(yolo_lines) + "\n")
        valid_distances = analysis.distances[analysis.distances > invalid_depth_value]
        content = state.to_dict()
        metadata = {
            "image": f"images/{name}.png",
            "image_number": number,
            "resolution": [self.width, self.height],
            "seed": seed,
            "scene_index": state.scene_index,
            "scene_attempt": state.scene_attempt,
            "scene_signature": state.signature(),
            "matrix_convention": "rows of 4 values, column vectors, clip = projection * view * model * point",
            "depth": {
                "file": f"depth/{name}.npy",
                "type": "euclidean_distance_to_camera",
                "unit": "scene_unit",
                "dtype": "float32",
                "invalid_value": invalid_depth_value,
                "minimum": float(valid_distances.min()),
                "maximum": float(valid_distances.max()),
            },
            "camera": self.camera_record(camera),
            "light": content["light"],
            "stage": content["stage"],
            "objects": records,
        }
        (self.folder / "metadata" / f"{name}.json").write_text(json.dumps(metadata, indent=2) + "\n")
        self.coco.add_image(number, f"images/{name}.png", self.width, self.height, coco_annotations)
        self.signatures.add(state.signature())
        self.next_number += 1
        return name

    def flush(self):
        self.coco.write()
