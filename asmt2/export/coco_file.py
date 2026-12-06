import json
from pathlib import Path


class coco_file:
    def __init__(self, path, class_names):
        self.path = Path(path)
        if self.path.is_file():
            self.content = json.loads(self.path.read_text())
        else:
            self.content = {
                "info": {"description": "synthetic furniture scenes", "version": "1.0"},
                "images": [],
                "annotations": [],
                "categories": [
                    {"id": class_id + 1, "name": name, "supercategory": "furniture"}
                    for class_id, name in enumerate(class_names)
                ],
            }
        self.next_annotation_id = max((annotation["id"] for annotation in self.content["annotations"]), default=0) + 1

    def add_image(self, image_id, file_name, width, height, annotations):
        self.content["images"].append({"id": image_id, "file_name": file_name, "width": width, "height": height})
        for annotation in annotations:
            annotation["id"] = self.next_annotation_id
            annotation["image_id"] = image_id
            self.content["annotations"].append(annotation)
            self.next_annotation_id += 1

    def write(self):
        self.path.write_text(json.dumps(self.content, separators=(",", ":")) + "\n")
