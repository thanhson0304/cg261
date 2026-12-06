import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

project_folder = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_folder))

from export.annotations import instance_color

sheet_columns = 4
sheet_rows = 3
tile_width = 480
tile_height = 360


def spread(values):
    array = np.asarray(values, dtype=np.float64)
    return {
        "minimum": float(array.min()),
        "median": float(np.median(array)),
        "maximum": float(array.max()),
    }


def build_report(metadata_list):
    records = [record for metadata in metadata_list for record in metadata["objects"]]
    width, height = metadata_list[0]["resolution"]
    return {
        "images": len(metadata_list),
        "instances": len(records),
        "objects_per_image": dict(sorted(Counter(len(metadata["objects"]) for metadata in metadata_list).items())),
        "class_counts": dict(sorted(Counter(record["class_name"] for record in records).items())),
        "visible_pixels": spread([record["visible_pixels"] for record in records]),
        "visibility_ratio": spread([record["visibility_ratio"] for record in records]),
        "box_area_fraction": spread([
            (record["bbox_xyxy"][2] - record["bbox_xyxy"][0]) * (record["bbox_xyxy"][3] - record["bbox_xyxy"][1]) / (width * height)
            for record in records
        ]),
        "truncated_instances": sum(record["truncated"] for record in records),
        "depth_minimum": spread([metadata["depth"]["minimum"] for metadata in metadata_list]),
        "depth_maximum": spread([metadata["depth"]["maximum"] for metadata in metadata_list]),
        "camera_field_of_view_degrees": spread([metadata["camera"]["field_of_view_y_degrees"] for metadata in metadata_list]),
        "unique_camera_positions": len({tuple(metadata["camera"]["position"]) for metadata in metadata_list}),
        "unique_light_positions": len({tuple(metadata["light"]["position"]) for metadata in metadata_list}),
        "floor_textures": dict(sorted(Counter(metadata["stage"]["floor_texture"] for metadata in metadata_list).items())),
        "wall_textures": dict(sorted(Counter(metadata["stage"]["wall_texture"] for metadata in metadata_list).items())),
        "detail_textures": dict(sorted(Counter(
            material["texture"] or "none" for record in records for material in record["materials"].values()
        ).items())),
    }


def draw_tile(folder, metadata):
    image = Image.open(folder / metadata["image"]).convert("RGB")
    width, height = image.size
    scale_x = tile_width / width
    scale_y = tile_height / height
    tile = image.resize((tile_width, tile_height))
    drawing = ImageDraw.Draw(tile)
    for record in metadata["objects"]:
        x_min, y_min, x_max, y_max = record["bbox_xyxy"]
        color = instance_color(record["instance_id"])
        corners = (x_min * scale_x, y_min * scale_y, x_max * scale_x, y_max * scale_y)
        drawing.rectangle(corners, outline=color, width=2)
        drawing.text((corners[0] + 3, corners[1] + 2), record["class_name"], fill=color)
    drawing.text((6, 6), metadata["image"].split("/")[-1], fill=(255, 255, 255))
    return tile


def build_contact_sheet(folder, metadata_list):
    count = sheet_columns * sheet_rows
    picks = np.linspace(0, len(metadata_list) - 1, min(count, len(metadata_list))).round().astype(int)
    sheet = Image.new("RGB", (sheet_columns * tile_width, sheet_rows * tile_height))
    for slot, pick in enumerate(picks):
        sheet.paste(draw_tile(folder, metadata_list[pick]), ((slot % sheet_columns) * tile_width, (slot // sheet_columns) * tile_height))
    return sheet


def main():
    folder = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else project_folder / "dataset"
    metadata_list = [json.loads(path.read_text()) for path in sorted((folder / "metadata").glob("*.json"))]
    if not metadata_list:
        raise SystemExit("no metadata files")
    report = build_report(metadata_list)
    (folder / "audit_report.json").write_text(json.dumps(report, indent=2) + "\n")
    build_contact_sheet(folder, metadata_list).save(folder / "contact_sheet.png")
    print(f"images {report['images']} instances {report['instances']}")
    print(f"unique_camera_positions {report['unique_camera_positions']} unique_light_positions {report['unique_light_positions']}")
    print(f"truncated_instances {report['truncated_instances']}")


if __name__ == "__main__":
    main()
