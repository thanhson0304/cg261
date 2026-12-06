import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

project_folder = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_folder))

from export.manifest import ignored_names
from shapes.model_import import load_model_file

geometry_tolerance = 0.03
minimum_consistent_fraction = 0.999


def decode_run_length(counts, height, width):
    flat = np.zeros(height * width, dtype=bool)
    position = 0
    value = False
    for count in counts:
        flat[position : position + count] = value
        position += count
        value = not value
    return flat.reshape((width, height)).T


def mask_box(mask):
    rows = np.flatnonzero(mask.any(axis=1))
    columns = np.flatnonzero(mask.any(axis=0))
    return [int(columns[0]), int(rows[0]), int(columns[-1]) + 1, int(rows[-1]) + 1]


def world_points_from_depth(metadata, depth):
    height, width = depth.shape
    view = np.array(metadata["camera"]["view_matrix"])
    projection = np.array(metadata["camera"]["projection_matrix"])
    rows, columns = np.indices((height, width), dtype=np.float64)
    normalized_x = 2.0 * (columns + 0.5) / width - 1.0
    normalized_y = 1.0 - 2.0 * (rows + 0.5) / height
    rays = np.stack([normalized_x / projection[0, 0], normalized_y / projection[1, 1], -np.ones_like(normalized_x)], axis=-1)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    view_points = rays * depth[..., None].astype(np.float64)
    camera_to_world = np.linalg.inv(view)
    return view_points @ camera_to_world[:3, :3].T + camera_to_world[:3, 3]


def check_depth_geometry(name, metadata, ids, depth, model_bounds, problems):
    world_points = world_points_from_depth(metadata, depth)
    wall_z = metadata["stage"]["wall_z"]
    background = (ids == 0) & (depth > 0)
    on_floor = np.abs(world_points[..., 1]) < geometry_tolerance
    on_wall = np.abs(world_points[..., 2] - wall_z) < geometry_tolerance
    consistent_fraction = float((on_floor | on_wall)[background].mean())
    if consistent_fraction < minimum_consistent_fraction:
        problems.append(f"{name}: only {consistent_fraction:.4f} of background depth lies on the floor or wall")
    for record in metadata["objects"]:
        mask = ids == record["instance_id"]
        low, high = model_bounds[record["model_file"]]
        to_model = np.linalg.inv(np.array(record["model_matrix"]))
        points = world_points[mask]
        model_points = points @ to_model[:3, :3].T + to_model[:3, 3]
        slack = geometry_tolerance / record["scale"]
        inside = np.all((model_points >= low - slack) & (model_points <= high + slack), axis=1)
        if inside.mean() < minimum_consistent_fraction:
            problems.append(f"{name}: instance {record['instance_id']} depth leaves its model box ({inside.mean():.4f} inside)")
    return consistent_fraction


def check_sample(folder, name, metadata, model_bounds, problems):
    width, height = metadata["resolution"]
    paths = {
        "image": folder / metadata["image"],
        "depth": folder / metadata["depth"]["file"],
        "ids": folder / "instance_ids" / f"{name}.png",
        "segmentation": folder / "segmentation_preview" / f"{name}.png",
        "depth_preview": folder / "depth_preview" / f"{name}.png",
        "labels": folder / "labels" / f"{name}.txt",
    }
    for label, path in paths.items():
        if not path.is_file():
            problems.append(f"{name}: missing {label} file")
            return None
    rgb = np.asarray(Image.open(paths["image"]))
    ids = np.asarray(Image.open(paths["ids"]))
    depth = np.load(paths["depth"])
    if rgb.shape != (height, width, 3) or rgb.dtype != np.uint8:
        problems.append(f"{name}: image shape {rgb.shape}")
    if ids.shape != (height, width) or ids.dtype != np.uint16:
        problems.append(f"{name}: instance id map shape {ids.shape} dtype {ids.dtype}")
    if depth.shape != (height, width) or depth.dtype != np.float32:
        problems.append(f"{name}: depth shape {depth.shape} dtype {depth.dtype}")
    if problems and problems[-1].startswith(f"{name}:"):
        return None
    if not np.all(np.isfinite(depth)) or np.any(depth < 0):
        problems.append(f"{name}: depth has non finite or negative values")
    if np.any((ids > 0) & (depth <= 0)):
        problems.append(f"{name}: object pixels without depth")
    instance_numbers = [record["instance_id"] for record in metadata["objects"]]
    if set(np.unique(ids).tolist()) != {0, *instance_numbers}:
        problems.append(f"{name}: instance ids in the map differ from the metadata")
    label_lines = paths["labels"].read_text().splitlines()
    if len(label_lines) != len(instance_numbers):
        problems.append(f"{name}: {len(label_lines)} label lines for {len(instance_numbers)} objects")
        return None
    for record, line in zip(metadata["objects"], label_lines):
        mask = ids == record["instance_id"]
        stored_mask = np.asarray(Image.open(folder / record["mask"])) > 0
        if not np.array_equal(mask, stored_mask):
            problems.append(f"{name}: instance {record['instance_id']} mask file differs from the id map")
        box = mask_box(mask)
        if box != record["bbox_xyxy"]:
            problems.append(f"{name}: instance {record['instance_id']} box {record['bbox_xyxy']} differs from mask box {box}")
        fields = line.split()
        expected = [
            (box[0] + box[2]) / (2 * width),
            (box[1] + box[3]) / (2 * height),
            (box[2] - box[0]) / width,
            (box[3] - box[1]) / height,
        ]
        if int(fields[0]) != record["class_id"] or not np.allclose([float(value) for value in fields[1:]], expected, atol=1e-6):
            problems.append(f"{name}: instance {record['instance_id']} yolo line differs from the mask")
        if int(mask.sum()) != record["visible_pixels"]:
            problems.append(f"{name}: instance {record['instance_id']} visible pixel count differs")
        if not 0.0 < record["visibility_ratio"] <= 1.0 + 1e-9:
            problems.append(f"{name}: instance {record['instance_id']} visibility ratio {record['visibility_ratio']}")
    return check_depth_geometry(name, metadata, ids, depth, model_bounds, problems)


def check_coco(folder, metadata_by_name, class_names, problems):
    coco = json.loads((folder / "annotations_coco.json").read_text())
    if [category["name"] for category in coco["categories"]] != class_names:
        problems.append("coco categories differ from classes.txt")
    if len(coco["images"]) != len(metadata_by_name):
        problems.append(f"coco has {len(coco['images'])} images for {len(metadata_by_name)} metadata files")
    images_by_id = {image["id"]: image for image in coco["images"]}
    expected_count = sum(len(metadata["objects"]) for metadata in metadata_by_name.values())
    if len(coco["annotations"]) != expected_count:
        problems.append(f"coco has {len(coco['annotations'])} annotations for {expected_count} objects")
    for annotation in coco["annotations"]:
        image = images_by_id[annotation["image_id"]]
        name = Path(image["file_name"]).stem
        metadata = metadata_by_name[name]
        if image["width"] != metadata["resolution"][0] or image["height"] != metadata["resolution"][1]:
            problems.append(f"{name}: coco image size differs")
        x_min, y_min, box_width, box_height = annotation["bbox"]
        matches = [
            record for record in metadata["objects"]
            if record["class_id"] + 1 == annotation["category_id"] and record["bbox_xyxy"] == [x_min, y_min, x_min + box_width, y_min + box_height]
        ]
        if len(matches) != 1:
            problems.append(f"{name}: coco annotation {annotation['id']} matches {len(matches)} objects")
            continue
        ids = np.asarray(Image.open(folder / "instance_ids" / f"{name}.png"))
        height, width = annotation["segmentation"]["size"]
        mask = decode_run_length(annotation["segmentation"]["counts"], height, width)
        if not np.array_equal(mask, ids == matches[0]["instance_id"]) or annotation["area"] != int(mask.sum()):
            problems.append(f"{name}: coco mask of annotation {annotation['id']} differs from the id map")


def check_uniqueness(folder, metadata_by_name, problems):
    image_hashes = Counter(hashlib.sha256(path.read_bytes()).hexdigest() for path in (folder / "images").glob("*.png"))
    duplicate_images = sum(count - 1 for count in image_hashes.values() if count > 1)
    signatures = Counter(metadata["scene_signature"] for metadata in metadata_by_name.values())
    duplicate_scenes = sum(count - 1 for count in signatures.values() if count > 1)
    if duplicate_images or duplicate_scenes:
        problems.append(f"{duplicate_images} duplicate images and {duplicate_scenes} duplicate scenes")
    return duplicate_images, duplicate_scenes


def check_checksums(folder, problems):
    checksum_path = folder / "checksums.sha256"
    if not checksum_path.is_file():
        problems.append("checksums.sha256 is missing")
        return
    listed = {}
    for line in checksum_path.read_text().splitlines():
        digest, relative_path = line.split("  ", 1)
        listed[relative_path] = digest
    for relative_path, digest in listed.items():
        path = folder / relative_path
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            problems.append(f"checksum mismatch {relative_path}")
    present = {
        path.relative_to(folder).as_posix()
        for path in folder.rglob("*")
        if path.is_file() and path.name not in ignored_names
    }
    if present != set(listed):
        problems.append(f"{len(present ^ set(listed))} files are not covered by checksums.sha256")


def main():
    folder = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else project_folder / "dataset"
    metadata_by_name = {path.stem: json.loads(path.read_text()) for path in sorted((folder / "metadata").glob("*.json"))}
    if not metadata_by_name:
        raise SystemExit("no metadata files")
    class_names = (folder / "classes.txt").read_text().splitlines()
    model_bounds = {}
    for metadata in metadata_by_name.values():
        for record in metadata["objects"]:
            if record["model_file"] not in model_bounds:
                model = load_model_file(project_folder / record["model_file"])
                model_bounds[record["model_file"]] = (model.low_corner, model.high_corner)
    problems = []
    fractions = []
    for name, metadata in metadata_by_name.items():
        fraction = check_sample(folder, name, metadata, model_bounds, problems)
        if fraction is not None:
            fractions.append(fraction)
    check_coco(folder, metadata_by_name, class_names, problems)
    duplicate_images, duplicate_scenes = check_uniqueness(folder, metadata_by_name, problems)
    check_checksums(folder, problems)
    counts = Counter(record["class_name"] for metadata in metadata_by_name.values() for record in metadata["objects"])
    print(f"images {len(metadata_by_name)}")
    print(f"instances {sum(counts.values())}")
    print("class_counts " + " ".join(f"{name}={counts[name]}" for name in class_names))
    print(f"minimum_depth_consistent_fraction {min(fractions):.5f}")
    print(f"duplicate_images {duplicate_images} duplicate_scenes {duplicate_scenes}")
    print(f"problems {len(problems)}")
    for problem in problems[:30]:
        print(f"problem {problem}")
    if problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
