import hashlib
import json
import sys
import zipfile
from pathlib import Path

models_folder = Path(__file__).resolve().parents[1] / "assets" / "models" / "furniture"
archive_model_folder = "Models/OBJ format"
class_sources = {
    "chair": "chair",
    "table": "table",
    "sofa": "loungeSofa",
    "lamp": "lampRoundFloor",
    "plant": "pottedPlant",
    "shelf": "bookcaseOpen",
    "stool": "stoolBar",
    "bench": "bench",
    "cabinet": "cabinetTelevision",
    "bed": "bedDouble",
}


def sha256_of(data):
    return hashlib.sha256(data).hexdigest()


def relinked_obj(obj_data, source_name, class_name):
    old_line = f"mtllib {source_name}.mtl".encode()
    new_line = f"mtllib {class_name}.mtl".encode()
    if old_line not in obj_data:
        raise SystemExit(f"{source_name}.obj has no line {old_line.decode()}")
    return obj_data.replace(old_line, new_line)


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: python scripts/install_models.py path_to_kenney_furniture_kit_zip")
    archive_path = Path(sys.argv[1]).expanduser().resolve()
    if not archive_path.is_file():
        raise SystemExit(f"not found {archive_path}")
    models_folder.mkdir(parents=True, exist_ok=True)
    for old_file in list(models_folder.glob("*.obj")) + list(models_folder.glob("*.mtl")):
        old_file.unlink()
    records = []
    with zipfile.ZipFile(archive_path) as package:
        for class_name, source_name in class_sources.items():
            source_obj = package.read(f"{archive_model_folder}/{source_name}.obj")
            source_mtl = package.read(f"{archive_model_folder}/{source_name}.mtl")
            installed_obj = relinked_obj(source_obj, source_name, class_name)
            (models_folder / f"{class_name}.obj").write_bytes(installed_obj)
            (models_folder / f"{class_name}.mtl").write_bytes(source_mtl)
            records.append({
                "class_name": class_name,
                "file": f"{class_name}.obj",
                "source_path": f"{archive_model_folder}/{source_name}.obj",
                "source_obj_sha256": sha256_of(source_obj),
                "source_mtl_sha256": sha256_of(source_mtl),
                "installed_obj_sha256": sha256_of(installed_obj),
            })
        (models_folder / "license_source.txt").write_bytes(package.read("License.txt"))
    catalog = {
        "source": "https://kenney.nl/assets/furniture-kit",
        "license": "CC0-1.0",
        "archive_sha256": sha256_of(archive_path.read_bytes()),
        "models": records,
    }
    (models_folder / "catalog.json").write_text(json.dumps(catalog, indent=2) + "\n")
    print(f"installed {len(records)} models")


if __name__ == "__main__":
    main()
