import hashlib
import json
import platform
import subprocess
from importlib import metadata
from pathlib import Path

import OpenGL.GL as gl

from scene.random_source import seed

project_folder = Path(__file__).resolve().parents[1]
package_names = ("numpy", "pillow", "pyglm", "PyOpenGL", "imgui-bundle")
ignored_names = {".DS_Store", "manifest.json", "checksums.sha256", "audit_report.json", "contact_sheet.png"}


def sha256_of_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def digests_of(paths, base_folder):
    return {path.relative_to(base_folder).as_posix(): sha256_of_file(path) for path in sorted(paths)}


def source_files():
    files = []
    for path in project_folder.rglob("*.py"):
        relative_parts = path.relative_to(project_folder).parts
        if any(part.startswith(".") or part == "__pycache__" for part in relative_parts):
            continue
        files.append(path)
    return files


def input_digests():
    asset_files = [path for path in (project_folder / "assets").rglob("*") if path.is_file() and path.name not in ignored_names]
    shader_files = [path for path in (project_folder / "render" / "shaders").glob("*") if path.is_file()]
    return {
        "assets": digests_of(asset_files, project_folder),
        "shaders": digests_of(shader_files, project_folder),
        "source": digests_of(source_files(), project_folder),
    }


def cpu_model():
    try:
        result = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=True)
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return platform.processor()


def environment_record():
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu": cpu_model(),
        "python": platform.python_version(),
        "packages": {name: metadata.version(name) for name in package_names},
        "gl_vendor": gl.glGetString(gl.GL_VENDOR).decode(),
        "gl_renderer": gl.glGetString(gl.GL_RENDERER).decode(),
        "gl_version": gl.glGetString(gl.GL_VERSION).decode(),
    }


def write_checksums(folder):
    lines = []
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.name not in ignored_names:
            lines.append(f"{sha256_of_file(path)}  {path.relative_to(folder).as_posix()}")
    checksum_path = folder / "checksums.sha256"
    checksum_path.write_text("\n".join(lines) + "\n")
    return sha256_of_file(checksum_path)


def write_manifest(folder, settings, command, writer):
    folder = Path(folder)
    inputs = input_digests()
    manifest = {
        "seed": seed,
        "command": command,
        "settings": settings.to_dict(),
        "image_count": writer.image_count(),
        "instance_count": writer.instance_count(),
        "class_names": writer.class_names,
        "environment": environment_record(),
        "inputs": inputs,
        "source_digest": hashlib.sha256(json.dumps(inputs["source"], sort_keys=True).encode()).hexdigest(),
        "checksums_sha256": write_checksums(folder),
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
