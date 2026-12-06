import struct
from pathlib import Path

import numpy as np

from shapes.mesh_data import flat_shaded_mesh

default_material_name = "default"
default_material_color = (0.8, 0.8, 0.8)
ply_type_codes = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "i2",
    "int16": "i2",
    "ushort": "u2",
    "uint16": "u2",
    "int": "i4",
    "int32": "i4",
    "uint": "u4",
    "uint32": "u4",
    "float": "f4",
    "float32": "f4",
    "double": "f8",
    "float64": "f8",
}
struct_letters = {"i1": "b", "u1": "B", "i2": "h", "u2": "H", "i4": "i", "u4": "I", "f4": "f", "f8": "d"}
ply_byte_orders = {"binary_little_endian": "<", "binary_big_endian": ">"}
ply_index_names = ["vertex_indices", "vertex_index"]


class model_parts:
    def __init__(self, positions, polygon_sizes, corner_positions, polygon_materials, material_names, material_colors):
        self.positions = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
        self.polygon_sizes = np.asarray(polygon_sizes, dtype=np.int64).reshape(-1)
        self.corner_positions = np.asarray(corner_positions, dtype=np.int64).reshape(-1)
        self.polygon_materials = np.asarray(polygon_materials, dtype=np.int64).reshape(-1)
        self.material_names = list(material_names)
        self.material_colors = dict(material_colors)


class model_data:
    def __init__(self, meshes, material_colors, low_corner, high_corner):
        self.meshes = meshes
        self.material_colors = material_colors
        self.low_corner = low_corner
        self.high_corner = high_corner

    def extent(self):
        return self.high_corner - self.low_corner


class ply_property:
    def __init__(self, name, value_type, count_type=None):
        self.name = name
        self.value_type = value_type
        self.count_type = count_type


class ply_element:
    def __init__(self, name, count):
        self.name = name
        self.count = count
        self.properties = []


class ply_list:
    def __init__(self, lengths, items):
        self.lengths = np.asarray(lengths, dtype=np.int64)
        self.items = items


def resolve_obj_index(token, defined_count):
    index = int(token)
    if index > 0:
        return index - 1
    if index < 0 and defined_count + index >= 0:
        return defined_count + index
    raise ValueError(f"bad index {token}")


def read_mtl_file(file_path):
    colors = {}
    path = Path(file_path)
    if not path.is_file():
        return colors
    current_name = None
    for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        parts = line.split("#", 1)[0].split()
        if len(parts) >= 2 and parts[0] == "newmtl":
            current_name = parts[1]
        elif len(parts) >= 4 and parts[0] == "Kd" and current_name is not None:
            colors[current_name] = (float(parts[1]), float(parts[2]), float(parts[3]))
    return colors


def read_obj_file(file_path):
    path = Path(file_path)
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    text = text.replace("\\\r\n", " ").replace("\\\n", " ")
    position_rows = []
    polygon_sizes = []
    corner_positions = []
    polygon_materials = []
    material_names = [default_material_name]
    material_files = []
    current_material = 0
    line_number = 0
    try:
        for line_number, line in enumerate(text.splitlines(), start=1):
            parts = line.split("#", 1)[0].split()
            if not parts:
                continue
            # v = vertex position
            if parts[0] == "v":
                position_rows.append((float(parts[1]), float(parts[2]), float(parts[3])))
            # f = face, keep only vertex index of v/vt/vn
            elif parts[0] == "f":
                for corner in parts[1:]:
                    corner_positions.append(resolve_obj_index(corner.split("/")[0], len(position_rows)))
                polygon_sizes.append(len(parts) - 1)
                polygon_materials.append(current_material)
            # usemtl = switch material color
            elif parts[0] == "usemtl":
                material_name = parts[1] if len(parts) > 1 else default_material_name
                if material_name not in material_names:
                    material_names.append(material_name)
                current_material = material_names.index(material_name)
            elif parts[0] == "mtllib":
                material_files.extend(parts[1:])
    except (ValueError, IndexError) as error:
        raise ValueError(f"obj line {line_number}: {error}") from None
    material_colors = {}
    for file_name in material_files:
        material_colors.update(read_mtl_file(path.parent / file_name))
    return model_parts(position_rows, polygon_sizes, corner_positions, polygon_materials, material_names, material_colors)


def ply_type(type_name):
    if type_name not in ply_type_codes:
        raise ValueError(f"unknown ply type {type_name}")
    return ply_type_codes[type_name]


def read_ply_header(data):
    if not data.startswith(b"ply"):
        raise ValueError("not a ply file")
    header_end = data.find(b"\nend_header")
    if header_end < 0:
        raise ValueError("ply header has no end_header line")
    line_end = data.find(b"\n", header_end + 1)
    body_start = len(data) if line_end < 0 else line_end + 1
    file_format = ""
    elements = []
    for line in data[:header_end].decode("ascii", errors="replace").splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 2 and parts[0] == "format":
            file_format = parts[1]
        elif len(parts) >= 3 and parts[0] == "element":
            element_count = int(parts[2])
            if element_count < 0:
                raise ValueError(f"ply element {parts[1]} has a negative count")
            elements.append(ply_element(parts[1], element_count))
        elif len(parts) >= 5 and parts[0] == "property" and parts[1] == "list" and elements:
            elements[-1].properties.append(ply_property(parts[4], ply_type(parts[3]), ply_type(parts[2])))
        elif len(parts) >= 3 and parts[0] == "property" and elements:
            elements[-1].properties.append(ply_property(parts[2], ply_type(parts[1])))
    return file_format, elements, body_start


def empty_element_values(element):
    values = {}
    for element_property in element.properties:
        if element_property.count_type is None:
            values[element_property.name] = np.zeros(0, dtype=element_property.value_type)
        else:
            values[element_property.name] = ply_list(np.zeros(0), np.zeros(0, dtype=element_property.value_type))
    return values


def gathered_values(element, scalar_values, list_lengths, list_items):
    values = {}
    for element_property in element.properties:
        if element_property.count_type is None:
            values[element_property.name] = np.asarray(scalar_values[element_property.name]).astype(element_property.value_type)
        else:
            values[element_property.name] = ply_list(list_lengths[element_property.name], np.asarray(list_items[element_property.name]).astype(element_property.value_type))
    return values


def empty_collections(element):
    scalar_values = {element_property.name: [] for element_property in element.properties if element_property.count_type is None}
    list_lengths = {element_property.name: [] for element_property in element.properties if element_property.count_type is not None}
    list_items = {element_property.name: [] for element_property in element.properties if element_property.count_type is not None}
    return scalar_values, list_lengths, list_items


def read_ascii_element(numbers, position, element):
    if element.count == 0 or not element.properties:
        return empty_element_values(element), position
    layout = []
    row_width = 0
    for element_property in element.properties:
        if element_property.count_type is None:
            layout.append((element_property, row_width, 0))
            row_width += 1
            continue
        if position + row_width >= len(numbers):
            raise ValueError(f"ply element {element.name} ends early")
        list_length = int(numbers[position + row_width])
        if list_length < 0:
            raise ValueError(f"ply element {element.name} has a negative list length")
        layout.append((element_property, row_width, list_length))
        row_width += 1 + list_length
    block_end = position + element.count * row_width
    if block_end <= len(numbers):
        rows = numbers[position:block_end].reshape(element.count, row_width)
        if all(element_property.count_type is None or (rows[:, column] == list_length).all() for element_property, column, list_length in layout):
            values = {}
            for element_property, column, list_length in layout:
                if element_property.count_type is None:
                    values[element_property.name] = rows[:, column].astype(element_property.value_type)
                else:
                    items = rows[:, column + 1 : column + 1 + list_length].reshape(-1).astype(element_property.value_type)
                    values[element_property.name] = ply_list(np.full(element.count, list_length), items)
            return values, block_end
    return read_ascii_rows_one_by_one(numbers, position, element)


def read_ascii_rows_one_by_one(numbers, position, element):
    scalar_values, list_lengths, list_items = empty_collections(element)
    for row_number in range(element.count):
        for element_property in element.properties:
            if position >= len(numbers):
                raise ValueError(f"ply element {element.name} ends early")
            if element_property.count_type is None:
                scalar_values[element_property.name].append(numbers[position])
                position += 1
                continue
            list_length = int(numbers[position])
            if list_length < 0 or position + 1 + list_length > len(numbers):
                raise ValueError(f"ply element {element.name} ends early")
            list_lengths[element_property.name].append(list_length)
            list_items[element_property.name].extend(numbers[position + 1 : position + 1 + list_length].tolist())
            position += 1 + list_length
    return gathered_values(element, scalar_values, list_lengths, list_items), position


def read_binary_element(data, offset, element, byte_order):
    if element.count == 0 or not element.properties:
        return empty_element_values(element), offset
    fields = []
    layout = []
    row_end = offset
    for index, element_property in enumerate(element.properties):
        if element_property.count_type is None:
            fields.append((f"value_{index}", byte_order + element_property.value_type))
            layout.append((element_property, index, 0))
            row_end += np.dtype(element_property.value_type).itemsize
            continue
        length_size = np.dtype(element_property.count_type).itemsize
        if row_end + length_size > len(data):
            raise ValueError(f"ply element {element.name} ends early")
        list_length = int(np.frombuffer(data, byte_order + element_property.count_type, 1, row_end)[0])
        if list_length < 0:
            raise ValueError(f"ply element {element.name} has a negative list length")
        fields.append((f"length_{index}", byte_order + element_property.count_type))
        fields.append((f"items_{index}", byte_order + element_property.value_type, (list_length,)))
        layout.append((element_property, index, list_length))
        row_end += length_size + list_length * np.dtype(element_property.value_type).itemsize
    row_type = np.dtype(fields)
    block_end = offset + element.count * row_type.itemsize
    if block_end <= len(data):
        rows = np.frombuffer(data, row_type, element.count, offset)
        if all(element_property.count_type is None or (rows[f"length_{index}"] == list_length).all() for element_property, index, list_length in layout):
            values = {}
            for element_property, index, list_length in layout:
                if element_property.count_type is None:
                    values[element_property.name] = rows[f"value_{index}"]
                else:
                    values[element_property.name] = ply_list(np.full(element.count, list_length), rows[f"items_{index}"].reshape(-1))
            return values, block_end
    return read_binary_rows_one_by_one(data, offset, element, byte_order)


def read_binary_rows_one_by_one(data, offset, element, byte_order):
    readers = []
    for element_property in element.properties:
        head_type = element_property.value_type if element_property.count_type is None else element_property.count_type
        readers.append((element_property, struct.Struct(byte_order + struct_letters[head_type]), np.dtype(element_property.value_type).itemsize))
    scalar_values, list_lengths, list_items = empty_collections(element)
    try:
        for row_number in range(element.count):
            for element_property, head_reader, item_size in readers:
                head_value = head_reader.unpack_from(data, offset)[0]
                offset += head_reader.size
                if element_property.count_type is None:
                    scalar_values[element_property.name].append(head_value)
                    continue
                if head_value < 0:
                    raise ValueError(f"ply element {element.name} has a negative list length")
                items_format = f"{byte_order}{head_value}{struct_letters[element_property.value_type]}"
                list_items[element_property.name].extend(struct.unpack_from(items_format, data, offset))
                list_lengths[element_property.name].append(head_value)
                offset += head_value * item_size
    except struct.error:
        raise ValueError(f"ply element {element.name} ends early") from None
    return gathered_values(element, scalar_values, list_lengths, list_items), offset


def read_ply_file(file_path):
    data = Path(file_path).read_bytes()
    file_format, elements, body_start = read_ply_header(data)
    if file_format != "ascii" and file_format not in ply_byte_orders:
        raise ValueError(f"unsupported ply format {file_format}")
    numbers = None
    position = body_start
    if file_format == "ascii":
        numbers = np.array(data[body_start:].split(), dtype=np.float64)
        position = 0
    tables = {}
    for element in elements:
        if numbers is not None:
            tables[element.name], position = read_ascii_element(numbers, position, element)
        else:
            tables[element.name], position = read_binary_element(data, position, element, ply_byte_orders[file_format])
        if "vertex" in tables and "face" in tables:
            break
    vertex = tables.get("vertex", {})
    face = tables.get("face", {})
    if not all(name in vertex for name in ("x", "y", "z")):
        raise ValueError("ply file has no vertex positions")
    index_lists = [face[name] for name in ply_index_names if isinstance(face.get(name), ply_list)]
    if not index_lists:
        raise ValueError("ply file has no faces")
    index_list = index_lists[0]
    positions = np.stack([vertex["x"], vertex["y"], vertex["z"]], axis=1)
    polygon_materials = np.zeros(len(index_list.lengths), dtype=np.int64)
    return model_parts(positions, index_list.lengths, index_list.items, polygon_materials, [default_material_name], {})


# polygon with n corners -> fan of n-2 triangles sharing corner 0
def fan_triangle_corners(polygon_sizes):
    triangle_counts = np.maximum(polygon_sizes - 2, 0)
    polygon_starts = np.cumsum(polygon_sizes) - polygon_sizes
    polygon_of_triangle = np.repeat(np.arange(len(polygon_sizes)), triangle_counts)
    first_triangle_of_polygon = np.cumsum(triangle_counts) - triangle_counts
    fan_step = np.arange(len(polygon_of_triangle)) - first_triangle_of_polygon[polygon_of_triangle] + 1
    fan_center = polygon_starts[polygon_of_triangle]
    return np.stack([fan_center, fan_center + fan_step, fan_center + fan_step + 1], axis=1)


def build_model_meshes(parts):
    position_count = len(parts.positions)
    if len(parts.corner_positions) != parts.polygon_sizes.sum():
        raise ValueError("face corner count does not match face sizes")
    if len(parts.corner_positions) and (parts.corner_positions.min() < 0 or parts.corner_positions.max() >= position_count):
        raise ValueError("a face uses a vertex that does not exist")
    triangle_corners = fan_triangle_corners(parts.polygon_sizes)
    if len(triangle_corners) == 0:
        raise ValueError("the model has no faces")
    triangle_materials = np.repeat(parts.polygon_materials, np.maximum(parts.polygon_sizes - 2, 0))
    triangle_coordinates = parts.positions[parts.corner_positions[triangle_corners]]
    if not np.isfinite(triangle_coordinates).all():
        raise ValueError("the model has vertex positions that are not finite")
    meshes = {}
    for material_index, material_name in enumerate(parts.material_names):
        selected = triangle_materials == material_index
        if selected.any():
            meshes[material_name] = flat_shaded_mesh(triangle_coordinates[selected])
    return meshes


def load_model_file(file_path):
    suffix = Path(file_path).suffix.lower()
    if suffix == ".obj":
        parts = read_obj_file(file_path)
    elif suffix == ".ply":
        parts = read_ply_file(file_path)
    else:
        raise ValueError(f"unsupported model format {suffix or 'with no extension'}")
    meshes = build_model_meshes(parts)
    # 3d bounding box = min/max of used vertices
    used_positions = parts.positions[np.unique(parts.corner_positions)]
    material_colors = {name: parts.material_colors.get(name, default_material_color) for name in meshes}
    return model_data(meshes, material_colors, used_positions.min(axis=0), used_positions.max(axis=0))
