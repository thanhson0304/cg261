import math
import struct
from pathlib import Path

import numpy as np

from shapes.mesh_data import mesh_data, vertex_normals_from_triangles

# ply type names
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
# binary read codes
struct_letters = {"i1": "b", "u1": "B", "i2": "h", "u2": "H", "i4": "i", "u4": "I", "f4": "f", "f8": "d"}
# ply byte orders
ply_byte_orders = {"binary_little_endian": "<", "binary_big_endian": ">"}
# ply property names
ply_index_names = ["vertex_indices", "vertex_index"]
ply_color_names = [("red", "green", "blue"), ("diffuse_red", "diffuse_green", "diffuse_blue")]
ply_texture_names = [("s", "t"), ("u", "v"), ("texture_u", "texture_v"), ("texture_s", "texture_t")]


# parsed model data
class model_parts:
    def __init__(self, positions, colors, texture_table, polygon_sizes, corner_positions, corner_textures):
        self.positions = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
        self.colors = None if colors is None else np.asarray(colors, dtype=np.float64).reshape(-1, 3)
        self.texture_table = np.asarray(texture_table, dtype=np.float64).reshape(-1, 2)
        self.polygon_sizes = np.asarray(polygon_sizes, dtype=np.int64).reshape(-1)
        self.corner_positions = np.asarray(corner_positions, dtype=np.int64).reshape(-1)
        self.corner_textures = np.asarray(corner_textures, dtype=np.int64).reshape(-1)


# ply property
class ply_property:
    def __init__(self, name, value_type, count_type=None):
        self.name = name
        self.value_type = value_type
        self.count_type = count_type


# ply element
class ply_element:
    def __init__(self, name, count):
        self.name = name
        self.count = count
        self.properties = []


# ply list values
class ply_list:
    def __init__(self, lengths, items):
        self.lengths = np.asarray(lengths, dtype=np.int64)
        self.items = items


# spherical texture coordinates
def spherical_texture_coordinates(positions):
    lengths = np.linalg.norm(positions, axis=1)
    safe_lengths = np.where(lengths > 1e-12, lengths, 1.0)
    directions = positions / safe_lengths[:, None]
    u_values = 0.5 + np.arctan2(directions[:, 0], directions[:, 2]) / (2.0 * math.pi)
    v_values = 0.5 + np.arcsin(np.clip(directions[:, 1], -1.0, 1.0)) / math.pi
    return np.stack([u_values, v_values], axis=1)


# obj index
def resolve_obj_index(token, defined_count):
    index = int(token)
    if index > 0:
        return index - 1
    if index < 0 and defined_count + index >= 0:
        return defined_count + index
    raise ValueError(f"bad index {token}")


# obj colors
def scaled_obj_colors(color_rows):
    colors = np.asarray(color_rows, dtype=np.float64)
    if colors.max() > 1.0:
        colors = colors / 255.0
    return np.clip(colors, 0.0, 1.0)


# obj reader
def read_obj_file(file_path):
    text = Path(file_path).read_text(encoding="utf-8-sig", errors="replace")
    text = text.replace("\\\r\n", " ").replace("\\\n", " ")
    position_rows = []
    color_rows = []
    texture_rows = []
    polygon_sizes = []
    corner_positions = []
    corner_textures = []
    line_number = 0
    try:
        for line_number, line in enumerate(text.splitlines(), start=1):
            parts = line.split("#", 1)[0].split()
            if not parts:
                continue
            # vertex
            if parts[0] == "v":
                position_rows.append((float(parts[1]), float(parts[2]), float(parts[3])))
                if len(parts) >= 7:
                    color_rows.append((float(parts[4]), float(parts[5]), float(parts[6])))
            # texture coordinate
            elif parts[0] == "vt":
                texture_rows.append((float(parts[1]), float(parts[2]) if len(parts) > 2 else 0.0))
            # face
            elif parts[0] == "f":
                for corner in parts[1:]:
                    fields = corner.split("/")
                    corner_positions.append(resolve_obj_index(fields[0], len(position_rows)))
                    if len(fields) > 1 and fields[1]:
                        corner_textures.append(resolve_obj_index(fields[1], len(texture_rows)))
                    else:
                        corner_textures.append(-1)
                polygon_sizes.append(len(parts) - 1)
    except (ValueError, IndexError) as error:
        raise ValueError(f"obj line {line_number}: {error}") from None
    # vertex colors
    colors = None
    if color_rows and len(color_rows) == len(position_rows):
        colors = scaled_obj_colors(color_rows)
    return model_parts(position_rows, colors, texture_rows, polygon_sizes, corner_positions, corner_textures)


# ply type check
def ply_type(type_name):
    if type_name not in ply_type_codes:
        raise ValueError(f"unknown ply type {type_name}")
    return ply_type_codes[type_name]


# ply header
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


# empty ply element
def empty_element_values(element):
    values = {}
    for prop in element.properties:
        if prop.count_type is None:
            values[prop.name] = np.zeros(0, dtype=prop.value_type)
        else:
            values[prop.name] = ply_list(np.zeros(0), np.zeros(0, dtype=prop.value_type))
    return values


# ply rows to arrays
def gathered_values(element, scalar_values, list_lengths, list_items):
    values = {}
    for prop in element.properties:
        if prop.count_type is None:
            values[prop.name] = np.asarray(scalar_values[prop.name]).astype(prop.value_type)
        else:
            values[prop.name] = ply_list(list_lengths[prop.name], np.asarray(list_items[prop.name]).astype(prop.value_type))
    return values


# empty row lists
def empty_collections(element):
    scalar_values = {prop.name: [] for prop in element.properties if prop.count_type is None}
    list_lengths = {prop.name: [] for prop in element.properties if prop.count_type is not None}
    list_items = {prop.name: [] for prop in element.properties if prop.count_type is not None}
    return scalar_values, list_lengths, list_items


# text ply element
def read_ascii_element(numbers, position, element):
    if element.count == 0 or not element.properties:
        return empty_element_values(element), position
    # first row layout
    layout = []
    row_width = 0
    for prop in element.properties:
        if prop.count_type is None:
            layout.append((prop, row_width, 0))
            row_width += 1
            continue
        if position + row_width >= len(numbers):
            raise ValueError(f"ply element {element.name} ends early")
        list_length = int(numbers[position + row_width])
        if list_length < 0:
            raise ValueError(f"ply element {element.name} has a negative list length")
        layout.append((prop, row_width, list_length))
        row_width += 1 + list_length
    # all rows at once
    block_end = position + element.count * row_width
    if block_end <= len(numbers):
        rows = numbers[position:block_end].reshape(element.count, row_width)
        if all(prop.count_type is None or (rows[:, column] == list_length).all() for prop, column, list_length in layout):
            values = {}
            for prop, column, list_length in layout:
                if prop.count_type is None:
                    values[prop.name] = rows[:, column].astype(prop.value_type)
                else:
                    items = rows[:, column + 1 : column + 1 + list_length].reshape(-1).astype(prop.value_type)
                    values[prop.name] = ply_list(np.full(element.count, list_length), items)
            return values, block_end
    # mixed rows
    return read_ascii_rows_one_by_one(numbers, position, element)


# text ply rows one by one
def read_ascii_rows_one_by_one(numbers, position, element):
    scalar_values, list_lengths, list_items = empty_collections(element)
    for row_number in range(element.count):
        for prop in element.properties:
            if position >= len(numbers):
                raise ValueError(f"ply element {element.name} ends early")
            if prop.count_type is None:
                scalar_values[prop.name].append(numbers[position])
                position += 1
                continue
            list_length = int(numbers[position])
            if list_length < 0 or position + 1 + list_length > len(numbers):
                raise ValueError(f"ply element {element.name} ends early")
            list_lengths[prop.name].append(list_length)
            list_items[prop.name].extend(numbers[position + 1 : position + 1 + list_length].tolist())
            position += 1 + list_length
    return gathered_values(element, scalar_values, list_lengths, list_items), position


# binary ply element
def read_binary_element(data, offset, element, byte_order):
    if element.count == 0 or not element.properties:
        return empty_element_values(element), offset
    # first row layout
    fields = []
    layout = []
    row_end = offset
    for index, prop in enumerate(element.properties):
        if prop.count_type is None:
            fields.append((f"value_{index}", byte_order + prop.value_type))
            layout.append((prop, index, 0))
            row_end += np.dtype(prop.value_type).itemsize
            continue
        length_size = np.dtype(prop.count_type).itemsize
        if row_end + length_size > len(data):
            raise ValueError(f"ply element {element.name} ends early")
        list_length = int(np.frombuffer(data, byte_order + prop.count_type, 1, row_end)[0])
        if list_length < 0:
            raise ValueError(f"ply element {element.name} has a negative list length")
        fields.append((f"length_{index}", byte_order + prop.count_type))
        fields.append((f"items_{index}", byte_order + prop.value_type, (list_length,)))
        layout.append((prop, index, list_length))
        row_end += length_size + list_length * np.dtype(prop.value_type).itemsize
    # all rows at once
    row_type = np.dtype(fields)
    block_end = offset + element.count * row_type.itemsize
    if block_end <= len(data):
        rows = np.frombuffer(data, row_type, element.count, offset)
        if all(prop.count_type is None or (rows[f"length_{index}"] == list_length).all() for prop, index, list_length in layout):
            values = {}
            for prop, index, list_length in layout:
                if prop.count_type is None:
                    values[prop.name] = rows[f"value_{index}"]
                else:
                    values[prop.name] = ply_list(np.full(element.count, list_length), rows[f"items_{index}"].reshape(-1))
            return values, block_end
    # mixed rows
    return read_binary_rows_one_by_one(data, offset, element, byte_order)


# binary ply rows one by one
def read_binary_rows_one_by_one(data, offset, element, byte_order):
    readers = []
    for prop in element.properties:
        head_type = prop.value_type if prop.count_type is None else prop.count_type
        readers.append((prop, struct.Struct(byte_order + struct_letters[head_type]), np.dtype(prop.value_type).itemsize))
    scalar_values, list_lengths, list_items = empty_collections(element)
    try:
        for row_number in range(element.count):
            for prop, head_reader, item_size in readers:
                head_value = head_reader.unpack_from(data, offset)[0]
                offset += head_reader.size
                if prop.count_type is None:
                    scalar_values[prop.name].append(head_value)
                    continue
                if head_value < 0:
                    raise ValueError(f"ply element {element.name} has a negative list length")
                items_format = f"{byte_order}{head_value}{struct_letters[prop.value_type]}"
                list_items[prop.name].extend(struct.unpack_from(items_format, data, offset))
                list_lengths[prop.name].append(head_value)
                offset += head_value * item_size
    except struct.error:
        raise ValueError(f"ply element {element.name} ends early") from None
    return gathered_values(element, scalar_values, list_lengths, list_items), offset


# ply vertex colors
def ply_vertex_colors(vertex):
    for names in ply_color_names:
        if all(name in vertex for name in names):
            channels = np.stack([vertex[name] for name in names], axis=1)
            if np.issubdtype(channels.dtype, np.integer):
                return channels / float(np.iinfo(channels.dtype.type).max)
            return np.clip(channels.astype(np.float64), 0.0, 1.0)
    return None


# ply texture coordinates
def ply_texture_coordinates(vertex, face, index_list):
    for u_name, v_name in ply_texture_names:
        if u_name in vertex and v_name in vertex:
            return np.stack([vertex[u_name], vertex[v_name]], axis=1), index_list.items
    corner_list = face.get("texcoord")
    if isinstance(corner_list, ply_list) and np.array_equal(corner_list.lengths, 2 * index_list.lengths):
        texture_table = np.asarray(corner_list.items, dtype=np.float64).reshape(-1, 2)
        return texture_table, np.arange(len(texture_table))
    return np.zeros((0, 2)), np.full(len(index_list.items), -1)


# ply reader
def read_ply_file(file_path):
    data = Path(file_path).read_bytes()
    file_format, elements, body_start = read_ply_header(data)
    if file_format != "ascii" and file_format not in ply_byte_orders:
        raise ValueError(f"unsupported ply format {file_format}")
    # text body as numbers
    numbers = None
    position = body_start
    if file_format == "ascii":
        numbers = np.array(data[body_start:].split(), dtype=np.float64)
        position = 0
    # elements
    tables = {}
    for element in elements:
        if numbers is not None:
            tables[element.name], position = read_ascii_element(numbers, position, element)
        else:
            tables[element.name], position = read_binary_element(data, position, element, ply_byte_orders[file_format])
        if "vertex" in tables and "face" in tables:
            break
    # vertices and faces
    vertex = tables.get("vertex", {})
    face = tables.get("face", {})
    if not all(name in vertex for name in ("x", "y", "z")):
        raise ValueError("ply file has no vertex positions")
    index_lists = [face[name] for name in ply_index_names if isinstance(face.get(name), ply_list)]
    if not index_lists:
        raise ValueError("ply file has no faces")
    index_list = index_lists[0]
    positions = np.stack([vertex["x"], vertex["y"], vertex["z"]], axis=1)
    texture_table, corner_textures = ply_texture_coordinates(vertex, face, index_list)
    return model_parts(positions, ply_vertex_colors(vertex), texture_table, index_list.lengths, index_list.items, corner_textures)


# polygon fan triangulation
def fan_triangle_corners(polygon_sizes):
    triangle_counts = np.maximum(polygon_sizes - 2, 0)
    polygon_starts = np.cumsum(polygon_sizes) - polygon_sizes
    polygon_of_triangle = np.repeat(np.arange(len(polygon_sizes)), triangle_counts)
    first_triangle_of_polygon = np.cumsum(triangle_counts) - triangle_counts
    fan_step = np.arange(len(polygon_of_triangle)) - first_triangle_of_polygon[polygon_of_triangle] + 1
    fan_center = polygon_starts[polygon_of_triangle]
    return np.stack([fan_center, fan_center + fan_step, fan_center + fan_step + 1], axis=1)


# model mesh
def build_model_mesh(parts):
    position_count = len(parts.positions)
    texture_count = len(parts.texture_table)
    # index checks
    if len(parts.corner_positions) != parts.polygon_sizes.sum():
        raise ValueError("face corner count does not match face sizes")
    if len(parts.corner_positions) and (parts.corner_positions.min() < 0 or parts.corner_positions.max() >= position_count):
        raise ValueError("a face uses a vertex that does not exist")
    if len(parts.corner_textures) and (parts.corner_textures.min() < -1 or parts.corner_textures.max() >= texture_count):
        raise ValueError("a face uses a texture coordinate that does not exist")
    # triangles
    triangle_corners = fan_triangle_corners(parts.polygon_sizes)
    if len(triangle_corners) == 0:
        raise ValueError("the model has no faces")
    triangle_positions = parts.corner_positions[triangle_corners]
    triangle_textures = parts.corner_textures[triangle_corners]
    # one vertex per position and texture pair
    corner_keys = triangle_positions.reshape(-1) * (texture_count + 1) + triangle_textures.reshape(-1) + 1
    unique_keys, first_corner, vertex_of_corner = np.unique(corner_keys, return_index=True, return_inverse=True)
    vertex_position_index = triangle_positions.reshape(-1)[first_corner]
    vertex_texture_index = triangle_textures.reshape(-1)[first_corner]
    # center and scale
    used_positions = parts.positions[vertex_position_index]
    if not np.isfinite(used_positions).all():
        raise ValueError("the model has vertex positions that are not finite")
    lowest = used_positions.min(axis=0)
    highest = used_positions.max(axis=0)
    largest_extent = max(float((highest - lowest).max()), 1e-12)
    scaled_positions = (parts.positions - (lowest + highest) / 2.0) * (2.0 / largest_extent)
    # normals
    position_normals = vertex_normals_from_triangles(scaled_positions, triangle_positions)
    vertex_positions = scaled_positions[vertex_position_index]
    # texture coordinates
    texture_coordinates = spherical_texture_coordinates(vertex_positions)
    has_texture = vertex_texture_index >= 0
    texture_coordinates[has_texture] = parts.texture_table[vertex_texture_index[has_texture]]
    # colors
    colors = None
    if parts.colors is not None:
        colors = parts.colors[vertex_position_index]
    return mesh_data(vertex_positions, position_normals[vertex_position_index], texture_coordinates, vertex_of_corner, colors)


# readers by file extension
model_readers = {".obj": read_obj_file, ".ply": read_ply_file}


# model loader
def load_model_file(file_path):
    suffix = Path(file_path).suffix.lower()
    if suffix not in model_readers:
        raise ValueError(f"unsupported model format {suffix or 'with no extension'}")
    return build_model_mesh(model_readers[suffix](file_path))
