import ast

import numpy as np

from shapes.mesh_data import grid_triangle_indices, mesh_data, vertex_normals_from_triangles

# allowed functions
formula_functions = {
    "sin": np.sin, "cos": np.cos, "tan": np.tan,
    "asin": np.arcsin, "acos": np.arccos, "atan": np.arctan, "atan2": np.arctan2,
    "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh,
    "exp": np.exp, "log": np.log, "log10": np.log10, "sqrt": np.sqrt,
    "abs": np.abs, "floor": np.floor, "ceil": np.ceil, "sign": np.sign,
    "min": np.minimum, "max": np.maximum,
}
# allowed constants
formula_constants = {"pi": np.pi, "e": np.e}
# allowed syntax
allowed_node_types = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name, ast.Load, ast.Constant,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod, ast.USub, ast.UAdd,
)


# formula safety check
def check_formula(formula_text):
    try:
        tree = ast.parse(formula_text.replace("^", "**"), mode="eval")
    except SyntaxError:
        raise ValueError("formula syntax error")
    for node in ast.walk(tree):
        if not isinstance(node, allowed_node_types):
            raise ValueError(f"not allowed in formula: {type(node).__name__.lower()}")
        if isinstance(node, ast.Name) and node.id not in formula_functions and node.id not in formula_constants and node.id not in ("x", "y"):
            raise ValueError(f"unknown name: {node.id}")
        if isinstance(node, ast.Call) and not (isinstance(node.func, ast.Name) and node.func.id in formula_functions):
            raise ValueError("only the listed functions can be called")
        if isinstance(node, ast.Constant) and (isinstance(node.value, bool) or not isinstance(node.value, (int, float))):
            raise ValueError("only numbers are allowed as constants")
    return compile(tree, "formula", "eval")


# formula evaluation on the grid
def evaluate_formula(compiled_formula, x_grid, y_grid):
    namespace = {"__builtins__": {}, "x": x_grid, "y": y_grid}
    namespace.update(formula_functions)
    namespace.update(formula_constants)
    with np.errstate(all="ignore"):
        result = eval(compiled_formula, namespace)
    return np.array(np.broadcast_to(np.asarray(result, dtype=np.float64), x_grid.shape))


# surface z = f(x, y)
def make_surface(formula_text, x_minimum, x_maximum, y_minimum, y_maximum, resolution):
    if x_maximum <= x_minimum or y_maximum <= y_minimum:
        raise ValueError("each range needs minimum < maximum")
    compiled_formula = check_formula(formula_text)
    # x y grid
    x_values = np.linspace(x_minimum, x_maximum, resolution + 1)
    y_values = np.linspace(y_minimum, y_maximum, resolution + 1)
    x_grid, y_grid = np.meshgrid(x_values, y_values, indexing="xy")
    # z values
    z_grid = evaluate_formula(compiled_formula, x_grid, y_grid)
    finite = np.isfinite(z_grid)
    if not finite.any():
        raise ValueError("formula has no finite values in this range")
    z_grid[~finite] = z_grid[finite].min()
    # positions with z as height
    positions = np.stack([x_grid, z_grid, -y_grid], axis=-1).reshape(-1, 3)
    # texture coordinates
    texture_u = (x_grid - x_minimum) / (x_maximum - x_minimum)
    texture_v = (y_grid - y_minimum) / (y_maximum - y_minimum)
    texture_coordinates = np.stack([texture_u, texture_v], axis=-1).reshape(-1, 2)
    # grid triangles without bad points
    triangles = grid_triangle_indices(resolution, resolution)
    kept_triangles = triangles[finite.reshape(-1)[triangles].all(axis=1)]
    # normals
    normals = vertex_normals_from_triangles(positions, kept_triangles)
    return mesh_data(positions, normals, texture_coordinates, kept_triangles)
