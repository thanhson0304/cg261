import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

project_folder = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_folder))

from scene.random_source import texture_random

textures_folder = project_folder / "assets" / "textures"
detail_size = 256
surface_size = 512


def rescale(values, low, high):
    span = max(float(values.max() - values.min()), 1e-12)
    return low + (high - low) * (values - values.min()) / span


def gray_image(luma):
    return np.repeat(luma[:, :, None], 3, axis=2)


def periodic_noise(size, cells_y, cells_x, random_generator):
    lattice = random_generator.random((cells_y, cells_x))
    y_positions = np.arange(size) * cells_y / size
    x_positions = np.arange(size) * cells_x / size
    y_low = np.floor(y_positions).astype(np.int64)
    x_low = np.floor(x_positions).astype(np.int64)
    y_fraction = y_positions - y_low
    x_fraction = x_positions - x_low
    y_blend = y_fraction * y_fraction * (3.0 - 2.0 * y_fraction)
    x_blend = x_fraction * x_fraction * (3.0 - 2.0 * x_fraction)
    y_high = (y_low + 1) % cells_y
    x_high = (x_low + 1) % cells_x
    y_low = y_low % cells_y
    x_low = x_low % cells_x
    top = lattice[np.ix_(y_low, x_low)] * (1.0 - x_blend) + lattice[np.ix_(y_low, x_high)] * x_blend
    bottom = lattice[np.ix_(y_high, x_low)] * (1.0 - x_blend) + lattice[np.ix_(y_high, x_high)] * x_blend
    return top * (1.0 - y_blend)[:, None] + bottom * y_blend[:, None]


def fractal_noise(size, cells_y, cells_x, octave_count, random_generator):
    total = np.zeros((size, size))
    amplitude = 1.0
    amplitude_sum = 0.0
    for octave in range(octave_count):
        total += amplitude * periodic_noise(size, cells_y * 2 ** octave, cells_x * 2 ** octave, random_generator)
        amplitude_sum += amplitude
        amplitude *= 0.5
    return total / amplitude_sum


def wood_luma(size, random_generator):
    warp = fractal_noise(size, 2, 2, 3, random_generator)
    streaks = periodic_noise(size, size // 4, 3, random_generator)
    rows = np.arange(size)[:, None] / size
    rings = 0.5 + 0.5 * np.sin(2.0 * np.pi * (7.0 * rows + 2.0 * warp))
    return rescale(0.6 * rings + 0.4 * streaks, 0.70, 1.0)


def detail_wood(random_generator):
    return gray_image(wood_luma(detail_size, random_generator))


def detail_fabric(random_generator):
    thread_count = 16
    rows, columns = np.mgrid[0:detail_size, 0:detail_size] / detail_size * thread_count
    horizontal_over = (np.floor(rows) + np.floor(columns)) % 2 == 0
    horizontal_shade = np.sin(np.pi * (rows - np.floor(rows)))
    vertical_shade = np.sin(np.pi * (columns - np.floor(columns)))
    shade = np.where(horizontal_over, horizontal_shade, vertical_shade)
    fibers = periodic_noise(detail_size, 128, 128, random_generator)
    return gray_image(rescale(0.75 * shade + 0.25 * fibers, 0.55, 1.0))


def detail_metal(random_generator):
    streaks = periodic_noise(detail_size, detail_size // 2, 4, random_generator)
    broad = fractal_noise(detail_size, 3, 3, 3, random_generator)
    return gray_image(rescale(0.8 * streaks + 0.2 * broad, 0.80, 1.0))


def detail_speckle(random_generator):
    return gray_image(rescale(fractal_noise(detail_size, 8, 8, 4, random_generator), 0.6, 1.0))


def floor_planks(random_generator):
    size = surface_size
    row_count = 8
    row_height = size // row_count
    plank_length = size // 2
    seam_width = 3
    grain_source = wood_luma(size, random_generator)
    base_color = np.array([0.66, 0.47, 0.30])
    image = np.zeros((size, size, 3))
    for row in range(row_count):
        offset = int(random_generator.integers(0, plank_length))
        rows = slice(row * row_height, (row + 1) * row_height)
        for plank in range(2):
            x_start = (offset + plank * plank_length) % size
            columns = (np.arange(plank_length) + x_start) % size
            tone = base_color * random_generator.uniform(0.80, 1.15) + random_generator.uniform(-0.03, 0.03, 3)
            grain = np.roll(grain_source, (int(random_generator.integers(0, size)), int(random_generator.integers(0, size))), axis=(0, 1))
            image[rows, columns] = tone * grain[rows][:, columns][..., None]
            image[rows, columns[:seam_width]] *= 0.4
        image[row * row_height : row * row_height + seam_width, :] *= 0.45
    return image


def floor_tiles(random_generator):
    size = surface_size
    tile_count = 4
    tile_size = size // tile_count
    grout_width = 6
    base_color = np.array([0.80, 0.78, 0.74])
    surface_noise = fractal_noise(size, 16, 16, 3, random_generator)
    image = np.zeros((size, size, 3))
    for row in range(tile_count):
        for column in range(tile_count):
            rows = slice(row * tile_size, (row + 1) * tile_size)
            columns = slice(column * tile_size, (column + 1) * tile_size)
            tone = base_color * random_generator.uniform(0.90, 1.06)
            image[rows, columns] = tone * (0.94 + 0.12 * surface_noise[rows, columns])[..., None]
    y_in_tile = np.arange(size)[:, None] % tile_size
    x_in_tile = np.arange(size)[None, :] % tile_size
    grout = (y_in_tile < grout_width) | (x_in_tile < grout_width)
    image[grout] = np.array([0.46, 0.45, 0.43])
    return image


def floor_concrete(random_generator):
    size = surface_size
    broad = rescale(fractal_noise(size, 4, 4, 5, random_generator), 0.0, 1.0)
    speckle = periodic_noise(size, size // 2, size // 2, random_generator)
    luma = 0.52 + 0.22 * broad + 0.10 * (speckle - 0.5)
    return luma[..., None] * np.array([1.0, 1.0, 1.03])


def floor_checker(random_generator):
    size = surface_size
    square_count = 8
    cell = size // square_count
    parity = (np.arange(size)[:, None] // cell + np.arange(size)[None, :] // cell) % 2
    light_color = np.array([0.84, 0.82, 0.78])
    dark_color = np.array([0.46, 0.49, 0.54])
    base = np.where(parity[..., None] == 0, light_color, dark_color)
    veins = 0.9 + 0.2 * fractal_noise(size, 6, 6, 4, random_generator)
    return base * veins[..., None]


def wall_plaster(random_generator):
    size = surface_size
    soft = fractal_noise(size, 3, 3, 4, random_generator)
    speckle = periodic_noise(size, size // 2, size // 2, random_generator)
    base_color = np.array([0.88, 0.85, 0.80])
    return base_color * (0.94 + 0.08 * soft + 0.03 * speckle)[..., None]


def wall_brick(random_generator):
    size = surface_size
    row_count = 8
    row_height = size // row_count
    brick_length = size // 4
    mortar_width = 6
    surface_noise = fractal_noise(size, 32, 32, 3, random_generator)
    mortar_color = np.array([0.74, 0.72, 0.68])
    brick_color = np.array([0.60, 0.28, 0.20])
    image = mortar_color * (0.95 + 0.1 * surface_noise)[..., None]
    for row in range(row_count):
        offset = (row % 2) * (brick_length // 2)
        rows = slice(row * row_height + mortar_width // 2, (row + 1) * row_height - mortar_width // 2)
        for brick in range(4):
            x_start = (offset + brick * brick_length) % size
            columns = (np.arange(mortar_width // 2, brick_length - mortar_width // 2) + x_start) % size
            tone = brick_color * random_generator.uniform(0.80, 1.20) + random_generator.uniform(-0.03, 0.03, 3)
            image[rows, columns] = tone * (0.88 + 0.24 * surface_noise[rows][:, columns])[..., None]
    return image


def wall_panels(random_generator):
    size = surface_size
    panel_count = 8
    panel_width = size // panel_count
    groove_width = 6
    grain_source = wood_luma(size, random_generator).T
    base_color = np.array([0.68, 0.54, 0.40])
    image = np.zeros((size, size, 3))
    for panel in range(panel_count):
        columns = slice(panel * panel_width, (panel + 1) * panel_width)
        tone = base_color * random_generator.uniform(0.85, 1.10)
        grain = np.roll(grain_source, int(random_generator.integers(0, size)), axis=0)
        image[:, columns] = tone * grain[:, columns][..., None]
        image[:, panel * panel_width : panel * panel_width + groove_width] *= 0.35
    return image


def wall_stripes(random_generator):
    size = surface_size
    pair_count = 8
    wave = np.sin(2.0 * np.pi * pair_count * np.arange(size)[None, :] / size)
    blend = np.clip(wave * 3.0 + 0.5, 0.0, 1.0) * np.ones((size, 1))
    color_a = np.array([0.88, 0.86, 0.80])
    color_b = np.array([0.64, 0.73, 0.79])
    base = color_a * (1.0 - blend[..., None]) + color_b * blend[..., None]
    soft = fractal_noise(size, 4, 4, 3, random_generator)
    return base * (0.96 + 0.06 * soft)[..., None]


texture_recipes = [
    ("detail_wood", "detail", 1.0, detail_wood),
    ("detail_fabric", "detail", 1.2, detail_fabric),
    ("detail_metal", "detail", 0.8, detail_metal),
    ("detail_speckle", "detail", 0.9, detail_speckle),
    ("floor_planks", "floor", 4.0, floor_planks),
    ("floor_tiles", "floor", 4.0, floor_tiles),
    ("floor_concrete", "floor", 6.0, floor_concrete),
    ("floor_checker", "floor", 8.0, floor_checker),
    ("wall_plaster", "wall", 6.0, wall_plaster),
    ("wall_brick", "wall", 2.4, wall_brick),
    ("wall_panels", "wall", 5.0, wall_panels),
    ("wall_stripes", "wall", 4.0, wall_stripes),
]


def main():
    textures_folder.mkdir(parents=True, exist_ok=True)
    records = []
    for name, kind, tile_size, recipe in texture_recipes:
        image = recipe(texture_random(name))
        pixels = (np.clip(image, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        Image.fromarray(pixels, mode="RGB").save(textures_folder / f"{name}.png")
        records.append({"name": name, "file": f"{name}.png", "kind": kind, "tile_size": tile_size})
    (textures_folder / "catalog.json").write_text(json.dumps({"textures": records}, indent=2) + "\n")
    print(f"wrote {len(records)} textures")


if __name__ == "__main__":
    main()
