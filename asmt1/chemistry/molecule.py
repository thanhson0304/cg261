import json
from pathlib import Path

import numpy as np

molecules_folder = Path(__file__).resolve().parents[1] / "assets" / "molecules"


class molecule_model:
    def __init__(self, name, atom_symbols, atom_positions, bonds):
        self.name = name
        self.atom_symbols = list(atom_symbols)
        self.atom_positions = [[float(value) for value in position] for position in atom_positions]
        self.bonds = [[int(first), int(second), int(order)] for first, second, order in bonds]

    def remove_atom(self, atom_index):
        del self.atom_symbols[atom_index]
        del self.atom_positions[atom_index]
        kept_bonds = []
        for first, second, order in self.bonds:
            if first == atom_index or second == atom_index:
                continue
            new_first = first - 1 if first > atom_index else first
            new_second = second - 1 if second > atom_index else second
            kept_bonds.append([new_first, new_second, order])
        self.bonds = kept_bonds


def load_molecule(file_path):
    data = json.loads(Path(file_path).read_text())
    atom_symbols = [atom["element"] for atom in data["atoms"]]
    atom_positions = [atom["position"] for atom in data["atoms"]]
    return molecule_model(data["name"], atom_symbols, atom_positions, data["bonds"])


def save_molecule(molecule, file_path):
    data = {
        "name": molecule.name,
        "atoms": [{"element": symbol, "position": position} for symbol, position in zip(molecule.atom_symbols, molecule.atom_positions)],
        "bonds": molecule.bonds,
    }
    Path(file_path).write_text(json.dumps(data, indent=1))


def preset_files():
    return sorted(molecules_folder.glob("*.json"))


def detect_bonds(molecule, elements, tolerance_factor):
    positions = np.asarray(molecule.atom_positions, dtype=np.float64)
    bonds = []
    for first in range(len(positions)):
        for second in range(first + 1, len(positions)):
            distance = np.linalg.norm(positions[first] - positions[second])
            radius_sum = elements.covalent_radius(molecule.atom_symbols[first]) + elements.covalent_radius(molecule.atom_symbols[second])
            if distance <= radius_sum * tolerance_factor:
                bonds.append([first, second, 1])
    return bonds


def center_of_mass(molecule, elements):
    positions = np.asarray(molecule.atom_positions, dtype=np.float64)
    masses = np.array([elements.atomic_weight(symbol) for symbol in molecule.atom_symbols])
    return (positions * masses[:, None]).sum(axis=0) / masses.sum()
