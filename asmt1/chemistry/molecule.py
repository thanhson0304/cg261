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


def load_molecule(file_path):
    data = json.loads(Path(file_path).read_text())
    atom_symbols = [atom["element"] for atom in data["atoms"]]
    atom_positions = [atom["position"] for atom in data["atoms"]]
    return molecule_model(data["name"], atom_symbols, atom_positions, data["bonds"])


def preset_files():
    return sorted(molecules_folder.glob("*.json"))


def center_of_mass(molecule, elements):
    positions = np.asarray(molecule.atom_positions, dtype=np.float64)
    masses = np.array([elements.atomic_weight(symbol) for symbol in molecule.atom_symbols])
    return (positions * masses[:, None]).sum(axis=0) / masses.sum()
