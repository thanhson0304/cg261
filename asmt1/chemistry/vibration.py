import numpy as np

bond_stiffness = 1.0
angle_stiffness = 0.1
difference_step = 1e-4


def angle_between(first_vector, second_vector):
    return float(np.arctan2(np.linalg.norm(np.cross(first_vector, second_vector)), np.dot(first_vector, second_vector)))


def angle_triples(atom_count, bonds):
    neighbors = [[] for _ in range(atom_count)]
    for first, second, _ in bonds:
        neighbors[first].append(second)
        neighbors[second].append(first)
    triples = []
    for center in range(atom_count):
        for first_position in range(len(neighbors[center])):
            for second_position in range(first_position + 1, len(neighbors[center])):
                triples.append((neighbors[center][first_position], center, neighbors[center][second_position]))
    return triples


class valence_force_field:
    def __init__(self, positions, bonds):
        self.bond_terms = []
        for first, second, order in bonds:
            rest_length = float(np.linalg.norm(positions[first] - positions[second]))
            self.bond_terms.append((first, second, bond_stiffness * order, rest_length))
        self.angle_terms = []
        for first, center, second in angle_triples(len(positions), bonds):
            rest_angle = angle_between(positions[first] - positions[center], positions[second] - positions[center])
            self.angle_terms.append((first, center, second, rest_angle))

    def bond_stretches(self, positions):
        return np.array([np.linalg.norm(positions[first] - positions[second]) - rest_length for first, second, _, rest_length in self.bond_terms])

    def angle_bends(self, positions):
        bends = []
        for first, center, second, rest_angle in self.angle_terms:
            bends.append(angle_between(positions[first] - positions[center], positions[second] - positions[center]) - rest_angle)
        return np.array(bends)

    def energy(self, positions):
        stiffnesses = np.array([stiffness for _, _, stiffness, _ in self.bond_terms])
        stretches = self.bond_stretches(positions)
        bends = self.angle_bends(positions)
        return 0.5 * float(np.sum(stiffnesses * stretches * stretches)) + 0.5 * angle_stiffness * float(np.sum(bends * bends))


def energy_hessian(field, positions):
    coordinates = positions.reshape(-1).astype(np.float64)
    size = len(coordinates)
    step = difference_step

    def shifted_energy(first_index, first_shift, second_index, second_shift):
        shifted = coordinates.copy()
        shifted[first_index] += first_shift
        shifted[second_index] += second_shift
        return field.energy(shifted.reshape(-1, 3))

    center_energy = field.energy(positions)
    hessian = np.zeros((size, size))
    for row in range(size):
        plus_energy = shifted_energy(row, step, row, 0.0)
        minus_energy = shifted_energy(row, -step, row, 0.0)
        hessian[row, row] = (plus_energy - 2.0 * center_energy + minus_energy) / (step * step)
        for column in range(row + 1, size):
            value = (
                shifted_energy(row, step, column, step)
                - shifted_energy(row, step, column, -step)
                - shifted_energy(row, -step, column, step)
                + shifted_energy(row, -step, column, -step)
            ) / (4.0 * step * step)
            hessian[row, column] = value
            hessian[column, row] = value
    return hessian


class vibration_mode:
    def __init__(self, eigenvalue, displacements, label):
        self.eigenvalue = eigenvalue
        self.displacements = displacements
        self.label = label
        self.relative_frequency = 1.0


def describe_mode(field, positions, displacements):
    moved_positions = positions + 1e-3 * displacements
    stretches = field.bond_stretches(moved_positions)
    bends = field.angle_bends(moved_positions)
    stiffnesses = np.array([stiffness for _, _, stiffness, _ in field.bond_terms])
    stretch_energy = float(np.sum(stiffnesses * stretches * stretches))
    bend_energy = angle_stiffness * float(np.sum(bends * bends))
    if bend_energy > stretch_energy:
        return "bend"
    significant_stretches = stretches[np.abs(stretches) > 0.01 * np.abs(stretches).max()]
    if np.all(significant_stretches > 0.0) or np.all(significant_stretches < 0.0):
        return "symmetric stretch"
    return "asymmetric stretch"


def normal_modes(positions, masses, bonds):
    positions = np.asarray(positions, dtype=np.float64)
    if len(positions) < 2 or len(bonds) == 0:
        return []
    field = valence_force_field(positions, bonds)
    hessian = energy_hessian(field, positions)
    mass_scale = np.repeat(1.0 / np.sqrt(np.asarray(masses, dtype=np.float64)), 3)
    weighted_hessian = hessian * np.outer(mass_scale, mass_scale)
    eigenvalues, eigenvectors = np.linalg.eigh(weighted_hessian)
    threshold = eigenvalues.max() * 1e-6
    modes = []
    for index in range(len(eigenvalues)):
        if eigenvalues[index] <= threshold:
            continue
        displacements = (eigenvectors[:, index] * mass_scale).reshape(-1, 3)
        displacements = displacements / np.linalg.norm(displacements, axis=1).max()
        modes.append(vibration_mode(float(eigenvalues[index]), displacements, describe_mode(field, positions, displacements)))
    if modes:
        highest_eigenvalue = max(mode.eigenvalue for mode in modes)
        for mode in modes:
            mode.relative_frequency = float(np.sqrt(mode.eigenvalue / highest_eigenvalue))
    return modes
