import numpy as np
from copy import deepcopy

class Particles:
    def __init__(self, n_particles, n_factions, use_gpu=True) -> None:
        self.n_particles = n_particles
        self.n_factions = n_factions

        self.positions = np.random.rand(n_particles * 2).reshape(n_particles, 2).astype(np.float32)
        self.factions = np.random.randint(0, n_factions, n_particles)
        self.speeds = np.zeros((n_particles, 2), dtype=np.float32)

        self.FLAG_render_info_update = True
        self.render_info = []

        self.generate_force_matrix(n_factions)
        self.MIN_RAD = 0.05 # 5%
        self.MAX_RAD = 0.10 # 10%
        self.FUNDAMENTAL_REPULSION_FORCE = -0.01

        if use_gpu:
            try:
                from api_C_CUDA import PhysicsApi
                self.api = PhysicsApi()
                self.api.gpu_info()
                self.HAS_GPU_ENABLED = True
            except Exception as e:
                print(f"ERROR LOADING GPU LIBRARY: {e}")
                self.HAS_GPU_ENABLED = False

            
    def generate_force_matrix(self, n_factions):
        self.FORCE_MATRIX = np.random.rand(n_factions * n_factions)
        self.FORCE_MATRIX *= 2
        self.FORCE_MATRIX -= 1
        self.FORCE_MATRIX /= 100
        self.FORCE_MATRIX = self.FORCE_MATRIX.reshape(n_factions, n_factions)
        return self.FORCE_MATRIX

    def set_n_particles(self, n):
        self.n_particles = n

    def set_n_factions(self, n):
        self.n_factions = n

    def get_n_particles(self):
        return self.n_particles

    def get_n_factions(self):
        return self.n_factions

    def get_positions(self, n_particles):
        if self.HAS_GPU_ENABLED:
            return self.api.get_positions_array(n_particles)
        else:
            return self.positions

    def get_factions(self): 
        return self.factions
        
    def get_speeds(self): 
        return self.speeds

    def set_scene_info(self, W, H):
        self.width = W
        self.height = H

    def get_scene_info(self):
        return (self.width, self.height)

    def get_render_info(self):
        if self.FLAG_render_info_update:
            self.FLAG_render_info_update = not self.FLAG_render_info_update

            w, h = self.get_scene_info()

            M = 6
            
            pixel_positions = deepcopy(self.get_positions(self.n_particles))
            pixel_positions[:, 0] *= w
            pixel_positions[:, 0] += 0
            pixel_positions[:, 1] *= (M - 1) * h / M
            pixel_positions[:, 1] += 0
            pixel_positions = pixel_positions.astype(np.int32)
            
            factions = self.get_factions()
            
            self.render_info = np.empty((self.get_n_particles(), 3), dtype=np.int32)
            self.render_info[:, :2] = pixel_positions
            self.render_info[:, 2] = factions
            
        return self.render_info

    def map_distance_to_force_normalized(self, distances):
        """Returns (repulsion, triangle). Repulsion ignores the force matrix; the triangle is scaled by it."""
        repulsion = np.zeros_like(distances)
        triangle = np.zeros_like(distances)
        mid = (self.MAX_RAD + self.MIN_RAD) / 2

        mask1 = distances < self.MIN_RAD
        repulsion[mask1] = self.FUNDAMENTAL_REPULSION_FORCE * (1 - distances[mask1] / self.MIN_RAD)

        mask2 = (distances >= self.MIN_RAD) & (distances < mid)
        triangle[mask2] = (distances[mask2] - self.MIN_RAD) / (mid - self.MIN_RAD)

        mask3 = (distances >= mid) & (distances < self.MAX_RAD)
        triangle[mask3] = 1 - (distances[mask3] - mid) / (self.MAX_RAD - mid)

        return repulsion, triangle

    NEIGHBOR_OFFSETS = np.array([(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)])  # own cell + 8 neighbours

    def compute_accelerations(self):
        """Sum of the forces on each particle, only looking at the 3x3 cells around it.

        The world is a torus: the right edge touches the left edge and the top touches the bottom.
        The grid has grid_size x grid_size square cells, each at least MAX_RAD wide, so every particle
        closer than MAX_RAD is in the particle's own cell or one of the 8 adjacent ones (wrapping around).
        """

        # Claude evil optimization. Lines 135-138 are pure chaos :/
        
        n = self.n_particles
        grid_size = int(1.0 / self.MAX_RAD)             # round DOWN: cells (1 / grid_size) stay >= MAX_RAD
        if grid_size < 3:
            raise ValueError("MAX_RAD must be <= 1/3 of the world, otherwise the 3x3 neighbourhood overlaps itself")

        # 1. Assign each particle to a cell and sort the particles by cell
        cells = np.floor(self.positions * grid_size).astype(np.int64)
        np.clip(cells, 0, grid_size - 1, out=cells)     # safety net for position == 1.0
        cell_id = cells[:, 0] * grid_size + cells[:, 1]

        order = np.argsort(cell_id, kind="stable")
        sorted_positions = self.positions[order]
        sorted_factions = self.factions[order]
        sorted_cells = cells[order]

        # 2. For every cell: where its particles start in the sorted array, and how many there are
        cell_counts = np.bincount(cell_id, minlength=grid_size * grid_size)
        cell_starts = np.cumsum(cell_counts) - cell_counts

        # 3. The 9 cells to inspect for each particle; indices wrap around to the opposite side of the world
        neighbor_cells = (sorted_cells[:, None, :] + self.NEIGHBOR_OFFSETS[None, :, :]) % grid_size   # (n, 9, 2)
        neighbor_ids = neighbor_cells[..., 0] * grid_size + neighbor_cells[..., 1]                    # (n, 9)
        candidates_per_cell = cell_counts[neighbor_ids].ravel()                                       # (n * 9,)
        first_candidate = cell_starts[neighbor_ids].ravel()                                           # (n * 9,)

        # 4. Expand into a flat list of (i, j) candidate pairs
        total_pairs = candidates_per_cell.sum()
        i_idx = np.repeat(np.repeat(np.arange(n), 9), candidates_per_cell)
        pair_offsets = np.arange(total_pairs) - np.repeat(np.cumsum(candidates_per_cell) - candidates_per_cell, candidates_per_cell)
        j_idx = np.repeat(first_candidate, candidates_per_cell) + pair_offsets

        # 5. Keep only the pairs that are actually in range (and not a particle with itself)
        directions = sorted_positions[j_idx] - sorted_positions[i_idx]
        directions -= np.rint(directions)               # shortest way, possibly through a wall (world size = 1)
        distances = np.linalg.norm(directions, axis=1)
        in_range = (distances > 0) & (distances < self.MAX_RAD)
        i_idx, j_idx = i_idx[in_range], j_idx[in_range]
        directions, distances = directions[in_range], distances[in_range]

        # 6. Force of each pair: matrix only scales the triangle, repulsion ignores it
        repulsion, triangle = self.map_distance_to_force_normalized(distances)
        pair_matrix = self.FORCE_MATRIX[sorted_factions[i_idx], sorted_factions[j_idx]]
        magnitude = (pair_matrix * triangle + repulsion) / distances    # divide by distance = normalise direction

        # 7. Add up the forces on each particle i, then undo the sorting
        sorted_acceleration = np.stack([
            np.bincount(i_idx, weights=directions[:, 0] * magnitude, minlength=n),
            np.bincount(i_idx, weights=directions[:, 1] * magnitude, minlength=n),
        ], axis=1)
        acceleration = np.empty_like(sorted_acceleration)
        acceleration[order] = sorted_acceleration
        return acceleration

    def simulation_step(self, dt_ms):
        dt_s = dt_ms / 1000.0
        new_positions = self.positions.copy()
        new_speeds = self.speeds.copy()

        new_speeds += self.compute_accelerations() * dt_s

        new_speeds *= 0.95
        new_positions += new_speeds * dt_s

        # loop boundary
        np.mod(new_positions, 1.0, out=new_positions)

        self.speeds = new_speeds
        self.positions = new_positions
        self.FLAG_render_info_update = True

    def simulation_step_GPU(self, dt_ms):
        if self.HAS_GPU_ENABLED:
            self.api.simulation_step(dt_ms)
            self.FLAG_render_info_update = True