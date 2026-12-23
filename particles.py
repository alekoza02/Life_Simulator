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
            except Exception as e:
                print(f"ERROR LOADING GPU LIBRARY: {e}")
                import sys
                sys.exit()

            
    def generate_force_matrix(self, n_factions):
        self.FORCE_MATRIX = np.random.rand(n_factions * n_factions)
        self.FORCE_MATRIX *= 2
        self.FORCE_MATRIX -= 1
        self.FORCE_MATRIX /= 100
        self.FORCE_MATRIX = self.FORCE_MATRIX.reshape(n_factions, n_factions)
        self.FORCE_MATRIX = self.FORCE_MATRIX.astype(np.float32)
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
        return self.api.get_positions_array(n_particles)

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

    def simulation_step(self, dt_ms):
        self.api.simulation_step(dt_ms)
        self.FLAG_render_info_update = True