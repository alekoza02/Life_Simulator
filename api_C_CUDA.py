import numpy as np
from ctypes import CDLL, c_float, POINTER, c_int32, c_int, c_char_p, create_string_buffer
import os

class PhysicsApi:
    def __init__(self) -> None:
        self.load_library()

    def load_library(self):
        self.path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "physics_api.dll")
        self.lib = CDLL(self.path)

        self.lib.cuda_device_info.argtypes = [c_char_p, c_int]
        self.lib.cuda_device_info.restype = c_int

        self.lib.simulation_step.argtypes = [c_int32]
        self.lib.simulation_step.restype = None

        self.lib.allocate_simulation_arrays.argtypes = [c_int32, c_int32]
        self.lib.allocate_simulation_arrays.restype = None

        self.lib.initalize_simulation_params.argtypes = [POINTER(c_float), POINTER(c_float), POINTER(c_int32), c_float, c_float, c_float, POINTER(c_float)]
        self.lib.initalize_simulation_params.restype = None

        self.lib.set_force_matrix.argtypes = [POINTER(c_float)]
        self.lib.set_force_matrix.restype = None

        self.lib.get_positions_array.argtypes = None
        self.lib.get_positions_array.restype = POINTER(c_float)

        self.lib.free_simulation_arrays.argtypes = None
        self.lib.free_simulation_arrays.restype = None
        
    def gpu_info(self) -> None:
        buf = create_string_buffer(256)
        n = self.lib.cuda_device_info(buf, len(buf))
        print(f"CUDA devices: {n}, first: {buf.value.decode()}")    

    def allocate_simulation_arrays(self, N_particles, N_factions) -> None:
        self.lib.allocate_simulation_arrays(N_particles, N_factions)

    def initalize_simulation_params(self, positions, speeds, factions, max_radius, min_radius, fundamental_force, force_matrix) -> None:
        pos = positions.ctypes.data_as(POINTER(c_float))
        spe = speeds.ctypes.data_as(POINTER(c_float))
        fac_int32 = np.ascontiguousarray(factions, dtype=np.int32)  # keep a reference during the call
        fac = fac_int32.ctypes.data_as(POINTER(c_int32))
        force_matx = force_matrix.ctypes.data_as(POINTER(c_float))
        max_r = c_float(max_radius)
        min_r = c_float(min_radius)
        fund_force = c_float(fundamental_force)
        self.lib.initalize_simulation_params(pos, spe, fac, max_r, min_r, fund_force, force_matx)

    def set_force_matrix(self, force_matrix) -> None:
        self.lib.set_force_matrix(force_matrix.ctypes.data_as(POINTER(c_float)))

    def get_positions_array(self, n_particles):
        positions = np.ctypeslib.as_array(self.lib.get_positions_array(), (n_particles, 2)) 
        return positions
        
    def free_simulation_arrays(self) -> None:
        self.lib.free_simulation_arrays()

    def simulation_step(self, dt_ms):
        c_dt_ms = c_int32(dt_ms)
        self.lib.simulation_step(c_dt_ms)

if __name__ == "__main__":
    api = PhysicsApi()
    api.gpu_info()