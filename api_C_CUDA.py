import numpy as np
import ctypes
import os

class PhysicsApi:
    def __init__(self) -> None:
        self.load_library()

    def load_library(self):
        self.path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "physics_api.dll")
        self.lib = ctypes.CDLL(self.path)

        self.lib.cuda_device_info.argtypes = [ctypes.c_char_p, ctypes.c_int]
        self.lib.cuda_device_info.restype = ctypes.c_int

        self.lib.simulation_step.argtypes = [ctypes.c_int32]
        self.lib.simulation_step.restype = None

        self.lib.allocate_simulation_arrays.argtypes = [ctypes.c_int32, ctypes.c_int32]
        self.lib.allocate_simulation_arrays.restype = None

        self.lib.copy_initial_arrays.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)]
        self.lib.copy_initial_arrays.restype = None

        self.lib.get_positions_array.argtypes = None
        self.lib.get_positions_array.restype = ctypes.POINTER(ctypes.c_float)

        self.lib.free_simulation_arrays.argtypes = None
        self.lib.free_simulation_arrays.restype = None
        
    def gpu_info(self) -> None:
        buf = ctypes.create_string_buffer(256)
        n = self.lib.cuda_device_info(buf, len(buf))
        print(f"CUDA devices: {n}, first: {buf.value.decode()}")    

    def allocate_simulation_arrays(self, N_particles, N_factions) -> None:
        self.lib.allocate_simulation_arrays(N_particles, N_factions)

    def copy_initial_arrays(self, positions, speeds) -> None:
        pos = positions.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        spe = speeds.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self.lib.copy_initial_arrays(pos, spe)

    def get_positions_array(self, n_particles):
        positions = np.ctypeslib.as_array(self.lib.get_positions_array(), (n_particles, 2)) 
        return positions
        
    def free_simulation_arrays(self) -> None:
        self.lib.free_simulation_arrays()

    def simulation_step(self, dt_ms):
        c_dt_ms = ctypes.c_int32(dt_ms)
        self.lib.simulation_step(c_dt_ms)

if __name__ == "__main__":
    api = PhysicsApi()
    api.gpu_info()