#ifndef PHYSICS_API_H
#define PHYSICS_API_H

/* MSVC/nvcc export nothing from a DLL by default: mark each public function. */
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

/* .cu files are compiled as C++: keep C names so ctypes can find them. */
#ifdef __cplusplus
#define EXTERN_C extern "C"
#else
#define EXTERN_C
#endif

EXTERN_C API int  cuda_device_info(char *name, int name_len);
EXTERN_C API void allocate_simulation_arrays(int N_particles_arg, int N_factions_arg);
EXTERN_C API void initalize_simulation_params(float* numpy_positions, float* numpy_speeds, int* numpy_factions, float max_rad_arg, float min_rad_arg, float fundamental_repulsion_force_arg, float* force_matrix_arg);
EXTERN_C API void set_force_matrix(float* force_matrix_arg);
EXTERN_C API float* get_positions_array(void);
EXTERN_C API void free_simulation_arrays(void);
EXTERN_C API void simulation_step(int dt_ms);
EXTERN_C API void compute_accelerations(void);

#endif
