#include <stdlib.h>
#include <cstring>
#include <cuda_runtime.h>
#include <stdio.h>
#include "physics_api.h"

float* OLD_positions;
float* OLD_speeds;
float* positions;
float* speeds;
int* factions;
int N_factions;
int N_particles;

// Fills `name` with the GPU name; returns the number of CUDA devices (or -1 on error).
int cuda_device_info(char *name, int name_len) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return -1;

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    strncpy(name, prop.name, name_len - 1);
    name[name_len - 1] = '\0';
    return count;
}

void allocate_simulation_arrays(int N_particles_arg, int N_factions_arg) {
    N_factions = N_factions_arg;
    N_particles = N_particles_arg;
    OLD_positions = (float*)malloc(2 * N_particles * sizeof(float));
    OLD_speeds = (float*)malloc(2 * N_particles * sizeof(float));
    positions = (float*)malloc(2 * N_particles * sizeof(float));
    speeds = (float*)malloc(2 * N_particles * sizeof(float));
    factions = (int*)malloc(N_particles * sizeof(int));
}

void copy_initial_arrays(float* numpy_positions, float* numpy_speeds) {
    for (int i = 0; i < N_particles * 2; i++) {
        positions[i] = numpy_positions[i];
        speeds[i] = numpy_speeds[i];
        OLD_positions[i] = numpy_positions[i];
        OLD_speeds[i] = numpy_speeds[i];
    }

}

float* get_positions_array(void) {
    return positions;
}

void free_simulation_arrays(void) {
    free(OLD_positions);
    free(OLD_speeds);
    free(positions);
    free(speeds);
    free(factions);
}

void simulation_step(int dt_ms) {

    float dt_s = dt_ms / 1000.0f;

    // Computing accelerations
    for (int i = 0; i < N_particles * 2; i++) {
        speeds[i] += 1 * dt_s;
    }
    
    for (int i = 0; i < N_particles * 2; i++) {
        // Dumpening and position updates
        speeds[i] *= 0.95f;
        positions[i] += speeds[i] * dt_s;

        // Loop boundary
        float r = (float)fmod(positions[i], 1.0);
        if (r < 0.0) {
            r += 1.0;
        }
        // Edge case: -0.0 or rounding very close to 1.0
        if (r >= 1.0 || r == 0.0) {
            r = 0.0;
        }
        positions[i] = r;
    
        // Saving
        OLD_positions[i] = positions[i];
        OLD_speeds[i] = speeds[i];
    }
}