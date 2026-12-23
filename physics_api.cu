#include <stdlib.h>
#include <cstring>
#include <cuda_runtime.h>
#include <stdio.h>
#include <math.h>
#include "physics_api.h"

float* OLD_positions;
float* OLD_speeds;
float* positions;
float* speeds;
float* accelerations;
int* factions;
int N_factions;
int N_particles;
float max_rad;
float min_rad;
float fundamental_repulsion_force;
float* force_matrix;
int* cells;
int* cell_starts;
int* cell_fill;
int* order;
int grid_size;
int n_cells;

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
    accelerations = (float*)malloc(2 * N_particles * sizeof(float));
    factions = (int*)malloc(N_particles * sizeof(int));
    force_matrix = (float*)malloc(N_factions * N_factions * sizeof(float));
}

void initalize_simulation_params(
    float* numpy_positions, 
    float* numpy_speeds,
    int* numpy_factions,
    float max_rad_arg,
    float min_rad_arg,
    float fundamental_repulsion_force_arg,
    float* force_matrix_arg
) {

    max_rad = max_rad_arg;
    min_rad = min_rad_arg;
    fundamental_repulsion_force = fundamental_repulsion_force_arg;
    
    // Copy of Force Matrix
    for (int i = 0; i < N_factions * N_factions; i++) {
        force_matrix[i] = force_matrix_arg[i];
    }
    
    // Copy of Factions
    for (int i = 0; i < N_particles; i++) {
        factions[i] = numpy_factions[i];
    }

    // Copy of Positions and Speeds
    for (int i = 0; i < N_particles * 2; i++) {
        positions[i] = numpy_positions[i];
        speeds[i] = numpy_speeds[i];
        OLD_positions[i] = numpy_positions[i];
        OLD_speeds[i] = numpy_speeds[i];
    }

    // Round DOWN: cells (1 / grid_size) stay >= max_rad
    grid_size = (int)(1.0f / max_rad);
    if (grid_size < 3) {
        fprintf(stderr, "max_rad must be <= 1/3 of the world, otherwise the 3x3 neighbourhood overlaps itself\n");
        return;
    }
    n_cells = grid_size * grid_size;

    cells = (int*)malloc(2 * N_particles * sizeof(int));       // (x, y) cell of each particle
    cell_starts = (int*)malloc((n_cells + 1) * sizeof(int));      // cell c holds order[cell_starts[c] .. cell_starts[c + 1])
    cell_fill = (int*)malloc(n_cells * sizeof(int));           // next free slot of each cell
    order = (int*)malloc(N_particles * sizeof(int));           // particle indices sorted by cell
    
    // CHECK
    // printf("MAX_RAD: %f\n", max_rad);
    // printf("MIN_RAD: %f\n", min_rad);
    // printf("REPULSION: %f\n", fundamental_repulsion_force);
    // printf("First value of MATRIX FORCE: %f\n", force_matrix[0]);
    // printf("First value of POSITIONS: %f\n", positions[0]);
    // printf("First value of SPEEDS: %f\n", speeds[0]);
}

void set_force_matrix(float* force_matrix_arg) {
    for (int i = 0; i < N_factions * N_factions; i++) {
        force_matrix[i] = force_matrix_arg[i];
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
    free(accelerations);
    free(factions);
    free(force_matrix);
    free(cells);
    free(cell_starts);
    free(cell_fill);
    free(order);
}

void simulation_step(int dt_ms) {

    float dt_s = dt_ms / 1000.0f;

    // Computing accelerations
    compute_accelerations();
    for (int i = 0; i < N_particles * 2; i++) {
        speeds[i] += accelerations[i] * dt_s;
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

void compute_accelerations() {
    memset(accelerations, 0, 2 * N_particles * sizeof *accelerations);
    memset(cell_starts, 0, (n_cells + 1) * sizeof *cell_starts);

    float mid = (max_rad + min_rad) / 2.0f;

    // 1. Assign each particle to a cell and count the particles per cell
    for (int i = 0; i < N_particles; i++) {
        for (int axis = 0; axis < 2; axis++) {
            int c = (int)floorf(positions[2 * i + axis] * grid_size);
            if (c < 0) c = 0;
            if (c > grid_size - 1) c = grid_size - 1;               // safety net for position == 1.0
            cells[2 * i + axis] = c;
        }
        cell_starts[cells[2 * i] * grid_size + cells[2 * i + 1] + 1]++;
    }

    // 2. Turn the counts into start offsets
    for (int c = 0; c < n_cells; c++) {
        cell_starts[c + 1] += cell_starts[c];
        cell_fill[c] = cell_starts[c];
    }

    // 3. Sort the particle indices by cell
    for (int i = 0; i < N_particles; i++) {
        order[cell_fill[cells[2 * i] * grid_size + cells[2 * i + 1]]++] = i;
    }

    // 4. For each particle, add up the forces from the particles in the 3x3 cells around it
    for (int i = 0; i < N_particles; i++) {
        float acc_x = 0.0f;
        float acc_y = 0.0f;

        for (int dx = -1; dx <= 1; dx++) {
            for (int dy = -1; dy <= 1; dy++) {
                // Indices wrap around to the opposite side of the world
                int cx = (cells[2 * i] + dx + grid_size) % grid_size;
                int cy = (cells[2 * i + 1] + dy + grid_size) % grid_size;
                int cell = cx * grid_size + cy;

                for (int k = cell_starts[cell]; k < cell_starts[cell + 1]; k++) {
                    int j = order[k];

                    // Shortest way, possibly through a wall (world size = 1)
                    float dir_x = positions[2 * j] - positions[2 * i];
                    float dir_y = positions[2 * j + 1] - positions[2 * i + 1];
                    dir_x -= rintf(dir_x);
                    dir_y -= rintf(dir_y);

                    float distance = sqrtf(dir_x * dir_x + dir_y * dir_y);
                    if (distance <= 0.0f || distance >= max_rad) continue;   // out of range, or itself

                    // The force matrix only scales the triangle, repulsion ignores it
                    float repulsion = 0.0f;
                    float triangle = 0.0f;
                    if (distance < min_rad) {
                        repulsion = fundamental_repulsion_force * (1.0f - distance / min_rad);
                    } else if (distance < mid) {
                        triangle = (distance - min_rad) / (mid - min_rad);
                    } else {
                        triangle = 1.0f - (distance - mid) / (max_rad - mid);
                    }

                    // Divide by distance = normalise direction
                    float magnitude = (force_matrix[factions[i] * N_factions + factions[j]] * triangle + repulsion) / distance;
                    acc_x += dir_x * magnitude;
                    acc_y += dir_y * magnitude;
                }
            }
        }

        accelerations[2 * i] = acc_x;
        accelerations[2 * i + 1] = acc_y;
    }
}