import sys
import time

import pygame
import numpy as np

from particles import Particles

# --- DPI awareness (must happen before pygame creates the window) ---
UI_SCALE = 1.0
if sys.platform == "win32":
    import ctypes
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # per-monitor DPI aware
    except (AttributeError, OSError):
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except (AttributeError, OSError):
            pass
    try:
        UI_SCALE = ctypes.windll.shcore.GetScaleFactorForDevice(0) / 100.0
    except (AttributeError, OSError):
        UI_SCALE = 1.0

def px(value):
    """Scale a pixel size designed for 100% DPI to the current display scale."""
    return round(value * UI_SCALE)

# Calculate window size
WINDOW_WIDTH = px(800)
WINDOW_HEIGHT = px(800)

# --- Initialize Pygame ---
pygame.init()
screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
clock = pygame.time.Clock()
font = pygame.font.SysFont("consolas", px(16))

# --- Initialize Game of Life ---
NUMBER_OF_PARTICLES = 2000
NUMBER_OF_FACTIONS = 4
FACTION_COLORS = [
    [220, 20, 60],
    [92, 184, 90],
    [148, 177, 255],
    [110, 26, 108],
    [255, 255, 255],
    [0, 0, 0]
]

particles = Particles(n_particles=NUMBER_OF_PARTICLES, n_factions=NUMBER_OF_FACTIONS)
particles.set_scene_info(WINDOW_WIDTH, WINDOW_HEIGHT)

def draw_loop():
    system_render_info = particles.get_render_info()

    screen.fill([40, 40, 40])
    for particle_render_info in system_render_info:
        color = FACTION_COLORS[particle_render_info[2]]
        pygame.draw.circle(screen, center=particle_render_info[:2], color=color, radius=px(0.5))


def draw_text(text, pos, color=(255, 255, 255)):
    screen.blit(font.render(text, True, color), pos)

def draw_timings(sim_ms, render_ms):
    line_h = px(20)
    y0 = WINDOW_HEIGHT - px(10) - 2 * line_h
    draw_text(f"Simulation step: {sim_ms:7.2f} us", (px(10), y0))
    draw_text(f"Render step:     {render_ms:7.2f} us", (px(10), y0 + line_h))

def draw_force_matrix():
    """Bottom-right. Row = faction that reacts, column = faction it reacts to."""
    matrix = particles.FORCE_MATRIX
    n = len(matrix)
    line_h = px(20)
    cell_w = px(70)
    x0 = WINDOW_WIDTH - px(10) - (px(20) + n * cell_w)
    y0 = WINDOW_HEIGHT - px(10) - (n + 1) * line_h

    for j in range(n):
        pygame.draw.rect(screen, FACTION_COLORS[j], (x0 + px(20) + j * cell_w + px(20), y0 + px(4), px(12), px(12)))
    for i in range(n):
        y = y0 + (i + 1) * line_h
        pygame.draw.rect(screen, FACTION_COLORS[i], (x0, y + px(4), px(12), px(12)))
        for j in range(n):
            value = matrix[i, j]
            color = (120, 255, 120) if value >= 0 else (255, 120, 120)
            draw_text(f"{value:+.4f}", (x0 + px(20) + j * cell_w, y), color)

# --- Main Loop ---
MAX_FPS = 0
SMOOTHING = 0.01  # exponential average so the numbers are readable

running = True
frame_count = 0
elapsed = 0
sim_us = 0.0
render_us = 0.0
fps = MAX_FPS

particles.api.allocate_simulation_arrays(NUMBER_OF_PARTICLES, NUMBER_OF_FACTIONS)
particles.api.initalize_simulation_params(particles.positions, particles.speeds, particles.factions, particles.MAX_RAD, particles.MIN_RAD, particles.FUNDAMENTAL_REPULSION_FORCE, particles.FORCE_MATRIX)

while running:
    dt = clock.tick(MAX_FPS)

    # 1. Handle Events
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                running = False
            elif event.key == pygame.K_r:
                force_matrix = particles.generate_force_matrix(particles.n_factions)
                particles.api.set_force_matrix(force_matrix)

    frame_count += 1

    t0 = time.perf_counter()
    particles.simulation_step(int(1000/15))
    t1 = time.perf_counter()
    draw_loop()
    t2 = time.perf_counter()

    sim_us += ((t1 - t0) * 1e6 - sim_us) * SMOOTHING
    render_us += ((t2 - t1) * 1e6 - render_us) * SMOOTHING

    draw_timings(sim_us, render_us)
    draw_force_matrix()

    pygame.display.flip()

    fps += (clock.get_fps() - fps) * SMOOTHING
    pygame.display.set_caption(f"FPS: {fps:.2f}")
        

pygame.quit()
particles.api.free_simulation_arrays()