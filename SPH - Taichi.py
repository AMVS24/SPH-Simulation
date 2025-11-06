import random
import os
import numpy as np
import numpy.linalg.linalg
import pyglet
import math
from numba import jit
import taichi as ti

ti.init(arch=ti.gpu)

screen_width = 1200
screen_height = 800

ORIGIN = np.array([screen_width / 2, screen_height / 2])
#win = pyglet.window.Window(screen_width, screen_height, caption="Balls")

window = ti.ui.Window("Taichi SPH Simulation", (screen_width, screen_height))
canvas = window.get_canvas()

# main_batch = pyglet.graphics.Batch()
dt = ti.field(dtype=ti.f32, shape=())
dt[None] = 0.01

size = ti.field(dtype=ti.f32, shape=())
size[None] = 14


#Params and variables
smoothening_radius = ti.field(dtype = ti.f32, shape = ())
smoothening_radius[None] = 7

particle_count = ti.field(dtype = ti.i32, shape = ())
particle_count[None] = 15000

m = ti.field(dtype = ti.f32, shape = ())
m[None] = 20

visc_constant = ti.field(dtype = ti.f32, shape = ())
visc_constant[None] = 150

box_attributes = ti.field(dtype = ti.f32, shape = 3)
box_attributes[0], box_attributes[1], box_attributes[2]  = 140, 140, 5  # width height thickness


grid_w = ti.field(dtype=ti.i32, shape=())
grid_w[None] = int(box_attributes[0] / smoothening_radius[None])
grid_h = ti.field(dtype=ti.i32, shape=())
grid_h[None] = int(box_attributes[1] / smoothening_radius[None])

cell_count = ti.field(dtype = ti.i32, shape = ())
cell_count[None] = int((box_attributes[0] / smoothening_radius[None]) * (box_attributes[1] / smoothening_radius[None]))



# box_b = pyglet.shapes.Rectangle(0.5 * (screen_width - 2 * box_attributes[2] - box_attributes[0]),
#                                 0.5 * (screen_height - 2 * box_attributes[2] - box_attributes[1]),
#                                 box_attributes[0] + 2 * box_attributes[2], box_attributes[2], batch=main_batch)
# box_l = pyglet.shapes.Rectangle(0.5 * (screen_width - 2 * box_attributes[2] - box_attributes[0]),
#                                  0.5 * (screen_height - 2 * box_attributes[2] - box_attributes[1]),
#                                 box_attributes[2], box_attributes[1] + 2 * box_attributes[2], batch=main_batch)
# box_t = pyglet.shapes.Rectangle(0.5 * (screen_width - 2 * box_attributes[2] - box_attributes[0]),
#                                 0.5 * (screen_height - 0 * box_attributes[2] + box_attributes[1]),
#                                 box_attributes[0] + 2 * box_attributes[2], box_attributes[2], batch=main_batch)
# box_r = pyglet.shapes.Rectangle(0.5 * (screen_width - 0 * box_attributes[2] + box_attributes[0]),
#                                 0.5 * (screen_height - 2 * box_attributes[2] - box_attributes[1]),
#                                 box_attributes[2], box_attributes[1] + 2 * box_attributes[2], batch=main_batch)

# Taichi vectors and fields

position_field = ti.Vector.field(2, dtype = ti.f32, shape  = particle_count[None])
velocity_field = ti.Vector.field(2, dtype = ti.f32, shape  = particle_count[None])
acceleration_field = ti.Vector.field(2, dtype = ti.f32, shape  = particle_count[None])
density_field = ti.field(dtype = ti.f32, shape = particle_count[None])
target_density = ti.field(dtype = ti.f32, shape = ())
target_density[None] = 3
pressure_multiplier = ti.field(dtype = ti.f32, shape = ())
pressure_multiplier[None] = 1000

# Spawn stuff
@ti.kernel
def spawn_all_particles():
    for i in range(particle_count[None]):
        rand_x = ti.random() * 80 - 40
        rand_y = ti.random() * 40 - 20
        rand_vx = ti.random() * 20 - 10
        rand_vy = ti.random() * 20 - 10
        position_field[i] = [rand_x, rand_y]
        velocity_field[i] = [rand_vx, rand_vy]

# xth index corresponds to the place where x cell index starts in ball list and total no of indices is total no of cels
start_indices = ti.field(dtype = ti.i32, shape = cell_count[None])
end_indices = ti.field(dtype = ti.i32, shape = cell_count[None])
@ti.kernel
def generate_start_indices():
    for i in range(particle_count[None]):
        key = particle_keys[i]
        if i == 0:
            start_indices[key] = i
        else:
            if particle_keys[i-1] != key:
                start_indices[key] = i
                end_indices[particle_keys[i-1]] = i         #you dont refer to key-1 cuz the previous frew keys might be empty, you check the last particle's key

    last_particle_key = particle_keys[particle_count[None] - 1]
    end_indices[last_particle_key] = particle_count[None]

@ti.kernel
def initialize_grid():
    # Reset all grid cells to -1 (empty)
    for i in range(cell_count[None]):
        start_indices[i] = -1
        end_indices[i] = -1
@ti.func
def cell_key(position):
    # Shift world position relative to the box's corner
    grid_x = ti.cast((position[0] + box_attributes[0] / 2) / smoothening_radius[None], dtype = ti.int32)
    grid_y = ti.cast((position[1] + box_attributes[1] / 2) / smoothening_radius[None], dtype = ti.int32)
    #print(position, grid_x, grid_y, grid_w)

    # Use the correct ROW-MAJOR formula and ensure it's an integer
    return ti.cast(grid_y * grid_w[None] + grid_x, dtype=ti.int32)



@ti.func
def kernel_taichi(q):
    h = smoothening_radius[None]
    normalising_constant = 4 / (math.pi * h**2)
    ker = 0.0
    if q == 0:
        ker = 0.0
    if q<=1:
        ker =  normalising_constant * (1-q**2)**3
    return ker

debugger= ti.field(dtype = ti.f32, shape = (particle_count[None]))

@ti.func
def kernel_pressure_taichi(r_vec):
    ker = ti.Vector([0.0, 0.0])
    h = smoothening_radius[None]
    q = r_vec.norm()
    if q != 0:
        direction = r_vec/q
        q /= h
        normalising_constant = 10 / (math.pi * h**2)
        if q<1:
            ker = -direction*normalising_constant * (1-q)**3
    return ker

@ti.kernel
def update_densities():
    for i in range(particle_count[None]):
        ri = position_field[i]
        density_field[i] = 0


        cell_x = ti.cast((ri[0] + box_attributes[0]/2)/ smoothening_radius[None], ti.i32)
        cell_y = ti.cast((ri[1] + box_attributes[1]/2)/ smoothening_radius[None], ti.i32)

        for x in range(cell_x-1, cell_x+2):
            for y in range(cell_y - 1, cell_y + 2):
                if x<0 or y<0:
                    continue
                key = x+y*grid_w[None]
                start = start_indices[key]
                if start == -1: #if chunk is empty skip
                    continue
                end = end_indices[key]

                for temp_j in range(start, end):
                    j = particle_ids[temp_j]
                    if cell_key(position_field[j]) != key:
                        break

                    if i == j:
                        continue
                    rj = position_field[j] 
                    q = (ri - rj).norm()/smoothening_radius[None]

                    density_field[i] += m[None]*kernel_taichi(q)

pressure_field = ti.field(dtype=ti.f32, shape=particle_count[None])

@ti.kernel
def convert_to_pressure():
    for i in range(particle_count[None]):
        pressure_field[i] = pressure_multiplier[None]*(density_field[i] - target_density[None])


@ti.kernel
def update_forces():
    for i in range(particle_count[None]):
        ri = position_field[i]
        acceleration_field[i] = 0


        cell_x = ti.cast((ri[0] + box_attributes[0]/2)/ smoothening_radius[None], ti.i32)
        cell_y = ti.cast((ri[1] + box_attributes[1]/2)/ smoothening_radius[None], ti.i32)
        # debugger[i, 0] = cell_x
        # debugger[i, 1] = cell_y

        di = density_field[i]
        pi = pressure_field[i]
        vi = velocity_field[i]


        for x in range(cell_x-1, cell_x+2):
            for y in range(cell_y - 1, cell_y + 2):
                if x<0 or y<0:
                    continue
                key = x+y*grid_w[None]

                start = start_indices[key]
                if start == -1: #if chunk is empty skip
                    continue
                end = end_indices[key]

                for temp_j in range(start, end):
                    j = particle_ids[temp_j]
                    if cell_key(position_field[j]) != key:
                        break

                    if i == j:
                        continue
                    rj = position_field[j]
                    distance = (ri-rj).norm()
                    if distance == 0:
                        continue
                    vj = velocity_field[j]
                    dj = density_field[j]
                    pj = pressure_field[j]
                    avg_pressure = pi/(di**2+0.0001) + pj/(dj**2+0.0001)
                    avg_density = (di+dj)/2 + 0.0000001

                    if dj == 0 or di == 0:
                        continue

                    kern_grad_vector = kernel_pressure_taichi(ri - rj)
                    acceleration_field[i] += (avg_pressure) * kern_grad_vector


                    # visc force =  -m*sum(X*spikey kernel) where X is viscocity term = constant*{h(vi-vj).(ri-rj)/|ri-rj|^2}/avg_density   { |ri-rj|^2 = q^2*h^2 }
                    # dot_prod = (vi - vj).dot(ri - rj)

                    # if dot_prod<0:
                    #     acceleration_field[i] += 0*(((visc_constant[None] * smoothening_radius[None] * dot_prod) / (distance**2 + 0.0001*smoothening_radius[None]**2)) / avg_density) * kern_grad_vector


@ti.kernel
def update_parameters():
    for i in range(particle_count[None]):
        velocity_field[i] += acceleration_field[i]*dt[None]
        position_field[i] += velocity_field[i]*dt[None]


particle_render_positions = ti.Vector.field(2, dtype=ti.f32, shape=particle_count[None]) # New field
@ti.kernel
def render():
    scale_factor = ti.Vector([1.0 / box_attributes[0], 1.0 / box_attributes[1]])
    origin = ti.Vector([0.5, 0.5])
    for i in position_field:
        particle_render_positions[i] = origin + position_field[i] * scale_factor


@ti.kernel
def check_box_collisions():
    DAMPING_COEFFICIENT = 0.5
    for i in range(particle_count[None]):
        if position_field[i][0] < -box_attributes[0]/2 + size[None]/2:
            position_field[i][0] = -box_attributes[0]/2 + size[None]/2
            velocity_field[i][0] *= -DAMPING_COEFFICIENT

        if position_field[i][0] > box_attributes[0]/2 - size[None]/2:
            position_field[i][0] = box_attributes[0]/2 - size[None]/2                    # flaw, doesnt check if vel is radially outwards from the origin, assummes that it is
            velocity_field[i][0] *= -DAMPING_COEFFICIENT

        if position_field[i][1] < -box_attributes[1]/2 + size[None]/2:
            position_field[i][1] = -box_attributes[1]/2 + size[None]/2
            velocity_field[i][1] *= -DAMPING_COEFFICIENT

        if position_field[i][1] > box_attributes[1]/2 - size[None]/2:
            position_field[i][1] = box_attributes[1]/2 - size[None]/2
            velocity_field[i][1] *= -DAMPING_COEFFICIENT



particle_keys = ti.field(ti.i32, shape=(particle_count[None]))
particle_ids = ti.field(ti.i32, shape=(particle_count[None]))
@ti.kernel
def compute_particle_keys():
    # This kernel runs in parallel for every particle
    for i in position_field:
        # Calculate the cell key for this particle
        key = cell_key(position_field[i])

        # Store the (key, value) pair
        particle_keys[i] = key
        particle_ids[i] = i  # original index

@ti.kernel
def set_gravity():
    for i in range(particle_count[None]):
        acceleration_field[i] += ti.Vector([0.0,-80.0])

if __name__ == "__main__":
    spawn_all_particles()
    while window.running:
        print(density_field[0])
        print(pressure_multiplier[None])
        print(target_density[None])
        print(pressure_field[0])
        print(start_indices)
        print(end_indices)
        compute_particle_keys()
        ti.algorithms.parallel_sort(keys = particle_keys, values=particle_ids)

        #sorted_id_list = particle_keys.to_numpy()[:, 1]
        #sorted_id_list = uncouple_particle_keys(particle_keys)
        initialize_grid()
        generate_start_indices()

        # for i in acceleration_field.to_numpy():
        #     if math.isnan(i[0]) or math.isnan(i[1]):
        #         #print("Not good before update_density")
        update_densities()
        # for i in density_field.to_numpy():
        #     if i[None] > 1000:
                #print("Not good before pressures")
        convert_to_pressure()
        # for i in acceleration_field.to_numpy():
        #     if math.isnan(i[0]) or math.isnan(i[1]):
                #print("Not good before forces")
        update_forces()
        # for i in acceleration_field.to_numpy():
        #     if math.isnan(i[0]) or math.isnan(i[1]):
                #print("Not good before grav")
        set_gravity()
        # for i in acceleration_field.to_numpy():
        #     if math.isnan(i[0]) or math.isnan(i[1]):
                #print("Not good after grav")
        check_box_collisions()
        update_parameters()
        # for i in position_field.to_numpy():
        #     if math.isnan(i[0]) or math.isnan(i[1]):
                #print("Not good after update")
        render()
        # for i in position_field.to_numpy():
        #     if math.isnan(i[0]) or math.isnan(i[1]):
                #print("Not good after render")


        canvas.set_background_color((0, 0.1, 0.1))
        canvas.circles(particle_render_positions, radius=0.02, color=(0.0, 0.0, 1.0)) # Draw all circles
        window.show()
        # for i in position_field.to_numpy():
        #     if math.isnan(i[0]) or math.isnan(i[1]):
                #print("Not good after loop end")
