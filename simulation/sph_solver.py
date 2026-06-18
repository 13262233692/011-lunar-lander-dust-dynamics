import numpy as np
from typing import Tuple, Optional, Dict, List
import time
import json


class LunarSoilParams:
    GRAVITY = 1.625
    SOIL_DENSITY = 1800.0
    PARTICLE_MASS = 0.05
    SMOOTHING_LENGTH = 0.08
    VISCOSITY = 0.45
    COHESION = 250.0
    ANGLE_OF_REPOSE = 35.0
    RESTITUTION = 0.35
    FRICTION = 0.65
    YOUNGS_MODULUS = 8.5e6
    POISSON_RATIO = 0.25
    DUST_DRAG = 0.012
    ATMOSPHERE = 1e-12
    THERMAL_VELOCITY = 0.15


class SPHKernel:
    @staticmethod
    def cubic_spline(r: np.ndarray, h: float) -> Tuple[float, np.ndarray]:
        r_norm = np.linalg.norm(r)
        if r_norm < 1e-10:
            return 0.0, np.zeros(3)
        if r_norm >= h:
            return 0.0, np.zeros(3)
        
        q = r_norm / h
        sigma = 1.0 / (np.pi * h ** 3)
        e_r = r / r_norm
        
        if q <= 0.5:
            val = sigma * (1 - 6 * q ** 2 + 6 * q ** 3)
            grad = sigma * (-12 * q + 18 * q ** 2) / h * e_r
        else:
            val = sigma * (2 * (1 - q) ** 3)
            grad = sigma * (-6 * (1 - q) ** 2) / h * e_r
        
        return val, grad

    @staticmethod
    def poly6(r_norm: float, h: float) -> float:
        if r_norm >= h or r_norm < 1e-10:
            return 0.0
        factor = 315.0 / (64.0 * np.pi * h ** 9)
        diff = h ** 2 - r_norm ** 2
        return factor * diff ** 3

    @staticmethod
    def spiky_grad(r: np.ndarray, h: float) -> np.ndarray:
        r_norm = np.linalg.norm(r)
        if r_norm >= h or r_norm < 1e-10:
            return np.zeros(3)
        factor = -45.0 / (np.pi * h ** 6)
        diff = h - r_norm
        return factor * diff ** 2 * (r / r_norm)

    @staticmethod
    def viscosity_laplacian(r_norm: float, h: float) -> float:
        if r_norm >= h or r_norm < 1e-10:
            return 0.0
        factor = 45.0 / (np.pi * h ** 6)
        return factor * (h - r_norm)


class SPHEngine:
    def __init__(self, params: LunarSoilParams = None):
        self.params = params or LunarSoilParams()
        self.kernel = SPHKernel()
        self.particles: Dict = {
            'positions': np.empty((0, 3), dtype=np.float64),
            'velocities': np.empty((0, 3), dtype=np.float64),
            'accelerations': np.empty((0, 3), dtype=np.float64),
            'densities': np.empty(0, dtype=np.float64),
            'pressures': np.empty(0, dtype=np.float64),
            'types': np.empty(0, dtype=np.int32),
            'lifetimes': np.empty(0, dtype=np.float64),
            'sizes': np.empty(0, dtype=np.float64),
            'colors': np.empty((0, 3), dtype=np.float64)
        }
        self.dust_particles: Dict = {
            'positions': np.empty((0, 3), dtype=np.float64),
            'velocities': np.empty((0, 3), dtype=np.float64),
            'accelerations': np.empty((0, 3), dtype=np.float64),
            'sizes': np.empty(0, dtype=np.float64),
            'lifetimes': np.empty(0, dtype=np.float64),
            'birth_times': np.empty(0, dtype=np.float64)
        }
        self.lander_state: Dict = {
            'position': np.array([0.0, 100.0, 0.0]),
            'velocity': np.array([0.0, 0.0, 0.0]),
            'acceleration': np.array([0.0, -self.params.GRAVITY, 0.0]),
            'attitude': np.array([0.0, 0.0, 0.0]),
            'angular_velocity': np.array([0.0, 0.0, 0.0]),
            'mass': 1200.0,
            'fuel': 100.0,
            'thrust': 0.0,
            'landed': False,
            'impact_force': 0.0,
            'contact_points': []
        }
        self.time = 0.0
        self.dt = 0.001
        self.substeps = 4
        self.terrain_resolution = 64
        self.terrain_heights = None
        self._init_terrain()
        self._init_soil_particles()

    def _init_terrain(self):
        size = self.terrain_resolution
        x = np.linspace(-50, 50, size)
        y = np.linspace(-50, 50, size)
        X, Y = np.meshgrid(x, y)
        np.random.seed(42)
        
        terrain = np.zeros_like(X)
        for octave in range(5):
            freq = 2 ** octave * 0.08
            amp = 0.8 ** octave * 2.5
            terrain += amp * (
                np.sin(X * freq) * np.cos(Y * freq * 0.7) +
                np.sin(X * freq * 1.3 + 1.5) * np.sin(Y * freq * 0.9 + 0.8)
            )
        
        x0, y0 = 0, 0
        dist = np.sqrt((X - x0) ** 2 + (Y - y0) ** 2)
        crater = -1.8 * np.exp(-dist ** 2 / (2 * 12 ** 2))
        terrain += crater
        
        small_craters = [
            (-20, 15, 6, 0.8),
            (25, -10, 5, 0.6),
            (-15, -20, 4, 0.5),
            (18, 22, 3.5, 0.4)
        ]
        for cx, cy, cr, cd in small_craters:
            d = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
            terrain += -cd * np.exp(-d ** 2 / (2 * cr ** 2))
        
        self.terrain_heights = terrain
        self.terrain_x = x
        self.terrain_y = y

    def get_terrain_height(self, x: float, y: float) -> float:
        if self.terrain_heights is None:
            return 0.0
        idx_x = int(np.clip((x + 50) / 100 * (self.terrain_resolution - 1), 0, self.terrain_resolution - 1))
        idx_y = int(np.clip((y + 50) / 100 * (self.terrain_resolution - 1), 0, self.terrain_resolution - 1))
        return float(self.terrain_heights[idx_y, idx_x])

    def get_terrain_normal(self, x: float, y: float) -> np.ndarray:
        eps = 0.5
        h_center = self.get_terrain_height(x, y)
        h_dx = self.get_terrain_height(x + eps, y)
        h_dy = self.get_terrain_height(x, y + eps)
        tangent_x = np.array([eps, h_dx - h_center, 0.0])
        tangent_y = np.array([0.0, h_dy - h_center, eps])
        normal = np.cross(tangent_x, tangent_y)
        return normal / (np.linalg.norm(normal) + 1e-10)

    def _init_soil_particles(self):
        nx, ny = 40, 40
        spacing = 0.12
        layers = 6
        h = self.params.SMOOTHING_LENGTH
        
        positions = []
        for ix in range(nx):
            for iy in range(ny):
                px = (ix - nx / 2) * spacing
                py = (iy - ny / 2) * spacing
                base_h = self.get_terrain_height(px, py)
                for layer in range(layers):
                    lh = base_h - layer * spacing * 0.7 + np.random.uniform(-0.02, 0.02)
                    positions.append([px, lh, py])
        
        n = len(positions)
        self.particles['positions'] = np.array(positions, dtype=np.float64)
        self.particles['velocities'] = np.zeros((n, 3), dtype=np.float64)
        self.particles['accelerations'] = np.zeros((n, 3), dtype=np.float64)
        self.particles['densities'] = np.full(n, self.params.SOIL_DENSITY, dtype=np.float64)
        self.particles['pressures'] = np.zeros(n, dtype=np.float64)
        self.particles['types'] = np.zeros(n, dtype=np.int32)
        self.particles['lifetimes'] = np.full(n, -1.0, dtype=np.float64)
        self.particles['sizes'] = np.full(n, h * 0.5, dtype=np.float64)
        self.particles['colors'] = np.full((n, 3), [0.72, 0.68, 0.63], dtype=np.float64)

    def _compute_neighbors(self, positions: np.ndarray, h: float) -> List[List[int]]:
        n = len(positions)
        neighbors = [[] for _ in range(n)]
        
        if n == 0:
            return neighbors
        
        cell_size = h * 1.2
        grid = {}
        
        for i in range(n):
            key = (int(positions[i, 0] / cell_size),
                   int(positions[i, 1] / cell_size),
                   int(positions[i, 2] / cell_size))
            if key not in grid:
                grid[key] = []
            grid[key].append(i)
        
        for i in range(n):
            cx = int(positions[i, 0] / cell_size)
            cy = int(positions[i, 1] / cell_size)
            cz = int(positions[i, 2] / cell_size)
            
            for dx in [-1, 0, 1]:
                for dy in [-1, 0, 1]:
                    for dz in [-1, 0, 1]:
                        key = (cx + dx, cy + dy, cz + dz)
                        if key in grid:
                            for j in grid[key]:
                                if j != i and j > i:
                                    dist = np.linalg.norm(positions[i] - positions[j])
                                    if dist < h * 1.2:
                                        neighbors[i].append(j)
                                        neighbors[j].append(i)
        
        return neighbors

    def _compute_density_pressure(self):
        n = len(self.particles['positions'])
        h = self.params.SMOOTHING_LENGTH
        m = self.params.PARTICLE_MASS
        
        if n == 0:
            return
        
        positions = self.particles['positions']
        neighbors = self._compute_neighbors(positions, h)
        
        densities = np.zeros(n, dtype=np.float64)
        
        for i in range(n):
            densities[i] = m * SPHKernel.poly6(0.0, h) * 0.5
            for j in neighbors[i]:
                r_norm = np.linalg.norm(positions[i] - positions[j])
                densities[i] += m * SPHKernel.poly6(r_norm, h)
        
        densities = np.clip(densities, self.params.SOIL_DENSITY * 0.5, self.params.SOIL_DENSITY * 3.0)
        self.particles['densities'] = densities
        
        rho0 = self.params.SOIL_DENSITY
        k = 1.5e4
        pressures = k * (np.power(densities / rho0, 7) - 1.0)
        pressures = np.clip(pressures, -5000.0, 1e6)
        self.particles['pressures'] = pressures
        
        return neighbors

    def _compute_forces(self, neighbors):
        n = len(self.particles['positions'])
        h = self.params.SMOOTHING_LENGTH
        m = self.params.PARTICLE_MASS
        mu = self.params.VISCOSITY
        
        positions = self.particles['positions']
        velocities = self.particles['velocities']
        densities = self.particles['densities']
        pressures = self.particles['pressures']
        
        accelerations = np.zeros((n, 3), dtype=np.float64)
        accelerations[:, 1] = -self.params.GRAVITY
        
        for i in range(n):
            rho_i = max(densities[i], 1e-6)
            p_i = pressures[i]
            
            for j in neighbors[i]:
                rho_j = max(densities[j], 1e-6)
                p_j = pressures[j]
                
                r_ij = positions[i] - positions[j]
                r_norm = np.linalg.norm(r_ij)
                
                if r_norm < 1e-10 or r_norm >= h:
                    continue
                
                pressure_force = -m * (p_i + p_j) / (2 * rho_j) * SPHKernel.spiky_grad(r_ij, h)
                accelerations[i] += pressure_force / rho_i
                
                v_ij = velocities[j] - velocities[i]
                visc_force = m * mu / rho_j * v_ij * SPHKernel.viscosity_laplacian(r_norm, h)
                accelerations[i] += visc_force / rho_i
                
                if r_norm < h * 0.4:
                    cohesion_dir = r_ij / (r_norm + 1e-10)
                    cohesion_mag = self.params.COHESION * (1 - r_norm / (h * 0.4)) ** 2
                    accelerations[i] -= cohesion_mag * m / (rho_i * rho_j) * cohesion_dir
        
        self.particles['accelerations'] = accelerations

    def _enforce_boundary(self):
        n = len(self.particles['positions'])
        if n == 0:
            return
        
        positions = self.particles['positions']
        velocities = self.particles['velocities']
        
        for i in range(n):
            terrain_h = self.get_terrain_height(positions[i, 0], positions[i, 2])
            
            if positions[i, 1] < terrain_h - 0.05:
                normal = self.get_terrain_normal(positions[i, 0], positions[i, 2])
                penetration = terrain_h - positions[i, 1] - 0.02
                
                if penetration > 0:
                    positions[i] += normal * penetration * 0.5
                    v_dot_n = np.dot(velocities[i], normal)
                    if v_dot_n < 0:
                        v_normal = v_dot_n * normal
                        v_tangent = velocities[i] - v_normal
                        velocities[i] = -v_normal * self.params.RESTITUTION + v_tangent * (1 - self.params.FRICTION)
            
            for axis in [0, 2]:
                if positions[i, axis] < -48:
                    positions[i, axis] = -48
                    velocities[i, axis] *= -self.params.RESTITUTION
                elif positions[i, axis] > 48:
                    positions[i, axis] = 48
                    velocities[i, axis] *= -self.params.RESTITUTION

    def _update_lander(self):
        state = self.lander_state
        
        if state['landed']:
            state['velocity'] *= 0.95
            state['angular_velocity'] *= 0.9
            return
        
        terrain_h = self.get_terrain_height(state['position'][0], state['position'][2])
        altitude = state['position'][1] - terrain_h
        
        hover_throttle = 0.3
        if altitude < 50 and state['fuel'] > 0:
            state['thrust'] = hover_throttle * 10000.0 * (1.0 - altitude / 50.0)
            state['fuel'] -= 0.008 * hover_throttle
            if state['fuel'] <= 0:
                state['fuel'] = 0.0
                state['thrust'] = 0.0
        else:
            state['thrust'] = 0.0
        
        thrust_vec = np.array([0.0, state['thrust'] / state['mass'], 0.0])
        gravity_vec = np.array([0.0, -self.params.GRAVITY, 0.0])
        
        if altitude < 8 and altitude > 0:
            terrain_normal = self.get_terrain_normal(state['position'][0], state['position'][2])
            correction = -terrain_normal * 0.1
            state['angular_velocity'] += correction * 0.1
            state['velocity'][0] += np.random.normal(0, 0.01)
            state['velocity'][2] += np.random.normal(0, 0.01)
        
        state['acceleration'] = gravity_vec + thrust_vec
        state['velocity'] += state['acceleration'] * self.dt
        state['velocity'] *= 0.999
        state['position'] += state['velocity'] * self.dt
        state['attitude'] += state['angular_velocity'] * self.dt
        state['angular_velocity'] *= 0.995
        state['attitude'] = np.clip(state['attitude'], -0.5, 0.5)
        
        landing_height = terrain_h + 1.8
        if state['position'][1] <= landing_height:
            state['position'][1] = landing_height
            impact_v = abs(state['velocity'][1])
            state['impact_force'] = impact_v * state['mass'] / max(self.dt * 10, 0.05)
            state['velocity'] = np.zeros(3)
            state['angular_velocity'] = np.zeros(3)
            state['landed'] = True
            self._eject_dust_on_landing(state['position'], state['impact_force'])
            self._eject_bulk_soil(state['position'], state['impact_force'])

    def _eject_dust_on_landing(self, position: np.ndarray, force: float):
        n_dust = min(int(force * 0.08), 600)
        if n_dust <= 0:
            return
        
        new_pos = np.random.normal(position, [0.8, 0.1, 0.8], (n_dust, 3))
        new_pos[:, 1] = position[1] - 1.2
        
        angles = np.random.uniform(0, 2 * np.pi, n_dust)
        radial_speed = np.random.uniform(1.5, 8.0, n_dust) * (force / 8000)
        vert_speed = np.random.uniform(2.0, 9.0, n_dust) * (force / 8000)
        
        new_vel = np.zeros((n_dust, 3), dtype=np.float64)
        new_vel[:, 0] = np.cos(angles) * radial_speed
        new_vel[:, 2] = np.sin(angles) * radial_speed
        new_vel[:, 1] = vert_speed
        
        new_acc = np.zeros((n_dust, 3), dtype=np.float64)
        new_sizes = np.random.uniform(0.005, 0.04, n_dust)
        new_lifetimes = np.random.uniform(8.0, 30.0, n_dust)
        birth_times = np.full(n_dust, self.time)
        
        self.dust_particles['positions'] = np.vstack([self.dust_particles['positions'], new_pos])
        self.dust_particles['velocities'] = np.vstack([self.dust_particles['velocities'], new_vel])
        self.dust_particles['accelerations'] = np.vstack([self.dust_particles['accelerations'], new_acc])
        self.dust_particles['sizes'] = np.concatenate([self.dust_particles['sizes'], new_sizes])
        self.dust_particles['lifetimes'] = np.concatenate([self.dust_particles['lifetimes'], new_lifetimes])
        self.dust_particles['birth_times'] = np.concatenate([self.dust_particles['birth_times'], birth_times])

    def _eject_bulk_soil(self, position: np.ndarray, force: float):
        n_soil = min(int(force * 0.004), 35)
        if n_soil <= 0:
            return
        
        p = self.particles
        n_existing = len(p['positions'])
        
        new_pos = np.random.normal(position, [0.4, 0.1, 0.4], (n_soil, 3))
        new_pos[:, 1] = position[1] - 1.0
        
        angles = np.random.uniform(0, 2 * np.pi, n_soil)
        radial_speed = np.random.uniform(0.8, 3.5, n_soil)
        vert_speed = np.random.uniform(1.2, 4.5, n_soil)
        
        new_vel = np.zeros((n_soil, 3), dtype=np.float64)
        new_vel[:, 0] = np.cos(angles) * radial_speed
        new_vel[:, 2] = np.sin(angles) * radial_speed
        new_vel[:, 1] = vert_speed
        
        new_acc = np.zeros((n_soil, 3), dtype=np.float64)
        new_dens = np.full(n_soil, self.params.SOIL_DENSITY)
        new_pres = np.zeros(n_soil)
        new_types = np.full(n_soil, 1, dtype=np.int32)
        new_life = np.random.uniform(30.0, 120.0, n_soil)
        new_sizes = np.full(n_soil, self.params.SMOOTHING_LENGTH * 0.5)
        new_colors = np.random.uniform([0.65, 0.6, 0.55], [0.78, 0.73, 0.68], (n_soil, 3))
        
        p['positions'] = np.vstack([p['positions'], new_pos])
        p['velocities'] = np.vstack([p['velocities'], new_vel])
        p['accelerations'] = np.vstack([p['accelerations'], new_acc])
        p['densities'] = np.concatenate([p['densities'], new_dens])
        p['pressures'] = np.concatenate([p['pressures'], new_pres])
        p['types'] = np.concatenate([p['types'], new_types])
        p['lifetimes'] = np.concatenate([p['lifetimes'], new_life])
        p['sizes'] = np.concatenate([p['sizes'], new_sizes])
        p['colors'] = np.vstack([p['colors'], new_colors])

    def _update_dust_particles(self):
        p = self.dust_particles
        n = len(p['positions'])
        if n == 0:
            return
        
        dt = self.dt
        
        p['accelerations'][:] = 0
        p['accelerations'][:, 1] = -self.params.GRAVITY * 0.35
        
        for i in range(n):
            speed = np.linalg.norm(p['velocities'][i]) + 1e-8
            drag = self.params.DUST_DRAG * speed * p['sizes'][i] * 50
            p['accelerations'][i] -= drag * p['velocities'][i] / speed
            p['accelerations'][i] += np.random.normal(0, 0.008, 3)
        
        p['velocities'] += p['accelerations'] * dt
        p['positions'] += p['velocities'] * dt
        
        for i in range(n):
            terrain_h = self.get_terrain_height(p['positions'][i, 0], p['positions'][i, 2])
            if p['positions'][i, 1] < terrain_h:
                p['positions'][i, 1] = terrain_h + 0.01
                if p['velocities'][i, 1] < 0:
                    p['velocities'][i, 1] *= -0.25
                    p['velocities'][i, 0] *= 0.6
                    p['velocities'][i, 2] *= 0.6
        
        alive = (self.time - p['birth_times']) < p['lifetimes']
        for key in p:
            if p[key].ndim == 2:
                p[key] = p[key][alive]
            else:
                p[key] = p[key][alive]

    def step(self):
        self.time += self.dt
        
        for _ in range(self.substeps):
            neighbors = self._compute_density_pressure()
            self._compute_forces(neighbors)
            
            self.particles['velocities'] += self.particles['accelerations'] * self.dt
            self.particles['positions'] += self.particles['velocities'] * self.dt
            
            self._enforce_boundary()
            self._update_dust_particles()
        
        self._update_lander()
        
        if self.time > 120 and len(self.particles['positions']) > 9600:
            indices = np.arange(len(self.particles['positions']))
            keep_mask = indices < 9600
            for key in self.particles:
                if self.particles[key].ndim == 2:
                    self.particles[key] = self.particles[key][keep_mask]
                else:
                    self.particles[key] = self.particles[key][keep_mask]

    def get_state(self) -> Dict:
        soil_count = len(self.particles['positions'])
        dust_count = len(self.dust_particles['positions'])
        
        soil_data = None
        dust_data = None
        
        if soil_count > 0:
            soil_data = {
                'positions': self.particles['positions'].astype(np.float32)[::2].tolist(),
                'colors': self.particles['colors'].astype(np.float32)[::2].tolist(),
                'sizes': self.particles['sizes'].astype(np.float32)[::2].tolist(),
                'count': soil_count
            }
        
        if dust_count > 0:
            dust_data = {
                'positions': self.dust_particles['positions'].astype(np.float32).tolist(),
                'sizes': self.dust_particles['sizes'].astype(np.float32).tolist(),
                'lifetimes': self.dust_particles['lifetimes'].tolist(),
                'birth_times': self.dust_particles['birth_times'].tolist(),
                'count': dust_count
            }
        
        terrain_h = self.get_terrain_height(
            self.lander_state['position'][0],
            self.lander_state['position'][2]
        )
        
        return {
            'time': self.time,
            'dt': self.dt,
            'lander': {
                'position': self.lander_state['position'].tolist(),
                'velocity': self.lander_state['velocity'].tolist(),
                'acceleration': self.lander_state['acceleration'].tolist(),
                'attitude': self.lander_state['attitude'].tolist(),
                'fuel': float(self.lander_state['fuel']),
                'altitude': float(self.lander_state['position'][1] - terrain_h),
                'landed': bool(self.lander_state['landed']),
                'impact_force': float(self.lander_state['impact_force']),
                'mass': float(self.lander_state['mass']),
                'thrust': float(self.lander_state['thrust'])
            },
            'soil_particles': soil_data,
            'dust_particles': dust_data,
            'stats': {
                'soil_count': soil_count,
                'dust_count': dust_count
            }
        }

    def reset(self):
        self.time = 0.0
        self.particles = {
            'positions': np.empty((0, 3), dtype=np.float64),
            'velocities': np.empty((0, 3), dtype=np.float64),
            'accelerations': np.empty((0, 3), dtype=np.float64),
            'densities': np.empty(0, dtype=np.float64),
            'pressures': np.empty(0, dtype=np.float64),
            'types': np.empty(0, dtype=np.int32),
            'lifetimes': np.empty(0, dtype=np.float64),
            'sizes': np.empty(0, dtype=np.float64),
            'colors': np.empty((0, 3), dtype=np.float64)
        }
        self.dust_particles = {
            'positions': np.empty((0, 3), dtype=np.float64),
            'velocities': np.empty((0, 3), dtype=np.float64),
            'accelerations': np.empty((0, 3), dtype=np.float64),
            'sizes': np.empty(0, dtype=np.float64),
            'lifetimes': np.empty(0, dtype=np.float64),
            'birth_times': np.empty(0, dtype=np.float64)
        }
        self.lander_state = {
            'position': np.array([0.0, 100.0, 0.0]),
            'velocity': np.array([0.0, 0.0, 0.0]),
            'acceleration': np.array([0.0, -self.params.GRAVITY, 0.0]),
            'attitude': np.array([0.0, 0.0, 0.0]),
            'angular_velocity': np.array([0.0, 0.0, 0.0]),
            'mass': 1200.0,
            'fuel': 100.0,
            'thrust': 0.0,
            'landed': False,
            'impact_force': 0.0,
            'contact_points': []
        }
        self._init_soil_particles()

    def set_lander_position(self, x: float, y: float, z: float):
        self.lander_state['position'] = np.array([x, y, z], dtype=np.float64)

    def get_terrain_data(self) -> Dict:
        return {
            'heights': self.terrain_heights.astype(np.float32).tolist(),
            'x': self.terrain_x.tolist(),
            'y': self.terrain_y.tolist(),
            'resolution': self.terrain_resolution,
            'size': 100
        }
