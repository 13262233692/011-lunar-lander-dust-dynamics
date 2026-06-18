import numpy as np
from typing import Tuple, Optional, Dict, List
from collections import deque
import time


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
    DUST_DRAG = 0.018
    ATMOSPHERE = 1e-12
    THERMAL_VELOCITY = 0.15
    CFL_COEFFICIENT = 0.25
    SOUND_SPEED = 150.0
    MIN_DT = 5e-5
    MAX_DT = 2e-3
    DUST_DIFFUSION = 0.0008
    DUST_REPULSION = 0.02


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


class RK4Integrator:
    def __init__(self, acceleration_fn):
        self.acc_fn = acceleration_fn

    def step(self, pos: np.ndarray, vel: np.ndarray, dt: float, *args) -> Tuple[np.ndarray, np.ndarray]:
        k1_v = self.acc_fn(pos, vel, *args)
        k1_p = vel.copy()

        k2_v = self.acc_fn(pos + 0.5 * dt * k1_p, vel + 0.5 * dt * k1_v, *args)
        k2_p = vel + 0.5 * dt * k1_v

        k3_v = self.acc_fn(pos + 0.5 * dt * k2_p, vel + 0.5 * dt * k2_v, *args)
        k3_p = vel + 0.5 * dt * k2_v

        k4_v = self.acc_fn(pos + dt * k3_p, vel + dt * k3_v, *args)
        k4_p = vel + dt * k3_v

        new_pos = pos + (dt / 6.0) * (k1_p + 2 * k2_p + 2 * k3_p + k4_p)
        new_vel = vel + (dt / 6.0) * (k1_v + 2 * k2_v + 2 * k3_v + k4_v)

        return new_pos, new_vel


class SPHEngine:
    def __init__(self, params: LunarSoilParams = None):
        self.params = params or LunarSoilParams()
        self.kernel = SPHKernel()

        self.particles: Dict = {
            'positions': np.empty((0, 3), dtype=np.float64),
            'positions_prev': np.empty((0, 3), dtype=np.float64),
            'velocities': np.empty((0, 3), dtype=np.float64),
            'velocities_half': np.empty((0, 3), dtype=np.float64),
            'accelerations': np.empty((0, 3), dtype=np.float64),
            'accelerations_prev': np.empty((0, 3), dtype=np.float64),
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
            'birth_times': np.empty(0, dtype=np.float64),
            'hash_cells': {}
        }

        self.lander_state: Dict = {
            'position': np.array([0.0, 100.0, 0.0]),
            'position_prev': np.array([0.0, 100.0, 0.0]),
            'velocity': np.array([0.0, 0.0, 0.0]),
            'acceleration': np.array([0.0, -self.params.GRAVITY, 0.0]),
            'jerk': np.array([0.0, 0.0, 0.0]),
            'attitude': np.array([0.0, 0.0, 0.0]),
            'angular_velocity': np.array([0.0, 0.0, 0.0]),
            'mass': 1200.0,
            'fuel': 100.0,
            'thrust': 0.0,
            'thrust_prev': 0.0,
            'landed': False,
            'impact_force': 0.0,
            'contact_points': [],
            'substep_correction': 0.0
        }

        self.time = 0.0
        self.dt = self.params.MIN_DT * 10
        self.accumulated_time = 0.0
        self.substeps_per_frame = 1
        self.cfl_adjust_count = 0

        self.state_history = deque(maxlen=60)
        self.max_velocity = 0.0
        self.max_acceleration = 0.0

        self.terrain_resolution = 64
        self.terrain_heights = None
        self._init_terrain()
        self._init_soil_particles()

        self.lander_rk4 = RK4Integrator(self._lander_acceleration)

    def _lander_acceleration(self, pos: np.ndarray, vel: np.ndarray, t: float, thrust: float) -> np.ndarray:
        gravity = np.array([0.0, -self.params.GRAVITY, 0.0])
        thrust_vec = np.array([0.0, thrust / self.lander_state['mass'], 0.0])

        terrain_h = self.get_terrain_height(pos[0], pos[2])
        altitude = pos[1] - terrain_h

        correction = np.zeros(3)
        if altitude < 15 and altitude > 0:
            terrain_normal = self.get_terrain_normal(pos[0], pos[2])
            target_up = np.array([0.0, 1.0, 0.0])
            alignment_correction = (target_up - terrain_normal) * 0.05
            correction[0] = -alignment_correction[0] * 2.0
            correction[2] = -alignment_correction[2] * 2.0

        drag = -0.0002 * np.linalg.norm(vel) * vel

        return gravity + thrust_vec + correction + drag

    def _init_terrain(self):
        size = self.terrain_resolution
        x = np.linspace(-50, 50, size)
        y = np.linspace(-50, 50, size)
        X, Y = np.meshgrid(x, y)
        np.random.seed(42)

        terrain = np.zeros_like(X)
        for octave in range(6):
            freq = 2 ** octave * 0.08
            amp = 0.78 ** octave * 2.4
            phase1 = np.random.uniform(0, np.pi * 2)
            phase2 = np.random.uniform(0, np.pi * 2)
            terrain += amp * (
                np.sin(X * freq + phase1) * np.cos(Y * freq * 0.7 + phase2) +
                np.sin(X * freq * 1.3 + phase1 + 1.5) * np.sin(Y * freq * 0.9 + phase2 + 0.8)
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

        fx = (x + 50) / 100 * (self.terrain_resolution - 1)
        fy = (y + 50) / 100 * (self.terrain_resolution - 1)

        ix0 = int(np.floor(np.clip(fx, 0, self.terrain_resolution - 2)))
        iy0 = int(np.floor(np.clip(fy, 0, self.terrain_resolution - 2)))
        ix1 = ix0 + 1
        iy1 = iy0 + 1

        tx = fx - ix0
        ty = fy - iy0

        h00 = self.terrain_heights[iy0, ix0]
        h10 = self.terrain_heights[iy0, ix1]
        h01 = self.terrain_heights[iy1, ix0]
        h11 = self.terrain_heights[iy1, ix1]

        h0 = (1 - tx) * h00 + tx * h10
        h1 = (1 - tx) * h01 + tx * h11
        return float((1 - ty) * h0 + ty * h1)

    def get_terrain_normal(self, x: float, y: float) -> np.ndarray:
        eps = 0.3
        h_center = self.get_terrain_height(x, y)
        h_dx = self.get_terrain_height(x + eps, y)
        h_dy = self.get_terrain_height(x, y + eps)
        tangent_x = np.array([eps, h_dx - h_center, 0.0])
        tangent_y = np.array([0.0, h_dy - h_center, eps])
        normal = np.cross(tangent_x, tangent_y)
        nrm = np.linalg.norm(normal)
        return normal / (nrm + 1e-10) if nrm > 0 else np.array([0.0, 1.0, 0.0])

    def _init_soil_particles(self):
        nx, ny = 40, 40
        spacing = 0.12
        layers = 6
        h = self.params.SMOOTHING_LENGTH

        positions = []
        np.random.seed(1234)
        for ix in range(nx):
            for iy in range(ny):
                px = (ix - nx / 2) * spacing
                py = (iy - ny / 2) * spacing
                base_h = self.get_terrain_height(px, py)
                for layer in range(layers):
                    jitter_x = (np.random.random() - 0.5) * 0.015
                    jitter_z = (np.random.random() - 0.5) * 0.015
                    lh = base_h - layer * spacing * 0.7 + np.random.uniform(-0.008, 0.008)
                    positions.append([px + jitter_x, lh, py + jitter_z])

        n = len(positions)
        pos_arr = np.array(positions, dtype=np.float64)

        self.particles['positions'] = pos_arr.copy()
        self.particles['positions_prev'] = pos_arr.copy()
        self.particles['velocities'] = np.zeros((n, 3), dtype=np.float64)
        self.particles['velocities_half'] = np.zeros((n, 3), dtype=np.float64)
        self.particles['accelerations'] = np.zeros((n, 3), dtype=np.float64)
        self.particles['accelerations_prev'] = np.zeros((n, 3), dtype=np.float64)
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
                                if j > i:
                                    diff = positions[i] - positions[j]
                                    dist_sq = diff[0] ** 2 + diff[1] ** 2 + diff[2] ** 2
                                    h_sq = (h * 1.2) ** 2
                                    if dist_sq < h_sq:
                                        neighbors[i].append(j)
                                        neighbors[j].append(i)

        return neighbors

    def _compute_density_pressure(self) -> Tuple[List, float]:
        n = len(self.particles['positions'])
        h = self.params.SMOOTHING_LENGTH
        m = self.params.PARTICLE_MASS

        if n == 0:
            return [], 0.0

        positions = self.particles['positions']
        velocities = self.particles['velocities']
        neighbors = self._compute_neighbors(positions, h)

        densities = np.full(n, m * SPHKernel.poly6(0.0, h) * 0.5, dtype=np.float64)

        for i in range(n):
            for j in neighbors[i]:
                diff = positions[i] - positions[j]
                r_norm_sq = diff[0] ** 2 + diff[1] ** 2 + diff[2] ** 2
                r_norm = np.sqrt(r_norm_sq)
                densities[i] += m * SPHKernel.poly6(r_norm, h)
                if j < n:
                    densities[j] += m * SPHKernel.poly6(r_norm, h)

        densities = np.clip(densities, self.params.SOIL_DENSITY * 0.5, self.params.SOIL_DENSITY * 3.0)
        self.particles['densities'] = densities

        rho0 = self.params.SOIL_DENSITY
        k = 1.5e4
        pressures = k * (np.power(densities / rho0, 7) - 1.0)
        pressures = np.clip(pressures, -5000.0, 1e6)
        self.particles['pressures'] = pressures

        max_vel = 0.0
        for i in range(n):
            v = velocities[i]
            speed = v[0] ** 2 + v[1] ** 2 + v[2] ** 2
            if speed > max_vel:
                max_vel = speed

        max_vel = np.sqrt(max_vel)

        return neighbors, max_vel

    def _compute_forces(self, neighbors: List[List[int]]) -> float:
        n = len(self.particles['positions'])
        h = self.params.SMOOTHING_LENGTH
        m = self.params.PARTICLE_MASS
        mu = self.params.VISCOSITY

        if n == 0:
            return 0.0

        positions = self.particles['positions']
        velocities = self.particles['velocities']
        densities = self.particles['densities']
        pressures = self.particles['pressures']

        accelerations = np.zeros((n, 3), dtype=np.float64)
        accelerations[:, 1] = -self.params.GRAVITY

        max_acc_mag = 0.0

        for i in range(n):
            rho_i = max(densities[i], 1e-6)
            p_i = pressures[i]
            acc = accelerations[i]

            for j in neighbors[i]:
                rho_j = max(densities[j], 1e-6)
                p_j = pressures[j]

                r_ij = positions[i] - positions[j]
                r_norm_sq = r_ij[0] ** 2 + r_ij[1] ** 2 + r_ij[2] ** 2
                r_norm = np.sqrt(r_norm_sq)

                if r_norm < 1e-10 or r_norm >= h:
                    continue

                pressure_force = -m * (p_i + p_j) / (2 * rho_j) * SPHKernel.spiky_grad(r_ij, h)
                acc += pressure_force / rho_i

                v_ij = velocities[j] - velocities[i]
                visc_force = m * mu / rho_j * v_ij * SPHKernel.viscosity_laplacian(r_norm, h)
                acc += visc_force / rho_i

                if r_norm < h * 0.4:
                    cohesion_dir = r_ij / (r_norm + 1e-10)
                    t_fac = 1 - r_norm / (h * 0.4)
                    cohesion_mag = self.params.COHESION * t_fac * t_fac
                    acc -= cohesion_mag * m / (rho_i * rho_j) * cohesion_dir

            acc_mag = acc[0] ** 2 + acc[1] ** 2 + acc[2] ** 2
            if acc_mag > max_acc_mag:
                max_acc_mag = acc_mag

            self.particles['accelerations'][i] = acc

        self.particles['accelerations_prev'] = self.particles.get('accelerations_prev', accelerations.copy())
        return np.sqrt(max_acc_mag)

    def _compute_adaptive_dt(self, max_vel: float, max_acc: float) -> float:
        h = self.params.SMOOTHING_LENGTH
        c = self.params.SOUND_SPEED

        dt_cfl = self.params.CFL_COEFFICIENT * h / (max(max_vel, 0.001) + c + 1e-8)

        dt_acc = np.inf
        if max_acc > 1e-6:
            dt_acc = self.params.CFL_COEFFICIENT * np.sqrt(h / (max_acc + 1e-8))

        dt_visc = self.params.CFL_COEFFICIENT * h * h * self.params.SOIL_DENSITY / (self.params.VISCOSITY + 1e-8)

        optimal_dt = min(dt_cfl, dt_acc, dt_visc)
        optimal_dt = max(self.params.MIN_DT, min(self.params.MAX_DT, optimal_dt))

        self.dt = 0.7 * self.dt + 0.3 * optimal_dt
        self.dt = max(self.params.MIN_DT, min(self.params.MAX_DT, self.dt))

        return self.dt

    def _verlet_integrate(self, dt: float):
        p = self.particles
        n = len(p['positions'])
        if n == 0:
            return

        acc = p['accelerations']
        acc_prev = p['accelerations_prev']
        pos = p['positions']
        pos_prev = p['positions_prev']
        vel = p['velocities']

        dt_sq = dt * dt
        half_dt = dt * 0.5

        new_pos = pos + vel * dt + half_dt * (2.0 * acc - acc_prev) * dt_sq / dt
        new_pos = 1.5 * pos - 0.5 * pos_prev + acc * dt_sq
        p['positions_prev'] = pos.copy()
        p['positions'] = new_pos

        vel_new = (p['positions'] - p['positions_prev']) / (dt + 1e-12)
        damping = 0.9999
        p['velocities'] = vel_new * damping

    def _enforce_boundary(self, dt: float):
        n = len(self.particles['positions'])
        if n == 0:
            return

        positions = self.particles['positions']
        positions_prev = self.particles['positions_prev']
        velocities = self.particles['velocities']

        for i in range(n):
            terrain_h = self.get_terrain_height(positions[i, 0], positions[i, 2])

            if positions[i, 1] < terrain_h - 0.01:
                normal = self.get_terrain_normal(positions[i, 0], positions[i, 2])
                penetration = terrain_h - 0.005 - positions[i, 1]

                if penetration > 0:
                    positions[i] += normal * penetration
                    if positions_prev is not None and len(positions_prev) > i:
                        positions_prev[i] += normal * penetration * 0.5

                    v_dot_n = velocities[i, 0] * normal[0] + velocities[i, 1] * normal[1] + velocities[i, 2] * normal[2]
                    if v_dot_n < 0:
                        v_normal = v_dot_n * normal
                        v_tangent = velocities[i] - v_normal
                        tangent_speed = np.sqrt(v_tangent[0] ** 2 + v_tangent[1] ** 2 + v_tangent[2] ** 2)
                        friction_factor = max(0.0, 1.0 - self.params.FRICTION * (1.0 + self.params.RESTITUTION))
                        if tangent_speed > 1e-10:
                            v_tangent = v_tangent * friction_factor
                        velocities[i] = -v_normal * self.params.RESTITUTION + v_tangent

                        positions_prev[i] = positions[i] - velocities[i] * dt * 0.9

            for axis in [0, 2]:
                if positions[i, axis] < -48:
                    positions[i, axis] = -48
                    if velocities[i, axis] < 0:
                        velocities[i, axis] *= -self.params.RESTITUTION
                        positions_prev[i, axis] = -48 + velocities[i, axis] * dt * 0.1
                elif positions[i, axis] > 48:
                    positions[i, axis] = 48
                    if velocities[i, axis] > 0:
                        velocities[i, axis] *= -self.params.RESTITUTION
                        positions_prev[i, axis] = 48 + velocities[i, axis] * dt * 0.1

    def _update_lander_rk4(self, dt: float):
        state = self.lander_state

        if state['landed']:
            state['velocity'] *= np.exp(-dt * 8.0)
            state['angular_velocity'] *= np.exp(-dt * 10.0)
            state['position'] += state['velocity'] * dt
            return

        terrain_h = self.get_terrain_height(state['position'][0], state['position'][2])
        altitude = state['position'][1] - terrain_h

        state['thrust_prev'] = state['thrust']
        hover_throttle = 0.0

        if altitude < 80 and state['fuel'] > 0:
            nominal_throttle = 0.0
            if altitude > 50:
                nominal_throttle = 0.08
            elif altitude > 30:
                nominal_throttle = 0.18
            elif altitude > 15:
                nominal_throttle = 0.28
            elif altitude > 5:
                v_vert = state['velocity'][1]
                target_landing_rate = altitude * 0.25
                throttle_error = (v_vert + target_landing_rate) * 4.5
                nominal_throttle = np.clip(0.3 + throttle_error, 0.05, 0.55)
            else:
                v_vert = state['velocity'][1]
                nominal_throttle = np.clip(0.22 - v_vert * 8.0, 0.0, 0.5)

            hover_throttle = nominal_throttle
            state['thrust'] = hover_throttle * 10000.0 * (state['mass'] / 1200.0)

            fuel_rate = 0.009 * hover_throttle * (1.0 + altitude * 0.005)
            state['fuel'] = max(0.0, state['fuel'] - fuel_rate * dt * 4)
            if state['fuel'] <= 0:
                state['fuel'] = 0.0
                state['thrust'] = 0.0
        else:
            state['thrust'] = 0.0

        current_thrust = state['thrust']

        state['position_prev'] = state['position'].copy()

        new_pos, new_vel = self.lander_rk4.step(
            state['position'].copy(),
            state['velocity'].copy(),
            dt,
            self.time,
            current_thrust
        )

        state['jerk'] = ((new_vel - state['velocity']) / (dt + 1e-12) - state['acceleration']) / (dt + 1e-12)
        state['acceleration'] = (new_vel - state['velocity']) / (dt + 1e-12)
        state['position'] = new_pos
        state['velocity'] = new_vel

        if altitude < 20 and altitude > 0:
            terrain_normal = self.get_terrain_normal(state['position'][0], state['position'][2])
            angular_correction = np.array([
                terrain_normal[2] * 0.08,
                (np.random.random() - 0.5) * 0.002,
                -terrain_normal[0] * 0.08
            ])
            state['angular_velocity'] += angular_correction * dt * 10
            drift_compensation = np.array([
                -state['velocity'][0] * 0.02,
                0.0,
                -state['velocity'][2] * 0.02
            ])
            state['velocity'] += drift_compensation * dt * 10

        state['attitude'] += state['angular_velocity'] * dt
        state['angular_velocity'] *= np.exp(-dt * 0.8)
        state['attitude'] = np.clip(state['attitude'], -0.4, 0.4)

        landing_height = terrain_h + 1.8
        if state['position'][1] <= landing_height:
            penetration = landing_height - state['position'][1]
            state['position'][1] = landing_height

            v_diff = state['position'] - state['position_prev']
            impact_v = max(0.0, -v_diff[1] / (dt + 1e-12))
            state['impact_force'] = impact_v * state['mass'] / max(dt * 15, 0.03)

            damping_factor = np.exp(-penetration * 50)
            state['velocity'] *= np.array([0.05, 0.0, 0.05]) * damping_factor
            state['angular_velocity'] *= np.exp(-penetration * 30)
            state['landed'] = True

            self._eject_dust_on_landing(state['position'], state['impact_force'])
            self._eject_bulk_soil(state['position'], state['impact_force'])

    def _build_dust_spatial_hash(self, cell_size: float):
        p = self.dust_particles
        n = len(p['positions'])
        cells = {}
        for i in range(n):
            key = (
                int(p['positions'][i, 0] / cell_size),
                int(p['positions'][i, 1] / cell_size),
                int(p['positions'][i, 2] / cell_size)
            )
            if key not in cells:
                cells[key] = []
            cells[key].append(i)
        p['hash_cells'] = cells
        return cells, cell_size

    def _dust_repulsion_force(self, idx: int, cells: Dict, cell_size: float) -> np.ndarray:
        p = self.dust_particles
        pos = p['positions'][idx]
        repulsion = np.zeros(3, dtype=np.float64)

        cx = int(pos[0] / cell_size)
        cy = int(pos[1] / cell_size)
        cz = int(pos[2] / cell_size)

        min_dist = cell_size * 0.35
        min_dist_sq = min_dist * min_dist
        strength = self.params.DUST_REPULSION * 1000

        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                for dz in [-1, 0, 1]:
                    key = (cx + dx, cy + dy, cz + dz)
                    if key not in cells:
                        continue
                    for j in cells[key]:
                        if j == idx:
                            continue
                        diff = pos - p['positions'][j]
                        dist_sq = diff[0] ** 2 + diff[1] ** 2 + diff[2] ** 2
                        if dist_sq < min_dist_sq and dist_sq > 1e-14:
                            dist = np.sqrt(dist_sq)
                            overlap = (min_dist - dist) / min_dist
                            repulsion += diff / dist * overlap * overlap * strength

        return repulsion

    def _update_dust_particles(self, dt: float):
        p = self.dust_particles
        n = len(p['positions'])
        if n == 0:
            return

        grav = -self.params.GRAVITY * 0.35

        cells, cell_size = self._build_dust_spatial_hash(0.18)

        acc = p['accelerations']
        vel = p['velocities']
        pos = p['positions']
        sizes = p['sizes']

        for i in range(n):
            speed_sq = vel[i, 0] ** 2 + vel[i, 1] ** 2 + vel[i, 2] ** 2
            speed = np.sqrt(speed_sq) + 1e-8
            drag = self.params.DUST_DRAG * speed * sizes[i] * 65

            acc[i, 0] = -drag * vel[i, 0] / speed
            acc[i, 1] = grav - drag * vel[i, 1] / speed
            acc[i, 2] = -drag * vel[i, 2] / speed

            rep = self._dust_repulsion_force(i, cells, cell_size)
            acc[i] += rep

            diffusion = np.random.normal(0, np.sqrt(self.params.DUST_DIFFUSION / max(dt, 1e-8)), 3)
            acc[i] += diffusion

            acc[i] += np.random.normal(0, 0.006, 3)

        vel += acc * dt
        pos += vel * dt

        for i in range(n):
            terrain_h = self.get_terrain_height(pos[i, 0], pos[i, 2])
            if pos[i, 1] < terrain_h + 0.002:
                pos[i, 1] = terrain_h + 0.003
                if vel[i, 1] < 0:
                    vel[i, 1] *= -0.2
                    tangent_mag = np.sqrt(vel[i, 0] ** 2 + vel[i, 2] ** 2)
                    if tangent_mag > 0.001:
                        friction = max(0.3, 1.0 - tangent_mag * 0.5)
                        vel[i, 0] *= friction
                        vel[i, 2] *= friction

        age = self.time - p['birth_times']
        alive = age < p['lifetimes']
        settled = np.logical_and(
            np.logical_and(
                np.abs(vel[:, 0]) < 0.02,
                np.abs(vel[:, 2]) < 0.02
            ),
            np.abs(vel[:, 1]) < 0.01
        )
        near_ground = np.array([self.get_terrain_height(pos[i, 0], pos[i, 2])
                                for i in range(n)]) + 0.01
        on_ground = pos[:, 1] < near_ground + 0.005
        dead_settled = np.logical_not(np.logical_and(settled, on_ground))
        alive = np.logical_and(alive, np.logical_or(dead_settled, age < 3.0))

        for key in p:
            if key == 'hash_cells':
                continue
            if p[key].ndim == 2:
                p[key] = p[key][alive]
            else:
                p[key] = p[key][alive]

    def _eject_dust_on_landing(self, position: np.ndarray, force: float):
        n_dust = min(int(force * 0.075), 600)
        if n_dust <= 0:
            return

        impact_radius = max(1.5, min(6.0, force / 4000))
        new_pos = np.zeros((n_dust, 3), dtype=np.float64)

        for i in range(n_dust):
            angle = np.random.uniform(0, 2 * np.pi)
            r = np.sqrt(np.random.uniform(0, 1)) * impact_radius
            new_pos[i, 0] = position[0] + np.cos(angle) * r
            new_pos[i, 2] = position[2] + np.sin(angle) * r
            surface_h = self.get_terrain_height(new_pos[i, 0], new_pos[i, 2])
            new_pos[i, 1] = surface_h + np.random.uniform(0.0, 0.15)

        angles = np.random.uniform(0, 2 * np.pi, n_dust)
        radial_dist = np.sqrt(np.sum((new_pos[:, [0, 2]] - position[[0, 2]]) ** 2, axis=1))
        normalized_dist = np.clip(radial_dist / impact_radius, 0.05, 1.0)

        force_factor = force / 10000.0
        radial_base = np.random.uniform(1.2, 5.5, n_dust) * force_factor
        radial_speed = radial_base * (0.3 + 0.7 * (1.0 - normalized_dist))

        vert_base = np.random.uniform(2.5, 8.0, n_dust) * force_factor
        vert_speed = vert_base * (0.4 + 0.6 * np.exp(-normalized_dist * 1.5))

        new_vel = np.zeros((n_dust, 3), dtype=np.float64)
        new_vel[:, 0] = np.cos(angles) * radial_speed
        new_vel[:, 2] = np.sin(angles) * radial_speed
        new_vel[:, 1] = vert_speed + np.random.uniform(0, 0.5, n_dust)

        new_acc = np.zeros((n_dust, 3), dtype=np.float64)
        new_sizes = np.random.uniform(0.008, 0.038, n_dust) * (1.0 + force_factor * 0.3)
        new_lifetimes = np.random.uniform(10.0, 32.0, n_dust) * (1.0 + normalized_dist * 0.5)
        birth_times = np.full(n_dust, self.time)

        p = self.dust_particles
        for key in ['positions', 'velocities', 'accelerations']:
            p[key] = np.vstack([p[key], locals()[f'new_{key[:-1]}']])
        p['sizes'] = np.concatenate([p['sizes'], new_sizes])
        p['lifetimes'] = np.concatenate([p['lifetimes'], new_lifetimes])
        p['birth_times'] = np.concatenate([p['birth_times'], birth_times])

    def _eject_bulk_soil(self, position: np.ndarray, force: float):
        n_soil = min(int(force * 0.0038), 30)
        if n_soil <= 0:
            return

        p = self.particles

        new_pos = np.zeros((n_soil, 3), dtype=np.float64)
        for i in range(n_soil):
            angle = np.random.uniform(0, 2 * np.pi)
            r = np.sqrt(np.random.uniform(0, 1)) * 0.7
            new_pos[i, 0] = position[0] + np.cos(angle) * r
            new_pos[i, 2] = position[2] + np.sin(angle) * r
            surface_h = self.get_terrain_height(new_pos[i, 0], new_pos[i, 2])
            new_pos[i, 1] = surface_h + np.random.uniform(-0.05, 0.05)

        angles = np.random.uniform(0, 2 * np.pi, n_soil)
        force_factor = force / 10000.0
        radial_speed = np.random.uniform(0.9, 3.2, n_soil) * (0.5 + force_factor * 0.5)
        vert_speed = np.random.uniform(1.4, 4.2, n_soil) * (0.5 + force_factor * 0.5)

        new_vel = np.zeros((n_soil, 3), dtype=np.float64)
        new_vel[:, 0] = np.cos(angles) * radial_speed
        new_vel[:, 2] = np.sin(angles) * radial_speed
        new_vel[:, 1] = vert_speed

        new_acc = np.zeros((n_soil, 3), dtype=np.float64)
        new_dens = np.full(n_soil, self.params.SOIL_DENSITY)
        new_pres = np.zeros(n_soil)
        new_types = np.full(n_soil, 1, dtype=np.int32)
        new_life = np.random.uniform(40.0, 150.0, n_soil)
        new_sizes = np.full(n_soil, self.params.SMOOTHING_LENGTH * 0.5)
        new_colors = np.random.uniform([0.65, 0.6, 0.55], [0.78, 0.73, 0.68], (n_soil, 3))

        p['positions'] = np.vstack([p['positions'], new_pos])
        p['positions_prev'] = np.vstack([p['positions_prev'], new_pos - new_vel * self.dt * 0.5])
        p['velocities'] = np.vstack([p['velocities'], new_vel])
        p['velocities_half'] = np.vstack([p['velocities_half'], new_vel])
        p['accelerations'] = np.vstack([p['accelerations'], new_acc])
        p['accelerations_prev'] = np.vstack([p['accelerations_prev'], new_acc])
        p['densities'] = np.concatenate([p['densities'], new_dens])
        p['pressures'] = np.concatenate([p['pressures'], new_pres])
        p['types'] = np.concatenate([p['types'], new_types])
        p['lifetimes'] = np.concatenate([p['lifetimes'], new_life])
        p['sizes'] = np.concatenate([p['sizes'], new_sizes])
        p['colors'] = np.vstack([p['colors'], new_colors])

    def _compute_substeps(self, target_frame_dt: float) -> Tuple[int, float]:
        if self.dt <= 0:
            self.dt = self.params.MIN_DT * 20

        ideal_n = int(np.ceil(target_frame_dt / self.dt))
        ideal_n = max(1, min(ideal_n, 16))

        actual_dt = target_frame_dt / ideal_n
        actual_dt = max(self.params.MIN_DT, min(self.params.MAX_DT, actual_dt))

        actual_n = max(1, int(np.ceil(target_frame_dt / actual_dt)))
        final_dt = target_frame_dt / actual_n
        final_dt = max(self.params.MIN_DT, min(self.params.MAX_DT * 1.5, final_dt))

        return actual_n, final_dt

    def step(self, frame_dt: Optional[float] = None):
        if frame_dt is None:
            frame_dt = 0.05
        frame_dt = max(1e-4, min(0.15, frame_dt))

        substeps, dt_actual = self._compute_substeps(frame_dt)

        for _ in range(substeps):
            neighbors, max_vel = self._compute_density_pressure()
            max_acc = self._compute_forces(neighbors)
            self._compute_adaptive_dt(max_vel, max_acc)

            dt_use = min(dt_actual, self.dt * 1.5)

            self._verlet_integrate(dt_use)
            self._enforce_boundary(dt_use)
            self._update_dust_particles(dt_use)
            self._update_lander_rk4(dt_use)

            self.time += dt_use
            self.accumulated_time += dt_use

        self.max_velocity = max_vel
        self.max_acceleration = max_acc

        self.state_history.append({
            't': self.time,
            'dt': dt_use,
            'lander_pos': self.lander_state['position'].copy(),
            'lander_vel': self.lander_state['velocity'].copy(),
            'lander_acc': self.lander_state['acceleration'].copy(),
            'lander_att': self.lander_state['attitude'].copy(),
            'substeps': substeps
        })

        if self.time > 180 and len(self.particles['positions']) > 9600:
            n = len(self.particles['positions'])
            keep_mask = np.ones(n, dtype=bool)
            keep_mask[9600:] = False
            for key in self.particles:
                if key == 'hash_cells':
                    continue
                if self.particles[key].ndim == 2:
                    self.particles[key] = self.particles[key][keep_mask]
                else:
                    self.particles[key] = self.particles[key][keep_mask]

    def get_state(self) -> Dict:
        soil_count = len(self.particles['positions'])
        dust_count = len(self.dust_particles['positions'])

        soil_data = None
        dust_data = None

        step = max(1, soil_count // 5000)
        if soil_count > 0:
            soil_data = {
                'positions': self.particles['positions'].astype(np.float32)[::step].tolist(),
                'colors': self.particles['colors'].astype(np.float32)[::step].tolist(),
                'sizes': self.particles['sizes'].astype(np.float32)[::step].tolist(),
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

        hist = []
        h_list = list(self.state_history)
        if len(h_list) >= 2:
            for h in h_list[-3:]:
                hist.append({
                    't': h['t'],
                    'p': h['lander_pos'].astype(np.float32).tolist(),
                    'v': h['lander_vel'].astype(np.float32).tolist(),
                    'a': h['lander_att'].astype(np.float32).tolist()
                })

        return {
            'time': self.time,
            'dt': self.dt,
            'frame_dt': 0.05,
            'actual_substeps': len(h_list) > 0 and h_list[-1].get('substeps', 1) or 1,
            'max_velocity': float(self.max_velocity),
            'max_acceleration': float(self.max_acceleration),
            'lander': {
                'position': self.lander_state['position'].tolist(),
                'position_prev': self.lander_state['position_prev'].tolist(),
                'velocity': self.lander_state['velocity'].tolist(),
                'acceleration': self.lander_state['acceleration'].tolist(),
                'jerk': self.lander_state['jerk'].tolist(),
                'attitude': self.lander_state['attitude'].tolist(),
                'fuel': float(self.lander_state['fuel']),
                'altitude': float(self.lander_state['position'][1] - terrain_h),
                'landed': bool(self.lander_state['landed']),
                'impact_force': float(self.lander_state['impact_force']),
                'mass': float(self.lander_state['mass']),
                'thrust': float(self.lander_state['thrust'])
            },
            'prediction': {
                'dt_horizon': 0.3,
                'history': hist
            },
            'soil_particles': soil_data,
            'dust_particles': dust_data,
            'stats': {
                'soil_count': soil_count,
                'dust_count': dust_count,
                'cfl_dt': self.dt,
                'cfl_adjustments': self.cfl_adjust_count
            }
        }

    def reset(self):
        self.time = 0.0
        self.accumulated_time = 0.0
        self.dt = self.params.MIN_DT * 10
        self.state_history.clear()
        self.max_velocity = 0.0
        self.max_acceleration = 0.0

        self.particles = {
            'positions': np.empty((0, 3), dtype=np.float64),
            'positions_prev': np.empty((0, 3), dtype=np.float64),
            'velocities': np.empty((0, 3), dtype=np.float64),
            'velocities_half': np.empty((0, 3), dtype=np.float64),
            'accelerations': np.empty((0, 3), dtype=np.float64),
            'accelerations_prev': np.empty((0, 3), dtype=np.float64),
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
            'birth_times': np.empty(0, dtype=np.float64),
            'hash_cells': {}
        }
        self.lander_state = {
            'position': np.array([0.0, 100.0, 0.0]),
            'position_prev': np.array([0.0, 100.0, 0.0]),
            'velocity': np.array([0.0, 0.0, 0.0]),
            'acceleration': np.array([0.0, -self.params.GRAVITY, 0.0]),
            'jerk': np.array([0.0, 0.0, 0.0]),
            'attitude': np.array([0.0, 0.0, 0.0]),
            'angular_velocity': np.array([0.0, 0.0, 0.0]),
            'mass': 1200.0,
            'fuel': 100.0,
            'thrust': 0.0,
            'thrust_prev': 0.0,
            'landed': False,
            'impact_force': 0.0,
            'contact_points': [],
            'substep_correction': 0.0
        }
        self._init_soil_particles()

    def set_lander_position(self, x: float, y: float, z: float):
        pos = np.array([x, y, z], dtype=np.float64)
        self.lander_state['position'] = pos.copy()
        self.lander_state['position_prev'] = pos.copy()

    def get_terrain_data(self) -> Dict:
        return {
            'heights': self.terrain_heights.astype(np.float32).tolist(),
            'x': self.terrain_x.tolist(),
            'y': self.terrain_y.tolist(),
            'resolution': self.terrain_resolution,
            'size': 100
        }
