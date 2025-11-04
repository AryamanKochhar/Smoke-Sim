import numpy as np
import matplotlib.pyplot as plt

class AdvancedSmokeSimulator:
    def __init__(self, size=128, dt=0.05, diff=0.001, visc=0.0, omega_sor=1.7, N_vc=0.05):
        self.size = size
        self.dt = dt
        self.diff = diff
        self.visc = visc
        self.omega_sor = omega_sor
        self.N_vc = N_vc
        self.dx = 1.0 / size
        self.u = np.zeros((size + 1, size))  # x-velocity on vertical faces (N+1 rows y, N cols x)
        self.v = np.zeros((size, size + 1))  # y-velocity on horizontal faces (N rows y, N+1 cols x)
        self.density = np.zeros((size, size))
        self.temperature = np.zeros((size, size))
        self.pressure = np.zeros((size, size))
        self.solid = np.zeros((size, size), bool)
        self._setup_obstacle()

    def _setup_obstacle(self):
        center = self.size / 2
        radius = 15
        y, x = np.ogrid[:self.size, :self.size]
        self.solid = ((x - center)**2 + (y - center)**2 <= radius**2)

    def add_density(self, x, y, amount=1.0):
        ix, iy = int(x), int(y)
        if 0 <= ix < self.size and 0 <= iy < self.size and not self.solid[iy, ix]:
            self.density[iy, ix] += amount
            self.temperature[iy, ix] += amount

    def add_velocity_source(self, x, y, vx=0.0, vy=0.0):
        ix, iy = int(x), int(y)
        if 0 <= ix < self.size and 0 <= iy < self.size:
            self.u[iy, ix] += vx
            self.v[iy, ix] += vy

    def _interpolate_velocity(self, x, y):
        """Bilinear interpolation at cell center (x col, y row)."""
        i = np.clip(int(y), 0, self.size - 2)  # row floor
        j = np.clip(int(x), 0, self.size - 2)  # col floor
        dx_ = x - j
        dy_ = y - i
        # u interpolation
        u00 = self.u[i, j]
        u10 = self.u[i + 1, j]
        u01 = self.u[i, j + 1]
        u11 = self.u[i + 1, j + 1]
        u = (1 - dx_) * (1 - dy_) * u00 + dx_ * (1 - dy_) * u01 + (1 - dx_) * dy_ * u10 + dx_ * dy_ * u11
        # v interpolation
        v00 = self.v[i, j]
        v10 = self.v[i + 1, j]
        v01 = self.v[i, j + 1]
        v11 = self.v[i + 1, j + 1]
        v = (1 - dx_) * (1 - dy_) * v00 + dx_ * (1 - dy_) * v01 + (1 - dx_) * dy_ * v10 + dx_ * dy_ * v11
        return u, v

    def _advect(self, d_old, u, v, dt, field='density'):
        """Advection for square fields (density/temp)."""
        d_new = np.zeros_like(d_old)
        dt0 = dt * self.size
        for i in range(self.size):  # rows y
            for j in range(self.size):  # cols x
                if self.solid[i, j]:
                    continue
                trace_x, trace_y = j + 0.5, i + 0.5
                u_, v_ = self._interpolate_velocity(trace_x, trace_y)
                trace_x -= dt0 * u_
                trace_y -= dt0 * v_
                trace_x = np.clip(trace_x, 0.5, self.size - 0.5)
                trace_y = np.clip(trace_y, 0.5, self.size - 0.5)
                i0 = np.clip(int(trace_y - 0.5), 0, self.size - 2)
                j0 = np.clip(int(trace_x - 0.5), 0, self.size - 2)
                s1 = trace_x - (j0 + 0.5)
                t1 = trace_y - (i0 + 0.5)
                s0, t0 = 1 - s1, 1 - t1
                if field == 'density':
                    bias = 0.5 * (1 + np.sign(u_ + v_))
                    s1 *= bias
                    t1 *= bias
                    s0, t0 = 1 - s1, 1 - t1
                d_new[i, j] = (s0 * (t0 * d_old[i0, j0] + t1 * d_old[i0, j1 := j0 + 1]) +
                               s1 * (t0 * d_old[i1 := i0 + 1, j0] + t1 * d_old[i1, j1]))
        return d_new

    def _advect_on_grid(self, d_old, u, v, dt, shape):
        """Advection for staggered fields (u/v)."""
        n1, n2 = shape
        d_new = np.zeros(shape)
        dt0 = dt * self.size
        for ii in range(n1):
            for jj in range(n2):
                trace_x, trace_y = jj + 0.5, ii + 0.5
                u_, v_ = self._interpolate_velocity(trace_x, trace_y)
                trace_x -= dt0 * u_
                trace_y -= dt0 * v_
                trace_x = np.clip(trace_x, 0.5, self.size - 0.5)
                trace_y = np.clip(trace_y, 0.5, self.size - 0.5)
                i0 = np.clip(int(trace_y - 0.5), 0, n1 - 2)
                j0 = np.clip(int(trace_x - 0.5), 0, n2 - 2)
                s1 = trace_x - (j0 + 0.5)
                t1 = trace_y - (i0 + 0.5)
                s0, t0 = 1 - s1, 1 - t1
                d_new[ii, jj] = (s0 * (t0 * d_old[i0, j0] + t1 * d_old[i0, j0 + 1]) +
                                 s1 * (t0 * d_old[i0 + 1, j0] + t1 * d_old[i0 + 1, j0 + 1]))
        return d_new

    def _diffuse(self, b, x, diff, dt):
        """Shape-aware diffusion with zero-gradient boundaries."""
        n1, n2 = x.shape
        a = dt * diff * self.size**2
        x_new = x.copy()
        for _ in range(20):
            for i in range(1, n1 - 1):
                for j in range(1, n2 - 1):
                    x_new[i, j] = (x[i, j] + a * (x_new[i-1, j] + x_new[i+1, j] +
                                                  x_new[i, j-1] + x_new[i, j+1])) / (1 + 4 * a)
        # Zero-gradient boundaries
        if n1 > 1:
            x_new[0, :] = x_new[1, :]
            x_new[-1, :] = x_new[-2, :]
        if n2 > 1:
            x_new[:, 0] = x_new[:, 1]
            x_new[:, -1] = x_new[:, -2]
        return x_new

    def _compute_vorticity(self):
        omega = np.zeros((self.size, self.size))
        for i in range(1, self.size - 1):
            for j in range(1, self.size - 1):
                if self.solid[i, j]: continue
                omega[i, j] = ((self.v[i, j+1] - self.v[i, j-1]) / (2 * self.dx) -
                               (self.u[i+1, j] - self.u[i-1, j]) / (2 * self.dx))
        return omega

    def _vorticity_confinement(self, dt):
        omega = self._compute_vorticity()
        omega_mag = np.sqrt(omega**2 + 1e-6)
        grad_mag_x = np.zeros_like(omega)
        grad_mag_y = np.zeros_like(omega)
        for i in range(1, self.size - 1):
            for j in range(1, self.size - 1):
                if self.solid[i, j]: continue
                grad_mag_x[i, j] = (omega_mag[i, j+1] - omega_mag[i, j-1]) / (2 * self.dx)
                grad_mag_y[i, j] = (omega_mag[i+1, j] - omega_mag[i-1, j]) / (2 * self.dx)
        force_x = self.N_vc * grad_mag_y * omega / omega_mag
        force_y = -self.N_vc * grad_mag_x * omega / omega_mag
        # Distribute forces to staggered grids
        self.u[1:, :] += dt * force_x
        self.u[:-1, :] += dt * force_x
        self.u /= 2
        self.v[:, 1:] += dt * force_y
        self.v[:, :-1] += dt * force_y
        self.v /= 2

    def _project(self):
      div = np.zeros((self.size, self.size))
      self.pressure.fill(0)
      for i in range(self.size):
          for j in range(self.size):
              if self.solid[i, j]: 
                  continue
              div[i, j] = 0.5 * ((self.u[i+1, j] - self.u[i, j]) +
                                (self.v[i, j+1] - self.v[i, j])) / self.dx

      # SOR red-black (interior only)
      for _ in range(20):
          for i in range(1, self.size - 1):
              for j in range(1 + (i % 2), self.size - 1, 2):  # ✅ fixed
                  if self.solid[i, j]:
                      continue
                  p_n = (self.pressure[i-1, j] + self.pressure[i+1, j] +
                        self.pressure[i, j-1] + self.pressure[i, j+1])
                  self.pressure[i, j] = (p_n + self.dx**2 * div[i, j]) / 4
                  self.pressure[i, j] = (self.omega_sor * self.pressure[i, j] + 
                                        (1 - self.omega_sor) * self.pressure[i, j])
          for i in range(1, self.size - 1):
              for j in range((i % 2), self.size - 1, 2):  # ✅ fixed
                  if self.solid[i, j]:
                      continue
                  p_n = (self.pressure[i-1, j] + self.pressure[i+1, j] +
                        self.pressure[i, j-1] + self.pressure[i, j+1])
                  self.pressure[i, j] = (p_n + self.dx**2 * div[i, j]) / 4
                  self.pressure[i, j] = (self.omega_sor * self.pressure[i, j] +
                                        (1 - self.omega_sor) * self.pressure[i, j])


    def _vel_step(self, dt):
        u_old = self.u.copy()
        v_old = self.v.copy()
        self.u = self._advect_on_grid(u_old, self.u, self.v, dt, self.u.shape)
        self.v = self._advect_on_grid(v_old, self.u, self.v, dt, self.v.shape)
        self.u = self._diffuse(1.0, self.u, self.visc, dt)
        self.v = self._diffuse(1.0, self.v, self.visc, dt)
        self._vorticity_confinement(dt)
        self._project()

    def _dens_step(self, dt):
        self.density = self._advect(self.density, self.u, self.v, dt, 'density')
        self.temperature = self._advect(self.temperature, self.u, self.v, dt, 'density')
        self.density = self._diffuse(1.0, self.density, self.diff, dt)
        self.temperature = self._diffuse(1.0, self.temperature, self.diff, dt)

    def _add_buoyancy(self, dt, amb_temp=0.0):
        for i in range(self.size-1):
            for j in range(self.size-1):
                if self.solid[i, j]: continue
                force = (self.temperature[i, j] - amb_temp) * 9.8
                self.v[i, j] += dt * force * 0.5
                self.v[i + 1, j] += dt * force * 0.5

    def step(self, substeps=4):
        sub_dt = self.dt / substeps
        max_vel = np.sqrt(np.max(self.u**2) + np.max(self.v**2))
        self.dt = min(self.dt, 0.5 * self.dx / (max_vel + 1e-6))
        for _ in range(substeps):
            self._vel_step(sub_dt)
            self._add_buoyancy(sub_dt)
            self._dens_step(sub_dt)

    def run(self, steps=1000, source_every=5):
        plt.ion()
        fig, ax = plt.subplots(figsize=(8, 8))
        im = ax.imshow(self.density, cmap='hot', origin='lower', vmin=0, vmax=0.5)
        ax.set_title('Advanced 2D Smoke Simulator (Fixed Diffusion)')
        ax.contour(self.solid.astype(float), levels=[0.5], colors='blue')
        for step in range(steps):
            if step % source_every == 0:
                for _ in range(10):
                    rx, ry = np.random.randint(20, 40), np.random.randint(5, 15)
                    self.add_density(rx, ry, 50)
            self.step()
            if step % 10 == 0:
                im.set_array(self.density)
                plt.pause(0.05)
        plt.ioff()
        plt.show()

if __name__ == "__main__":
    sim = AdvancedSmokeSimulator(size=128, diff=0.0005, N_vc=0.1)
    sim.run(steps=2000, source_every=3)