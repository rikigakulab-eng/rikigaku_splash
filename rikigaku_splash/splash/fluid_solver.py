from __future__ import annotations
import numpy as np
from scipy.ndimage import sobel
from splash.config import SIM_CONFIG
from splash.surface_extractor import build_surface_maps
from splash.materials import MATERIAL_DB
from splash.water_gun import WaterGun
from splash.balloon import WaterBalloonLauncher
from splash.bucket import WaterBucketThrower

class MultiphysicsFluidSolver:
    def __init__(self, width_px: int = 256, height_px: int = 256, spacing_m: float = 0.001):
        self.w, self.h, self.dx, self.g = width_px, height_px, spacing_m, 9.80665
        self.rheo = MATERIAL_DB["water"]
        self.gun = WaterGun(width_px, height_px, spacing_m)
        self.balloon = WaterBalloonLauncher(width_px, height_px, spacing_m)
        self.bucket = WaterBucketThrower(width_px, height_px, spacing_m)
        gy, gx = np.mgrid[0:height_px, 0:width_px]
        self._coords = np.column_stack([(gx.ravel() + 0.5) * spacing_m, (gy.ravel() + 0.5) * spacing_m]).astype(np.float32)
        self._vols = np.full(width_px * height_px, spacing_m * spacing_m, dtype=np.float32)
        self.h0 = np.zeros((height_px, width_px), dtype=np.float32)
        self.s_abs = np.zeros((height_px, width_px), dtype=np.float32)
        self.perm = np.full((height_px, width_px), 0.55, dtype=np.float32)
        self.z_surf = np.zeros((height_px, width_px), dtype=np.float32)
        self.grad_x = np.zeros((height_px, width_px), dtype=np.float32)
        self.grad_y = np.zeros((height_px, width_px), dtype=np.float32)
        self.normal_x = np.zeros((height_px, width_px), dtype=np.float32)
        self.normal_y = np.zeros((height_px, width_px), dtype=np.float32)
        self.normal_z = np.ones((height_px, width_px), dtype=np.float32)
        self.seam_barrier = np.ones((height_px, width_px), dtype=np.float32)
        self.fsi_softness = np.ones((height_px, width_px), dtype=np.float32)
        self.char_mask = np.ones((height_px, width_px), dtype=np.float32)
        self.fsi_disp = np.zeros((height_px, width_px, 2), dtype=np.float32)
        self.fsi_vel = np.zeros((height_px, width_px, 2), dtype=np.float32)
        self._lap_fsi = np.zeros_like(self.fsi_disp)
        self.rivulets = []
        self._has_h, self._has_fsi = False, False

    def set_material(self, spec): self.rheo = spec

    def reset(self):
        self.h0.fill(0.0); self.s_abs.fill(0.0); self.fsi_disp.fill(0.0); self.fsi_vel.fill(0.0)
        self.rivulets.clear(); self.balloon.in_flight.clear(); self.bucket.in_flight.clear(); self.bucket.impacts.clear(); self.bucket.droplets = self.bucket.droplets[:0]; self._has_h = self._has_fsi = False

    def wipe(self, uv, rad_mult: float = 1.3, duv=(0.0, 0.0), power: float = 0.52, push: float = 1.2):
        cx, cy = float(uv[0]) * self.w, float(uv[1]) * self.h
        r_uv = 0.018 * float(rad_mult)
        rx = max(2.2, r_uv * self.w)
        ry = max(2.2, r_uv * self.h)
        yy, xx = np.ogrid[0:self.h, 0:self.w]
        d2 = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
        falloff = np.exp(-2.2 * d2) * (d2 < 2.2)

        dx, dy = float(duv[0]), float(duv[1])
        if (dx * dx + dy * dy) > 1e-8 and SIM_CONFIG.jiggle_power > 0.0:
            imp = (0.24 * float(push) * SIM_CONFIG.jiggle_power) * falloff * self.fsi_softness
            self.fsi_vel[..., 0] = np.clip(self.fsi_vel[..., 0] + dx * imp, -0.06, 0.06)
            self.fsi_vel[..., 1] = np.clip(self.fsi_vel[..., 1] + dy * imp, -0.06, 0.06)
            self._has_fsi = True

        if not self._has_h and not self.rivulets:
            return
        atten = 1.0 - float(np.clip(power, 0.05, 0.98)) * falloff
        self.h0 *= atten
        self.s_abs *= atten
        if self.rivulets:
            self.rivulets = [rv for rv in self.rivulets if ((rv[0] - cx) / rx) ** 2 + ((rv[1] - cy) / ry) ** 2 > 1.0]
        if not self.rivulets and float(np.max(self.h0)) < 5.0e-8:
            self.h0.fill(0.0); self.s_abs.fill(0.0); self._has_h = False

    def _apply_impact(self, dh, iv):
        dh_g, iv_g = dh.reshape(self.h, self.w), iv.reshape(self.h, self.w, 2)
        self.h0 += dh_g * (1.8 + 0.6 * self.char_mask) * (0.65 + 0.35 * self.seam_barrier)
        self._has_h = True
        imp = 0.11 * SIM_CONFIG.jiggle_power * (self.rheo.density / 1000.0) ** 1.35
        if imp > 0.0:
            spd_mag = np.hypot(iv_g[..., 0], iv_g[..., 1])
            scale = self.rheo.density * dh_g * imp * self.fsi_softness
            self.fsi_vel[..., 0] += np.clip((iv_g[..., 0] + self.normal_x * spd_mag * 0.45) * scale, -0.08, 0.08)
            self.fsi_vel[..., 1] += np.clip((iv_g[..., 1] + self.normal_y * spd_mag * 0.45) * scale, -0.08, 0.08)
            self._has_fsi = True

    def shoot(self, uv, dt=0.03, is_initial_click=False):
        dh, iv, _ = self.gun.fire(uv, self._coords, self._vols, dt, is_initial_click=is_initial_click, rheo=self.rheo)
        self._apply_impact(dh, iv)

    def throw_balloon(self, uv):
        self.balloon.throw(uv, rheo=self.rheo)

    def throw_bucket(self, uv, swing_vec=(0.0, 0.0), path=None, speeds=None):
        self.bucket.splash(uv, rheo=self.rheo, swing_vec=swing_vec, path=path, speeds=speeds)

    def extract_surface_from_image(self, rgb):
        maps = build_surface_maps(rgb, self.w, self.h)
        self.z_surf = maps["z_surf"].astype(np.float32)
        self.grad_x = sobel(self.z_surf, 1)
        self.grad_y = sobel(self.z_surf, 0)
        self.normal_x = maps["normal_x"].astype(np.float32)
        self.normal_y = maps["normal_y"].astype(np.float32)
        self.normal_z = maps["normal_z"].astype(np.float32)
        self.seam_barrier = maps["seam_barrier"].astype(np.float32)
        self.perm = maps["perm"].astype(np.float32)
        self.fsi_softness = maps["fsi_softness"].astype(np.float32)
        self.char_mask = maps["char_mask"].astype(np.float32)
        self.balloon.surface_maps = maps
        self.bucket.surface_maps = maps

    def step(self, dt=0.03):
        self.gun.step_airborne(dt); r = self.rheo; cfg = SIM_CONFIG
        bdh, biv, _ = self.balloon.step_and_burst(dt, self._coords)
        if np.any(bdh > 0.0):
            self._apply_impact(bdh, biv)
        kdh, kiv, _ = self.bucket.step_and_splash(dt, self._coords)
        if np.any(kdh > 0.0):
            self._apply_impact(kdh, kiv)
        if self._has_fsi:
            damp = 7.5 + 8.5 * min(1.0, (r.consistency_k * cfg.viscosity_mult / 2.5) ** 0.45)
            stiff = 55.0 * (1.0 + min(0.8, r.elastic_mod / 30.0))
            lap = self._lap_fsi
            lap[1:-1,1:-1] = self.fsi_disp[:-2,1:-1]+self.fsi_disp[2:,1:-1]+self.fsi_disp[1:-1,:-2]+self.fsi_disp[1:-1,2:]-4.0*self.fsi_disp[1:-1,1:-1]
            self.fsi_vel += (0.06 * lap - stiff * self.fsi_disp - damp * self.fsi_vel) * dt
            self.fsi_disp += self.fsi_vel * dt
            if float(np.max(np.abs(self.fsi_disp))) < 1e-6 and float(np.max(np.abs(self.fsi_vel))) < 1e-6:
                self.fsi_disp.fill(0.0); self.fsi_vel.fill(0.0); self._has_fsi = False

        if self._has_h or self.rivulets or len(self.balloon.droplets) > 0 or len(self.bucket.droplets) > 0:
            mu = max(r.consistency_k * max(cfg.viscosity_mult, 0.05), 1e-4)
            rho = max(r.density, 100.0)
            g_eff = self.g * max(cfg.gravity_power, 0.0)
            slip = 1.0 + 1.6 * cfg.skin_slip_boost
            yield_h = (r.yield_stress * 0.00026) / max(rho / 1000.0 * max(g_eff / 9.8, 0.2), 0.1)
            tens_eff = max(r.tension * cfg.surface_tension_mult, 0.01)
            tens_ratio = tens_eff / 0.0728
            thresh = (0.00048 * tens_ratio + yield_h) / max(cfg.gravity_power, 0.25)
            visc_eff = mu ** (0.55 + 0.35 * r.flow_index_n)

            if len(self.rivulets) < 60 and float(np.max(self.h0)) > thresh:
                ys, xs = np.nonzero(self.h0 > thresh)
                if len(ys) > 0:
                    idx = np.random.randint(0, len(ys))
                    py, px = int(ys[idx]), int(xs[idx])
                    y0, y1 = max(0, py - 2), min(self.h, py + 3)
                    x0, x1 = max(0, px - 2), min(self.w, px + 3)
                    patch = self.h0[y0:y1, x0:x1]
                    my, mx = np.unravel_index(np.argmax(patch), patch.shape)
                    sy, sx = y0 + my, x0 + mx
                    ay0, ay1 = max(0, sy - 1), min(self.h, sy + 2)
                    ax0, ax1 = max(0, sx - 1), min(self.w, sx + 2)
                    sub = self.h0[ay0:ay1, ax0:ax1]
                    excess = np.maximum(sub - thresh * 0.55, 0.0) * 0.65
                    take = float(np.sum(excess))
                    if take > 0.00035:
                        sub -= excess
                        trail_val = max(0.00035, take * 0.08) * cfg.trail_remain_power
                        self.rivulets.append([float(sx), float(sy), take, 0.0, trail_val, sy, sx])

            scale_f = max(cfg.world_scale_mult / 0.12, 0.15)
            spd_scale = (rho * g_eff * slip * scale_f) / (26.0 + 135.0 * visc_eff)
            stop_mass = 0.00014 + yield_h * 0.45
            alive = []
            for rv in self.rivulets:
                rx, ry, mass, vy, tr, py_prev, px_prev = rv
                if 0 <= py_prev < self.h and 0 <= px_prev < self.w:
                    self.h0[py_prev, px_prev] = max(self.h0[py_prev, px_prev] - mass, tr)
                ix, iy = int(round(rx)), int(round(ry))
                if not (0 <= ix < self.w and 0 <= iy < self.h - 1): continue
                if self.h0[iy, ix] > thresh * 0.85:
                    sip = min((self.h0[iy, ix] - thresh * 0.95) * 0.25, 0.0002)
                    self.h0[iy, ix] -= sip; mass += sip
                slope_y = np.clip(1.0 + self.grad_y[iy, ix] * 480.0, 0.22, 2.4)
                mass_boost = np.clip((mass - stop_mass) * 900.0, 0.15, 1.5)
                seam_slow = self.seam_barrier[iy, ix] ** 1.35
                vy = min(vy * (0.65 + 0.15 * seam_slow) + spd_scale * slope_y * mass_boost * seam_slow * dt * 3.5, 0.75 * scale_f)
                pull_x = 0.0
                if 2 <= ix < self.w - 2 and iy + 1 < self.h:
                    l_wet = self.h0[iy + 1, ix - 1] + 0.5 * self.h0[iy + 1, ix - 2]
                    r_wet = self.h0[iy + 1, ix + 1] + 0.5 * self.h0[iy + 1, ix + 2]
                    pull_x = np.clip((r_wet - l_wet) * 1400.0 * tens_ratio, -0.75, 0.75)
                edge_guide = 0.0
                if 1 <= ix < self.w - 1 and iy + 1 < self.h:
                    b_down = self.seam_barrier[iy + 1, ix]
                    if b_down < 0.75:
                        b_l, b_r = self.seam_barrier[iy + 1, ix - 1], self.seam_barrier[iy + 1, ix + 1]
                        edge_guide = np.clip((b_r - b_l) * 3.2 * (1.0 - b_down), -1.1, 1.1)
                gx_slope = -self.grad_x[iy, ix] * (680.0 / (1.0 + 0.5 * visc_eff)) + edge_guide
                jitter_x = (np.random.random() - 0.5) * (0.35 / ((1.0 + visc_eff) * (0.7 + 0.3 * tens_ratio)))
                nx = np.clip(rx + gx_slope * dt + pull_x + jitter_x, 1.0, self.w - 2.0)
                ny = ry + vy
                steps = max(1, int(np.ceil(ny - ry)))
                for s in range(1, steps + 1):
                    cy = int(round(ry + (ny - ry) * (s / steps)))
                    cx = int(round(rx + (nx - rx) * (s / steps)))
                    if 0 <= cy < self.h and 0 <= cx < self.w and mass > stop_mass:
                        add_tr = max(0.0, tr - self.h0[cy, cx])
                        use = min(max(add_tr, tr * 0.35), mass - stop_mass)
                        self.h0[cy, cx] += add_tr; mass -= use
                mass *= 0.92
                hy, hx = int(round(ny)), int(round(nx))
                if 0 <= hy < self.h and 0 <= hx < self.w:
                    self.h0[hy, hx] += mass
                    if mass > stop_mass and hy < self.h - 2:
                        alive.append([nx, ny, mass, vy, tr, hy, hx])
            self.rivulets = alive

            visc_factor = 1.0 / (1.0 + 4.5 * visc_eff)
            decay = max(0.0, 1.0 - 0.24 * visc_factor * dt)
            evap = r.evap_rate * (2.0 + 18.0 * visc_factor)
            self.h0 = np.maximum(self.h0 * decay - evap * dt, 0.0)
            if not self.rivulets and float(np.max(self.h0)) < 5.0e-8:
                self.h0.fill(0.0); self.s_abs.fill(0.0); self._has_h = False
