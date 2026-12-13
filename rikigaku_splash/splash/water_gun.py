from __future__ import annotations
import numpy as np
from splash.config import SIM_CONFIG, _FLOAT_TINY
from .materials import FluidMaterialSpec, MATERIAL_DB

class WaterGun:
    MODES = ("jet", "mist")
    SHAPES = ("circle", "slit", "burst")
    NOZZLE = {"circle": (0.94, 1.00), "slit": (0.78, 0.78), "burst": (0.72, 1.15)}

    def __init__(self, width_px: int, height_px: int, spacing_m: float):
        self.w, self.h, self.dx = width_px, height_px, spacing_m
        self.mode, self.shape = "jet", "circle"
        self.origin_uv = (0.85, 1.02)
        self.flow_mult, self.press_mult, self.rad_mult, self.z_dist_m = 0.08, 1.0, 1.3, 0.85
        self.tank_air, self.t_trig, self.firing = 1.0, 0.0, False
        self.air_droplets = np.empty((0, 5), dtype=np.float64); self._prev_aim = None
        self.last_telemetry: dict = {}

    def set_origin(self, uv: tuple[float, float]) -> None:
        self.origin_uv = (float(np.clip(uv[0], -0.2, 1.2)), float(np.clip(uv[1], -0.2, 1.2)))

    def cycle_mode(self) -> str:
        self.mode = self.MODES[(self.MODES.index(self.mode) + 1) % len(self.MODES)]; return self.mode

    def cycle_shape(self) -> str:
        self.shape = self.SHAPES[(self.SHAPES.index(self.shape) + 1) % 3]; return self.shape

    def _shape_kernel(self, rel: np.ndarray, rad: float, dx: float, dy: float, st: float) -> np.ndarray:
        px, py = -dy, dx
        da, dp = (rel[:, 0] * dx + rel[:, 1] * dy) / st, rel[:, 0] * px + rel[:, 1] * py
        r2 = max(rad ** 2, _FLOAT_TINY)
        if self.shape == "slit":
            d2 = (da / 0.36) ** 2 + (dp / 2.7) ** 2
        elif self.shape == "burst":
            ang = np.arctan2(dp, da)
            p1, p2, p3 = np.random.uniform(0, 6.283, 3)
            r_mod = np.maximum(1.0 + 0.48 * np.cos(3 * ang + p1) + 0.35 * np.sin(5 * ang + p2) + 0.25 * np.cos(9 * ang + p3), 0.25)
            d2 = (da ** 2 + dp ** 2) / (r_mod ** 2)
        else:
            ang = np.arctan2(dp, da)
            p1, p2 = np.random.uniform(0, 6.283, 2)
            jag = float(np.clip(0.18 * SIM_CONFIG.splash_wildness, 0.0, 0.45))
            r_mod = np.maximum(1.0 + jag * (0.6 * np.cos(3 * ang + p1) + 0.4 * np.sin(7 * ang + p2)), 0.4)
            d2 = (da ** 2 + dp ** 2) / (r_mod ** 2)
        k = np.exp(-0.5 * d2 / r2)
        k[d2 > 3.2 * r2] = 0.0
        return k
    def fire(self, target_uv: tuple[float, float], coords_m: np.ndarray, volumes_m3: np.ndarray, dt: float, is_initial_click: bool = False, rheo: FluidMaterialSpec | None = None):
        spec = rheo or MATERIAL_DB["water"]
        n_c = len(coords_m)
        dh_tot, imp_vel = np.zeros(n_c), np.zeros((n_c, 2))
        if is_initial_click: self.t_trig = 0.0; self._prev_aim = None
        self.t_trig += dt; self.firing = True
        is_burst = (self.shape == "burst" and self.mode == "jet")
        p_jitter = np.random.uniform(0.55, 1.65) if is_burst else 1.0
        self.tank_air = min(self.tank_air + 0.18 * self.flow_mult * dt, 1.85)
        p_tk = (1.8e5 * ((self.press_mult * p_jitter) ** 1.4)) * ((1.0 / self.tank_air) ** 1.25)
        cd, dr = self.NOZZLE.get(self.shape, (0.94, 1.0))
        dn = 0.0034 * self.rad_mult * dr
        visc_drag = 1.0 / (1.0 + 0.22 * np.log1p(spec.consistency_k * 120.0) / max(self.press_mult ** 0.65, 0.25))
        v_ex = float(cd * visc_drag * np.sqrt(max(2.0 * p_tk / max(spec.density, 1.0), 0.0)) * (1.0 - np.exp(-self.t_trig / 0.018)) * (1.0 + 0.38 * np.exp(-self.t_trig / 0.035)))

        rl, ml = max(spec.density, 100.0), max(spec.consistency_k, 1e-4)
        sig = max(spec.tension * (1.0 - 0.35 * spec.gas_content), 0.015)
        we_l, oh = (rl * (v_ex ** 2) * dn) / sig, ml / np.sqrt(rl * sig * dn)
        zd = float(np.clip(self.z_dist_m, 0.15, 3.5))
        lb = 0.02 if self.mode == "mist" else 11.5 * dn * np.sqrt(max(we_l, 1.0)) * (1.0 + 3 * oh)
        brk = float(np.clip((zd - 0.55 * lb) / max(0.65 * lb, 0.05), 0.0, 1.0))
        if is_burst: brk = min(1.0, brk + 0.45)
        dd = (0.00018 * self.rad_mult) if self.mode == "mist" else (dn * 1.89 * ((1.0 + 3 * oh) ** (1.0 / 6.0)))
        de = dn * (1.0 - brk) + dd * brk
        ra = max((1.204 * v_ex * de) / 1.81e-5, 1e-3)
        cdd = ((24.0 / ra) * (1.0 + 0.15 * (ra ** 0.687)) + 0.42 / (1.0 + 4.25e4 * (ra ** -1.16))) * (0.28 + 0.72 * brk)
        kd = (0.75 * 1.204 * cdd) / max(rl * de, 1e-5)
        v_im = float(v_ex * np.exp(-np.clip(kd * zd, 0.0, 3.5)))
        t_fl = float((np.exp(np.clip(kd * zd, 0.0, 3.5)) - 1.0) / max(kd * v_ex, 0.1))
        ksp = float(((rl * (v_im ** 2) * de / sig) ** 0.5) * ((rl * v_im * de / ml) ** 0.25))
        spr = float(np.clip(0.28 * np.log(max(ksp / 57.7, 1.0)), 0.0, 0.85))
        au = float(np.clip(target_uv[0] + (np.random.normal(0.0, 0.035) if is_burst else 0.0), 0.0, 1.0))
        av = float(np.clip(target_uv[1] + (0.5 * 9.80665 * (t_fl ** 2) / max(self.h * self.dx, 0.1)) * 0.42 + (np.random.normal(0.0, 0.035) if is_burst else 0.0), 0.0, 1.0))
        cov = float(np.clip(self.flow_mult, 0.005, 1.0))
        aspect_norm = float(np.hypot(self.w * self.dx, self.h * self.dx)) / 0.543
        rsc = float(np.sqrt(cov)) * 1.32 * self.rad_mult * SIM_CONFIG.world_scale_mult * aspect_norm * (1.0 + 0.45 * brk)
        ssc = float(np.sqrt(cov)) * 1.55 * self.rad_mult * SIM_CONFIG.world_scale_mult * aspect_norm * (1.0 + 1.35 * brk)
        vx, vy = (au - self.origin_uv[0]) * self.w * self.dx, (av - self.origin_uv[1]) * self.h * self.dx
        dist = float(np.hypot(vx, vy))
        dx, dy = (vx / dist, vy / dist) if dist > _FLOAT_TINY else (0.0, -1.0)
        px, py = -dy, dx
        st = float(np.clip(1.0 + dist * 2.2 * (1.0 - 0.5 * brk), 1.0, 1.9))
        noz_area_gain = float(np.clip(self.rad_mult ** 1.45, 0.25, 6.0))
        vstep = (0.201 * 0.000055) * cov * noz_area_gain * (SIM_CONFIG.world_scale_mult ** 2) * min(dt * 1.4, 0.12)

        spots = []
        if self.mode == "jet":
            cs = (0.45 if is_burst else 0.78) * (1.0 - 0.65 * brk)
            if self._prev_aim is not None and not is_initial_click and not is_burst:
                pu, pv = self._prev_aim
                n_seg = int(np.clip(np.hypot((au - pu) * self.w, (av - pv) * self.h) / 2.5, 1, 6))
                for k_i in range(1, n_seg + 1):
                    t_s = k_i / n_seg
                    spots.append((pu + (au - pu) * t_s, pv + (av - pv) * t_s, 0.0135, cs / n_seg, True, v_im * 0.26))
            else:
                spots.append((au, av, 0.0135, cs, True, v_im * 0.26))
            self._prev_aim = (au, av)
            ns = max(3, int(round(((9 if is_burst else 3) + 6 * brk) * min(ssc, 2.2))))
            for _ in range(ns):
                spots.append((au + dx * np.random.uniform(-0.015, 0.025) * ssc + px * np.random.normal(0.0, 0.016 if is_burst else 0.0085) * ssc,
                              av + dy * np.random.uniform(-0.015, 0.025) * ssc + py * np.random.normal(0.0, 0.016 if is_burst else 0.0085) * ssc,
                              np.random.uniform(0.0055, 0.011 if is_burst else 0.008), (1.0 - cs) / ns, False, v_im * 0.20))
        elif self.mode == "mist":
            ns = max(4, int(round(20 * min(ssc, 2.2))))
            for _ in range(ns):
                spots.append((au + dx * np.random.normal(0.0, 0.115) * ssc + px * np.random.normal(0.0, 0.125) * ssc,
                              av + dy * np.random.normal(0.0, 0.115) * ssc + py * np.random.normal(0.0, 0.125) * ssc,
                              0.0022, 0.65 / ns, False, v_im * 0.05))
        rg = 0.35 + 1.45 * spr
        c2d, dh2d, iv2d = coords_m.reshape(self.h, self.w, 2), dh_tot.reshape(self.h, self.w), imp_vel.reshape(self.h, self.w, 2)
        cell_vol = self.dx * self.dx
        for su, sv, br, ws, us, spd in spots:
            rad = max(br * rsc, self.dx * 1.5)
            cx_m, cy_m = np.clip(su, 0.0, 1.0) * self.w * self.dx, np.clip(sv, 0.0, 1.0) * self.h * self.dx
            rp = int(np.ceil((rad * 2.1) / self.dx)) + 1
            ix, iy = int(cx_m / self.dx), int(cy_m / self.dx)
            rx0, rx1, ry0, ry1 = max(0, ix - rp), min(self.w, ix + rp + 1), max(0, iy - rp), min(self.h, iy + rp + 1)
            if rx1 <= rx0 or ry1 <= ry0: continue
            sub_rel = (c2d[ry0:ry1, rx0:rx1] - np.array([cx_m, cy_m])).reshape(-1, 2)
            k = self._shape_kernel(sub_rel, rad, dx, dy, st) if us else np.where((d2 := np.sum(sub_rel ** 2, axis=1)) > 3.2 * rad ** 2, 0.0, np.exp(-0.5 * d2 / max(rad ** 2, _FLOAT_TINY)))
            wt = float(np.sum(k)) * cell_vol
            if wt > _FLOAT_TINY:
                dhs = ((vstep * ws) / wt) * k
                sh, sw = ry1 - ry0, rx1 - rx0
                dh2d[ry0:ry1, rx0:rx1] += dhs.reshape(sh, sw)
                m = (dhs > 0).reshape(sh, sw)
                sr2 = sub_rel.reshape(sh, sw, 2)
                inv_r = 1.0 / max(rad, _FLOAT_TINY)
                iv2d[ry0:ry1, rx0:rx1, 0][m] = dx * spd + sr2[..., 0][m] * inv_r * rg
                iv2d[ry0:ry1, rx0:rx1, 1][m] = dy * spd + sr2[..., 1][m] * inv_r * rg
        drip = float(np.clip(1.0 - np.sqrt(max(we_l, 0.0) / 85.0), 0.0, 1.0)) if self.mode != "mist" else 0.0
        self.last_telemetry = {"v_exit": round(v_ex, 2), "v_imp": round(v_im, 2), "brk": round(brk, 3), "drip": round(drip, 3), "sp": round(spr, 3), "r_imp_uv": round(0.012 * rsc / max(self.w * self.dx, 0.1), 4), "aim": (round(au, 4), round(av, 4))}
        return dh_tot, imp_vel, spr

    def step_airborne(self, dt: float) -> np.ndarray:
        if not self.firing:
            self.tank_air = max(1.0, self.tank_air - 0.65 * dt)
            self.t_trig = 0.0
        self.firing = False
        return self.air_droplets