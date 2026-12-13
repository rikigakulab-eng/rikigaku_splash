from __future__ import annotations
import time
import numpy as np
from splash.config import SIM_CONFIG, _FLOAT_TINY
from .materials import FluidMaterialSpec, MATERIAL_DB

class WaterBucketThrower:
    def __init__(self, width_px: int, height_px: int, spacing_m: float):
        self.w, self.h, self.dx = width_px, height_px, spacing_m
        self.origin_uv = (0.85, 1.02)
        self.vol_mult = 1.0
        self.swing_mult = 1.0
        self.z_dist_m = 0.85
        self.in_flight: list[dict] = []
        self.droplets = np.empty((0, 8), dtype=np.float32)
        self.impacts: list[dict] = []
        self.last_telemetry: dict = {}
        self.surface_maps: dict | None = None

    def set_origin(self, uv: tuple[float, float]) -> None:
        self.origin_uv = (float(np.clip(uv[0], -0.2, 1.2)), float(np.clip(uv[1], -0.2, 1.2)))

    def splash(self, target_uv: tuple[float, float], rheo: FluidMaterialSpec | None = None, swing_vec: tuple[float, float] = (0.0, 0.0), path: list | None = None, speeds: list | None = None) -> None:
        spec = rheo or MATERIAL_DB["water"]
        zd = float(np.clip(self.z_dist_m, 0.15, 3.5))
        vol_k = float(np.clip(self.vol_mult, 0.25, 2.5))
        sw_k = float(np.clip(self.swing_mult, 0.3, 2.5))
        w_m = max((self.w * self.dx) / max(SIM_CONFIG.world_scale_mult, 0.05), 0.25)
        h_m = max((self.h * self.dx) / max(SIM_CONFIG.world_scale_mult, 0.05), 0.25)
        total_mass = 0.85 * vol_k * (spec.density / 1000.0)

        pts = path if (path and len(path) >= 2) else [[target_uv[0], target_uv[1]]]
        spds = speeds if (speeds and len(speeds) == len(pts)) else [1.0] * len(pts)
        n = len(pts)

        el_norm = float(np.clip(spec.elastic_mod / 28.0, 0.0, 1.2))
        yd_norm = float(np.clip(spec.yield_stress / 4.5, 0.0, 1.2))
        rem_m = 1.0
        t_delay = 0.0
        for i in range(n):
            v_inst = float(np.clip(spds[i] * 0.45, 0.15, 3.5)) * sw_k
            base_shed = (0.14 + 0.16 * (v_inst ** 1.4)) / (1.0 + 0.45 * yd_norm / max(v_inst, 0.4))
            cohesive_pull = el_norm * float(np.clip(v_inst * 0.85, 0.0, 1.0)) * 0.78
            shed_frac = 1.0 if i == n - 1 else float(np.clip(base_shed + cohesive_pull, 0.08, 0.94))
            m_out = rem_m * shed_frac
            rem_m = max(0.0, rem_m - m_out)
            if m_out < 0.008: continue

            tu, tv = float(np.clip(pts[i][0], 0.02, 0.98)), float(np.clip(pts[i][1], 0.02, 0.98))
            p_prev, p_next = pts[max(0, i - 1)], pts[min(n - 1, i + 1)]
            tx, ty = float(p_next[0] - p_prev[0]), float(p_next[1] - p_prev[1])
            tl = max(float(np.hypot(tx, ty)), 1e-4)
            tang = (tx / tl, ty / tl)

            cohesion = max(0.08, (rem_m + m_out) + 0.65 * el_norm)
            scatter = max(0.0, 1.0 - cohesion) * 0.032 + min(0.02, 0.004 * (v_inst ** 1.2))
            tu = float(np.clip(tu + np.random.normal(0.0, scatter), 0.02, 0.98))
            tv = float(np.clip(tv + np.random.normal(0.0, scatter), 0.02, 0.98))

            z_eff = float(np.clip(zd * (0.45 + 0.35 * min(v_inst, 2.5)), 0.18, 3.5))
            v_throw = (5.2 + 5.8 * v_inst) / ((total_mass / 0.85) ** 0.18)
            x0, y0, z0 = self.origin_uv[0] * w_m, self.origin_uv[1] * h_m, 0.0
            xt, yt, zt = tu * w_m, tv * h_m, z_eff
            t_est = float(np.clip(np.hypot(np.hypot(xt - x0, yt - y0), zt - z0) / max(v_throw, 2.0), 0.08, 0.32))

            self.in_flight.append({
                "orig": self.origin_uv, "targ": (tu, tv), "pos": [x0, y0, z0],
                "vel": [(xt - x0) / t_est, (yt - y0 - 0.5 * 9.80665 * (t_est ** 2)) / t_est, (zt - z0) / t_est],
                "zt": zt, "w_m": w_m, "h_m": h_m, "mass": total_mass * m_out, "zd": z_eff,
                "vol_share": vol_k * m_out, "v_inst": v_inst, "cohesion": cohesion,
                "spec": spec, "delay": t_delay, "t": 0.0, "t_tot": t_est,
                "span_m": 0.13 * (vol_k ** 0.4) * (cohesion ** 0.7), "tang": tang,
            })
            t_delay += 0.018 / max(v_inst, 0.5)

    def step_and_splash(self, dt: float, coords_m: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        n_c = len(coords_m)
        dh_tot, imp_vel = np.zeros(n_c, dtype=np.float32), np.zeros((n_c, 2), dtype=np.float32)
        still_flying = []
        max_spr = 0.0
        for b in self.in_flight:
            if b["delay"] > 0.0:
                b["delay"] -= dt
                still_flying.append(b)
                continue
            px, py, pz = b["pos"]; vx, vy, vz = b["vel"]
            spd = float(np.hypot(np.hypot(vx, vy), vz))
            c_drag = (0.5 * 1.204 * 0.85 * (b["span_m"] ** 2) * spd) / max(b["mass"] * 3.0, 1e-4)
            vx -= c_drag * vx * dt; vy += (9.80665 - c_drag * vy) * dt; vz -= c_drag * vz * dt
            px += vx * dt; py += vy * dt; pz += vz * dt
            b["pos"] = [px, py, pz]; b["vel"] = [vx, vy, vz]; b["t"] += dt
            if pz < b["zt"]:
                still_flying.append(b)
            else:
                b["v_imp"] = spd
                b["targ"] = (float(np.clip(px / b["w_m"], 0.0, 1.0)), float(np.clip(py / b["h_m"], 0.0, 1.0)))
                max_spr = max(max_spr, self._impact_by_weber(b, coords_m, dh_tot, imp_vel))
        self.in_flight = still_flying

        if len(self.droplets) > 0:
            self._advect_droplets(dt, coords_m, dh_tot, imp_vel)
        if self.impacts:
            self._apply_impacts(dt, coords_m, dh_tot, imp_vel)
        return dh_tot, imp_vel, max_spr

    def _impact_by_weber(self, b: dict, coords_m: np.ndarray, dh_tot: np.ndarray, imp_vel: np.ndarray) -> float:
        spec: FluidMaterialSpec = b["spec"]
        vol_s, v_inst, coh, v_im = b["vol_share"], b["v_inst"], b["cohesion"], b["v_imp"]
        au, av = b["targ"]
        scale_ratio = max(SIM_CONFIG.world_scale_mult, 0.03) / 0.12
        elastic_k = min(spec.elastic_mod / 25.0, 1.5)
        yield_k = min(spec.yield_stress / 4.0, 1.5)
        pinch_k = np.clip(spec.pinch_strength, 0.1, 1.5)
        visc_k = max(spec.consistency_k * SIM_CONFIG.viscosity_mult, 1e-4)
        visc_damp = 1.0 / (1.0 + 1.55 * (visc_k ** 0.6) + 0.7 * elastic_k + 0.5 * yield_k)

        z_persp = float(np.clip(1.0 / (0.55 + 0.65 * b["zd"]), 0.35, 1.65))
        aspect_norm = (float(np.hypot(self.w * self.dx, self.h * self.dx)) / 0.543) * z_persp
        v_packet = (0.201 * 0.00052) * vol_s * (SIM_CONFIG.world_scale_mult ** 2)

        we_breakup = float(np.clip((0.22 * v_inst * pinch_k * visc_damp) / max(coh, 0.15), 0.08, 1.0))
        core_ratio = max(0.0, 0.62 * (1.0 - we_breakup))

        idx, idy = b["tang"]
        inc_ang = float(np.arctan2(idy, idx))
        cx_m, cy_m = au * self.w * self.dx, av * self.h * self.dx
        base_r = max(0.045 * np.sqrt(max(vol_s, 0.02)) * SIM_CONFIG.world_scale_mult * aspect_norm, self.dx * 1.6)

        if core_ratio > 0.04:
            self._deposit_blob(cx_m, cy_m, idx, idy, v_packet * core_ratio, base_r, v_im * 0.5, coords_m, dh_tot, imp_vel, False)

        n_drops = int(np.clip(round(6 + 24 * vol_s * (0.5 + we_breakup)), 5, 36))
        new_drops = np.zeros((n_drops, 8), dtype=np.float32)
        rem_v = v_packet * (1.0 - core_ratio)
        snx, sny, scm = self._sample_surface_bias(au, av)
        depth_scale = 0.72 + 0.35 * scm
        base_spd = (1.4 + 2.8 * v_inst * visc_damp) * SIM_CONFIG.world_scale_mult * aspect_norm * (0.7 + 0.5 * z_persp) * depth_scale
        idx = idx * 0.75 + snx * 0.65
        idy = idy * 0.75 + sny * 0.65
        angs = inc_ang + np.random.normal(0.0, 0.32 + 0.35 * we_breakup, size=n_drops)
        spds = base_spd * np.random.uniform(0.35, 1.55, size=n_drops)
        new_drops[:, 0] = cx_m; new_drops[:, 1] = cy_m
        new_drops[:, 2] = np.cos(angs) * spds; new_drops[:, 3] = np.sin(angs) * spds
        new_drops[:, 4] = rem_v / n_drops
        new_drops[:, 5] = np.maximum(base_r * np.random.uniform(0.14, 0.34, size=n_drops) * (1.0 + 0.6 * elastic_k), self.dx * 1.1)
        new_drops[:, 7] = np.random.uniform(0.04, 0.16 + 0.12 * visc_damp, size=n_drops) * (0.65 + 0.55 * z_persp)
        self.droplets = np.vstack([self.droplets, new_drops]) if len(self.droplets) else new_drops

        spr = float(np.clip(0.35 * v_inst * visc_damp, 0.05, 0.95))
        ke_norm = (0.5 * b["mass"] * (v_im ** 2)) / 6.0
        self.impacts.append({"cx": cx_m, "cy": cy_m, "dx": idx, "dy": idy, "rad": max(base_r * 1.8, self.dx * 12.0 * (scale_ratio ** 0.5)), "spd": v_im, "ke": ke_norm * scale_ratio * (spec.density / 1000.0), "vol_s": vol_s, "t": 0.0, "dur": 0.12 + 0.07 * elastic_k})
        self.last_telemetry = {"id": round(time.time() + np.random.uniform(0, 0.01), 4), "v_imp": round(v_im, 2), "energy": round(v_inst * vol_s * 3.0, 2), "sp": round(spr, 3), "aim": (round(au, 4), round(av, 4))}
        return spr

    def _advect_droplets(self, dt: float, coords_m: np.ndarray, dh_tot: np.ndarray, imp_vel: np.ndarray) -> None:
        g_world = 9.80665 * SIM_CONFIG.gravity_power * SIM_CONFIG.world_scale_mult
        w_m, h_m = self.w * self.dx, self.h * self.dx
        drag = float(np.exp(-3.6 * dt))
        d = self.droplets
        d[:, 0] += d[:, 2] * dt
        d[:, 1] += d[:, 3] * dt + 0.5 * g_world * (dt ** 2)
        d[:, 2] *= drag
        d[:, 3] = (d[:, 3] + g_world * dt) * drag
        d[:, 6] += dt
        spds = np.hypot(d[:, 2], d[:, 3])
        alive_mask = (d[:, 6] < d[:, 7]) & (d[:, 0] >= 0.0) & (d[:, 0] <= w_m) & (d[:, 1] >= 0.0) & (d[:, 1] <= h_m)
        for i in range(len(d)):
            nx, ny, nvx, nvy, vol, rad, nage, max_age = d[i]
            spd = float(spds[i])
            dx, dy = (nvx / spd, nvy / spd) if spd > _FLOAT_TINY else (0.0, 1.0)
            if not alive_mask[i]:
                self._deposit_blob(nx, ny, dx, dy, vol, rad, spd * 0.45, coords_m, dh_tot, imp_vel, True)
            else:
                shed = vol * min(0.30, dt / max(max_age, 1e-3))
                self._deposit_blob(nx, ny, dx, dy, shed, rad * 0.85, spd * 0.3, coords_m, dh_tot, imp_vel, True)
                d[i, 4] = vol - shed
                d[i, 5] = rad * 0.94
        self.droplets = d[alive_mask] if np.any(alive_mask) else np.empty((0, 8), dtype=np.float32)

    def _deposit_blob(self, cx_m: float, cy_m: float, dx: float, dy: float, vol: float, rad: float, spd: float, coords_m: np.ndarray, dh_tot: np.ndarray, imp_vel: np.ndarray, is_streak: bool = False) -> None:
        if vol <= _FLOAT_TINY: return
        c2d = coords_m.reshape(self.h, self.w, 2); dh2d = dh_tot.reshape(self.h, self.w); iv2d = imp_vel.reshape(self.h, self.w, 2)
        ix, iy = int(cx_m / self.dx), int(cy_m / self.dx)
        r2 = max(rad ** 2, _FLOAT_TINY)

        if float(np.hypot(dx, dy)) <= _FLOAT_TINY:
            n_steps = 5
            alpha = 0.18
            rp = int(np.ceil((rad * 2.5) / self.dx)) + 2 + (n_steps + 1)
            rx0, rx1, ry0, ry1 = max(0, ix - rp), min(self.w, ix + rp + 1), max(0, iy - rp), min(self.h, iy + rp + 1)
            if rx1 <= rx0 or ry1 <= ry0: return
            sh, sw = ry1 - ry0, rx1 - rx0
            rel = c2d[ry0:ry1, rx0:rx1] - np.array([cx_m, cy_m], dtype=np.float32)
            d2 = np.sum(rel * rel, axis=2)
            k = np.where(d2 > 5.5 * r2, 0.0, np.exp(-0.5 * d2 / r2)).astype(np.float32)
            if sh >= 3 and sw >= 3:
                k[0, :] = 0.0; k[-1, :] = 0.0; k[:, 0] = 0.0; k[:, -1] = 0.0
                for _ in range(n_steps):
                    lap = (
                        k[:-2, 1:-1] + k[2:, 1:-1]
                        + k[1:-1, :-2] + k[1:-1, 2:]
                        - 4.0 * k[1:-1, 1:-1]
                    )
                    k[1:-1, 1:-1] = np.maximum(0.0, k[1:-1, 1:-1] + alpha * lap)
                    k[0, :] = 0.0; k[-1, :] = 0.0; k[:, 0] = 0.0; k[:, -1] = 0.0
            else:
                k.fill(0.0)
            wt = float(np.sum(k)) * (self.dx * self.dx)
            if wt > _FLOAT_TINY:
                dh2d[ry0:ry1, rx0:rx1] += (vol / wt) * k
            return

        stretch = float(np.clip(1.0 + spd * 3.0, 1.0, 4.8)) if is_streak else 1.35
        rp = int(np.ceil((rad * stretch * 2.5) / self.dx)) + 2
        rx0, rx1, ry0, ry1 = max(0, ix - rp), min(self.w, ix + rp + 1), max(0, iy - rp), min(self.h, iy + rp + 1)
        if rx1 <= rx0 or ry1 <= ry0: return
        sub_rel = (c2d[ry0:ry1, rx0:rx1] - np.array([cx_m, cy_m], dtype=np.float32)).reshape(-1, 2)
        da = sub_rel[:, 0] * dx + sub_rel[:, 1] * dy
        dp = -sub_rel[:, 0] * dy + sub_rel[:, 1] * dx
        d2 = (da / stretch) ** 2 + (dp * 1.1) ** 2
        k = np.where(d2 > 5.5 * r2, 0.0, np.exp(-0.5 * d2 / r2))
        wt = float(np.sum(k)) * (self.dx * self.dx)
        if wt > _FLOAT_TINY:
            dhs = (vol / wt) * k
            sh, sw = ry1 - ry0, rx1 - rx0
            dh2d[ry0:ry1, rx0:rx1] += dhs.reshape(sh, sw)
            m = (dhs > 0).reshape(sh, sw)
            scale_inv = 1.0 / max(SIM_CONFIG.world_scale_mult, 0.05)
            iv2d[ry0:ry1, rx0:rx1, 0][m] += dx * spd * 1.5 * scale_inv
            iv2d[ry0:ry1, rx0:rx1, 1][m] += dy * spd * 1.5 * scale_inv

    def _apply_impacts(self, dt: float, coords_m: np.ndarray, dh_tot: np.ndarray, imp_vel: np.ndarray) -> None:
        c2d = coords_m.reshape(self.h, self.w, 2); dh2d = dh_tot.reshape(self.h, self.w); iv2d = imp_vel.reshape(self.h, self.w, 2)
        alive = []
        for im in self.impacts:
            im["t"] += dt
            if im["t"] >= im["dur"]: continue
            tau = im["t"] / im["dur"]
            wave = float(np.sin(tau * np.pi * 2.0) * np.exp(-1.7 * tau))
            cx_w, cy_w = im["cx"] + im["dx"] * im["rad"] * 1.45 * tau, im["cy"] + im["dy"] * im["rad"] * 1.45 * tau
            r = im["rad"] * (0.9 + 0.4 * tau)
            ix, iy = int(cx_w / self.dx), int(cy_w / self.dx)
            rp = int(np.ceil((r * 2.4) / self.dx)) + 2
            rx0, rx1, ry0, ry1 = max(0, ix - rp), min(self.w, ix + rp + 1), max(0, iy - rp), min(self.h, iy + rp + 1)
            if rx1 > rx0 and ry1 > ry0:
                rel = c2d[ry0:ry1, rx0:rx1] - np.array([cx_w, cy_w], dtype=np.float32)
                d2 = np.sum(rel ** 2, axis=2)
                k = np.where(d2 > 5.5 * (r ** 2), 0.0, np.exp(-0.5 * d2 / (r ** 2)))
                dh2d[ry0:ry1, rx0:rx1] += 1e-7 * im["vol_s"] * k * abs(wave)
                push = im["spd"] * 10500.0 * im.get("ke", 1.0) * wave * k
                iv2d[ry0:ry1, rx0:rx1, 0] += im["dx"] * push
                iv2d[ry0:ry1, rx0:rx1, 1] += im["dy"] * push
            alive.append(im)
        self.impacts = alive

    def _sample_surface_bias(self, au: float, av: float) -> tuple[float, float, float]:
        if not self.surface_maps: return 0.0, 0.0, 1.0
        ix = int(np.clip(au * (self.w - 1), 0, self.w - 1))
        iy = int(np.clip(av * (self.h - 1), 0, self.h - 1))
        return float(self.surface_maps["normal_x"][iy, ix]), float(self.surface_maps["normal_y"][iy, ix]), float(self.surface_maps["char_mask"][iy, ix])
