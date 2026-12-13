from __future__ import annotations
import time
import numpy as np
from splash.config import SIM_CONFIG, _FLOAT_TINY
from .materials import FluidMaterialSpec, MATERIAL_DB

class WaterBalloonLauncher:
    def __init__(self, width_px: int, height_px: int, spacing_m: float):
        self.w, self.h, self.dx = width_px, height_px, spacing_m
        self.origin_uv = (0.85, 1.02)
        self.fill_mult = 1.0
        self.tension_mult = 1.0
        self.z_dist_m = 0.85
        self.in_flight: list[dict] = []
        self.impacts: list[dict] = []
        self.droplets = np.empty((0, 8), dtype=np.float32)
        self.last_telemetry: dict = {}
        self.surface_maps: dict | None = None

    def set_origin(self, uv: tuple[float, float]) -> None:
        self.origin_uv = (float(np.clip(uv[0], -0.2, 1.2)), float(np.clip(uv[1], -0.2, 1.2)))

    def throw(self, target_uv: tuple[float, float], rheo: FluidMaterialSpec | None = None) -> None:
        spec = rheo or MATERIAL_DB["water"]
        zd = float(np.clip(self.z_dist_m, 0.15, 3.5))
        fill = float(np.clip(self.fill_mult, 0.3, 2.5))
        tens = float(np.clip(self.tension_mult, 0.4, 2.5))
        r_m = 0.076 * (fill ** (1.0 / 3.0))
        mass_kg = (4.0 / 3.0) * np.pi * (r_m ** 3) * max(spec.density, 100.0)
        sig_eff = max(spec.tension * SIM_CONFIG.surface_tension_mult, 0.01) + 0.18 * tens
        rho = max(spec.density, 100.0)
        mu = max(spec.consistency_k * SIM_CONFIG.viscosity_mult, 1e-4)
        w2 = float(np.sqrt((8.0 * sig_eff) / max(rho * (r_m ** 3), 1e-9)))
        w3 = float(np.sqrt((30.0 * sig_eff) / max(rho * (r_m ** 3), 1e-9)))
        g2 = float((5.0 * mu) / max(rho * (r_m ** 2), 1e-7))
        g3 = float((12.0 * mu) / max(rho * (r_m ** 2), 1e-7))

        w_m = max((self.w * self.dx) / max(SIM_CONFIG.world_scale_mult, 0.05), 0.25)
        h_m = max((self.h * self.dx) / max(SIM_CONFIG.world_scale_mult, 0.05), 0.25)
        x0, y0, z0 = self.origin_uv[0] * w_m, self.origin_uv[1] * h_m, 0.0
        xt, yt, zt = np.clip(target_uv[0], 0.0, 1.0) * w_m, np.clip(target_uv[1], 0.0, 1.0) * h_m, zd
        v_throw = 8.5 * (0.85 + 0.25 * tens) / ((mass_kg / 0.25) ** 0.22)
        t_est = float(np.clip(np.hypot(np.hypot(xt - x0, yt - y0), zt - z0) / max(v_throw, 2.0), 0.22, 0.90))
        vx = (xt - x0) / t_est
        vy = (yt - y0 - 0.5 * 9.80665 * (t_est ** 2)) / t_est
        vz = (zt - z0) / t_est

        self.in_flight.append({
            "orig": self.origin_uv, "targ": (float(np.clip(target_uv[0], 0.0, 1.0)), float(np.clip(target_uv[1], 0.0, 1.0))),
            "pos": [x0, y0, z0], "vel": [vx, vy, vz], "zt": zt, "w_m": w_m, "h_m": h_m,
            "r_m": r_m, "mass": mass_kg, "zd": zd, "v_imp": v_throw * np.exp(-0.18 * zd),
            "fill": fill, "tens": tens, "spec": spec,
            "a2": 0.15 / np.sqrt(tens), "va2": 0.0, "w2": w2, "g2": g2,
            "a3": 0.045 / np.sqrt(tens), "va3": 0.8, "w3": w3, "g3": g3,
        })

    def step_and_burst(self, dt: float, coords_m: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        n_c = len(coords_m)
        dh_tot, imp_vel = np.zeros(n_c, dtype=np.float32), np.zeros((n_c, 2), dtype=np.float32)
        still_flying = []
        max_spr = 0.0
        for b in self.in_flight:
            px, py, pz = b["pos"]; vx, vy, vz = b["vel"]
            spd = float(np.hypot(np.hypot(vx, vy), vz))
            c_drag = (0.5 * 1.204 * 0.47 * np.pi * (b["r_m"] ** 2) * spd) / max(b["mass"], 1e-4)
            vx -= c_drag * vx * dt; vy += (9.80665 - c_drag * vy) * dt; vz -= c_drag * vz * dt
            px += vx * dt; py += vy * dt; pz += vz * dt
            b["pos"] = [px, py, pz]; b["vel"] = [vx, vy, vz]

            acc2 = -(b["w2"] ** 2) * b["a2"] - 2.0 * b["g2"] * b["va2"]
            b["va2"] += acc2 * dt; b["a2"] += b["va2"] * dt
            acc3 = -(b["w3"] ** 2) * b["a3"] - 2.0 * b["g3"] * b["va3"]
            b["va3"] += acc3 * dt; b["a3"] += b["va3"] * dt

            if pz < b["zt"]:
                still_flying.append(b)
            else:
                b["v_imp"] = spd
                b["targ"] = (float(np.clip(px / b["w_m"], 0.0, 1.0)), float(np.clip(py / b["h_m"], 0.0, 1.0)))
                max_spr = max(max_spr, self._rupture_and_spawn(b, coords_m, dh_tot, imp_vel))
        self.in_flight = still_flying

        if len(self.droplets) > 0:
            self._advect_and_deposit_droplets(dt, coords_m, dh_tot, imp_vel)
        if self.impacts:
            self._apply_contact_impacts(dt, coords_m, dh_tot, imp_vel)
        return dh_tot, imp_vel, max_spr

    def _rupture_and_spawn(self, b: dict, coords_m: np.ndarray, dh_tot: np.ndarray, imp_vel: np.ndarray) -> float:
        spec: FluidMaterialSpec = b["spec"]
        fill, tens, v_im = b["fill"], b["tens"], b["v_imp"]
        world_h_m = max((self.h * self.dx) / max(SIM_CONFIG.world_scale_mult, 0.05), 0.25)
        au = b["targ"][0]
        av = float(np.clip(b["targ"][1] + (0.5 * 9.80665 * ((b["zd"] / max(v_im, 3.0)) ** 2) / world_h_m) * 0.45, 0.0, 1.0))

        scale_ratio = max(SIM_CONFIG.world_scale_mult, 0.03) / 0.12
        gas_boost = 1.0 + 0.45 * spec.gas_content
        elastic_k = min(spec.elastic_mod / 25.0, 1.5)
        yield_k = min(spec.yield_stress / 4.0, 1.5)
        pinch_k = np.clip(spec.pinch_strength, 0.1, 1.5)

        burst_e = (0.65 * fill + 0.55 * tens) * (v_im / 9.0) * (scale_ratio ** 0.65) * (gas_boost ** 1.4) / (1.0 + 0.55 * elastic_k)
        visc_k = max(spec.consistency_k * SIM_CONFIG.viscosity_mult, 1e-4)
        visc_damp = 1.0 / (1.0 + 1.85 * (visc_k ** 0.65) + 0.85 * elastic_k + 0.65 * yield_k)
        n_cracks = 1 if (fill * tens * gas_boost < 1.15) else int(np.clip(round(fill * tens * gas_boost * 2.2), 2, 7))

        z_persp = float(np.clip(1.0 / (0.55 + 0.65 * b["zd"]), 0.35, 1.65))
        aspect_norm = (float(np.hypot(self.w * self.dx, self.h * self.dx)) / 0.543) * z_persp
        v_total = (0.201 * 0.00014) * fill * (SIM_CONFIG.world_scale_mult ** 2)
        spr = float(np.clip(0.32 * burst_e * visc_damp, 0.05, 0.95))

        ivx = (au - b["orig"][0]) * self.w * self.dx
        ivy = (av - b["orig"][1]) * self.h * self.dx
        idist = float(np.hypot(ivx, ivy))
        idx, idy = (ivx / idist, ivy / idist) if idist > _FLOAT_TINY else (0.0, 1.0)
        oblique = float(np.clip(idist / max(b["zd"] * SIM_CONFIG.world_scale_mult, 0.05), 0.15, 1.8))
        phase_rnd = float(np.random.uniform(0.0, 2.0 * np.pi))
        crack_angles = np.array([phase_rnd + (2 * np.pi * i / n_cracks) + np.random.normal(0, 0.45) for i in range(n_cracks)], dtype=np.float32)
        crack_gains = (np.random.dirichlet(np.ones(n_cracks) * 1.4) * n_cracks).astype(np.float32)

        core_rad = max(0.026 * np.sqrt(fill) * SIM_CONFIG.world_scale_mult * aspect_norm, self.dx * 2.0)
        cx_m, cy_m = au * self.w * self.dx, av * self.h * self.dx
        carry_spd = 0.45 * oblique * SIM_CONFIG.world_scale_mult * aspect_norm
        self._deposit_streak(cx_m, cy_m, idx * carry_spd, idy * carry_spd, v_total * 0.34, core_rad, v_im * 1.35, coords_m, dh_tot, imp_vel)

        n_drops = int(np.clip(round(36 * burst_e * pinch_k * (0.45 + 0.55 * visc_damp)), 10, 110))
        new_drops = np.zeros((n_drops, 8), dtype=np.float32)
        rem_vol = v_total * 0.66
        snx, sny, scm = self._sample_surface_bias(au, av)
        depth_scale = 0.72 + 0.35 * scm
        base_spd = (1.6 + 3.4 * burst_e * visc_damp) * SIM_CONFIG.world_scale_mult * aspect_norm * (0.7 + 0.5 * z_persp) * depth_scale
        idx = idx * 0.75 + snx * 0.65
        idy = idy * 0.75 + sny * 0.65
        mom_push = base_spd * (0.55 + 0.55 * oblique)

        c_idxs = np.arange(n_drops) % n_cracks
        angs = crack_angles[c_idxs] + np.random.normal(0.0, 0.26 + 0.32 * (1.0 - visc_damp), size=n_drops)
        spds = base_spd * crack_gains[c_idxs] * np.random.uniform(0.35, 1.55, size=n_drops)
        new_drops[:, 0] = cx_m; new_drops[:, 1] = cy_m
        new_drops[:, 2] = np.cos(angs) * spds + idx * mom_push * np.random.uniform(0.5, 1.3, size=n_drops)
        new_drops[:, 3] = np.sin(angs) * spds + idy * mom_push * np.random.uniform(0.5, 1.3, size=n_drops)
        new_drops[:, 4] = rem_vol / n_drops
        new_drops[:, 5] = np.maximum(core_rad * np.random.uniform(0.14, 0.38, size=n_drops) * (1.0 + 0.85 * elastic_k + 0.35 * yield_k) / (0.7 + 0.3 * pinch_k), self.dx * 1.1)
        new_drops[:, 7] = np.random.uniform(0.04, 0.16 + 0.14 * visc_damp + 0.08 * elastic_k, size=n_drops) * (0.65 + 0.55 * z_persp)
        self.droplets = np.vstack([self.droplets, new_drops]) if len(self.droplets) else new_drops

        ke_norm = (0.5 * b["mass"] * (v_im ** 2)) / 8.0
        self.impacts.append({"cx": cx_m, "cy": cy_m, "dx": idx, "dy": idy, "rad": max(core_rad * 2.4, self.dx * 12.0 * (scale_ratio ** 0.5)), "spd": v_im, "ke": ke_norm * scale_ratio * (spec.density / 1000.0), "fill": fill, "t": 0.0, "dur": 0.12 + 0.08 * elastic_k})
        self.last_telemetry = {"id": round(time.time(), 4), "v_imp": round(v_im, 2), "cracks": n_cracks, "energy": round(burst_e, 2), "sp": round(spr, 3), "aim": (round(au, 4), round(av, 4))}
        return spr

    def _advect_and_deposit_droplets(self, dt: float, coords_m: np.ndarray, dh_tot: np.ndarray, imp_vel: np.ndarray) -> None:
        g_world = 9.80665 * SIM_CONFIG.gravity_power * SIM_CONFIG.world_scale_mult
        w_m, h_m = self.w * self.dx, self.h * self.dx
        drag = float(np.exp(-3.8 * dt))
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
            if not alive_mask[i]:
                self._deposit_streak(nx, ny, nvx, nvy, vol, rad, spd * 0.45, coords_m, dh_tot, imp_vel)
            else:
                shed = vol * min(0.28, dt / max(max_age, 1e-3))
                self._deposit_streak(nx, ny, nvx, nvy, shed, rad * 0.85, spd * 0.3, coords_m, dh_tot, imp_vel)
                d[i, 4] = vol - shed
                d[i, 5] = rad * 0.94
        self.droplets = d[alive_mask] if np.any(alive_mask) else np.empty((0, 8), dtype=np.float32)

    def _deposit_streak(self, cx_m: float, cy_m: float, vx: float, vy: float, vol: float, rad: float, spd: float, coords_m: np.ndarray, dh_tot: np.ndarray, imp_vel: np.ndarray) -> None:
        if vol <= _FLOAT_TINY: return
        vel_mag = float(np.hypot(vx, vy))
        stretch = float(np.clip(1.0 + vel_mag * 3.2, 1.0, 5.2))
        dx, dy = (vx / vel_mag, vy / vel_mag) if vel_mag > _FLOAT_TINY else (0.0, 1.0)
        c2d = coords_m.reshape(self.h, self.w, 2); dh2d = dh_tot.reshape(self.h, self.w); iv2d = imp_vel.reshape(self.h, self.w, 2)
        rp = int(np.ceil((rad * stretch * 3.6) / self.dx)) + 2
        ix, iy = int(cx_m / self.dx), int(cy_m / self.dx)
        rx0, rx1, ry0, ry1 = max(0, ix - rp), min(self.w, ix + rp + 1), max(0, iy - rp), min(self.h, iy + rp + 1)
        if rx1 <= rx0 or ry1 <= ry0: return
        sub_rel = (c2d[ry0:ry1, rx0:rx1] - np.array([cx_m, cy_m], dtype=np.float32)).reshape(-1, 2)
        da = sub_rel[:, 0] * dx + sub_rel[:, 1] * dy
        dp = -sub_rel[:, 0] * dy + sub_rel[:, 1] * dx
        d2 = (da / stretch) ** 2 + (dp * (1.0 + 0.25 * (stretch - 1.0))) ** 2
        r2 = max(rad ** 2, _FLOAT_TINY)
        k = np.where(d2 > 5.5 * r2, 0.0, np.exp(-0.5 * d2 / r2))
        wt = float(np.sum(k)) * (self.dx * self.dx)
        if wt > _FLOAT_TINY:
            dhs = (vol / wt) * k
            sh, sw = ry1 - ry0, rx1 - rx0
            dh2d[ry0:ry1, rx0:rx1] += dhs.reshape(sh, sw)
            m = (dhs > 0).reshape(sh, sw)
            sr2 = sub_rel.reshape(sh, sw, 2)
            inv_r = 1.0 / max(rad, _FLOAT_TINY)
            rad_push = max(14.0, spd * 3.5) / max(SIM_CONFIG.world_scale_mult, 0.05)
            iv2d[ry0:ry1, rx0:rx1, 0][m] += (dx * spd * 1.8 + sr2[..., 0][m] * inv_r * rad_push)
            iv2d[ry0:ry1, rx0:rx1, 1][m] += (dy * spd * 1.8 + sr2[..., 1][m] * inv_r * rad_push)

    def _apply_contact_impacts(self, dt: float, coords_m: np.ndarray, dh_tot: np.ndarray, imp_vel: np.ndarray) -> None:
        c2d = coords_m.reshape(self.h, self.w, 2); dh2d = dh_tot.reshape(self.h, self.w); iv2d = imp_vel.reshape(self.h, self.w, 2)
        alive = []
        for im in self.impacts:
            im["t"] += dt
            if im["t"] >= im["dur"]: continue
            tau = im["t"] / im["dur"]
            wave = float(np.sin(tau * np.pi * 2.0) * np.exp(-1.8 * tau))
            cx_w, cy_w = im["cx"] + im["dx"] * im["rad"] * 1.55 * tau, im["cy"] + im["dy"] * im["rad"] * 1.55 * tau
            r = im["rad"] * (0.85 + 0.45 * tau)
            ix, iy = int(cx_w / self.dx), int(cy_w / self.dx)
            rp = int(np.ceil((r * 3.6) / self.dx)) + 2
            rx0, rx1, ry0, ry1 = max(0, ix - rp), min(self.w, ix + rp + 1), max(0, iy - rp), min(self.h, iy + rp + 1)
            if rx1 > rx0 and ry1 > ry0:
                rel = c2d[ry0:ry1, rx0:rx1] - np.array([cx_w, cy_w], dtype=np.float32)
                d2 = np.sum(rel ** 2, axis=2)
                k = np.where(d2 > 5.5 * (r ** 2), 0.0, np.exp(-0.5 * d2 / (r ** 2)))
                dh2d[ry0:ry1, rx0:rx1] += 1e-7 * im["fill"] * k * abs(wave)
                push = im["spd"] * 9800.0 * im.get("ke", 1.0) * wave * k
                iv2d[ry0:ry1, rx0:rx1, 0] += im["dx"] * push
                iv2d[ry0:ry1, rx0:rx1, 1] += im["dy"] * push
            alive.append(im)
        self.impacts = alive

    def _sample_surface_bias(self, au: float, av: float) -> tuple[float, float, float]:
        if not self.surface_maps: return 0.0, 0.0, 1.0
        ix = int(np.clip(au * (self.w - 1), 0, self.w - 1))
        iy = int(np.clip(av * (self.h - 1), 0, self.h - 1))
        return float(self.surface_maps["normal_x"][iy, ix]), float(self.surface_maps["normal_y"][iy, ix]), float(self.surface_maps["char_mask"][iy, ix])
