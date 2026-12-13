from __future__ import annotations
import importlib, io, json, os, threading, webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import cv2
import numpy as np
from PIL import Image
import splash.config as cfg_mod
from splash.fluid_solver import MultiphysicsFluidSolver
from splash.materials import MATERIAL_DB, MATERIAL_ORDER

MAX_SIM_DIM = 256

class PhysicsBridgeState:
    def __init__(self):
        self.lock = threading.Lock()
        self.sim_w, self.sim_h = MAX_SIM_DIM, MAX_SIM_DIM
        self.solver = MultiphysicsFluidSolver(width_px=self.sim_w, height_px=self.sim_h)
        self.rgba_buf = np.zeros((self.sim_h, self.sim_w, 4), dtype=np.uint8)
        self.rgba_buf[..., 2:] = 128
        self.fsi_on = True

    def reset_with_image(self, img_bytes: bytes):
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        img.thumbnail((MAX_SIM_DIM, MAX_SIM_DIM), Image.Resampling.LANCZOS)
        arr = np.array(img)
        h, w = arr.shape[:2]
        with self.lock:
            self.sim_w, self.sim_h = w, h
            self.solver = MultiphysicsFluidSolver(width_px=w, height_px=h)
            self.rgba_buf = np.zeros((h, w, 4), dtype=np.uint8)
            self.rgba_buf[..., 2:] = 128
            self.solver.extract_surface_from_image(arr)

    def apply_cmd_unlocked(self, cmd: dict):
        act = cmd.get("action")
        if act == "shoot":
            g = self.solver.gun
            g.mode, g.shape = cmd.get("mode", "jet"), cmd.get("shape", "circle")
            g.set_origin(tuple(cmd.get("origin", [0.85, 0.96])))
            g.flow_mult = float(cmd.get("flow", 1.0))
            g.press_mult = float(cmd.get("press", 1.0))
            g.rad_mult = float(cmd.get("rad", 1.0))
            g.z_dist_m = float(cmd.get("z", cmd.get("dist", 0.85)))
            self.solver.shoot(tuple(cmd["uv"]), dt=0.03, is_initial_click=bool(cmd.get("click", False)))
        elif act == "mat" and cmd.get("key") in MATERIAL_DB:
            self.solver.set_material(MATERIAL_DB[cmd["key"]])
        elif act == "fsi":
            self.fsi_on = bool(cmd.get("value", True))
        elif act == "custom_nozzle":
            arr = np.array(cmd.get("grid", []), dtype=np.float32)
            if arr.size == 1024:
                self.solver.gun.set_custom_mask(arr.reshape((32, 32)))
        elif act == "balloon":
            b = self.solver.balloon
            b.set_origin(tuple(cmd.get("origin", [0.85, 0.96])))
            b.fill_mult = float(cmd.get("fill", 1.0))
            b.tension_mult = float(cmd.get("tens", 1.0))
            b.z_dist_m = float(cmd.get("z", 0.85))
            self.solver.throw_balloon(tuple(cmd["uv"]))
        elif act == "bucket":
            k = self.solver.bucket
            k.set_origin(tuple(cmd.get("origin", [0.85, 0.96])))
            k.vol_mult = float(cmd.get("vol", 1.0))
            k.swing_mult = float(cmd.get("swing", 1.0))
            k.z_dist_m = float(cmd.get("z", 0.85))
            self.solver.throw_bucket(tuple(cmd["uv"]), tuple(cmd.get("svec", [0.0, 0.0])), cmd.get("path"), cmd.get("speeds"))
        elif act == "wipe":
            self.solver.wipe(tuple(cmd["uv"]), rad_mult=float(cmd.get("rad", 1.3)), duv=tuple(cmd.get("duv", [0.0, 0.0])), power=float(cmd.get("power", 0.52)), push=float(cmd.get("push", 1.2)))
        elif act == "clear":
            self.solver.reset()

    def step_and_get_frame(self, cmds: list[dict] | None = None) -> tuple[int, int, bytes]:
        with self.lock:
            if cmds:
                for c in cmds:
                    self.apply_cmd_unlocked(c)
            if not self.fsi_on and self.solver._has_fsi:
                self.solver.fsi_disp.fill(0.0); self.solver.fsi_vel.fill(0.0); self.solver._has_fsi = False
            self.solver.step(dt=0.03)
            rgba = self.rgba_buf
            if self.solver._has_h:
                h0 = cv2.GaussianBlur(self.solver.h0, (3, 3), 0.35)
                np.clip(h0 * 115000.0, 0, 255, out=h0)
                rgba[..., 0] = h0.astype(np.uint8)
                if np.any(self.solver.s_abs > 0.0):
                    s_blur = cv2.GaussianBlur(self.solver.s_abs, (5, 5), 0.6)
                    np.clip(s_blur * 140000.0, 0, 255, out=s_blur)
                    rgba[..., 1] = s_blur.astype(np.uint8)
                else:
                    rgba[..., 1] = 0
            else:
                rgba[..., :2] = 0
            if self.solver._has_fsi:
                rgba[..., 2] = np.clip(self.solver.fsi_disp[..., 0] * 220000.0 + 128.0, 0, 255).astype(np.uint8)
                rgba[..., 3] = np.clip(self.solver.fsi_disp[..., 1] * 220000.0 + 128.0, 0, 255).astype(np.uint8)
            else:
                rgba[..., 2:] = 128
            return self.sim_w, self.sim_h, rgba.tobytes()

STATE = PhysicsBridgeState()

class BridgeHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        web_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web")
        super().__init__(*args, directory=web_dir, **kwargs)

    def log_message(self, format, *args): pass

    def _send_frame(self, w: int, h: int, raw: bytes):
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("X-Sim-W", str(w))
        self.send_header("X-Sim-H", str(h))
        telem = dict(STATE.solver.gun.last_telemetry)
        b_mgr = STATE.solver.balloon
        b_out = []
        for x in b_mgr.in_flight:
            px, py, pz = x["pos"]
            vx, vy, vz = x["vel"]
            persp = 1.0 / (0.65 + 0.55 * pz)
            u = (px / x["w_m"] - 0.5) * persp + 0.5
            v = (py / x["h_m"] - 0.5) * persp + 0.5
            r_uv = (x["r_m"] / x["w_m"]) * persp
            ang = float(__import__("math").atan2(vy / x["h_m"], vx / x["w_m"]))
            b_out.append({"u": round(u, 4), "v": round(v, 4), "r": round(r_uv, 4), "ang": round(ang, 3), "a2": round(x["a2"], 4), "a3": round(x["a3"], 4), "pz": round(pz, 3)})
        telem["balloons"] = b_out
        if b_mgr.last_telemetry:
            telem["b_burst"] = b_mgr.last_telemetry
        k_mgr = STATE.solver.bucket
        k_out = []
        for x in k_mgr.in_flight:
            px, py, pz = x["pos"]; vx, vy, vz = x["vel"]
            persp = 1.0 / (0.65 + 0.55 * pz)
            u, v = (px / x["w_m"] - 0.5) * persp + 0.5, (py / x["h_m"] - 0.5) * persp + 0.5
            ang = float(__import__("math").atan2(vy / x["h_m"], vx / x["w_m"]))
            k_out.append({"u": round(u, 4), "v": round(v, 4), "r": round((x["span_m"] / x["w_m"]) * persp, 4), "ang": round(ang, 3), "p": round(x["t"] / max(x["t_tot"], 1e-4), 3)})
        telem["buckets"] = k_out
        if k_mgr.last_telemetry:
            telem["k_burst"] = k_mgr.last_telemetry
        self.send_header("X-Gun-Telemetry", json.dumps(telem, separators=(",", ":")))
        self.send_header("Access-Control-Expose-Headers", "X-Sim-W, X-Sim-H, X-Gun-Telemetry")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/favicon.ico":
            self.send_response(204); self.end_headers(); return
        if self.path == "/api/materials":
            items = []
            for k in MATERIAL_ORDER:
                m = MATERIAL_DB[k]
                rgb = m.tint_rgb if m.tint_rgb is not None else (0.95, 0.99, 1.0)
                visc_n = min(1.0, (m.consistency_k / 2.5) ** 0.45)
                swell = 1.0 + min(0.55, (m.elastic_mod / 40.0) + 0.18 * visc_n)
                splash = max(0.05, (1.0 - 0.85 * visc_n) * (m.density / 1000.0))
                items.append({"key": m.key, "name": m.label, "ior": m.refractive_index, "tint": list(rgb), "alpha": m.opacity, "gloss": m.glossiness, "visc": round(visc_n, 3), "swell": round(swell, 3), "splash": round(splash, 3), "elastic": round(min(1.0, m.elastic_mod / 25.0), 3), "css": f"rgba({int(rgb[0]*255)},{int(rgb[1]*255)},{int(rgb[2]*255)},"})
            raw = json.dumps(items, ensure_ascii=False).encode("utf-8")
            self.send_response(200); self.send_header("Content-Type", "application/json; charset=utf-8"); self.send_header("Content-Length", str(len(raw))); self.end_headers(); self.wfile.write(raw); return
        if self.path.startswith("/api/step"):
            w, h, raw = STATE.step_and_get_frame()
            self._send_frame(w, h, raw); return
        super().do_GET()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length)
        if self.path == "/api/step":
            payload = json.loads(body.decode("utf-8")) if body else {}
            w, h, raw = STATE.step_and_get_frame(payload.get("cmds", []))
            self._send_frame(w, h, raw); return
        if self.path == "/api/image":
            STATE.reset_with_image(body)
        elif self.path == "/api/cmd":
            cmd = json.loads(body.decode("utf-8"))
            with STATE.lock:
                STATE.apply_cmd_unlocked(cmd)
        self.send_response(200); self.end_headers()

def run_server(port: int = 0):
    server = ThreadingHTTPServer(("127.0.0.1", port), BridgeHandler)
    actual_port = server.server_address[1]
    url = f"http://127.0.0.1:{actual_port}"
    print(f"[力学水撃場 - Rikigaku Splash Server] {url}")
    threading.Timer(0.2, lambda: webbrowser.open(url)).start()
    server.serve_forever()

if __name__ == "__main__":
    run_server(0)
