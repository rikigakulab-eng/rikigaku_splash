from __future__ import annotations
import cv2
import numpy as np
from splash.config import SIM_CONFIG
from splash.terrain import analyze_body_and_face_context, infer_structural_context

def build_surface_maps(rgb: np.ndarray, sim_w: int, sim_h: int) -> dict:
    """
    画像(RGBまたはRGBA)から一度だけ2.5D立体深度・法線・部位マスクを解析し、
    シミュレーション格子サイズ(sim_w x sim_h)の物理マップ辞書を返す。
    """
    if rgb.ndim == 3 and rgb.shape[2] == 4:
        alpha_fg = (rgb[:, :, 3].astype(np.float32) / 255.0)
        rgb_in = rgb[:, :, :3]
    else:
        alpha_fg = np.ones((rgb.shape[0], rgb.shape[1]), dtype=np.float32)
        rgb_in = rgb

    # 解析速度と精度のバランスを取るため長辺512px基準で解析
    h0, w0 = rgb_in.shape[:2]
    sc = min(1.0, 512.0 / max(w0, h0))
    aw, ah = max(64, int(round(w0 * sc))), max(64, int(round(h0 * sc)))
    rgb_a = cv2.resize(rgb_in, (aw, ah), interpolation=cv2.INTER_AREA)
    fg_a = (cv2.resize(alpha_fg, (aw, ah), interpolation=cv2.INTER_AREA) > 0.15).astype(np.float32)
    gray_a = cv2.cvtColor(rgb_a, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    body = analyze_body_and_face_context(rgb_a, gray_a, fg_a)
    struct = infer_structural_context(rgb_a, gray_a, fg_a)

    char_m = struct["char_mask"]
    # キャラ立体高さ(前景) ＋ 背景奥行き(後景) の統合Zマップ
    z_char = (
        body["z_auto"] * 0.55
        + (struct["target_rel"] - 0.5) * 0.35
        + struct["occ_z"] * 0.45
        + body["z_micro"] * 0.25
        + 0.25
    ) * char_m
    z_raw = z_char + struct["bg_depth"]

    # シミュレーション格子(sim_w x sim_h)へリサイズ
    rsz = lambda m: cv2.resize(m.astype(np.float32), (sim_w, sim_h), interpolation=cv2.INTER_LINEAR).astype(np.float64)
    z_norm = rsz(z_raw)
    seam = np.clip(rsz(struct["seam_barrier"]), 0.15, 1.0)
    skin = np.clip(rsz(body["skin"]), 0.0, 1.0)
    hair = np.clip(rsz(body["hair"]), 0.0, 1.0)
    char_mask = np.clip(rsz(char_m), 0.0, 1.0)

    # 物理スケール(m)への換算と表面法線ベクトルの算出
    z_scale = 0.045 * max(SIM_CONFIG.world_scale_mult / 0.12, 0.2)
    z_surf = z_norm * z_scale
    dx_m = 0.256 / max(sim_w, 1)
    gx = cv2.Sobel(z_surf.astype(np.float32), cv2.CV_64F, 1, 0, ksize=3) / (8.0 * dx_m)
    gy = cv2.Sobel(z_surf.astype(np.float32), cv2.CV_64F, 0, 1, ksize=3) / (8.0 * dx_m)
    norm_len = np.sqrt(gx * gx + gy * gy + 1.0)
    nx, ny, nz = -gx / norm_len, -gy / norm_len, 1.0 / norm_len

    # 部位別の浸透率(perm)とFSI弾性柔らかさ(fsi_softness)
    perm = np.clip(0.06 + hair * 0.42 - skin * 0.03, 0.01, 0.65)
    fsi_softness = np.clip(0.15 + char_mask * 0.40 + skin * 1.15 - hair * 0.35, 0.08, 2.1)

    return {
        "z_surf": z_surf,
        "z_norm": z_norm,
        "normal_x": nx,
        "normal_y": ny,
        "normal_z": nz,
        "seam_barrier": seam,
        "perm": perm,
        "fsi_softness": fsi_softness,
        "char_mask": char_mask,
        "skin": skin,
    }
