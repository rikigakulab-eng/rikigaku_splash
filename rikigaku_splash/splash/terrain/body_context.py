import cv2
import numpy as np
from .micro_terrain import compute_micro_terrain

def _scan_profile(fg: np.ndarray, y0: int, y1: int, fb_x: float):
    h, w = fg.shape
    y0, y1 = max(0, int(y0)), min(h - 1, int(y1))
    if y1 < y0: return np.array([1e9], dtype=np.float32), np.array([fb_x], dtype=np.float32)
    gap = max(4, int(w * 0.03))
    n = y1 - y0 + 1
    widths = np.full(n, 1e9, dtype=np.float32)
    centers = np.full(n, fb_x, dtype=np.float32)
    for i, y in enumerate(range(y0, y1 + 1)):
        xs = np.flatnonzero(fg[y])
        if xs.size == 0: continue
        segs = np.split(xs, np.flatnonzero(np.diff(xs) > gap) + 1)
        best = min(segs, key=lambda s: abs(0.5 * (s[0] + s[-1]) - fb_x))
        widths[i], centers[i] = float(best[-1] - best[0] + 1), 0.5 * float(best[0] + best[-1])
    return widths, centers

def _split_hair(hair_m: np.ndarray, face_m: np.ndarray, fg: np.ndarray, fy: float, r: float, is_back: bool):
    if is_back:
        return np.zeros_like(hair_m), cv2.GaussianBlur(hair_m, (0, 0), max(2.5, r * 0.1))
    h, w = hair_m.shape
    h_bin = (hair_m > 0.28).astype(np.uint8)
    k_sz = max(3, int(r * 0.12))
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.erode(h_bin, kern), connectivity=8)
    bg_dil = cv2.dilate((fg == 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    front = np.zeros((h, w), dtype=np.float32)
    for idx in range(1, n_lbl):
        if stats[idx, cv2.CC_STAT_AREA] < 8: continue
        comp = (labels == idx)
        cy = stats[idx, cv2.CC_STAT_TOP] + stats[idx, cv2.CC_STAT_HEIGHT] * 0.5
        if float(np.mean(face_m[comp])) > 0.14 or (cy < fy + r * 0.55 and float(np.mean(bg_dil[comp])) < 0.22):
            front[comp] = 1.0
    front = cv2.dilate(front, kern) * h_bin
    back = np.clip(h_bin - front, 0.0, 1.0)
    return cv2.GaussianBlur(front * hair_m, (0, 0), max(2.0, r * 0.08)), cv2.GaussianBlur(back * hair_m, (0, 0), max(3.0, r * 0.14))

def _analyze_face_features(rgb: np.ndarray, gray: np.ndarray, ycrcb: np.ndarray, skin: np.ndarray, face_m: np.ndarray, front_m: np.ndarray, fx: float, fy: float, r: float, is_back: bool):
    h, w = gray.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if is_back:
        return np.zeros((h, w), dtype=np.float32), {"face": (fx, fy, r)}

    blur_g = cv2.GaussianBlur(gray, (0, 0), max(w, h) * 0.015)
    dark_eye = np.maximum(0.0, blur_g - gray)
    gy_e = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    eye_map = cv2.GaussianBlur(dark_eye * gy_e, (0, 0), max(w, h) * 0.006) * (skin > 0)

    sk_u8 = (skin > 0.3).astype(np.uint8)
    sk_u8 = cv2.morphologyEx(sk_u8, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    num_l, _, stats, cents = cv2.connectedComponentsWithStats(sk_u8)
    best_sc = -1.0
    for i in range(1, num_l):
        area = float(stats[i, cv2.CC_STAT_AREA])
        cx_i, cy_i = float(cents[i][0]), float(cents[i][1])
        bw_i, bh_i = float(stats[i, cv2.CC_STAT_WIDTH]), float(stats[i, cv2.CC_STAT_HEIGHT])
        if area < w * h * 0.002 or area > w * h * 0.12 or cy_i > h * 0.55: continue
        compact = min(bw_i, bh_i) / max(bw_i, bh_i, 1.0)
        if compact < 0.48: continue
        x0, y0 = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP]
        x1, y1 = min(w, x0 + int(bw_i)), min(h, y0 + int(bh_i))
        ey_end = y0 + max(1, int((y1 - y0) * 0.65))
        mid_x = int(cx_i)
        e_l = float(np.max(eye_map[y0:ey_end, x0:max(x0+1, mid_x)])) if mid_x > x0 else 0.0
        e_r = float(np.max(eye_map[y0:ey_end, min(x1-1, mid_x):x1])) if x1 > mid_x else 0.0
        pair_sc = min(e_l, e_r) * 2.0 + (e_l + e_r) * 0.25
        y_prior = 1.0 if cy_i < h * 0.45 else 0.35
        sc = pair_sc * (compact ** 0.8) * y_prior
        if sc > best_sc:
            best_sc = sc
            fx, fy = cx_i, cy_i
            r = float(np.clip(np.sqrt(area) * 0.58, min(w, h) * 0.08, min(w, h) * 0.145))

    f_mask = ((xx - fx)**2 + (yy - fy)**2) < (r * 1.15)**2
    el_m = f_mask & (xx < fx - r * 0.12) & (yy < fy + r * 0.15) & (yy > fy - r * 0.55)
    er_m = f_mask & (xx > fx + r * 0.12) & (yy < fy + r * 0.15) & (yy > fy - r * 0.55)
    mo_m = f_mask & (np.abs(xx - fx) < r * 0.45) & (yy > fy + r * 0.15) & (yy < fy + r * 1.0)

    def _peak_cent(m_reg, sc_map, def_pt):
        if not np.any(m_reg): return def_pt
        sub = np.where(m_reg, sc_map, 0.0)
        mx = float(np.max(sub))
        if mx <= 1e-6: return def_pt
        w_m = np.maximum(0.0, sub - mx * 0.5)
        s = float(np.sum(w_m))
        return (float(np.sum(xx * w_m) / s), float(np.sum(yy * w_m) / s)) if s > 1e-6 else def_pt

    el = _peak_cent(el_m, eye_map, (fx - r * 0.36, fy - r * 0.12))
    er = _peak_cent(er_m, eye_map, (fx + r * 0.36, fy - r * 0.12))
    mouth_sc = eye_map * (0.5 + np.clip((ycrcb[:, :, 1] - 145.0) / 25.0, 0.0, 1.5))
    mo = _peak_cent(mo_m, mouth_sc, (fx, fy + r * 0.46))

    sc_l = float(np.max(np.where(el_m, eye_map, 0.0))) if np.any(el_m) else 0.0
    sc_r = float(np.max(np.where(er_m, eye_map, 0.0))) if np.any(er_m) else 0.0
    if sc_l > sc_r * 2.2:
        eye_mid = (el[0] - r * 0.22, el[1])
    elif sc_r > sc_l * 2.2:
        eye_mid = (er[0] - r * 0.34, er[1])
    else:
        eye_mid = ((el[0] + er[0]) * 0.5, (el[1] + er[1]) * 0.5)

    nx_pred = eye_mid[0] * 0.56 + mo[0] * 0.44
    ny_pred = eye_mid[1] * 0.54 + mo[1] * 0.46
    hi_map = np.maximum(0.0, gray - blur_g) + np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)) * 0.35
    nose_m = ((xx - nx_pred)**2 + (yy - ny_pred)**2) < (r * 0.22)**2
    nose_pt = _peak_cent(nose_m & (skin > 0.2), hi_map, (nx_pred, ny_pred))

    fm_new = cv2.GaussianBlur(f_mask.astype(np.float32), (0, 0), r * 0.35)
    z_face = fm_new * 0.40
    for px_e, py_e in (el, er):
        z_face -= np.exp(-((xx - px_e)**2 + (yy - py_e)**2) / max((r * 0.22)**2, 1.0)) * 0.025
    vx_n, vy_n = nose_pt[0] - eye_mid[0], nose_pt[1] - eye_mid[1]
    l2_n = max(vx_n*vx_n + vy_n*vy_n, 1.0)
    t_n = np.clip(((xx - eye_mid[0])*vx_n + (yy - eye_mid[1])*vy_n) / l2_n, 0.0, 1.0)
    d_nose = np.hypot(xx - (eye_mid[0] + t_n*vx_n), yy - (eye_mid[1] + t_n*vy_n))
    z_face += np.exp(-(d_nose**2) / max((r * 0.16)**2, 1.0)) * (0.045 + 0.030 * t_n)
    return z_face, {"face": (fx, fy, r), "eye_l": el, "eye_r": er, "mouth": mo, "nose": nose_pt}

def analyze_body_and_face_context(rgb: np.ndarray, gray: np.ndarray, fg: np.ndarray) -> dict:
    h, w = gray.shape
    z_micro, hair_m = compute_micro_terrain(rgb, gray, fg)
    fg_ys = np.flatnonzero(np.any(fg > 0, axis=1))
    top_y = float(np.percentile(fg_ys, 2)) if fg_ys.size else h * 0.15
    bot_y = float(np.percentile(fg_ys, 97)) if fg_ys.size else h * 0.90
    r = float(int(max(16, min(w * 0.14, max(bot_y - top_y, h * 0.2) * 0.14))))

    ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    skin = np.exp(-(((ycrcb[:, :, 1] - 150.0) / 26.0) ** 2 + ((ycrcb[:, :, 2] - 105.0) / 24.0) ** 2)) * (fg > 0)

    w_arr, c_arr = _scan_profile(fg, int(top_y), int(top_y + r * 2.2), w * 0.5)
    valid = w_arr < 1e8
    if np.any(valid):
        mi = int(np.argmax(np.where(valid, w_arr, 0.0)))
        fy_s, fx_s = float(int(top_y) + mi), float(c_arr[mi])
    else:
        fy_s, fx_s = top_y + r, w * 0.5

    x0, x1 = max(0, int(fx_s - r * 1.1)), min(w, int(fx_s + r * 1.1) + 1)
    y0, y1 = max(0, int(fy_s - r * 1.1)), min(h, int(fy_s + r * 1.1) + 1)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    disk = (((xx - fx_s) ** 2 + (yy - fy_s) ** 2) <= (r * 1.1) ** 2) & (fg[y0:y1, x0:x1] > 0)
    sub_skin = skin[y0:y1, x0:x1]
    is_back = (float(np.mean(sub_skin[disk])) if np.any(disk) else 0.0) < 0.04
    if not is_back and np.any((sub_skin * disk) > 0.3):
        sy, sx = np.nonzero((sub_skin * disk) > 0.3)
        fx, fy = float(x0 + np.mean(sx)), float(y0 + np.mean(sy))
    else:
        fx, fy = fx_s, fy_s

    xs_1d, ys_1d = np.arange(w, dtype=np.float32)[None, :], np.arange(h, dtype=np.float32)[:, None]
    face_m = np.exp(-(((xs_1d - fx) / (r * 0.95)) ** 2 + ((ys_1d - fy) / (r * 1.15)) ** 2) * 1.5)
    front_m, back_m = _split_hair(hair_m, face_m, fg, fy, r, is_back)

    ny0 = int(fy + r * 0.75)
    nw, nc = _scan_profile(fg, ny0, int(fy + r * 1.85), fx)
    ni = int(np.argmin(nw))
    ny, nx = float(ny0 + ni), float(nc[ni])

    sy0 = int(ny + r * 0.15)
    sw, sc = _scan_profile(fg, sy0, int(ny + r * 1.25), nx)
    si = int(np.argmax(np.where(sw < 1e8, sw, 0.0)))
    cy_p, cx_m = float(sy0 + si), float(sc[si])
    dx_p = max(float(sw[si]) * 0.32, r * 0.75) if sw[si] < 1e8 else r * 0.95

    wy0, wy1 = int(cy_p + r * 0.35), int(min(bot_y - r * 0.35, cy_p + r * 1.65))
    if wy1 > wy0 + 4:
        ww, wc = _scan_profile(fg, wy0, wy1, cx_m)
        wi = int(np.argmin(ww))
        wy, wx = float(wy0 + wi), float(wc[wi])
    else:
        wy, wx = min(h - 1.0, cy_p + r), cx_m

    z_face_detail, face_pts = _analyze_face_features(rgb, gray, ycrcb, skin, face_m, front_m, fx, fy, r, is_back)
    z_tot = np.maximum.reduce([front_m * 1.02, z_face_detail, face_m * (1.0 if is_back else 0.74), back_m * (0.95 if is_back else 0.28)]) * fg
    pts_out = {"face": [fx, fy, r], "neck": [nx, ny], "chest": [cx_m, cy_p, dx_p], "waist": [wx, wy], "bot_y": bot_y}
    pts_out.update(face_pts)
    return {
        "z_auto": cv2.GaussianBlur(z_tot, (5, 5), 0),
        "z_micro": z_micro,
        "z_face": z_face_detail,
        "hair": hair_m,
        "front_hair": front_m,
        "back_hair": back_m,
        "face": face_m,
        "skin": skin,
        "is_back": is_back,
        "pts": pts_out
    }
