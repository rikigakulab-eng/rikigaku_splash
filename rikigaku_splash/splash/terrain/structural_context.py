import cv2
import numpy as np

def separate_foreground_and_bg_depth(rgb: np.ndarray, gray: np.ndarray, alpha_fg: np.ndarray) -> dict:
    h, w = gray.shape
    if np.mean(alpha_fg > 0) < 0.88:
        char_mask = cv2.GaussianBlur(alpha_fg.astype(np.float32), (0, 0), max(w, h) * 0.004)
        return {"char_mask": char_mask, "bg_depth": np.zeros((h, w), dtype=np.float32)}

    sc = 256.0 / max(w, h)
    sw, sh = max(64, int(round(w * sc))), max(64, int(round(h * sc)))
    rgb_s = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
    lab_s = cv2.cvtColor(rgb_s, cv2.COLOR_RGB2LAB).astype(np.float32)

    border_pixels = np.vstack([
        lab_s[0:3, :].reshape(-1, 3),
        lab_s[:int(sh * 0.7), 0:3].reshape(-1, 3),
        lab_s[:int(sh * 0.7), -3:].reshape(-1, 3),
    ])
    med_col = np.median(border_pixels, axis=0)
    dist_main = np.linalg.norm(lab_s - med_col[None, None, :], axis=2)
    far_mask = dist_main > np.percentile(dist_main, 65)
    if np.any(far_mask):
        sub_col = np.median(lab_s[far_mask], axis=0)
        col_dist = np.minimum(dist_main, np.linalg.norm(lab_s - sub_col[None, None, :], axis=2))
    else:
        col_dist = dist_main
    col_score = np.clip(col_dist / max(float(np.percentile(col_dist, 85)), 1.0), 0.0, 1.0)

    gx = cv2.Sobel(gray_s := cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_s, cv2.CV_32F, 0, 1, ksize=3)
    edge_dens = cv2.GaussianBlur(np.hypot(gx, gy), (0, 0), max(sw, sh) * 0.035)
    sharp_score = np.clip(edge_dens / max(float(np.percentile(edge_dens, 88)), 1e-4), 0.0, 1.0)

    chroma = np.hypot(lab_s[:, :, 1] - 128.0, lab_s[:, :, 2] - 128.0)
    chroma_score = np.clip(chroma / max(float(np.percentile(chroma, 90)), 1.0), 0.0, 1.0)

    ycrcb_s = cv2.cvtColor(rgb_s, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    skin_s = np.exp(-(((ycrcb_s[:, :, 1] - 150.0) / 24.0) ** 2 + ((ycrcb_s[:, :, 2] - 105.0) / 22.0) ** 2))
    skin_spread = cv2.GaussianBlur(skin_s, (0, 0), max(sw, sh) * 0.045)

    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    nx = (xx / max(sw - 1, 1)) * 2.0 - 1.0
    ny = (yy / max(sh - 1, 1))
    spatial_prior = np.clip(1.15 - (nx ** 2) * 0.55 - np.maximum(0.0, 0.25 - ny) * 1.4, 0.15, 1.0)

    raw_fg = (col_score * 0.35 + sharp_score * 0.35 + chroma_score * 0.15 + np.clip(skin_spread * 1.8, 0.0, 1.0) * 0.25) * spatial_prior
    gc_mask = np.full((sh, sw), cv2.GC_PR_BGD, dtype=np.uint8)
    gc_mask[raw_fg > np.percentile(raw_fg, 68)] = cv2.GC_PR_FGD
    gc_mask[raw_fg > np.percentile(raw_fg, 88)] = cv2.GC_FGD
    gc_mask[raw_fg < np.percentile(raw_fg, 22)] = cv2.GC_BGD

    if np.any(gc_mask == cv2.GC_FGD) and np.any(gc_mask == cv2.GC_BGD):
        try:
            cv2.grabCut(rgb_s, gc_mask, None, np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64), 2, cv2.GC_INIT_WITH_MASK)
            refined_s = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 1.0, 0.0).astype(np.float32)
            fg_s = cv2.GaussianBlur(refined_s * 0.75 + np.clip(raw_fg, 0.0, 1.0) * 0.25, (3, 3), 0)
        except cv2.error:
            fg_s = np.clip(raw_fg, 0.0, 1.0)
    else:
        fg_s = np.clip(raw_fg, 0.0, 1.0)

    char_mask = np.clip(cv2.resize(fg_s, (w, h), interpolation=cv2.INTER_LINEAR), 0.0, 1.0)
    y_norm = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    bg_ramp = (y_norm ** 1.6) * 0.18 * (1.0 - char_mask)
    return {"char_mask": char_mask, "bg_depth": bg_ramp}

def infer_structural_context(rgb: np.ndarray, gray: np.ndarray, fg: np.ndarray) -> dict:
    h, w = gray.shape
    fg_f = fg.astype(np.float32)

    sc = 0.5 if max(w, h) > 720 else 1.0
    if sc < 1.0:
        sw, sh = max(64, int(w * sc)), max(64, int(h * sc))
        rgb_s = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
        smooth_s = cv2.bilateralFilter(rgb_s, d=7, sigmaColor=42, sigmaSpace=7)
        smooth_rgb = cv2.resize(smooth_s, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        smooth_rgb = cv2.bilateralFilter(rgb, d=9, sigmaColor=45, sigmaSpace=9)

    smooth_g = cv2.cvtColor(smooth_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    lab = cv2.cvtColor(smooth_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    gL = np.hypot(cv2.Sobel(lab[:, :, 0], cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(lab[:, :, 0], cv2.CV_32F, 0, 1, ksize=3))
    ga = np.hypot(cv2.Sobel(lab[:, :, 1], cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(lab[:, :, 1], cv2.CV_32F, 0, 1, ksize=3))
    gb = np.hypot(cv2.Sobel(lab[:, :, 2], cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(lab[:, :, 2], cv2.CV_32F, 0, 1, ksize=3))
    edge_str = gL * 0.60 + np.hypot(ga, gb) * 1.05
    p92 = max(float(np.percentile(edge_str[fg > 0], 92)) if np.any(fg > 0) else 1.0, 1e-4)
    edge_norm = np.clip(edge_str / p92, 0.0, 1.0)
    seam_barrier = (1.0 - np.clip(edge_norm * 1.15, 0.0, 0.78)) * fg_f

    gx = cv2.Sobel(smooth_g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth_g, cv2.CV_32F, 0, 1, ksize=3)
    sig_t = max(w, h) * 0.012
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), sig_t)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), sig_t)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), sig_t)
    tr = jxx + jyy + 1e-6
    coh = (np.sqrt(np.maximum(0.0, (jxx - jyy) ** 2 + 4.0 * jxy * jxy)) / tr) ** 2
    pattern_suppress = 1.0 - np.clip(coh * 0.75, 0.0, 0.75)

    win = max(int(min(w, h) * 0.045) | 1, 5)
    local_lit = cv2.GaussianBlur(smooth_g, (0, 0), win * 0.5)
    shade_diff = (smooth_g - local_lit) * pattern_suppress
    occ_z = cv2.GaussianBlur(np.clip(shade_diff * 2.1, -0.30, 0.30), (0, 0), max(w, h) * 0.005) * fg_f

    macro_lit = cv2.GaussianBlur(smooth_g, (0, 0), max(w, h) * 0.03)
    target_rel = np.clip((smooth_g - macro_lit) * 1.8 + 0.5, 0.0, 1.0) * fg_f

    bg_sep = separate_foreground_and_bg_depth(rgb, gray, fg)

    return {
        "seam_barrier": seam_barrier,
        "occ_z": occ_z,
        "target_rel": target_rel,
        "edge_norm": edge_norm * fg_f,
        "char_mask": bg_sep["char_mask"],
        "bg_depth": bg_sep["bg_depth"],
    }
