import cv2
import numpy as np

def compute_channel_micro(ch: np.ndarray, fg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h, w = ch.shape
    scale = 0.5 if max(w, h) > 720 else 1.0
    if scale < 1.0:
        sw, sh = max(64, int(w * scale)), max(64, int(h * scale))
        ch_s = cv2.resize(ch, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        sw, sh, ch_s = w, h, ch

    gx = cv2.Sobel(ch_s, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(ch_s, cv2.CV_32F, 0, 1, ksize=3)
    sig = max(sw, sh) * 0.015
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), sig)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), sig)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), sig)
    tr = jxx + jyy + 1e-6
    coh = (np.sqrt(np.maximum(0.0, (jxx - jyy) ** 2 + 4.0 * jxy * jxy)) / tr) ** 2
    dens = np.clip(tr / max(float(np.percentile(tr, 95)), 1e-4), 0.0, 1.0)
    hair_m = cv2.GaussianBlur(dens * coh, (0, 0), sig * 0.8)
    hair_m = np.clip(hair_m / max(float(np.percentile(hair_m, 97)), 1e-4), 0.0, 1.0)
    local_base = cv2.GaussianBlur(ch_s, (0, 0), sigmaX=max(sw, sh) * 0.028)
    z_m_s = cv2.GaussianBlur((ch_s - local_base) * 0.48 + hair_m * 0.16, (0, 0), sigmaX=max(sw, sh) * 0.006)

    if scale < 1.0:
        z_micro = cv2.resize(z_m_s, (w, h), interpolation=cv2.INTER_LINEAR) * fg
        hair_full = cv2.resize(hair_m, (w, h), interpolation=cv2.INTER_LINEAR) * fg
        return z_micro, hair_full
    return z_m_s * fg, hair_m * fg

def compute_micro_terrain(rgb: np.ndarray, gray: np.ndarray, fg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return compute_channel_micro(gray, fg)
