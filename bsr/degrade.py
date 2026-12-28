"""影像劣化：抗鋸齒下採樣，可選擇再加高斯雜訊與 JPEG 壓縮。

順序：下採樣 → 雜訊（模擬偵測器雜訊）→ JPEG（模擬傳輸／儲存壓縮）。
所有隨機性都由呼叫端給的 rng 決定，同一張影像每次結果相同。
"""

import zlib

import cv2
import numpy as np

from .common import resize_to


def pid_rng(seed, pid):
    """每張影像固定的亂數產生器（與處理順序無關）。"""
    return np.random.default_rng([int(seed), zlib.crc32(str(pid).encode())])


def add_noise_jpeg(img, noise_sigma=0.0, jpeg_quality=None, rng=None):
    out = img
    if noise_sigma and noise_sigma > 0:
        rng = rng or np.random.default_rng()
        noisy = out.astype(np.float32) + rng.normal(0.0, noise_sigma, out.shape)
        out = np.clip(noisy, 0, 255).round().astype(np.uint8)
    if jpeg_quality:
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)])
        if not ok:
            raise RuntimeError("JPEG encode failed")
        out = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    return out


def degrade(hr, lr_hw, deg_cfg, interp="area", rng=None):
    """hr: uint8 灰階；lr_hw: (h, w)；deg_cfg: {"noise_sigma": float, "jpeg_quality": int|None}。"""
    lr = resize_to(hr, lr_hw, interp)
    deg_cfg = deg_cfg or {}
    return add_noise_jpeg(
        lr, deg_cfg.get("noise_sigma", 0.0), deg_cfg.get("jpeg_quality"), rng=rng
    )
