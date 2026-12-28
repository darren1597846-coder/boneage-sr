"""共用工具：讀寫影像、設定、尺寸計算。"""

import hashlib
import json
import random
from pathlib import Path

import cv2
import numpy as np

INTERP = {
    "nearest": cv2.INTER_NEAREST,
    "linear": cv2.INTER_LINEAR,
    "bilinear": cv2.INTER_LINEAR,
    "cubic": cv2.INTER_CUBIC,
    "bicubic": cv2.INTER_CUBIC,
    "area": cv2.INTER_AREA,
    "lanczos": cv2.INTER_LANCZOS4,
}


def load_config(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def read_gray(path):
    """讀成 8-bit 灰階。RSNA PNG 為 8-bit；若遇到 16-bit 則線性縮到 0–255。"""
    # 用 np.fromfile + imdecode，Windows 上含中文的路徑也讀得到（cv2.imread 不行）
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        data = np.empty(0, np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED) if data.size else None
    if img is None:
        raise FileNotFoundError(path)
    if img.ndim == 3:
        code = cv2.COLOR_BGRA2GRAY if img.shape[2] == 4 else cv2.COLOR_BGR2GRAY
        img = cv2.cvtColor(img, code)
    if img.dtype != np.uint8:
        img = img.astype(np.float32)
        lo, hi = float(img.min()), float(img.max())
        img = ((img - lo) / max(hi - lo, 1e-6) * 255.0).round().astype(np.uint8)
    return img


def write_gray(path, img):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".png", img)  # 支援中文路徑
    if not ok:
        raise OSError(f"cannot encode {path}")
    buf.tofile(str(path))


def longest_side_shape(shape, longest):
    """回傳把最長邊縮放成 `longest` 後的 (h, w)，保持長寬比。"""
    h, w = shape[:2]
    s = longest / max(h, w)
    return max(1, round(h * s)), max(1, round(w * s))


def resize_to(img, hw, interp):
    h, w = hw
    return cv2.resize(img, (w, h), interpolation=INTERP[interp])


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()
