"""超解析度：以 spandrel 載入 Real-ESRGAN / RealESRNet 官方 .pth 權重並做分塊推論。

為什麼不用官方 realesrgan 套件：它依賴 basicsr，而 basicsr 1.4.2 會 import
torchvision.transforms.functional_tensor，這個模組在 torchvision 0.17 以後已移除，
新環境（含 Colab）常直接報錯。spandrel 可直接讀同一份權重、網路結構相同（RRDBNet）。
"""

from pathlib import Path

import cv2
import numpy as np
import torch

# 官方權重（GitHub Releases，BSD-3-Clause）。sha256 為本專案下載時實測值。
SR_MODELS = {
    "realesrgan_x4": {
        "file": "RealESRGAN_x4plus.pth",
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        "sha256": "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1",
        "scale": 4,
    },
    "realesrgan_x2": {
        "file": "RealESRGAN_x2plus.pth",
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
        "sha256": "49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb",
        "scale": 2,
    },
    # 同一個 RRDBNet、同一套合成劣化，但只用 L1 損失訓練、沒有 GAN/感知損失。
    # 拿它和 RealESRGAN 對照，可分離「GAN 生成紋理」對骨齡預測的影響。
    "realesrnet_x4": {
        "file": "RealESRNet_x4plus.pth",
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.1/RealESRNet_x4plus.pth",
        "sha256": "a820b9bde89a874d7599d545567308ce6c128fc8754a53208eda016d40aa81df",
        "scale": 4,
    },
    # 用 RSNA fold 3/4 影像、L1 損失微調的 RealESRNet（scripts/06_finetune_sr.py 產生）
    "rsna_ft_x4": {
        "file": "RSNA_ESRNet_x4_ft.pth",
        "url": None,
        "sha256": None,
        "scale": 4,
    },
}


def pick_model(method, factor):
    """依需要放大的倍率挑選權重。factor >= 3 用 x4，否則用 x2（若存在）。"""
    if method == "realesrgan":
        return "realesrgan_x4" if factor >= 3 else "realesrgan_x2"
    if method == "realesrnet":
        return "realesrnet_x4" if factor >= 3 else None  # 官方沒有 RealESRNet x2
    if method == "realesrnet_ft":
        return "rsna_ft_x4" if factor >= 3 else None
    raise ValueError(method)


class SuperResolver:
    def __init__(self, weights_dir, device=None, tile=256, tile_pad=16):
        self.weights_dir = Path(weights_dir)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tile, self.tile_pad = tile, tile_pad
        self._cache = {}

    def _load(self, key):
        if key not in self._cache:
            from spandrel import ModelLoader

            info = SR_MODELS[key]
            path = self.weights_dir / info["file"]
            if not path.is_file():
                hint = (
                    "請先執行 python scripts/06_finetune_sr.py 產生微調權重"
                    if info["url"] is None
                    else "請先執行 python scripts/00_download_weights.py"
                )
                raise FileNotFoundError(f"{path} 不存在，{hint}")
            m = ModelLoader().load_from_file(str(path))
            assert m.scale == info["scale"], (key, m.scale)
            self._cache[key] = m.model.eval().to(self.device)
        return self._cache[key]

    @torch.inference_mode()
    def upscale(self, gray, key):
        """gray: uint8 HxW。回傳 uint8 (H*s)x(W*s) 灰階。"""
        net = self._load(key)
        s = SR_MODELS[key]["scale"]
        # Real-ESRGAN 以 RGB 訓練：灰階複製成 3 通道，輸出取三通道平均
        x = np.repeat(gray[..., None], 3, axis=2).astype(np.float32) / 255.0
        x = torch.from_numpy(x).permute(2, 0, 1)[None].to(self.device)
        out = self._tiled(net, x, s)
        y = out[0].clamp(0, 1).mean(0).cpu().numpy()
        return (y * 255.0).round().astype(np.uint8)

    def _tiled(self, net, x, s):
        _, c, h, w = x.shape
        t, p = self.tile, self.tile_pad
        if not t or (h <= t and w <= t):
            return net(x)
        out = x.new_zeros((1, c, h * s, w * s))
        for y0 in range(0, h, t):
            for x0 in range(0, w, t):
                y1, x1 = min(y0 + t, h), min(x0 + t, w)
                py0, px0 = max(y0 - p, 0), max(x0 - p, 0)
                py1, px1 = min(y1 + p, h), min(x1 + p, w)
                o = net(x[:, :, py0:py1, px0:px1])
                oy, ox = (y0 - py0) * s, (x0 - px0) * s
                out[:, :, y0 * s : y1 * s, x0 * s : x1 * s] = o[
                    :, :, oy : oy + (y1 - y0) * s, ox : ox + (x1 - x0) * s
                ]
        return out


def restore(gray_lr, method, target_hw, sr=None):
    """把低解析度影像放大到 target_hw（模型輸入空間）。

    none     ：雙線性放大。等同直接把小圖丟給骨齡模型時，模型內建
               albumentations LongestMaxSize 的預設行為（INTER_LINEAR），
               也就是「不做額外修復」。
    bicubic  ：OpenCV INTER_CUBIC。
    realesrgan / realesrnet ：先用 SR 模型以原生倍率放大，再用 bicubic（放大）
               或 area（縮小）微調到精確的 target_hw，確保各組尺寸完全一致。
    回傳 (影像, 參數 dict)。
    """
    th, tw = target_hw
    if method == "none":
        return cv2.resize(gray_lr, (tw, th), interpolation=cv2.INTER_LINEAR), {}
    if method == "bicubic":
        return cv2.resize(gray_lr, (tw, th), interpolation=cv2.INTER_CUBIC), {}
    factor = th / gray_lr.shape[0]
    key = pick_model(method, factor)
    if key is None:
        return None, {"skipped": f"{method} 無適合倍率 {factor:.2f} 的官方權重"}
    up = sr.upscale(gray_lr, key)
    interp = cv2.INTER_AREA if up.shape[0] > th else cv2.INTER_CUBIC
    out = cv2.resize(up, (tw, th), interpolation=interp)
    return out, {"sr_model": key, "sr_native_hw": f"{up.shape[0]}x{up.shape[1]}"}
