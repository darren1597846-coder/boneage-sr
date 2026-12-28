"""骨齡模型包裝：ianpan/bone-age（3-fold ConvNeXtV2-Tiny ensemble）與裁切模型。

推論流程與作者的 bone-age-prediction/src/bone_age_training/inference.py 相同：
  (裁切) -> (對 ref_img.png 做直方圖匹配) -> model.preprocess (最長邊 512 + 補邊) -> 模型(影像, female)
輸出單位：月。female：1=女、0=男。
"""

import numpy as np
import torch


def _device(device):
    return device or ("cuda" if torch.cuda.is_available() else "cpu")


class CropModel:
    def __init__(self, repo, revision, device=None):
        from transformers import AutoModel

        self.device = _device(device)
        self.model = (
            AutoModel.from_pretrained(repo, revision=revision, trust_remote_code=True)
            .eval()
            .to(self.device)
        )

    @torch.inference_mode()
    def box(self, image):
        """回傳像素座標 (x0, y0, x1, y1)。"""
        prepared = self.model.preprocess(image)
        x = torch.from_numpy(np.ascontiguousarray(prepared)).float()[None, None].to(self.device)
        shape = torch.tensor([image.shape[:2]], device=self.device)
        coords = self.model(x, shape)[0].cpu().numpy()
        if not np.isfinite(coords).all():
            raise ValueError("crop model returned non-finite coords")
        x, y, w, h = coords.astype(int)
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(image.shape[1], x + w), min(image.shape[0], y + h)
        if x1 <= x0 or y1 <= y0:
            raise ValueError("empty crop box")
        return int(x0), int(y0), int(x1), int(y1)


class BoneAgeModel:
    def __init__(self, repo, revision, members="ensemble", device=None, hist_match=True):
        from huggingface_hub import hf_hub_download
        from transformers import AutoModel

        from .common import read_gray

        self.device = _device(device)
        model = AutoModel.from_pretrained(repo, revision=revision, trust_remote_code=True)
        self.model = model.eval().to(self.device)
        self.members = members
        self.ref = None
        if hist_match:
            ref_path = hf_hub_download(repo, "ref_img.png", revision=revision)
            self.ref = read_gray(ref_path)

    def prepare(self, image):
        from skimage.exposure import match_histograms

        if self.ref is not None:
            image = match_histograms(image, self.ref).astype("uint8")
        return self.model.preprocess(image)

    @torch.inference_mode()
    def predict(self, images, females, members=None):
        members = members or self.members
        xs = [self.prepare(im) for im in images]
        x = torch.from_numpy(np.stack(xs)).float()[:, None].to(self.device)
        f = torch.tensor(females, dtype=torch.float32, device=self.device)
        if members == "ensemble":
            y = self.model(x, f)
        else:  # 例如 "net0"：只用單一 fold 的子模型
            y = getattr(self.model, members)(x, f)
        return y.reshape(-1).float().cpu().numpy()


class DummyBoneAgeModel:
    """只用於在沒有網路／GPU 時驗證管線能跑通的假模型，結果沒有任何醫學意義。

    預測值 = 真實骨齡 + 與影像高頻能量相關的偏移，讓不同修復方法產生不同數字，
    以測試評估腳本。正式實驗絕對不能使用。
    """

    def __init__(self, labels):
        self.labels = labels

    def predict_one(self, image, pid):
        import cv2

        im = cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32)
        hf = float(np.abs(cv2.Laplacian(im, cv2.CV_32F)).mean())
        return float(self.labels[pid]) + 30.0 / (1.0 + hf) - 3.0
