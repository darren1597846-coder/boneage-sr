"""產生假的「手部 X 光樣」影像與標籤，只用來測試管線能否跑通（不是醫學資料）。

  python tests/make_synthetic.py --n 6 --out tests/synthetic
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def fake_hand(rng, h=1600, w=1280):
    img = np.full((h, w), 20, np.uint8)
    cv2.ellipse(img, (w // 2, int(h * 0.62)), (int(w * 0.28), int(h * 0.22)), 0, 0, 360, 70, -1)
    for k in range(5):  # 指骨：三節 + 生長板縫隙
        cx = int(w * (0.26 + 0.12 * k))
        y = int(h * 0.42)
        for seg in range(3):
            L = int(h * (0.11 - 0.02 * seg))
            cv2.rectangle(img, (cx - 22, y - L), (cx + 22, y), 170, -1)
            cv2.line(img, (cx - 22, y - L + 6), (cx + 22, y - L + 6), 60, 3)  # 生長板
            y -= L + 10
    cv2.rectangle(img, (int(w * 0.38), int(h * 0.8)), (int(w * 0.62), h), 160, -1)  # 橈尺骨
    cv2.line(img, (int(w * 0.38), int(h * 0.84)), (int(w * 0.62), int(h * 0.84)), 60, 4)
    noise = rng.normal(0, 6, img.shape)
    img = np.clip(cv2.GaussianBlur(img, (0, 0), 1.2) + noise, 0, 255).astype(np.uint8)
    cv2.putText(img, "L", (60, 140), cv2.FONT_HERSHEY_SIMPLEX, 4, 255, 8)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--out", default="tests/synthetic")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(a.n):
        pid = 99001 + i  # 刻意避開 RSNA 真實 ID
        cv2.imwrite(str(out / "images" / f"{pid}.png"), fake_hand(rng))
        rows.append({"Case ID": pid, "Sex": "F" if i % 2 else "M", "Ground truth bone age (months)": float(rng.integers(24, 200))})
    pd.DataFrame(rows).to_csv(out / "labels.csv", index=False)
    print(f"寫出 {a.n} 張到 {out}")


if __name__ == "__main__":
    main()
