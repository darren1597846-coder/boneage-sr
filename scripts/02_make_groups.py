"""產生所有實驗組影像。

流程（每張影像）：
  1. 讀原始高解析度影像 HR。
  2. 裁切（預設在 HR 上用 ianpan/bone-age-crop 算一次裁切框，所有組別共用同一框，
     避免「裁切框跟著劣化程度改變」干擾比較）。
  3. ref：把裁切後 HR 以 INTER_AREA 縮到最長邊 512（= 骨齡模型實際看到的解析度）。
     這同時是 hr 組的輸入，也是 PSNR/SSIM 的參考影像。
  4. 對每個劣化等級 L（最長邊像素數，例如 256/128/64）：
       lr = HR_crop 以 INTER_AREA 縮到最長邊 L（含抗鋸齒，模擬低解析度擷取）
       再用每種方法（none/bicubic/realesrgan/realesrnet）放大回 ref 的精確尺寸。
  所有組別送進模型前尺寸完全相同，之後的直方圖匹配與正規化也完全相同。

輸出：
  work/images/<group>/<pid>.png、work/lr/<L>/<pid>.png、work/groups.csv、work/crop_boxes.csv、
  work/config_used.json
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bsr.common import (  # noqa: E402
    load_config,
    longest_side_shape,
    read_gray,
    resize_to,
    set_seed,
    write_gray,
)
from bsr.degrade import degrade, pid_rng  # noqa: E402
from bsr.sr import SuperResolver, restore  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config.json"))
    ap.add_argument("--test", default="data/test.csv")
    ap.add_argument("--work", default="work")
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-crop", action="store_true", help="不裁切（或沒有網路取得裁切模型時）")
    ap.add_argument("--limit", type=int, default=None, help="只處理前 N 張（測試用）")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.config, work / "config_used.json")

    test = pd.read_csv(args.test, dtype={"pid": str})
    if args.limit:
        test = test.head(args.limit)

    do_crop = cfg["crop"] and not args.no_crop
    cropper = None
    if do_crop:
        from bsr.boneage import CropModel

        cm = cfg["crop_model"]
        cropper = CropModel(cm["repo"], cm["revision"], device=args.device)

    sr = None
    if {"realesrgan", "realesrnet", "realesrnet_ft"} & set(cfg["methods"]):
        sr = SuperResolver(cfg["sr_weights_dir"], device=args.device, tile=cfg["sr_tile"])

    size = cfg["model_input_size"]
    rows, boxes = [], []
    t0 = time.time()
    for i, r in enumerate(test.itertuples(index=False), 1):
        hr = read_gray(r.imgfile)
        if do_crop:
            x0, y0, x1, y1 = cropper.box(hr)
        else:
            x0, y0, x1, y1 = 0, 0, hr.shape[1], hr.shape[0]
        boxes.append(
            dict(pid=r.pid, orig_h=hr.shape[0], orig_w=hr.shape[1], x0=x0, y0=y0, x1=x1, y1=y1)
        )
        hr_c = hr[y0:y1, x0:x1]
        target = longest_side_shape(hr_c.shape, size)

        ref = resize_to(hr_c, target, "area")
        p = work / "images" / "hr" / f"{r.pid}.png"
        write_gray(p, ref)
        rows.append(dict(pid=r.pid, group="hr", level="hr", method="hr", path=str(p), params="{}"))

        for L in cfg["lr_sizes"]:
            lr_hw = longest_side_shape(hr_c.shape, L)
            deg = cfg.get("degradation") or {}
            lr = degrade(
                hr_c, lr_hw, deg, cfg["downsample_interpolation"],
                rng=pid_rng(cfg["seed"] + L, r.pid),
            )
            write_gray(work / "lr" / str(L) / f"{r.pid}.png", lr)
            for m in cfg["methods"]:
                g = f"lr{L}_{m}"
                p = work / "images" / g / f"{r.pid}.png"
                if p.is_file():
                    params = {"cached": True}
                else:
                    img, params = restore(lr, m, target, sr)
                    if img is None:
                        continue
                    write_gray(p, img)
                params.update(
                    lr_hw=f"{lr_hw[0]}x{lr_hw[1]}",
                    target_hw=f"{target[0]}x{target[1]}",
                    noise_sigma=deg.get("noise_sigma", 0),
                    jpeg_quality=deg.get("jpeg_quality"),
                )
                rows.append(
                    dict(
                        pid=r.pid,
                        group=g,
                        level=str(L),
                        method=m,
                        path=str(p),
                        params=json.dumps(params, ensure_ascii=False),
                    )
                )
        if i % 100 == 0 or i == len(test):
            print(f"[{i}/{len(test)}] {time.time() - t0:.0f}s", flush=True)

    pd.DataFrame(rows).to_csv(work / "groups.csv", index=False)
    pd.DataFrame(boxes).to_csv(work / "crop_boxes.csv", index=False)
    print(f"完成：{len(rows)} 張組別影像 -> {work / 'groups.csv'}")


if __name__ == "__main__":
    main()
