"""用 RSNA 手部 X 光微調超解析度模型（x4）。

起點：RealESRNet_x4plus（與 Real-ESRGAN 同結構、無 GAN）。損失：只用 L1，
目標是「忠實還原」而不是「看起來清楚」，避免 GAN 幻覺。

資料洩漏控制：只用作者 fold 清單中 fold 3、4 的影像訓練（預設），並額外排除
--exclude 指定的評估清單（data/test.csv）中所有 ID。評估用的 fold 0–2 影像
完全不會被 SR 看到。

訓練資料對：影像縮到最長邊 512（或 256）當 HR，INTER_AREA 縮小 4 倍當 LR，
與實驗中 128→512、64→256 的放大情境相同。依 --realistic-prob 的機率，在 LR 上
加入隨機雜訊與 JPEG，讓同一個模型也能處理第二輪的真實劣化。

  python scripts/06_finetune_sr.py --images-dir <訓練影像資料夾> --exclude data/test.csv
輸出：weights/RSNA_ESRNet_x4_ft.pth（spandrel 可直接讀取），以及 val PSNR 報告。
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bsr.common import longest_side_shape, read_gray, resize_to, set_seed  # noqa: E402
from bsr.degrade import add_noise_jpeg  # noqa: E402


def to_tensor(batch, device):
    x = torch.from_numpy(np.stack(batch)).float().div(255.0)[:, None]
    return x.repeat(1, 3, 1, 1).to(device)


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 99.0 if mse == 0 else 10 * math.log10(255.0**2 / mse)


@torch.inference_mode()
def sr_full(net, lr, device):
    y = net(to_tensor([lr], device)).clamp(0, 1).mean(1)[0]
    return (y.cpu().numpy() * 255).round().astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--ext", default=".png")
    ap.add_argument("--splits", default=str(ROOT / "data/rsna_trainval_splits_ianpan.csv"))
    ap.add_argument("--folds", type=int, nargs="+", default=[3, 4])
    ap.add_argument("--exclude", nargs="*", default=["data/test.csv"])
    ap.add_argument("--n-images", type=int, default=2000)
    ap.add_argument("--n-val", type=int, default=100)
    ap.add_argument("--init", default="weights/RealESRNet_x4plus.pth")
    ap.add_argument("--out", default="weights/RSNA_ESRNet_x4_ft.pth")
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--realistic-prob", type=float, default=0.5)
    ap.add_argument("--noise-max", type=float, default=4.0)
    ap.add_argument("--jpeg-range", type=int, nargs=2, default=[50, 95])
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--device", default=None)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    set_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    # ---------- 挑訓練影像（排除評估集） ----------
    sp = pd.read_csv(args.splits, dtype={"pid": str})
    ids = sp[sp.fold.isin(args.folds)].pid
    excluded = set()
    for f in args.exclude or []:
        if Path(f).is_file():
            excluded |= set(pd.read_csv(f, dtype={"pid": str}).pid)
    img_dir = Path(args.images_dir)
    ids = [p for p in ids if p not in excluded and (img_dir / f"{p}{args.ext}").is_file()]
    if len(ids) < args.n_val + 10:
        sys.exit(f"可用的訓練影像只有 {len(ids)} 張，請確認 --images-dir 與 fold 設定")
    ids = list(rng.permutation(ids))[: args.n_images + args.n_val]
    val_ids, train_ids = ids[: args.n_val], ids[args.n_val :]
    print(f"訓練 {len(train_ids)} 張、驗證 {len(val_ids)} 張（fold {args.folds}，已排除評估集 {len(excluded)} 張）")

    def load(pid):
        img = read_gray(img_dir / f"{pid}{args.ext}")
        return resize_to(img, longest_side_shape(img.shape, 512), "area")

    t0 = time.time()
    train = [load(p) for p in train_ids]
    val = [load(p) for p in val_ids]
    n0 = len(train)
    train = [im for im in train if min(im.shape) >= 64]  # 排除極細長、裁不出訓練區塊的影像
    print(f"載入影像 {time.time() - t0:.0f}s（排除過細長影像 {n0 - len(train)} 張）")

    # ---------- 模型 ----------
    from spandrel import ModelLoader

    start = args.out if args.resume and Path(args.out).is_file() else args.init
    net = ModelLoader().load_from_file(start).model.to(device)
    print(f"起始權重：{start}")

    def make_pair(img512):
        # 一半機率用 512 尺度（對應 128→512），一半用 256 尺度（對應 64→256）
        hr_img = img512 if rng.random() < 0.5 else resize_to(img512, longest_side_shape(img512.shape, 256), "area")
        fits = [s for s in (192, 128, 96, 64) if min(hr_img.shape) >= s]
        if not fits:  # 極細長的影像在 256 尺度下放不下最小區塊，改用 512 尺度
            hr_img = img512
            fits = [s for s in (192, 128, 96, 64) if min(hr_img.shape) >= s]
        ph = fits[0]
        y = int(rng.integers(0, (hr_img.shape[0] - ph) // 4 + 1)) * 4
        x = int(rng.integers(0, (hr_img.shape[1] - ph) // 4 + 1)) * 4
        hr = hr_img[y : y + ph, x : x + ph]
        if rng.random() < 0.5:
            hr = hr[:, ::-1]
        hr = np.ascontiguousarray(hr)
        lr = cv2.resize(hr, (ph // 4, ph // 4), interpolation=cv2.INTER_AREA)
        if rng.random() < args.realistic_prob:
            lr = add_noise_jpeg(
                lr,
                noise_sigma=float(rng.uniform(0, args.noise_max)),
                jpeg_quality=int(rng.integers(args.jpeg_range[0], args.jpeg_range[1] + 1)),
                rng=rng,
            )
        return lr, hr

    def val_psnr():
        net.eval()
        scores = []
        for img in val:
            lr = resize_to(img, longest_side_shape(img.shape, 128), "area")
            out = sr_full(net, lr, device)
            out = cv2.resize(out, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_CUBIC)
            scores.append(psnr(img, out))
        net.train()
        return float(np.mean(scores))

    def bicubic_psnr():
        s = []
        for img in val:
            lr = resize_to(img, longest_side_shape(img.shape, 128), "area")
            s.append(psnr(img, cv2.resize(lr, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_CUBIC)))
        return float(np.mean(s))

    report = {"bicubic_val_psnr": bicubic_psnr(), "before_val_psnr": val_psnr()}
    print(f"驗證 PSNR（128→512）：bicubic {report['bicubic_val_psnr']:.2f}，微調前 {report['before_val_psnr']:.2f} dB")

    opt = torch.optim.Adam(net.parameters(), lr=args.lr, betas=(0.9, 0.99))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.iters, eta_min=args.lr * 0.05)
    use_amp = device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    net.train()
    t0, running = time.time(), 0.0
    for it in range(1, args.iters + 1):
        pairs = [make_pair(train[int(rng.integers(len(train)))]) for _ in range(args.batch)]
        sizes = {p[1].shape for p in pairs}
        if len(sizes) > 1:  # 一個 batch 內 patch 尺寸需一致
            ph = min(s[0] for s in sizes)
            pairs = [(lr[: ph // 4, : ph // 4], hr[:ph, :ph]) for lr, hr in pairs]
        lr_t = to_tensor([np.ascontiguousarray(p[0]) for p in pairs], device)
        hr_t = to_tensor([np.ascontiguousarray(p[1]) for p in pairs], device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            loss = torch.nn.functional.l1_loss(net(lr_t), hr_t)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        running += loss.item()
        if it % 100 == 0 or it == args.iters:
            print(f"[{it}/{args.iters}] L1 {running / min(100, it):.4f}  {time.time() - t0:.0f}s", flush=True)
            running = 0.0
        if it % 1000 == 0 or it == args.iters:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            torch.save(net.state_dict(), args.out)

    report["after_val_psnr"] = val_psnr()
    report.update(iters=args.iters, batch=args.batch, lr=args.lr, n_train=len(train), n_val=len(val),
                  folds=args.folds, realistic_prob=args.realistic_prob)
    print(f"驗證 PSNR：微調後 {report['after_val_psnr']:.2f} dB")
    Path(args.out).with_suffix(".json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"權重 → {args.out}")


if __name__ == "__main__":
    main()
