"""分批執行一輪實驗，每批完成立刻存到 Google Drive；斷線後重跑同一指令會跳過已完成的批次。

每一批：02 產生組別影像 → 03 骨齡預測 → 04 算逐張影像品質 → 複製結果到 Drive → 刪除本機影像（省空間）。
全部批次完成後：合併各批的預測與影像品質 → 04 對全體做統計 → 結果存到 Drive。

  python scripts/run_chunked.py --name clean --config config_clean_ft.json \
      --test data/test_full.csv --drive /content/drive/MyDrive/boneage_optional
"""

import argparse
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def run(cmd):
    print(f"\n$ {' '.join(cmd)}", flush=True)
    r = subprocess.run(cmd)
    if r.returncode != 0:
        sys.exit(f"指令失敗（exit {r.returncode}）：{' '.join(cmd)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="這一輪的名稱，例如 clean 或 real")
    ap.add_argument("--config", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--drive", required=True, help="存放分批結果的資料夾（Google Drive）")
    ap.add_argument("--chunk", type=int, default=1000)
    ap.add_argument("--device", default=None)
    ap.add_argument("--backend", default="hf")
    ap.add_argument("--no-crop", action="store_true")
    args = ap.parse_args()

    py = sys.executable
    test = pd.read_csv(args.test, dtype={"pid": str})
    n = math.ceil(len(test) / args.chunk)
    store = Path(args.drive) / args.name
    store.mkdir(parents=True, exist_ok=True)
    dev = ["--device", args.device] if args.device else []
    print(f"第 {args.name} 輪：{len(test)} 張，分 {n} 批（每批 {args.chunk} 張），結果存到 {store}")

    t_all = time.time()
    for k in range(n):
        dst = store / f"chunk{k:02d}"
        if (dst / "DONE").is_file():
            print(f"[批次 {k + 1}/{n}] 已完成，跳過")
            continue
        t0 = time.time()
        print(f"\n========== 批次 {k + 1}/{n} ==========", flush=True)
        part = ROOT / "data" / f"{args.name}_part{k:02d}.csv"
        test.iloc[k * args.chunk : (k + 1) * args.chunk].to_csv(part, index=False)
        work = ROOT / f"work_{args.name}_{k:02d}"
        crop = ["--no-crop"] if args.no_crop else []
        run([py, str(ROOT / "scripts/02_make_groups.py"), "--config", args.config,
             "--test", str(part), "--work", str(work), *dev, *crop])
        run([py, str(ROOT / "scripts/03_predict.py"), "--config", args.config,
             "--test", str(part), "--work", str(work), "--backend", args.backend, *dev])
        run([py, str(ROOT / "scripts/04_evaluate.py"), "--config", args.config,
             "--work", str(work), "--out", str(work / "res")])
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy(work / "predictions.csv", dst / "predictions.csv")
        shutil.copy(work / "res" / "image_quality_per_image.csv", dst / "image_quality_per_image.csv")
        shutil.copy(work / "crop_boxes.csv", dst / "crop_boxes.csv")
        (dst / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
        shutil.rmtree(work)  # 影像已用完，刪掉省空間
        print(f"[批次 {k + 1}/{n}] 完成並已存到 Drive，{(time.time() - t0) / 60:.1f} 分鐘", flush=True)

    # ---------- 合併並做全體統計 ----------
    done = sorted(store.glob("chunk*/DONE"))
    if len(done) < n:
        sys.exit(f"只有 {len(done)}/{n} 批完成，請重跑本指令")
    merged = ROOT / f"work_{args.name}_merged"
    merged.mkdir(exist_ok=True)
    pr = pd.concat([pd.read_csv(d.parent / "predictions.csv", dtype={"pid": str, "level": str}) for d in done])
    iq = pd.concat([pd.read_csv(d.parent / "image_quality_per_image.csv", dtype={"pid": str}) for d in done])
    boxes = pd.concat([pd.read_csv(d.parent / "crop_boxes.csv", dtype={"pid": str}) for d in done])
    if pr.duplicated(["pid", "group"]).any():
        sys.exit("合併後有重複的影像，請檢查各批次")
    pr.to_csv(merged / "predictions.csv", index=False)
    iq.to_csv(merged / "image_quality_per_image.csv", index=False)
    boxes.to_csv(merged / "crop_boxes.csv", index=False)
    print(f"\n合併 {len(done)} 批：{pr.pid.nunique()} 張影像、{len(pr)} 筆預測")
    out = ROOT / f"results_{args.name}"
    run([py, str(ROOT / "scripts/04_evaluate.py"), "--config", args.config, "--work", str(merged),
         "--out", str(out), "--iq-csv", str(merged / "image_quality_per_image.csv")])
    final = Path(args.drive) / f"results_{args.name}"
    if final.exists():
        shutil.rmtree(final)
    shutil.copytree(out, final)
    shutil.copy(merged / "predictions.csv", final / "predictions_all.csv")
    shutil.copy(Path(args.config), final / "config_used.json")
    print(f"\n全部完成（本次 {(time.time() - t_all) / 60:.1f} 分鐘）。結果已存到 {final}")


if __name__ == "__main__":
    main()
