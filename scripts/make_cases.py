"""分批執行後產生個案放大圖：挑 5–10 歲中 128 像素 Real-ESRGAN 預測偏移最大的幾張，
只為這幾張重新產生組別影像，再畫手指與手腕的放大比較圖。

  python scripts/make_cases.py --name clean --config config_clean_ft.json --test data/test_full.csv --store store
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def run(cmd):
    r = subprocess.run(cmd)
    if r.returncode != 0:
        sys.exit(f"指令失敗：{' '.join(cmd)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="clean")
    ap.add_argument("--config", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--store", required=True)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--level", default="128")
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-crop", action="store_true")
    args = ap.parse_args()

    res = Path(args.store) / f"results_{args.name}"
    pr = pd.read_csv(res / "predictions_all.csv", dtype={"pid": str, "level": str})
    w = pr.pivot(index="pid", columns="group", values="prediction")
    age = pr.drop_duplicates("pid").set_index("pid").bone_age
    shift = w[f"lr{args.level}_realesrgan"] - w["hr"]
    pick = shift[(age >= 60) & (age < 120)].sort_values(ascending=False).head(args.n).index
    cols = [c for c in ["hr", f"lr{args.level}_none", f"lr{args.level}_bicubic", f"lr{args.level}_realesrnet_ft",
                        f"lr{args.level}_realesrnet", f"lr{args.level}_realesrgan"] if c in w.columns]
    table = w.loc[pick, cols].round(1)
    table.insert(0, "true", age[pick])
    print(table.to_string())
    table.to_csv(res / "cases_table.csv")

    test = pd.read_csv(args.test, dtype={"pid": str})
    work = ROOT / f"work_{args.name}_cases"
    cases = ROOT / "data" / f"{args.name}_cases.csv"
    test[test.pid.isin(pick)].to_csv(cases, index=False)
    dev = ["--device", args.device] if args.device else []
    py = sys.executable
    run([py, str(ROOT / "scripts/02_make_groups.py"), "--config", args.config, "--test", str(cases),
         "--work", str(work), *dev, *(["--no-crop"] if args.no_crop else [])])
    pr[pr.pid.isin(pick)].to_csv(work / "predictions.csv", index=False)
    pids = list(pick)
    for name, zoom in [("fingers", ["0.15", "0.08", "0.70", "0.35"]), ("wrist", ["0.30", "0.62", "0.40", "0.30"])]:
        out = res / f"cases_{name}"
        if out.exists():
            shutil.rmtree(out)
        run([py, str(ROOT / "scripts/05_visualize.py"), "--work", str(work), "--out", str(out),
             "--level", args.level, "--zoom", *zoom, "--pids", *pids])
    print(f"個案圖已存到 {res}/cases_fingers 與 cases_wrist")


if __name__ == "__main__":
    main()
