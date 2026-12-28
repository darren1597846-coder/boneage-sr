"""個案檢查：把同一張影像的各組結果並排，含局部放大，並標上各組預測骨齡。

  python scripts/05_visualize.py --pids 4360 4361 --zoom 0.30 0.55 0.40 0.30
  python scripts/05_visualize.py --worst 5      # 自動挑 SR 造成預測偏移最大的 5 張

--zoom x y w h 為相對於（裁切後）影像的比例座標。手部 X 光裁切後，
遠端橈尺骨生長板大約在下方中央，掌指骨骨骺在中上方；請依實際影像調整。
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bsr.common import read_gray  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="work")
    ap.add_argument("--out", default="results/cases")
    ap.add_argument("--pids", nargs="*")
    ap.add_argument("--worst", type=int, default=0)
    ap.add_argument("--level", default=None, help="只顯示某劣化等級（例如 128）")
    ap.add_argument("--zoom", nargs=4, type=float, default=[0.30, 0.62, 0.40, 0.30])
    args = ap.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    work = Path(args.work)
    g = pd.read_csv(work / "groups.csv", dtype={"pid": str, "level": str})
    pr = pd.read_csv(work / "predictions.csv", dtype={"pid": str, "level": str})
    g = g.merge(pr[["pid", "group", "prediction", "bone_age"]], on=["pid", "group"])
    if args.level:
        g = g[(g.level == args.level) | (g.group == "hr")]

    pids = list(args.pids or [])
    if args.worst:
        w = pr.pivot(index="pid", columns="group", values="prediction")
        sr_cols = [c for c in w.columns if c.endswith(("realesrgan", "realesrnet"))]
        shift = w[sr_cols].sub(w["hr"], axis=0).abs().max(axis=1)
        pids += list(shift.sort_values(ascending=False).head(args.worst).index)
    if not pids:
        sys.exit("請指定 --pids 或 --worst")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    zx, zy, zw, zh = args.zoom
    for pid in pids:
        sub = g[g.pid == pid].reset_index(drop=True)
        n = len(sub)
        fig, axes = plt.subplots(2, n, figsize=(2.2 * n, 5.2), dpi=130)
        for j, r in sub.iterrows():
            im = read_gray(r.path)
            h, w = im.shape
            x0, y0, ww, hh = int(zx * w), int(zy * h), int(zw * w), int(zh * h)
            axes[0, j].imshow(im, cmap="gray", vmin=0, vmax=255)
            axes[0, j].add_patch(patches.Rectangle((x0, y0), ww, hh, fill=False, ec="y", lw=0.8))
            axes[0, j].set_title(f"{r.group}\npred {r.prediction:.1f}", fontsize=7)
            axes[1, j].imshow(im[y0 : y0 + hh, x0 : x0 + ww], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            for a in axes[:, j]:
                a.axis("off")
        fig.suptitle(f"pid {pid}  true bone age {sub.bone_age.iloc[0]:.0f} mo", fontsize=9)
        fig.tight_layout()
        fig.savefig(out / f"case_{pid}.png")
        plt.close(fig)
        print(f"寫出 {out / f'case_{pid}.png'}")


if __name__ == "__main__":
    main()
