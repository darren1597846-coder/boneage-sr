"""用同一個固定的骨齡模型對所有組別推論。

  python scripts/03_predict.py                 # 正式：ianpan/bone-age（需能連 Hugging Face）
  python scripts/03_predict.py --backend dummy # 只測試管線，數字無意義

輸出 work/predictions.csv：pid, group, level, method, bone_age, female, prediction
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bsr.common import load_config, read_gray, set_seed  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config.json"))
    ap.add_argument("--test", default="data/test.csv")
    ap.add_argument("--work", default="work")
    ap.add_argument("--backend", choices=["hf", "dummy"], default="hf")
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    work = Path(args.work)
    test = pd.read_csv(args.test, dtype={"pid": str}).set_index("pid")
    groups = pd.read_csv(work / "groups.csv", dtype={"pid": str, "level": str})
    groups = groups.join(test[["bone_age", "female"]], on="pid")

    preds = []
    t0 = time.time()
    if args.backend == "dummy":
        from bsr.boneage import DummyBoneAgeModel

        print("警告：使用 dummy 模型，只驗證流程，結果沒有任何意義！")
        model = DummyBoneAgeModel(test["bone_age"].to_dict())
        for r in groups.itertuples(index=False):
            preds.append(model.predict_one(read_gray(r.path), r.pid))
    else:
        from bsr.boneage import BoneAgeModel

        bm = cfg["bone_age_model"]
        model = BoneAgeModel(
            bm["repo"],
            bm["revision"],
            members=bm["members"],
            device=args.device,
            hist_match=cfg["histogram_matching"],
        )
        oof = "fold" in test.columns
        if oof:
            # 每張影像只交給「訓練時沒看過它」的子模型 net{fold}
            groups = groups.join(test[["fold"]], on="pid")
            groups["members"] = "net" + groups["fold"].astype(int).astype(str)
            print("OOF 模式：依 fold 使用 net0/net1/net2，不使用 ensemble")
        else:
            groups["members"] = bm["members"]
        groups = groups.reset_index(drop=True)
        pred_arr = [None] * len(groups)
        for mem, sub in groups.groupby("members"):
            idx = list(sub.index)
            for s in range(0, len(idx), args.batch_size):
                ii = idx[s : s + args.batch_size]
                imgs = [read_gray(groups.at[i, "path"]) for i in ii]
                fem = [int(groups.at[i, "female"]) for i in ii]
                for i, p in zip(ii, model.predict(imgs, fem, members=mem).tolist()):
                    pred_arr[i] = p
                done = min(s + args.batch_size, len(idx))
                if done == len(idx) or (s // args.batch_size) % 50 == 0:
                    print(f"[{mem} {done}/{len(idx)}] {time.time() - t0:.0f}s", flush=True)
        preds = pred_arr

    groups["prediction"] = preds
    groups["backend"] = args.backend
    out = work / "predictions.csv"
    groups.drop(columns=["path", "params"]).to_csv(out, index=False)
    print(f"寫出 {out}")


if __name__ == "__main__":
    main()
