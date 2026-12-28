"""建立評估用的 test.csv（pid, bone_age, female, imgfile），並做資料洩漏檢查。

重要：ianpan/bone-age 用 RSNA 挑戰賽全部 14,036 張 training+validation 影像訓練。
用這個「固定、不重新訓練」的模型時，評估集只能用挑戰賽的 200 張 test set，
否則等於拿模型看過的影像考它（資料洩漏）。本腳本預設會比對作者公開的
split 清單（data/rsna_trainval_splits_ianpan.csv），一旦發現重疊就中止。

用法範例：
  python scripts/01_prepare_testset.py \
      --images-dir /data/rsna/test_images \
      --labels "/data/rsna/Bone age ground truth.xlsx" \
      --out data/test.csv

欄位名稱會自動偵測常見寫法（Case ID / id / pid；Ground truth bone age (months) / boneage；
Sex / male / female），偵測不到時用 --id-col --age-col --sex-col 指定。
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ID_CANDIDATES = ["pid", "id", "case id", "case_id", "image id"]
AGE_CANDIDATES = [
    "bone_age",
    "boneage",
    "ground truth bone age (months)",
    "bone age (months)",
    "bone age",
]
SEX_CANDIDATES = ["female", "male", "sex", "gender"]


def find_col(df, explicit, candidates, what):
    if explicit:
        return explicit
    lower = {c.strip().lower(): c for c in df.columns}
    for cand in candidates:
        if cand in lower:
            return lower[cand]
    sys.exit(f"找不到{what}欄位，現有欄位：{list(df.columns)}；請用參數指定")


def to_female(series, colname):
    name = colname.strip().lower()
    vals = series.astype(str).str.strip().str.lower()
    if name == "female":
        m = {"1": 1, "true": 1, "0": 0, "false": 0}
    elif name == "male":
        m = {"1": 0, "true": 0, "0": 1, "false": 1}
    else:
        m = {"f": 1, "female": 1, "m": 0, "male": 0}
    out = vals.map(m)
    if out.isna().any():
        bad = sorted(set(vals[out.isna()]))[:5]
        sys.exit(f"性別欄位 {colname} 有無法解析的值：{bad}")
    return out.astype(int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--labels", required=True, help=".csv 或 .xlsx")
    ap.add_argument("--out", default="data/test.csv")
    ap.add_argument("--id-col")
    ap.add_argument("--age-col")
    ap.add_argument("--sex-col")
    ap.add_argument("--ext", default=".png")
    ap.add_argument(
        "--train-splits",
        default=str(ROOT / "data/rsna_trainval_splits_ianpan.csv"),
        help="模型訓練用過的影像 ID 清單，用於洩漏檢查",
    )
    ap.add_argument(
        "--oof",
        action="store_true",
        help="Out-of-fold 模式：用 Kaggle 有標籤的訓練影像，只保留 fold 0/1/2，"
        "之後每張由沒看過它的子模型 net{fold} 預測",
    )
    ap.add_argument("--sample", type=int, default=None, help="OOF 模式下每個 fold 隨機抽 N 張（省時間）")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument(
        "--allow-overlap",
        action="store_true",
        help="只有在你自行重新訓練骨齡模型、且已另外確保切分正確時才使用",
    )
    args = ap.parse_args()

    lab = Path(args.labels)
    df = pd.read_excel(lab) if lab.suffix.lower() in {".xlsx", ".xls"} else pd.read_csv(lab)
    id_col = find_col(df, args.id_col, ID_CANDIDATES, "ID")
    age_col = find_col(df, args.age_col, AGE_CANDIDATES, "骨齡")
    sex_col = find_col(df, args.sex_col, SEX_CANDIDATES, "性別")
    print(f"使用欄位：ID={id_col!r} 骨齡={age_col!r} 性別={sex_col!r}")

    out = pd.DataFrame(
        {
            "pid": df[id_col].astype(int).astype(str),
            "bone_age": pd.to_numeric(df[age_col], errors="raise").astype(float),
            "female": to_female(df[sex_col], sex_col),
        }
    )
    if out["pid"].duplicated().any():
        sys.exit("ID 有重複")
    if (out["bone_age"] < 0).any() or (out["bone_age"] > 240).any():
        sys.exit("骨齡超出 0–240 月範圍，請確認單位是否為「月」")

    img_dir = Path(args.images_dir).resolve()
    out["imgfile"] = [str(img_dir / f"{p}{args.ext}") for p in out["pid"]]
    missing = [p for p, f in zip(out["pid"], out["imgfile"]) if not Path(f).is_file()]
    if missing:
        print(f"警告：{len(missing)} 張影像找不到，已排除（例：{missing[:5]}）")
        out = out[~out["pid"].isin(missing)]

    # ---- 資料洩漏檢查 ----
    sp = Path(args.train_splits)
    if args.oof:
        splits = pd.read_csv(sp, dtype={"pid": str})
        splits = splits[splits.fold.isin([0, 1, 2])][["pid", "fold"]]
        n0 = len(out)
        out = out.merge(splits, on="pid", how="inner")
        print(f"OOF：{n0} 張中有 {len(out)} 張屬於 fold 0/1/2（fold 3/4 被三個子模型都看過，已排除）")
        if args.sample:
            parts = [
                out[out.fold == f].sample(min(args.sample, int((out.fold == f).sum())), random_state=args.seed)
                for f in sorted(out.fold.unique())
            ]
            out = pd.concat(parts, ignore_index=True)
            print(f"每個 fold 抽樣 {args.sample} 張 → {len(out)} 張")
        print(out.groupby("fold").size().rename("張數").to_string())
    elif sp.is_file():
        train_ids = set(pd.read_csv(sp)["pid"].astype(str))
        overlap = sorted(set(out["pid"]) & train_ids)
        if overlap and not args.allow_overlap:
            sys.exit(
                f"資料洩漏：{len(overlap)} 張評估影像出現在骨齡模型的訓練集中"
                f"（例：{overlap[:5]}）。固定預訓練模型只能用 RSNA 挑戰賽 200 張 test set 評估。"
            )
        print(f"洩漏檢查通過：{len(out)} 張評估影像皆不在模型訓練用的 {len(train_ids)} 張之中")
    else:
        print(f"警告：找不到 {sp}，略過洩漏檢查")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(
        f"寫出 {args.out}：{len(out)} 張，女性 {int(out.female.sum())}，"
        f"骨齡 {out.bone_age.min():.0f}–{out.bone_age.max():.0f} 月（平均 {out.bone_age.mean():.1f}）"
    )


if __name__ == "__main__":
    main()
