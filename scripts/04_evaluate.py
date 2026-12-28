"""評估：骨齡準確度（主要結果）與影像品質（次要、分開呈現）。

骨齡（每組）：MAE、RMSE、bias、MAE 的 bootstrap 95% CI、|誤差| > 門檻的比例、
             相對 hr 組預測的平均偏移（prediction shift，衡量「影像處理改變了多少答案」）。
成對比較：同一批影像在不同組別之間是「配對」資料，因此用
  ΔMAE = mean(|e_A| − |e_B|) + 配對 bootstrap 95% CI + Wilcoxon signed-rank，
  並對所有比較做 Holm 多重比較校正。
  比較兩類：(a) 每組 vs hr；(b) 同一劣化等級內，各修復方法 vs none。
影像品質（每組）：PSNR、SSIM，參考影像為 hr 組（裁切後 HR 以 INTER_AREA 縮到 512，
  也就是模型實際能看到的最佳影像）。這兩個指標只描述像素相似度，不代表診斷資訊被正確還原。

輸出 results/：summary.csv、comparisons.csv、image_quality_per_image.csv、report.md、
  mae_vs_resolution.png、psnr_vs_error.png
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bsr.common import load_config, read_gray  # noqa: E402


def boot_ci(values, n, rng):
    values = np.asarray(values)
    idx = rng.integers(0, len(values), size=(n, len(values)))
    means = values[idx].mean(1)
    return np.percentile(means, [2.5, 97.5])


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config.json"))
    ap.add_argument("--work", default="work")
    ap.add_argument("--out", default="results")
    ap.add_argument("--skip-image-quality", action="store_true")
    ap.add_argument(
        "--iq-csv",
        default=None,
        help="已算好的逐張影像品質（分批執行後合併用），提供時不再讀影像",
    )
    args = ap.parse_args()

    cfg = load_config(args.config)
    rng = np.random.default_rng(cfg["seed"])
    nboot = cfg["bootstrap_iterations"]
    thr = cfg["clinically_significant_error_months"]
    work, out = Path(args.work), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    pr = pd.read_csv(work / "predictions.csv", dtype={"pid": str, "level": str})
    backend = pr["backend"].iloc[0]
    pr["err"] = pr["prediction"] - pr["bone_age"]
    pr["abs_err"] = pr["err"].abs()
    wide_abs = pr.pivot(index="pid", columns="group", values="abs_err")
    wide_pred = pr.pivot(index="pid", columns="group", values="prediction")
    # 只用「所有組別都有結果」的影像，確保每組樣本完全相同
    complete = wide_abs.dropna().index
    pr = pr[pr.pid.isin(complete)]
    wide_abs, wide_pred = wide_abs.loc[complete], wide_pred.loc[complete]
    meta = pr.drop_duplicates("group").set_index("group")[["level", "method"]]

    # ---------- 影像品質 ----------
    iq = None
    if args.iq_csv:
        iq = pd.read_csv(args.iq_csv, dtype={"pid": str})
        iq = iq[iq.pid.isin(complete)]
        iq.to_csv(out / "image_quality_per_image.csv", index=False)
    elif not args.skip_image_quality:
        g = pd.read_csv(work / "groups.csv", dtype={"pid": str, "level": str})
        g = g[g.pid.isin(complete)]
        ref_paths = g[g.group == "hr"].set_index("pid")["path"]
        recs = []
        for r in g[g.group != "hr"].itertuples(index=False):
            a, b = read_gray(ref_paths[r.pid]), read_gray(r.path)
            recs.append(
                dict(
                    pid=r.pid,
                    group=r.group,
                    psnr=peak_signal_noise_ratio(a, b, data_range=255),
                    ssim=structural_similarity(a, b, data_range=255),
                )
            )
        iq = pd.DataFrame(recs)
        iq.to_csv(out / "image_quality_per_image.csv", index=False)

    # ---------- 每組摘要 ----------
    summ = []
    for grp in wide_abs.columns:
        sub = pr[pr.group == grp].set_index("pid").loc[complete]
        lo, hi = boot_ci(sub.abs_err.values, nboot, rng)
        shift = (wide_pred[grp] - wide_pred["hr"]).abs()
        row = dict(
            group=grp,
            level=meta.loc[grp, "level"],
            method=meta.loc[grp, "method"],
            n=len(sub),
            MAE=mean_absolute_error(sub.bone_age, sub.prediction),
            MAE_CI95_low=lo,
            MAE_CI95_high=hi,
            RMSE=float(np.sqrt(mean_squared_error(sub.bone_age, sub.prediction))),
            bias=sub.err.mean(),
            pct_abs_err_gt_thr=(sub.abs_err > thr).mean() * 100,
            mean_shift_vs_hr=shift.mean(),
            pct_shift_gt_thr=(shift > thr).mean() * 100,
        )
        if iq is not None and grp != "hr":
            q = iq[iq.group == grp]
            row.update(PSNR=q.psnr.mean(), SSIM=q.ssim.mean())
        summ.append(row)
    summ = pd.DataFrame(summ)
    order = {"hr": 0, "none": 1, "bicubic": 2, "realesrnet_ft": 3, "realesrnet": 4, "realesrgan": 5}
    summ["_l"] = summ.level.map(lambda v: -1 if v == "hr" else -int(v))
    summ["_m"] = summ.method.map(order)
    summ = summ.sort_values(["_l", "_m"]).drop(columns=["_l", "_m"])
    summ.to_csv(out / "summary.csv", index=False)

    # ---------- 各年齡層偏差（預測 − 真實，月） ----------
    bins = [0, 60, 120, 168, 10_000]
    labels = ["<5y (0-59m)", "5-10y (60-119m)", "10-14y (120-167m)", ">=14y (168m+)"]
    pr["age_bin"] = pd.cut(pr.bone_age, bins, labels=labels, right=False)
    age_bias = pr.pivot_table(index="group", columns="age_bin", values="err", aggfunc="mean", observed=False)
    age_bias = age_bias.reindex(index=list(summ.group), columns=labels)
    age_n = pr[pr.group == "hr"].age_bin.value_counts().reindex(labels).fillna(0)
    age_bias.loc["n"] = age_n.to_numpy()
    age_bias.round(2).to_csv(out / "bias_by_age.csv")

    # ---------- 成對比較 ----------
    comps = []
    for grp in wide_abs.columns:
        if grp == "hr":
            continue
        comps.append((grp, "hr"))
        lvl, m = meta.loc[grp, "level"], meta.loc[grp, "method"]
        base = f"lr{lvl}_none"
        if m != "none" and base in wide_abs.columns:
            comps.append((grp, base))
        # 關鍵比較：X 光微調後的 SR 是否比原版 RealESRNet 好
        if m == "realesrnet_ft" and f"lr{lvl}_realesrnet" in wide_abs.columns:
            comps.append((grp, f"lr{lvl}_realesrnet"))
    crow = []
    for a, b in comps:
        d = (wide_abs[a] - wide_abs[b]).values
        lo, hi = boot_ci(d, nboot, rng)
        p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
        crow.append(dict(group=a, vs=b, n=len(d), delta_MAE=d.mean(), CI95_low=lo, CI95_high=hi, p_wilcoxon=p))
    comp = pd.DataFrame(crow)
    comp["p_holm"] = holm(comp.p_wilcoxon)
    comp["significant_0.05"] = comp.p_holm < 0.05
    comp.to_csv(out / "comparisons.csv", index=False)

    # ---------- 圖 ----------
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"none": "#7f7f7f", "bicubic": "#1f77b4", "realesrnet": "#2ca02c", "realesrgan": "#d62728", "realesrnet_ft": "#9467bd"}
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    lr = summ[summ.level != "hr"].copy()
    lr["L"] = lr.level.astype(int)
    for m, sub in lr.groupby("method"):
        sub = sub.sort_values("L")
        yerr = [sub.MAE - sub.MAE_CI95_low, sub.MAE_CI95_high - sub.MAE]
        ax.errorbar(sub.L, sub.MAE, yerr=yerr, marker="o", capsize=3, label=m, color=colors.get(m))
    hr_mae = summ.loc[summ.group == "hr", "MAE"].item()
    ax.axhline(hr_mae, ls="--", color="k", lw=1, label=f"hr ({hr_mae:.2f})")
    ax.set_xscale("log", base=2)
    ax.set_xticks(sorted(lr.L.unique()))
    ax.set_xticklabels([str(v) for v in sorted(lr.L.unique())])
    ax.invert_xaxis()
    ax.set_xlabel("Low-resolution longest side (px)  ← more degradation")
    ax.set_ylabel("Bone-age MAE (months), 95% CI")
    ax.set_title("Bone-age error vs. input resolution")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "mae_vs_resolution.png")
    plt.close(fig)

    if iq is not None:
        fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
        sub = summ[summ.group != "hr"]
        for r in sub.itertuples():
            ax.scatter(r.PSNR, r.MAE, color=colors.get(r.method), s=30)
            ax.annotate(r.group, (r.PSNR, r.MAE), fontsize=6, xytext=(3, 3), textcoords="offset points")
        ax.set_xlabel("PSNR vs. hr (dB)")
        ax.set_ylabel("Bone-age MAE (months)")
        ax.set_title("Image fidelity vs. bone-age accuracy (one point per group)")
        fig.tight_layout()
        fig.savefig(out / "psnr_vs_error.png")
        plt.close(fig)

    # ---------- 報告 ----------
    fmt = lambda v: f"{v:.2f}" if isinstance(v, float) else str(v)  # noqa: E731
    lines = [
        "# 骨齡 × 影像修復 實驗結果",
        "",
        f"- 骨齡模型 backend：**{backend}**" + ("（⚠ dummy：僅驗證流程，數字無意義）" if backend == "dummy" else ""),
        f"- 評估影像數：{len(complete)}（所有組別樣本完全相同）",
        f"- 臨床顯著誤差門檻：{thr} 個月（待與指導老師確認）",
        "",
        "## 各組摘要",
        "",
        "| 組別 | MAE (95% CI) | RMSE | bias | |誤差|>門檻 % | 相對 hr 平均偏移 | PSNR | SSIM |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in summ.itertuples():
        lines.append(
            f"| {r.group} | {r.MAE:.2f} ({r.MAE_CI95_low:.2f}–{r.MAE_CI95_high:.2f}) | {r.RMSE:.2f} | "
            f"{r.bias:+.2f} | {r.pct_abs_err_gt_thr:.1f} | {r.mean_shift_vs_hr:.2f} | "
            f"{fmt(getattr(r, 'PSNR', float('nan')))} | {fmt(getattr(r, 'SSIM', float('nan')))} |"
        )
    lines += [
        "",
        "## 成對比較（ΔMAE = A − B，負值代表 A 較準）",
        "",
        "| A | B | ΔMAE | 95% CI | Wilcoxon p | Holm p |",
        "|---|---|---|---|---|---|",
    ]
    for r in comp.itertuples():
        lines.append(
            f"| {r.group} | {r.vs} | {r.delta_MAE:+.2f} | {r.CI95_low:+.2f} ~ {r.CI95_high:+.2f} | "
            f"{r.p_wilcoxon:.3g} | {r.p_holm:.3g} |"
        )
    lines += [
        "",
        "![MAE vs resolution](mae_vs_resolution.png)",
        "",
        "![PSNR vs error](psnr_vs_error.png)" if iq is not None else "",
        "",
        "> 解讀提醒：PSNR/SSIM 較高不代表骨齡較準；請以骨齡 MAE 與成對比較為主要結論，"
        "並搭配 05_visualize.py 的局部放大圖檢查骨骺、生長板是否被 SR 改變。",
    ]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(summ.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"\n結果已寫入 {out}/")


if __name__ == "__main__":
    main()
